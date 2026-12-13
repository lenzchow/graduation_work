#!/usr/bin/env python
"""Smoke-train and generate POI/time records with the Chapter 4 CoST-Diff core."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "CoST-Diff_exp" / "CoST-Diff"
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from poi_data import batch_by_length, load_prepared, write_jsonl
from poi_baseline_utils import truncate_at_window_end
from poi_node2vec import load_or_train_node2vec
from models.diff_module import diff_CSDI
from models.model import Diff_RNTraj


def make_buckets(records: list[dict]):
    indices, times, slots, weekdays, bucket_records = {}, {}, {}, {}, {}
    for index, row in enumerate(records):
        length = len(row["poi_indices"])
        indices.setdefault(length, []).append(row["poi_indices"])
        times.setdefault(length, []).append(row["times_minutes"])
        slots.setdefault(length, []).append(row["slots"])
        weekdays.setdefault(length, []).append(int(row["weekday"]))
        bucket_records.setdefault(length, []).append(row)
    return indices, times, slots, weekdays, bucket_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-train", type=int, default=4, help="maximum training sequences per epoch; 0 means all")
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--diffusion-steps", type=int, default=8)
    parser.add_argument("--rdcl-layers", type=int, default=1)
    parser.add_argument("--variant", choices=("full", "node2vec", "lstm", "transformer", "context", "kl_loss"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.generate, args.diffusion_steps, args.rdcl_layers) < 1:
        parser.error("epochs, batch-size, generate, diffusion-steps, and rdcl-layers must be positive")

    data = load_prepared(args.data)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.variant == "node2vec":
        embedding_array = load_or_train_node2vec(data, dim=64, seed=args.seed)
        embedding_source = "Node2Vec (p=q=1) on the train-only POI transition graph"
    else:
        embedding_array = data.embeddings
        embedding_source = "train-only VGAE"
    embeddings = torch.as_tensor(embedding_array, dtype=torch.float32, device=device)
    # CoST's loss expects 1 for a disallowed transition; construct it from train-only edges.
    valid = data.transition > 0
    invalid = (~valid).astype(np.float32)
    np.fill_diagonal(invalid, 0.0)
    forbidden_transition = torch.as_tensor(invalid, dtype=torch.float32, device=device)

    category_ids = data.category_ids + 1  # reserve 0 for embedding padding
    coords_scaled = data.node_features[:, :2]
    cond_features = np.column_stack((coords_scaled, category_ids, data.grid_ids)).astype(np.float32)
    cond_feat = torch.as_tensor(cond_features, dtype=torch.float32, device=device)
    counts = np.bincount(np.concatenate([row["poi_indices"] for row in data.train]), minlength=len(data.poi_ids)).astype(np.float32)
    real_freq = torch.as_tensor(counts / counts.sum(), dtype=torch.float32, device=device)

    beta = torch.linspace(1e-4, 2e-2, args.diffusion_steps, device=device)
    alpha = 1.0 - beta
    diffusion = {"T": args.diffusion_steps, "alpha": alpha, "alpha_bar": torch.cumprod(alpha, dim=0)}
    module_type = args.variant if args.variant in ("lstm", "transformer") else "none"
    use_context = args.variant != "context"
    model_args = SimpleNamespace(embedding_hour_dim=64, pre_trained_dim=64, use_fourier=True,
                                 tim_dec_linear_hid1=64, module_type=module_type, rdcl=args.rdcl_layers,
                                 use_context=use_context,
                                 tf_nhead=4, tf_layers=1, tf_dropout=0.0)
    denoiser = diff_CSDI(channels=32, inputdim=128, num_steps=args.diffusion_steps,
                         embedding_dim=64, rdcl=args.rdcl_layers, args=model_args)
    model = Diff_RNTraj(denoiser, diffusion, model_args, n_ac=data.category_count + 1,
                        n_dist=data.grid_count + 1, device=device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    max_train = None if args.max_train == 0 else args.max_train
    history = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for length, rows in batch_by_length(data.train, args.batch_size, max_train):
            ids = torch.as_tensor([row["poi_indices"] for row in rows], dtype=torch.long, device=device)
            times = torch.as_tensor([row["times_minutes"] for row in rows], dtype=torch.float32, device=device)
            gaps = torch.as_tensor([row["inter_event_gaps_minutes"] for row in rows], dtype=torch.float32, device=device)
            slots = torch.as_tensor([row["slots"] for row in rows], dtype=torch.long, device=device)
            weekdays = torch.as_tensor([[row["weekday"]] for row in rows], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            noise, graph, reconstruction, time_loss, frequency = model(
                forbidden_transition, embeddings, gaps, ids, times, cond_feat, slots, weekdays, real_freq
            )
            spatial_kl_weight = 0.0 if args.variant == "kl_loss" else 0.5
            loss = noise + graph + reconstruction + time_loss + spatial_kl_weight * frequency
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite CoST-Diff POI loss at epoch {epoch}, length {length}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append({"length": length, "count": len(rows), "loss": float(loss.detach().cpu()),
                           "noise": float(noise.detach().cpu()), "transition": float(graph.detach().cpu()),
                           "reconstruction": float(reconstruction.detach().cpu()),
                           "time_interval": float(time_loss.detach().cpu()),
                           "frequency": float(frequency.detach().cpu())})
        if not losses:
            raise ValueError("No train sequences available for CoST-Diff")
        history.append(losses)
        print(f"epoch={epoch}/{args.epochs} batches={len(losses)} mean_loss={np.mean([r['loss'] for r in losses]):.5f}", flush=True)

    train_buckets = make_buckets(data.train)
    index_buckets, time_buckets, slot_buckets, weekday_buckets, record_buckets = train_buckets
    rng = np.random.default_rng(args.seed)
    length_values = np.asarray([len(row["poi_indices"]) for row in data.train], dtype=np.int64)
    time_window_truncated_sequences = 0
    time_window_truncated_events = 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "poi_experiments" / "runs" / f"costdiff_{args.variant}_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    generated = []
    model.eval()
    with torch.no_grad():
        while len(generated) < args.generate:
            length = int(rng.choice(length_values))
            amount = min(args.batch_size, args.generate - len(generated))
            dt, ids, source_indices = model.generate_data(
                forbidden_transition, embeddings, amount, length, 64, None, None,
                cond_feat, index_buckets, time_buckets, slot_buckets, weekday_buckets
            )
            ids_np = ids.detach().cpu().numpy()
            dt_np = dt.detach().cpu().numpy()
            source_np = source_indices.detach().cpu().numpy().reshape(-1)
            source_rows = record_buckets[length]
            for sequence, gaps, source_bucket_index in zip(ids_np, dt_np, source_np):
                source = source_rows[int(source_bucket_index)]
                start_minute = float(source["times_minutes"][0])
                event_times = [start_minute]
                generated_gaps = np.maximum(np.asarray(gaps[:-1], dtype=np.float64), 0.0)
                for gap in generated_gaps:
                    event_times.append(event_times[-1] + float(gap))
                sequence = [int(value) for value in sequence]
                if len(sequence) != len(event_times):
                    raise RuntimeError("CoST-Diff location and event-time lengths differ before serialization")
                if not sequence:
                    raise RuntimeError("CoST-Diff generation produced an empty trajectory")
                sequence, event_times, removed_events = truncate_at_window_end(sequence, event_times)
                if removed_events:
                    time_window_truncated_sequences += 1
                    time_window_truncated_events += removed_events
                original_ids = [data.poi_ids[index] for index in sequence]
                coords = data.coords[np.asarray(sequence, dtype=np.int64)].tolist()
                generated.append({
                    "trajectory_index": len(generated),
                    "poi_indices": sequence,
                    "original_poi_ids": original_ids,
                    "coordinates_lat_lon": coords,
                    "arrival_minutes": event_times,
                    "inter_event_gaps_minutes": np.diff(event_times).tolist(),
                    "events_truncated_at_window_end": removed_events,
                    "weekday": int(source["weekday"]),
                    "source_sequence_index": int(source["sequence_index"]),
                    "source_bucket_index": int(source_bucket_index),
                    "window_hours": 24,
                    "time_semantics": "check-in event time; gaps are inter-event intervals, not dwell duration",
                })

    write_jsonl(run_dir / "generated.jsonl", generated)
    summary = {
        "model": "CoST-Diff",
        "variant": args.variant,
        "embedding_source": embedding_source,
        "denoiser_backbone": module_type,
        "rdcl_layers": args.rdcl_layers,
        "context_module_enabled": use_context,
        "spatial_kl_weight": 0.0 if args.variant == "kl_loss" else 0.5,
        "dataset": "Marionette Istanbul",
        "device": str(device),
        "epochs": args.epochs,
        "max_train_sequences_per_epoch": args.max_train,
        "train_sequences_seen": sum(row["count"] for epoch in history for row in epoch),
        "train_batches": sum(len(epoch) for epoch in history),
        "diffusion_steps": args.diffusion_steps,
        "vocabulary_size": len(data.poi_ids),
        "generated_sequences": len(generated),
        "generated_length_min_max": [min(map(len, (row["poi_indices"] for row in generated))), max(map(len, (row["poi_indices"] for row in generated)))],
        "generated_poi_in_vocabulary": all(0 <= poi < len(data.poi_ids) for row in generated for poi in row["poi_indices"]),
        "generated_times_inside_24h": all(all(0 <= t < 1440 for t in row["arrival_minutes"]) for row in generated),
        "time_boundary_policy": "truncate at the first event with time >= 1440 minutes and truncate the aligned POI suffix",
        "sequences_truncated_at_window_end": time_window_truncated_sequences,
        "events_truncated_at_window_end": time_window_truncated_events,
        "time_metric_applicable": True,
        "time_metric_note": "CoST-Diff generates event times; inter-check-in gaps are not dwell durations.",
        "condition_source_pairs": len(generated),
        "condition_source_indices_valid": all(0 <= row["source_sequence_index"] < len(data.train) for row in generated),
        "node_condition_mapping": "POI category id and derived 1-km grid cell; normalized coordinates are static attributes",
        "time_conditions": "supplied weekday, start check-in minute, and event slots derived from arrival_times",
        "time_semantics": "inter-check-in intervals, not dwell duration",
        "transition_constraint": "train-only complement of observed directed POI transitions (1=disallowed)",
        "history": history,
        "artifacts": ["model.pt", "generated.jsonl", "run.json"],
    }
    (run_dir / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"CoST-Diff POI smoke complete: {len(generated)} trajectories -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
