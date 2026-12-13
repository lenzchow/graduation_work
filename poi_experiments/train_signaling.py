#!/usr/bin/env python
"""Smoke-train and generate POI sequences with the Chapter 3 SignalingTraj core."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "SignalingTraj_exp" / "SignalingTraj"
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from poi_data import batch_by_length, load_prepared, write_jsonl
from poi_node2vec import load_or_train_node2vec
from models.diff_module import diff_CSDI
from models.model import Diff_RNTraj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "signaling")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=16, help="maximum training sequences per epoch; 0 means all")
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=8)
    parser.add_argument("--variant", choices=("full", "embed", "graph", "node2vec"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.generate, args.diffusion_steps) < 1:
        parser.error("epochs, batch-size, generate, and diffusion-steps must be positive")

    data = load_prepared(args.data)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    if args.variant == "embed":
        embedding_array = np.eye(len(data.poi_ids), dtype=np.float32)
        embedding_source = "POI identity one-hot; VGAE removed"
    elif args.variant == "node2vec":
        embedding_array = load_or_train_node2vec(data, dim=64, seed=args.seed)
        embedding_source = "Node2Vec (p=q=1) on the train-only POI transition graph"
    else:
        embedding_array = data.embeddings
        embedding_source = "train-only VGAE"
    embeddings = torch.as_tensor(embedding_array, dtype=torch.float32, device=device)
    # The SignalingTraj constraint treats observed directed training transitions as valid.
    adjacency = torch.as_tensor(data.transition > 0, dtype=torch.float32, device=device)
    beta = torch.linspace(1e-4, 2e-2, args.diffusion_steps, device=device)
    alpha = 1.0 - beta
    diffusion = {"T": args.diffusion_steps, "alpha": alpha, "alpha_bar": torch.cumprod(alpha, dim=0)}

    denoiser = diff_CSDI(channels=32, inputdim=embeddings.shape[1], num_steps=args.diffusion_steps,
                         embedding_dim=64, pre_dim=embeddings.shape[1], rdcl=2)
    model = Diff_RNTraj(denoiser, diffusion).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    max_train = None if args.max_train == 0 else args.max_train
    history = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for length, rows in batch_by_length(data.train, args.batch_size, max_train):
            indices = torch.as_tensor([row["poi_indices"] for row in rows], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            noise_loss, graph_loss, x0_loss = model(adjacency, embeddings, indices)
            graph_weight = 0.0 if args.variant == "graph" else 1.0
            loss = noise_loss + graph_weight * graph_loss + x0_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            values = {"length": length, "count": len(rows), "loss": float(loss.detach().cpu()),
                      "noise": float(noise_loss.detach().cpu()), "transition": float(graph_loss.detach().cpu()),
                      "reconstruction": float(x0_loss.detach().cpu())}
            losses.append(values)
        if not losses:
            raise ValueError("No train sequences available for SignalingTraj")
        history.append(losses)
        print(f"epoch={epoch}/{args.epochs} batches={len(losses)} mean_loss={np.mean([r['loss'] for r in losses]):.5f}", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "poi_experiments" / "runs" / f"signaling_{args.variant}_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    lengths = np.asarray([len(row["poi_indices"]) for row in data.train], dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    generated = []
    model.eval()
    with torch.no_grad():
        while len(generated) < args.generate:
            length = int(rng.choice(lengths))
            amount = min(args.batch_size, args.generate - len(generated))
            samples = model.generate_data(adjacency, embeddings, amount, length, embeddings.shape[1])
            for sequence in samples.detach().cpu().numpy().tolist():
                original_ids = [data.poi_ids[int(index)] for index in sequence]
                coords = data.coords[np.asarray(sequence, dtype=np.int64)].tolist()
                generated.append({"trajectory_index": len(generated), "poi_indices": sequence,
                                  "original_poi_ids": original_ids, "coordinates_lat_lon": coords,
                                  "window_hours": 24, "time_output": "not modeled by Chapter 3 SignalingTraj"})

    write_jsonl(run_dir / "generated.jsonl", generated)
    summary = {
        "model": "SignalingTraj",
        "variant": args.variant,
        "embedding_source": embedding_source,
        "graph_constraint_weight": 0.0 if args.variant == "graph" else 1.0,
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
        "time_metric_applicable": False,
        "time_metric_note": "The Chapter 3 SignalingTraj core generates POI sequences only; no synthetic times were invented.",
        "time_semantics": "the Chapter 3 SignalingTraj core generates POI sequences only; no synthetic times were invented",
        "history": history,
        "artifacts": ["model.pt", "generated.jsonl", "run.json"],
    }
    (run_dir / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SignalingTraj POI smoke complete: {len(generated)} trajectories -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
