#!/usr/bin/env python3
"""Adapt CoST-Diff user-day splits to MIRAGE's marked temporal-point-process input."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
MIRAGE_CODE = BASE / "mirage" / "MIRAGE-main" / "code"
sys.path[:0] = [str(BASE), str(MIRAGE_CODE)]

from dpp.data.batch import Batch
from dpp.data.dataset import SequenceDataset
from dpp.data.sequence import Sequence
from dpp.models.model import MODEL
from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated


def build_sequences(data, category_ids):
    sequences = []
    for index, (stations, elapsed, start_minute) in enumerate(zip(
        data.train_sequences, data.train_times, data.train_start_minutes
    ), start=1):
        absolute = np.asarray(elapsed, dtype=np.float64) + float(start_minute)
        inter_times = [float(absolute[0] / 1440.0)]
        inter_times.extend((np.diff(absolute) / 1440.0).tolist())
        inter_times.append(max(1e-6, (1440.0 - absolute[-1]) / 1440.0))
        marks = [category_ids[str(data.index_to_areacode[str(station)])] for station in stations]
        revisit = []
        seen = set()
        for station in stations:
            revisit.append(int(station in seen))
            seen.add(station)
        gps = [data.index_to_lat_lon[str(station)] for station in stations]
        sequences.append(Sequence(
            inter_times=inter_times,
            checkins=[station + 1 for station in stations],
            gps=gps,
            day_hour=[int((time // 60) % 24) for time in absolute],
            seq_idx=[index],
            marks=marks,
            revisit=revisit,
        ))
    return sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--vae-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--generate-batch-size", type=int, default=32)
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = load_operator_data(ROOT, args.operator)
    categories = sorted({str(data.index_to_areacode[str(i)]) for i in range(data.vocabulary_size)})
    category_ids = {category: i + 1 for i, category in enumerate(categories)}
    sequences = build_sequences(data, category_ids)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE / "mirage" / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_ragged_npz(run_dir / "adapted_train.npz", {
        "inter_times_days": [sequence.inter_times.numpy() for sequence in sequences],
        "station_indices_plus_padding": [sequence.checkins.numpy() for sequence in sequences],
        "area_mark_ids": [sequence.marks.numpy() for sequence in sequences],
        "gps_lat_lon": [sequence.gps.numpy() for sequence in sequences],
        "day_hour": [sequence.day_hour.numpy() for sequence in sequences],
        "revisit_flags": [sequence.revisit.numpy() for sequence in sequences],
    })
    (run_dir / "adaptation.json").write_text(json.dumps({
        "baseline": "mirage", "operator": args.operator,
        "area_code_to_mark_id": category_ids,
        "train_trajectories": len(sequences),
        "length_quota_source": "training trajectory-length histogram",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dataset = SequenceDataset(sequences, num_marks=len(categories) + 1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=Batch.from_list)
    log_mean, log_std = dataset.get_inter_time_statistics()
    gps = {i + 1: f"{data.index_to_lat_lon[str(i)][0]},{data.index_to_lat_lon[str(i)][1]}"
           for i in range(data.vocabulary_size)}
    poi_category = {i + 1: category_ids[str(data.index_to_areacode[str(i)])]
                    for i in range(data.vocabulary_size)}
    model = MODEL(
        num_marks=len(categories) + 1, sequence_count=len(dataset) + 1,
        num_locations=data.vocabulary_size + 1,
        mean_log_inter_time=float(log_mean), std_log_inter_time=max(1e-4, float(log_std)),
        tpp_sequence_embedding_size=32, context_size=64,
        tpp_mark_embedding_size=32, time_interval_embedding_size=32,
        tpp_loc_embedding_size=32, tpp_time_embedding_size=16,
        tpp_num_mix_components=16, vae_hidden=32, vae_latent=8,
        vae_mse_lambda=1.0, poi_category=poi_category,
        poi_gps_dict=gps, tpp_sequential_type="GRU",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            for name in ("inter_times", "checkins", "day_hour", "mask", "marks", "gps", "revisit"):
                value = getattr(batch, name, None)
                if isinstance(value, torch.Tensor):
                    setattr(batch, name, value.to(device))
            batch.seq_idx = torch.cat(batch.seq_idx).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.log_prob(batch).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"MIRAGE produced non-finite loss at epoch {epoch}")
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()):
                raise RuntimeError(f"MIRAGE produced non-finite gradients at epoch {epoch}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "nll": float(np.mean(losses))})
        print(f"epoch={epoch} nll={history[-1]['nll']:.5f}", flush=True)

    for parameter in model.sequence_encoder.parameters():
        parameter.requires_grad_(False)
    seq_ids = torch.arange(1, len(dataset) + 1)
    vae_loader = DataLoader(TensorDataset(seq_ids), batch_size=args.batch_size, shuffle=True)
    vae_optimizer = torch.optim.Adam(model.user_vae.parameters(), lr=args.learning_rate)
    for epoch in range(args.vae_epochs):
        model.train()
        for (ids,) in vae_loader:
            embedding = model.sequence_encoder(ids.to(device))
            mse, kld = model.user_vae(embedding)
            loss = mse + kld
            vae_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            vae_optimizer.step()
        print(f"vae_epoch={epoch + 1} loss={float(loss.detach().cpu()):.5f}", flush=True)

    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "mirage", "operator": args.operator, "epochs": args.epochs,
        "vae_epochs": args.vae_epochs, "seed": args.seed, "device": str(device),
        "train_trajectories": len(dataset),
        "training_length_targets": sum(data.target_lengths.values()), "history": history,
    }, indent=2) + "\n", encoding="utf-8")

    generated = []
    model.eval()
    with torch.no_grad():
        for length, amount in sorted(data.target_lengths.items()):
            for offset in range(0, amount, args.generate_batch_size):
                batch_count = min(args.generate_batch_size, amount - offset)
                sampled = model.sample(t_end=1.0, batch_size=batch_count, max_events=length)
                for row in range(batch_count):
                    stations = sampled.checkins[row, :length].long().cpu().tolist()
                    times = (sampled.inter_times[row, :length].cumsum(-1) * 1440.0).cpu().tolist()
                    if len(stations) != length or 0 in stations:
                        raise RuntimeError(f"MIRAGE returned invalid station count for requested length {length}")
                    origin = times[0]
                    generated.append(([int(station) - 1 for station in stations],
                                      [float(value - origin) for value in times]))
    validate_target_lengths(generated, data.target_lengths)
    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    from baseline_eval import evaluate_run
    evaluate_run("mirage", args.operator, run_dir, generated, data, stamp)
    print(f"MIRAGE complete: {len(generated)} trajectories -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
