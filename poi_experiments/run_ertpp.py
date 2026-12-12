#!/usr/bin/env python
"""Smoke-train the Chapter 4 ERTPP baseline on POI check-in events."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CoST-Diff_exp" / "baselines" / "ertpp"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ertpp
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=32)
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = load_prepared(args.data)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    ertpp.DEVICE = str(device)
    train_rows = data.train[:args.max_train] if args.max_train else data.train
    train_sequences = [row["poi_indices"] for row in train_rows]
    train_gaps = [row["inter_event_gaps_minutes"] for row in train_rows]
    dataset = ertpp.VarLenTPP_Sta(train_sequences, train_gaps)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=ertpp.collate_pack, num_workers=0)
    model = ertpp.ERTPP(len(data.poi_ids)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, args.epochs + 1):
        time_loss, poi_loss = ertpp.train_epoch(model, loader, optimizer)
        history.append({"epoch": epoch, "time_nll": time_loss, "poi_nll": poi_loss})
        print(f"epoch={epoch}/{args.epochs} time_nll={time_loss:.5f} poi_nll={poi_loss:.5f}", flush=True)

    rng = np.random.default_rng(args.seed)
    starts = np.asarray([row["times_minutes"][0] for row in data.train], dtype=float)
    target_lengths = sample_target_lengths(data.train, args.generate, args.seed)
    first_marks = np.asarray([row["poi_indices"][0] for row in data.train], dtype=np.int64)
    routes, clocks = [], []
    model.eval()
    with torch.no_grad():
        for length in target_lengths:
            route = [int(rng.choice(first_marks))]
            clock = [float(rng.choice(starts))]
            previous_gap = 0.0
            while len(route) < length:
                marks = torch.as_tensor(route, dtype=torch.long, device=device).unsqueeze(0)
                gaps = torch.as_tensor([0.0] + [max(1e-3, x) for x in np.diff(clock)],
                                       dtype=torch.float32, device=device).unsqueeze(0)
                mu, sigma, logits = model(marks, gaps, lengths=torch.tensor([len(route)], device=device))
                dt = float(torch.exp(mu[0, -1] + sigma[0, -1] * torch.randn((), device=device)).clamp_min(1e-3).cpu())
                remaining = length - len(route)
                max_gap = max(1e-3, (1439.0 - clock[-1]) / remaining)
                dt = min(dt, max_gap)
                probabilities = torch.softmax(logits[0, -1], dim=-1)
                next_poi = int(torch.multinomial(probabilities, 1).item())
                route.append(next_poi)
                clock.append(clock[-1] + dt)
                previous_gap = dt
            routes.append(route)
            clocks.append(clock)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_ertpp_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "ERTPP", "chapter": 4, "epochs": args.epochs,
        "train_trajectories_seen": len(dataset), "history": history,
        "input_time": "inter-check-in intervals in minutes; no dwell time is available",
        "generation_time": "sampled from log-normal head and capped to the 24-hour window",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, clocks, model="ertpp", chapter=4, seed=args.seed,
                   notes={"training_rows": len(train_rows), "time_and_mark_heads": True})
    print(f"ERTPP chapter 4: trained {len(dataset)} trajectories; generated and validated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
