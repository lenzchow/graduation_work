#!/usr/bin/env python
"""Smoke-train the Chapter 4 MIRAGE core on POI check-in events."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "CoST-Diff_exp" / "baselines"
MIRAGE_CODE = BASE / "mirage" / "MIRAGE-main" / "code"
sys.path.insert(0, str(MIRAGE_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dpp.data.batch import Batch
from dpp.data.dataset import SequenceDataset
from dpp.data.sequence import Sequence
from dpp.models.model import MODEL
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


def make_sequences(rows, category_ids):
    sequences = []
    for index, row in enumerate(rows, start=1):
        minutes = np.asarray(row["times_minutes"], dtype=np.float64)
        pois = [int(poi) for poi in row["poi_indices"]]
        inter = [float(minutes[0] / 1440.0)]
        inter.extend((np.diff(minutes) / 1440.0).tolist())
        inter.append(max(1e-6, (1440.0 - float(minutes[-1])) / 1440.0))
        revisit, seen = [], set()
        for poi in pois:
            revisit.append(int(poi in seen))
            seen.add(poi)
        sequences.append(Sequence(
            inter_times=inter,
            checkins=[poi + 1 for poi in pois],
            gps=[row["coordinates"][i] for i in range(len(pois))],
            day_hour=[int(value // 60) for value in minutes],
            seq_idx=[index],
            marks=[int(category_ids[poi]) for poi in pois],
            revisit=revisit,
        ))
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--vae-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=16)
    parser.add_argument("--generate", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = load_prepared(args.data)
    train_rows = data.train[:args.max_train] if args.max_train else data.train
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    categories = sorted({int(category) for category in data.category_ids.tolist()})
    category_ids = {category: index + 1 for index, category in enumerate(categories)}
    category_by_poi = np.asarray(data.category_ids, dtype=np.int64)
    poi_mark_ids = {poi: category_ids[int(category_by_poi[poi])]
                    for poi in range(len(data.poi_ids))}
    sequences = make_sequences(train_rows, poi_mark_ids)
    dataset = SequenceDataset(sequences, num_marks=len(categories) + 1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=Batch.from_list)
    mean_log, std_log = dataset.get_inter_time_statistics()
    gps = {poi + 1: f"{data.coords[poi][0]},{data.coords[poi][1]}" for poi in range(len(data.poi_ids))}
    poi_category = {poi + 1: poi_mark_ids[poi] for poi in range(len(data.poi_ids))}
    model = MODEL(
        num_marks=len(categories) + 1,
        sequence_count=len(dataset) + 1,
        num_locations=len(data.poi_ids) + 1,
        mean_log_inter_time=float(mean_log),
        std_log_inter_time=max(1e-4, float(std_log)),
        tpp_sequence_embedding_size=16,
        context_size=32,
        tpp_mark_embedding_size=16,
        time_interval_embedding_size=16,
        tpp_loc_embedding_size=16,
        tpp_time_embedding_size=8,
        tpp_num_mix_components=4,
        vae_hidden=16,
        vae_latent=4,
        vae_mse_lambda=1.0,
        poi_category=poi_category,
        poi_gps_dict=gps,
        tpp_sequential_type="GRU",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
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
                raise RuntimeError(f"MIRAGE non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "nll": float(np.mean(losses))})
        print(f"epoch={epoch}/{args.epochs} nll={history[-1]['nll']:.5f}", flush=True)

    for parameter in model.sequence_encoder.parameters():
        parameter.requires_grad_(False)
    seq_ids = torch.arange(1, len(dataset) + 1)
    vae_loader = DataLoader(TensorDataset(seq_ids), batch_size=args.batch_size, shuffle=True)
    vae_opt = torch.optim.Adam(model.user_vae.parameters(), lr=1e-3)
    for epoch in range(args.vae_epochs):
        model.train()
        for (ids,) in vae_loader:
            embedding = model.sequence_encoder(ids.to(device))
            mse, kld = model.user_vae(embedding)
            loss = mse + kld
            vae_opt.zero_grad(set_to_none=True)
            loss.backward()
            vae_opt.step()
        print(f"vae_epoch={epoch + 1}/{args.vae_epochs} loss={float(loss.detach().cpu()):.5f}", flush=True)

    target_lengths = sample_target_lengths(data.train, args.generate, args.seed)
    routes, clocks = [], []
    model.eval()
    with torch.no_grad():
        for length in target_lengths:
            sample = model.sample(t_end=1.0, batch_size=1, max_events=length)
            route = (sample.checkins[0, :length].long() - 1).cpu().tolist()
            times = (sample.inter_times[0, :length].cumsum(-1) * 1440.0).cpu().tolist()
            if len(route) != length or min(route) < 0:
                raise RuntimeError(f"MIRAGE returned invalid POI sequence for requested length {length}")
            if times[-1] >= 1440.0:
                scale = 1439.999 / times[-1]
                times = [float(value * scale) for value in times]
            routes.append([int(x) for x in route])
            clocks.append([float(x) for x in times])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "runs" / f"ch4_mirage_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "MIRAGE", "chapter": 4, "epochs": args.epochs, "vae_epochs": args.vae_epochs,
        "train_trajectories_seen": len(dataset), "history": history, "device": str(device),
        "mark_mapping": "dataset-supplied POI category IDs remapped to model mark IDs; POI GPS uses supplied coordinates",
        "time_semantics": "check-in event intervals; no dwell duration or persistent user ID is supplied by this package",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, clocks, model="mirage", chapter=4, seed=args.seed,
                   notes={"train_rows": len(train_rows), "mark_mapping": "POI category", "time_window": "24h"})
    print(f"MIRAGE chapter 4: trained {len(dataset)} trajectories; generated and validated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
