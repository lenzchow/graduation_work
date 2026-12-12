#!/usr/bin/env python
"""Smoke-train the MoveSim core on a short POI-event context window."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MOVESIM = ROOT / "SignalingTraj_exp" / "baselines" / "MoveSim" / "code"
sys.path.insert(0, str(MOVESIM))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.generator import ATGenerator
from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


class ShortWindowDiscriminator(nn.Module):
    """MoveSim's text-CNN discriminator with kernels bounded by its POI window."""

    def __init__(self, total_locations: int, window: int, embedding_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(total_locations, embedding_dim)
        self.filter_sizes = list(range(1, window + 1))
        self.filters = [32] * len(self.filter_sizes)
        self.convs = nn.ModuleList(
            nn.Conv2d(1, n, (size, embedding_dim)) for n, size in zip(self.filters, self.filter_sizes)
        )
        width = sum(self.filters)
        self.highway = nn.Linear(width, width)
        self.dropout = nn.Dropout(p=0.3)
        self.linear = nn.Linear(width, 2)
        for param in self.parameters():
            param.data.uniform_(-0.05, 0.05)

    def forward(self, x):
        emb = self.embedding(x).unsqueeze(1)
        pooled = []
        for conv in self.convs:
            feature = F.relu(conv(emb)).squeeze(3)
            pooled.append(F.max_pool1d(feature, feature.size(2)).squeeze(2))
        value = torch.cat(pooled, dim=1)
        highway = self.highway(value)
        value = torch.sigmoid(highway) * F.relu(highway) + (1 - torch.sigmoid(highway)) * value
        return F.log_softmax(self.linear(self.dropout(value)), dim=-1)


def make_matrices(data):
    size = len(data.poi_ids)
    transition = np.zeros((size, size), dtype=np.float32)
    for row in data.train:
        for source, target in zip(row["poi_indices"], row["poi_indices"][1:]):
            transition[source, target] += 1
    denom = transition.sum(axis=1, keepdims=True)
    np.divide(transition, denom, out=transition, where=denom > 0)
    coords = np.radians(data.coords.astype(np.float64))
    mean_lat = float(np.mean(coords[:, 0]))
    spatial = np.empty((size, size), dtype=np.float32)
    for index in range(size):
        dy = (coords[:, 0] - coords[index, 0]) * 6371.0
        dx = (coords[:, 1] - coords[index, 1]) * np.cos(mean_lat) * 6371.0
        spatial[index] = 1.0 / (1.0 + np.hypot(dx, dy))
    first_counts = np.bincount([r["poi_indices"][0] for r in data.train], minlength=size).astype(np.float32)
    first_counts /= first_counts.sum()
    return transition, spatial, first_counts


def sample_training_windows(data, batch_size, window, rng, device):
    eligible = [row for row in data.train if len(row["poi_indices"]) >= window]
    locations, hours = [], []
    for _ in range(batch_size):
        row = eligible[int(rng.integers(len(eligible)))]
        start = int(rng.integers(len(row["poi_indices"]) - window + 1))
        locations.append(row["poi_indices"][start:start + window])
        hours.append((np.asarray(row["times_minutes"][start:start + window]) // 60).astype(np.int64) % 24)
    return (torch.as_tensor(np.asarray(locations), dtype=torch.long, device=device),
            torch.as_tensor(np.asarray(hours), dtype=torch.long, device=device))


def sample_event_hours(data, count, length, rng):
    gaps = np.concatenate([np.diff(row["times_minutes"]) for row in data.train if len(row["times_minutes"]) > 1])
    gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
    start_samples = np.asarray([row["times_minutes"][0] for row in data.train], dtype=np.float64)
    all_hours, all_minutes = [], []
    for _ in range(count):
        minute = float(rng.choice(start_samples))
        minutes = [minute]
        for step in range(length - 1):
            remaining_steps = length - step - 1
            max_gap = max(1e-3, (1439.999 - minute) / remaining_steps)
            minute += min(float(rng.choice(gaps)), max_gap)
            minutes.append(minute)
        all_minutes.append(minutes)
        all_hours.append([int(value // 60) % 24 for value in minutes])
    return np.asarray(all_hours, dtype=np.int64), all_minutes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "signaling")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_batches, args.generate, args.window) < 1:
        parser.error("epochs, batch-size, max-batches, generate, and window must be positive")
    data = load_prepared(args.data)
    if min(len(row["poi_indices"]) for row in data.train) < args.window:
        parser.error("window exceeds the shortest training trajectory")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    transition, spatial, first_counts = make_matrices(data)
    generator = ATGenerator(total_locations=len(data.poi_ids), device=device,
                            starting_sample="real", starting_dist=first_counts,
                            spatial_matrices=(transition, spatial)).to(device)
    discriminator = ShortWindowDiscriminator(len(data.poi_ids), args.window).to(device)
    g_opt = torch.optim.Adam(generator.parameters(), lr=1e-4)
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=1e-5)
    nll = nn.NLLLoss()
    history = []
    batches = min(args.max_batches, max(1, int(np.ceil(len(data.train) / args.batch_size))))
    for epoch in range(1, args.epochs + 1):
        generator.train()
        nlls = []
        for _ in range(batches):
            locations, hours = sample_training_windows(data, args.batch_size, args.window, rng, device)
            prediction = generator(locations[:, :-1], hours[:, :-1])
            loss = nll(prediction, locations[:, 1:].reshape(-1))
            g_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
            g_opt.step()
            nlls.append(float(loss.detach().cpu()))

        real, hours = sample_training_windows(data, args.batch_size, args.window, rng, device)
        generator.eval()
        with torch.no_grad():
            fake = generator.sample(args.batch_size, args.window, time_seq=hours)
        discriminator.train()
        d_loss = nll(discriminator(real), torch.ones(args.batch_size, dtype=torch.long, device=device))
        d_loss = d_loss + nll(discriminator(fake.detach()), torch.zeros(args.batch_size, dtype=torch.long, device=device))
        d_opt.zero_grad(set_to_none=True)
        d_loss.backward()
        d_opt.step()

        _, time_conditions = sample_training_windows(data, args.batch_size, args.window, rng, device)
        generator.eval()
        with torch.no_grad():
            fake = generator.sample(args.batch_size, args.window, time_seq=time_conditions)
        generator.train()
        prediction = generator(fake[:, :-1], time_conditions[:, :-1])
        selected = prediction.gather(1, fake[:, 1:].reshape(-1, 1)).squeeze(1)
        reward = discriminator(fake).exp()[:, 1].detach().repeat_interleave(args.window - 1)
        policy_loss = -(selected * reward).mean()
        g_opt.zero_grad(set_to_none=True)
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
        g_opt.step()
        history.append({"epoch": epoch, "next_poi_nll": float(np.mean(nlls)),
                        "discriminator_nll": float(d_loss.detach().cpu()),
                        "generator_policy_loss": float(policy_loss.detach().cpu())})
        print(f"epoch={epoch}/{args.epochs} next_poi_nll={history[-1]['next_poi_nll']:.5f}", flush=True)

    target_lengths = sample_target_lengths(data.train, args.generate, args.seed)
    routes, clocks = [], []
    generator.eval()
    with torch.no_grad():
        for length in target_lengths:
            hours, minutes = sample_event_hours(data, 1, length, rng)
            cond = torch.as_tensor(hours, dtype=torch.long, device=device)
            route = generator.sample(1, length, time_seq=cond)[0].cpu().numpy().astype(int).tolist()
            routes.append(route)
            clocks.append(minutes[0])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "runs" / f"ch3_movesim_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(generator.state_dict(), run_dir / "generator.pt")
    torch.save(discriminator.state_dict(), run_dir / "discriminator.pt")
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "MoveSim", "chapter": 3, "epochs": args.epochs, "batch_size": args.batch_size,
        "batches_per_epoch": batches,
        "context_window_events": args.window, "device": str(device), "history": history,
        "adaptation": "The source discriminator has kernels up to 20 and assumes 48 steps; the POI variant uses kernels 1..window and short event windows because Istanbul trajectories have median length 5. Generator attention, POI embedding, time embedding, transition and coordinate matrices, and adversarial objective are retained.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_generated(data, run_dir, routes, clocks, model="movesim", chapter=3, seed=args.seed,
                   notes={"context_window_events": args.window, "adversarial_training": True,
                          "time_condition": "hours derived from sampled train-only inter-check-in gaps"},
                   time_metric_applicable=False,
                   time_metric_note="MoveSim generates POI locations; the adapter supplies sampled times only as its time-conditioned input.")
    print(f"MoveSim chapter 3: trained {args.epochs} epoch(s); generated and validated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
