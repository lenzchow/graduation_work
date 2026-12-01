#!/usr/bin/env python3
"""Train the supplied MoveSim sequence model on a SignalingTraj split."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(BASE.parent))
sys.path.insert(0, str(BASE / "code"))

from models.discriminator import Discriminator
from models.generator import ATGenerator

from common import (
    evaluate_baseline,
    load_signaling_operator,
    match_length_quotas,
    require_coordinates,
    write_release,
)

WINDOW = 48


def spatial_matrices(data):
    size = data.vocabulary_size
    transitions = np.zeros((size, size), dtype=np.float32)
    for sequence in data.train_sequences:
        for source, target in zip(sequence, sequence[1:]):
            transitions[source, target] += 1
    totals = transitions.sum(axis=1, keepdims=True)
    np.divide(transitions, totals, out=transitions, where=totals > 0)

    coords = np.radians(data.coordinates.astype(np.float64))
    lat = coords[:, 0]
    lon = coords[:, 1]
    mean_lat = float(np.nanmean(lat))
    spatial = np.empty((size, size), dtype=np.float32)
    for index in range(size):
        dy = (lat - lat[index]) * 6371.0
        dx = (lon - lon[index]) * np.cos(mean_lat) * 6371.0
        distance = np.hypot(dx, dy)
        spatial[index] = 1.0 / (1.0 + distance)
    return transitions, spatial


def sample_windows(data, batch_size, rng, device):
    locations, hours = [], []
    hour_bins = [np.floor(values).astype(np.int64) % 24 for values in data.train_hours]
    for _ in range(batch_size):
        index = int(rng.integers(len(data.train_sequences)))
        sequence = data.train_sequences[index]
        start = int(rng.integers(len(sequence) - WINDOW + 1))
        locations.append(sequence[start:start + WINDOW])
        hours.append(hour_bins[index][start:start + WINDOW])
    return (torch.as_tensor(np.asarray(locations), dtype=torch.long, device=device),
            torch.as_tensor(np.asarray(hours), dtype=torch.long, device=device))


def sample_time_conditions(data, batch_size, rng, device):
    positive_gaps = np.concatenate([
        np.diff(times) for times in data.train_times_minutes if len(times) > 1
    ])
    positive_gaps = positive_gaps[np.isfinite(positive_gaps) & (positive_gaps > 0)]
    if not len(positive_gaps):
        raise ValueError("MoveSim needs positive training inter-event gaps")
    result = np.empty((batch_size, WINDOW), dtype=np.int64)
    for row in range(batch_size):
        minute = float(rng.choice(data.start_hours) * 60)
        for index in range(WINDOW):
            result[row, index] = int(minute // 60) % 24
            if index + 1 < WINDOW:
                minute += float(rng.choice(positive_gaps))
    return torch.as_tensor(result, dtype=torch.long, device=device)


def fit(data, args, run_dir, rng, device):
    transitions, spatial = spatial_matrices(data)
    first_counts = np.bincount(
        [sequence[0] for sequence in data.train_sequences], minlength=data.vocabulary_size
    ).astype(np.float32)
    first_counts /= first_counts.sum()
    generator = ATGenerator(
        total_locations=data.vocabulary_size,
        device=device,
        starting_sample="real",
        starting_dist=first_counts,
        spatial_matrices=(transitions, spatial),
    ).to(device)
    discriminator = Discriminator(total_locations=data.vocabulary_size).to(device)
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-5)
    criterion = nn.NLLLoss()
    history = []
    batches = max(1, int(np.ceil(len(data.train_sequences) / args.batch_size)))

    for epoch in range(args.epochs):
        generator.train()
        losses = []
        for _ in range(batches):
            locations, hours = sample_windows(data, args.batch_size, rng, device)
            prediction = generator(locations[:, :-1], hours[:, :-1])
            loss = criterion(prediction, locations[:, 1:].reshape(-1))
            generator_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
            generator_optimizer.step()
            losses.append(float(loss.detach().cpu()))

        generator.eval()
        real, _ = sample_windows(data, args.batch_size, rng, device)
        times = sample_time_conditions(data, args.batch_size, rng, device)
        with torch.no_grad():
            fake = generator.sample(args.batch_size, WINDOW, time_seq=times)
        discriminator.train()
        real_scores = discriminator(real)
        fake_scores = discriminator(fake.detach())
        discriminator_loss = (criterion(real_scores, torch.ones(args.batch_size, dtype=torch.long, device=device)) +
                              criterion(fake_scores, torch.zeros(args.batch_size, dtype=torch.long, device=device)))
        discriminator_optimizer.zero_grad(set_to_none=True)
        discriminator_loss.backward()
        discriminator_optimizer.step()

        generator.train()
        times = sample_time_conditions(data, args.batch_size, rng, device)
        with torch.no_grad():
            fake = generator.sample(args.batch_size, WINDOW, time_seq=times)
        prediction = generator(fake[:, :-1], times[:, :-1])
        selected_log_prob = prediction.gather(1, fake[:, 1:].reshape(-1, 1)).squeeze(1)
        reward = discriminator(fake).exp()[:, 1].detach().repeat_interleave(WINDOW - 1)
        adversarial_loss = -(selected_log_prob * reward).mean()
        generator_optimizer.zero_grad(set_to_none=True)
        adversarial_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
        generator_optimizer.step()
        history.append({
            "epoch": epoch + 1,
            "next_station_nll": float(np.mean(losses)),
            "discriminator_nll": float(discriminator_loss.detach().cpu()),
            "generator_policy_loss": float(adversarial_loss.detach().cpu()),
        })
        print(f"epoch {epoch + 1}/{args.epochs}: nll={history[-1]['next_station_nll']:.4f}", flush=True)

    torch.save(generator.state_dict(), run_dir / "generator.pt")
    torch.save(discriminator.state_dict(), run_dir / "discriminator.pt")
    sources, targets = np.nonzero(transitions)
    np.savez_compressed(
        run_dir / "adapted_train.npz",
        transition_edges=np.column_stack((sources, targets)),
        transition_probabilities=transitions[sources, targets],
        station_coordinates=data.coordinates,
        start_station_distribution=first_counts,
    )
    (run_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return generator


def generate_candidates(model, data, amount, rng, device, batch_size):
    candidates = []
    model.eval()
    with torch.no_grad():
        remaining = amount
        while remaining:
            size = min(batch_size, remaining)
            times = sample_time_conditions(data, size, rng, device)
            stations = model.sample(size, WINDOW, time_seq=times).cpu().numpy()
            hour_values = times.cpu().numpy().astype(np.float64)
            for sequence, hours in zip(stations, hour_values):
                candidates.append((sequence.tolist(), hours.tolist()))
            remaining -= size
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    data = load_signaling_operator(ROOT, args.operator)
    require_coordinates(data)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = BASE / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    model = fit(data, args, run_dir, rng, device)

    candidate_count = max(1, sum(data.target_lengths.values()))
    candidates = generate_candidates(model, data, candidate_count, rng, device, args.batch_size)
    generated = match_length_quotas(candidates, data.target_lengths, rng)
    (run_dir / "training.json").write_text(
        json.dumps({
            "baseline": "MoveSim",
            "operator": args.operator,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": str(device),
            "train_trajectories": len(data.train_sequences),
            "generated_trajectories": len(generated),
            "target_length_counts": data.target_lengths,
            "length_quota_source": "training trajectory-length histogram",
            "user_ids_used_for_generation": False,
            "split_dir": str(data.split_dir),
            "model": "attention location generator and convolutional discriminator",
            "length_adaptation": "nearest-neighbor resampling to exact training-derived length histogram",
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    generated_dir = write_release(run_dir, generated, data)
    evaluate_baseline(ROOT, "movesim", data, run_dir, generated_dir, stamp)
    print(f"MoveSim complete: {len(generated)} trajectories -> {generated_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
