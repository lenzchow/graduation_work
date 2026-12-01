#!/usr/bin/env python3
"""Fit aggregate TimeGeo statistics and generate SignalingTraj releases."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (
    evaluate_baseline,
    load_signaling_operator,
    match_length_quotas,
    require_coordinates,
    write_release,
)
from timegeo import Time_geo


def fit_training_statistics(data):
    station_counts = Counter(station for sequence in data.train_sequences for station in sequence)
    population = np.asarray([station_counts[index] for index in range(data.vocabulary_size)], dtype=np.float64)
    population /= population.sum()

    weekly_activity = np.zeros(7 * 144, dtype=np.float64)
    for timestamps in data.train_times_minutes:
        for minute in timestamps:
            dt = datetime.fromtimestamp(minute * 60)
            slot = dt.weekday() * 144 + dt.hour * 6 + dt.minute // 10
            weekly_activity[slot] += 1
    if weekly_activity.sum() == 0:
        raise ValueError("No training activity available to fit TimeGeo's weekly rhythm")
    # The TimeGeo transition equations expect a small movement probability;
    # retain the observed weekly shape while scaling its maximum to 0.003.
    rhythm = weekly_activity / weekly_activity.max() * 0.003
    start_times = [int(timestamps[0] * 60) for timestamps in data.train_times_minutes]
    return population, rhythm, start_times


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    data = load_signaling_operator(root, args.operator)
    require_coordinates(data)
    np.random.seed(args.seed)
    random.seed(args.seed)
    population, rhythm, start_times = fit_training_statistics(data)
    candidate_count = max(1, sum(data.target_lengths.values()))
    model = Time_geo(
        data.coordinates,
        population,
        p_t_raw=rhythm,
        pop_num=candidate_count,
        time_slot=10,
        simu_slot=144,
        start_times=start_times,
    )

    candidates = []
    for person in model.pop_info:
        trace = person["trace"]
        stations = trace[:, 0].astype(int).tolist()
        hours = [datetime.fromtimestamp(float(timestamp)).hour +
                 datetime.fromtimestamp(float(timestamp)).minute / 60
                 for timestamp in trace[:, 1]]
        candidates.append((stations, hours))
    generated = match_length_quotas(candidates, data.target_lengths, np.random.default_rng(args.seed))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(__file__).resolve().parent / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(run_dir / "adapted_train.npz", station_population=population, weekly_activity=rhythm)
    (run_dir / "training.json").write_text(
        json.dumps({
            "baseline": "TimeGeo",
            "operator": args.operator,
            "seed": args.seed,
            "train_trajectories": len(data.train_sequences),
            "generated_trajectories": len(generated),
            "target_length_counts": data.target_lengths,
            "length_quota_source": "training trajectory-length histogram",
            "user_ids_used_for_generation": False,
            "split_dir": str(data.split_dir),
            "spatial_input": "training-side base-station coordinates",
            "temporal_input": "training-only weekly 10-minute activity profile",
            "length_adaptation": "nearest-neighbor resampling to exact training-derived length histogram",
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    generated_dir = write_release(run_dir, generated, data)
    evaluate_baseline(root, "timegeo", data, run_dir, generated_dir, stamp)
    print(f"TimeGeo complete: {len(generated)} trajectories -> {generated_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
