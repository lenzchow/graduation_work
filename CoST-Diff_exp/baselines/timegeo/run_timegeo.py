#!/usr/bin/env python3
"""Train and generate the independent CoST-Diff TimeGeo-style baseline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "timegeo"))

from timegeo_model import fit_timegeo, generate_trajectories
from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated
from baseline_eval import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    data = load_operator_data(ROOT, args.operator)
    coordinates = [data.index_to_lat_lon[str(i)] for i in range(data.vocabulary_size)]
    model = fit_timegeo(data.train_sequences, data.train_times, coordinates,
                        data.train_start_minutes)
    generated = generate_trajectories(model, data.target_lengths, rng)
    validate_target_lengths(generated, data.target_lengths)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE / "timegeo" / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_ragged_npz(run_dir / "adapted_train.npz", {
        "station_indices": data.train_sequences, "elapsed_minutes": data.train_times,
        "start_minutes": [[value] for value in data.train_start_minutes],
    })
    np.savez_compressed(run_dir / "model.npz", coordinates=model.coordinates,
                        initial_stations=model.initial_stations,
                        initial_probabilities=model.initial_probabilities,
                        home_stations=model.home_stations,
                        home_probabilities=model.home_probabilities,
                        start_minute_samples=model.start_minute_samples,
                        station_popularity=model.station_popularity,
                        activity_by_10min_slot=model.activity_by_slot,
                        exploration_parameters=np.asarray([model.rho, model.gamma, model.alpha]))
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "timegeo", "operator": args.operator, "seed": args.seed,
        "model": "daily time-of-day activity profile with EPR exploration and preferential return",
        "spatial_input": "CoST-Diff station coordinates and training-derived home/station frequencies",
        "temporal_input": "training-only inter-event gaps grouped by 10-minute time-of-day slots",
        "parameters": {"rho": model.rho, "gamma": model.gamma, "alpha": model.alpha},
        "train_trajectories": len(data.train_sequences),
        "target_length_counts": data.target_lengths,
        "length_quota_source": "training-only length histogram",
        "assumptions": ["home is the most visited station in each user-day training trajectory",
                        "weekday-specific activity is unavailable in the current split adapter"],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    evaluate_run("timegeo", args.operator, run_dir, generated, data, stamp)
    print(f"CoST-Diff TimeGeo complete: {len(generated)} -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
