#!/usr/bin/env python3
"""Generate and evaluate a first-order Markov baseline on SignalingTraj data."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import evaluate_baseline, load_signaling_operator, write_release
from markov import fit_markov, generate_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--operator", choices=("operator0", "operator1", "operator3"), required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    data = load_signaling_operator(root, args.operator)
    model = fit_markov(data.train_sequences, data.train_times_minutes, data.vocabulary_size)
    rng = np.random.default_rng(args.seed)
    samples = generate_trajectories(model, data.target_lengths, rng)
    generated = []
    for stations, elapsed in samples:
        start_minute = float(rng.choice(data.start_hours) * 60)
        hours = [((start_minute + minute) % 1440) / 60 for minute in elapsed]
        generated.append((stations, hours))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(__file__).resolve().parent / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "training.json").write_text(
        json.dumps(
            {
                "baseline": "markov",
                "operator": args.operator,
                "seed": args.seed,
                "train_trajectories": len(data.train_sequences),
                "generated_trajectories": len(generated),
                "target_length_counts": data.target_lengths,
                "length_quota_source": "training trajectory-length histogram",
                "user_ids_used_for_generation": False,
                "model": "global first-order station transition probabilities",
                "time_model": "empirical positive inter-event gaps and training start-hour distribution",
                "split_dir": str(data.split_dir),
                "length_adaptation": "exact training-derived length histogram",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    flattened = [(source, target, float(probability))
                 for source, (stations, probabilities) in model.transitions.items()
                 for target, probability in zip(stations, probabilities)]
    np.savez_compressed(
        run_dir / "adapted_train.npz",
        initial_stations=model.initial_stations,
        initial_probabilities=model.initial_probabilities,
        transition_edges=np.asarray([(source, target) for source, target, _ in flattened], dtype=np.int64),
        transition_probabilities=np.asarray([probability for _, _, probability in flattened], dtype=np.float64),
        fallback_stations=model.fallback_stations,
        fallback_probabilities=model.fallback_probabilities,
        positive_gap_pool=model.gap_pool,
    )

    generated_dir = write_release(run_dir, generated, data)
    evaluate_baseline(root, "markov", data, run_dir, generated_dir, stamp)
    print(f"Markov complete: {len(generated)} trajectories -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
