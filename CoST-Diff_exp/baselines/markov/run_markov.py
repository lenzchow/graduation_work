#!/usr/bin/env python3
"""Train and generate the CoST-Diff first-order Markov baseline."""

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
sys.path.insert(0, str(BASE / "markov"))

from markov_model import fit_markov, generate_trajectories
from split_data import load_operator_data, save_ragged_npz, validate_target_lengths, write_generated
from baseline_eval import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    data = load_operator_data(ROOT, args.operator)
    model = fit_markov(data.train_sequences, data.train_times, data.vocabulary_size)
    generated = generate_trajectories(model, data.target_lengths, rng)
    validate_target_lengths(generated, data.target_lengths)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE / "markov" / "runs" / f"{args.operator}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_ragged_npz(run_dir / "adapted_train.npz", {
        "station_indices": data.train_sequences, "elapsed_minutes": data.train_times,
        "start_minutes": [[value] for value in data.train_start_minutes],
    })
    transition_rows = [(source, int(target), float(probability))
                       for source, (targets, probabilities) in model.transitions.items()
                       for target, probability in zip(targets, probabilities)]
    np.savez_compressed(
        run_dir / "model.npz", initial_stations=model.initial_stations,
        initial_probabilities=model.initial_probabilities,
        fallback_stations=model.fallback_stations,
        fallback_probabilities=model.fallback_probabilities,
        transition_edges=np.asarray([(source, target) for source, target, _ in transition_rows], dtype=np.int64),
        transition_probabilities=np.asarray([probability for _, _, probability in transition_rows]),
        positive_gaps=model.positive_gaps,
    )
    (run_dir / "training.json").write_text(json.dumps({
        "baseline": "markov", "operator": args.operator, "seed": args.seed,
        "model": "global first-order station transition frequencies",
        "time_model": "empirical positive inter-event gaps",
        "train_trajectories": len(data.train_sequences),
        "target_length_counts": data.target_lengths,
        "length_quota_source": "training-only length histogram",
    }, indent=2) + "\n", encoding="utf-8")
    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    evaluate_run("markov", args.operator, run_dir, generated, data, stamp)
    print(f"CoST-Diff Markov complete: {len(generated)} -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
