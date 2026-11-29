#!/usr/bin/env python3
"""Generate and evaluate a first-order Markov baseline on the CoST-Diff split."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
BASELINE_UTILS = ROOT / "CoST-Diff_exp" / "baselines"
sys.path.insert(0, str(BASELINE_UTILS))

from baseline_eval import evaluate_run
from markov import fit_markov, generate_trajectories
from split_data import load_operator_data, validate_target_lengths, write_generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--operator", choices=("operator0", "operator1", "operator3"), required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_operator_data(ROOT, args.operator)
    model = fit_markov(data.train_sequences, data.train_times, data.vocabulary_size)
    generated = generate_trajectories(
        model, data.target_lengths, np.random.default_rng(args.seed)
    )
    validate_target_lengths(generated, data.target_lengths)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASELINE_UTILS / "markov" / "runs" / f"{args.operator}_{stamp}"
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
                "holdout_used_for": "target trajectory-length histogram only",
                "user_ids_used_for_generation": False,
                "model": "global first-order station transition probabilities",
                "time_model": "empirical positive inter-event gaps from train trajectories",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    generated_dir = run_dir / "generated"
    write_generated(generated_dir, generated, data)
    evaluate_run("markov", args.operator, run_dir, generated, data, stamp)
    print(f"Markov complete: {len(generated)} trajectories -> {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
