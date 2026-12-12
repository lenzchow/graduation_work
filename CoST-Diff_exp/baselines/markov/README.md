# CoST-Diff Markov baseline

This is an independent CoST-Diff adapter and implementation, not the SignalingTraj Markov runner. It fits one global first-order transition model from `privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff/<operator>/train.csv` through `split_data.py`. Initial station and transition probabilities are empirical counts; positive inter-event gaps are resampled from training data. The training-only length histogram determines release sizes and trajectory lengths. Holdout rows are only read by the existing evaluator.

Run from the repository root:

```bash
python3 CoST-Diff_exp/baselines/markov/run_markov.py --operator operator0 --seed 42
```

Runs, adapted training data, model parameters, generated CoST-Diff six-column text, and the existing baseline evaluation report are stored under this directory's `runs/`. Requires Python, NumPy, and the prepared CoST-Diff station maps and train/holdout split. No source IDs are written to the generated release.
