# CoST-Diff Hawkes baseline

This directory makes Hawkes a separately runnable CoST-Diff baseline; it does not import or edit TrajSynVAE's shared `baselines.py`. It uses a sparse marked exponential Hawkes process: the event intensity has a constant baseline plus exponentially decayed past-event excitation, while station marks mix training station frequencies with the empirical transition distribution following the previous station. The kernel decay defaults to `0.1 min^-1`; branching ratio defaults to `0.25` and is constrained below one. These are explicit standalone reimplementation settings, not fitted multivariate parameters from `tick` and not claimed as an exact reproduction of the TrajSynVAE code. The target count and lengths come from the training-only length histogram.

Run from the repository root:

```bash
python3 CoST-Diff_exp/baselines/hawkes/run_hawkes.py --operator operator0 --seed 42
```

Requires Python, NumPy, prepared CoST-Diff splits and station maps. Each run saves the adapted training arrays, parameter artifact, training metadata, generated six-column CoST-Diff text, canonical generated JSON, and the existing evaluation report under `runs/`.
