# Markov

This baseline uses a global first-order Markov chain over station IDs. It estimates initial-station frequencies and consecutive-station transition probabilities from training trajectories. If a station has no observed outgoing transition, it samples the next station from the global station-frequency distribution. Inter-event gaps are sampled from positive training gaps. Generated elapsed time starts at zero, matching the shared evaluator's format.

The runner reuses the existing CoST-Diff user-day split. It fits on `train.csv`; `holdout.csv` contributes only the target trajectory-length histogram. It does not condition on user IDs or save them in artifacts.

From the repository root, run one operator:

```bash
python SignalingTraj_exp/baselines/Markov/run_markov.py --operator operator0 --seed 42
```

Supported operators are `operator0`, `operator1`, and `operator3`. The runner writes generated trajectories and reports to `CoST-Diff_exp/baselines/markov/` and `CoST-Diff_exp/`.
