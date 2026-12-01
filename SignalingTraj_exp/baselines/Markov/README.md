# Markov

This baseline uses a global first-order Markov chain over station IDs. It estimates initial-station frequencies, consecutive-station transition probabilities, positive inter-event gaps, and start-hour distribution from SignalingTraj training trajectories. If a station has no observed outgoing transition, it samples the next station from the global station-frequency distribution.

The runner reuses the existing SignalingTraj user-day split. It fits on `train.csv` and derives generation length quotas from training trajectories. The holdout split is reserved for evaluation. It does not condition on user IDs or save them in artifacts.

From the repository root, run one operator:

```bash
BASELINES=markov OPERATORS=operator0 bash SignalingTraj_exp/baselines/run_baselines.sh
```

Supported operators are `operator0`, `operator1`, and `operator3`. The runner writes generated trajectories under `SignalingTraj_exp/baselines/Markov/runs/` and privacy reports under `SignalingTraj_exp/`.
