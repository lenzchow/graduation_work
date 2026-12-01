# Baselines

Use the same split definition as the proposed models for fair comparisons. Never add private data or model weights to Git.

## Included baselines

- [MoveSim](MoveSim/): upstream source with its MIT license and provenance recorded alongside it. Dataset files are excluded.
- [TimeGeo](TimeGeo/): TimeGeo-specific implementation extracted from the supplied baseline file, with only its required helper functions.
- [Markov](Markov/): first-order station-transition baseline fitted on the SignalingTraj training split.

All three baselines use `privacy_eval/local/splits/SignalingTraj_exp/SignalingTraj/<operator>/`. They fit on `train.csv`; generation counts and length quotas also come from training trajectories. The holdout split is reserved for evaluation. Run selected baselines with `bash SignalingTraj_exp/baselines/run_baselines.sh`. Generated releases and privacy reports are stored under `SignalingTraj_exp/`.
