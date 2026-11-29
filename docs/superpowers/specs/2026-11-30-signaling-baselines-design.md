# SignalingTraj Privacy-Evaluation Baselines

## Goal

Provide Markov, TimeGeo, and MoveSim baselines in the SignalingTraj experiment family, using the same train/holdout boundary, release format, and privacy-evaluation reports. Remove the mistakenly added Markov integration from CoST-Diff.

## Data and split

- Read `privacy_eval/local/splits/SignalingTraj_exp/SignalingTraj/<operator>/train.csv` and `holdout.csv` only.
- Fit baseline parameters from `train.csv` and training-side station metadata only.
- Read `holdout.csv` only to obtain exact requested trajectory-length counts.
- Group source records by `(c_number, c_day)` and sort by `c_timestamp`; discard user identifiers after grouping.
- Use the existing SignalingTraj eligible length range of 50–200 records.
- Do not read CoST-Diff splits, station maps, reports, or evaluator helpers for these baselines.

## Models and length adaptation

- Markov estimates initial-station probabilities, first-order station transitions, and positive inter-event gaps from SignalingTraj training trajectories.
- TimeGeo estimates population-level spatial popularity and weekly activity rhythm from SignalingTraj training trajectories, then simulates synthetic trajectories without assigning them to source users.
- MoveSim uses the supplied sequence-generation model components adapted to the training station vocabulary and coordinates; training and generation do not use source user identities.
- TimeGeo and MoveSim may resample/truncate generated station and time sequences to the exact holdout length histogram, as approved by the user. Every emitted sequence must preserve chronological nondecreasing time values.

## Outputs and evaluation

- Write each run under `SignalingTraj_exp/baselines/<Baseline>/runs/<operator>_<timestamp>/` with model checkpoint where applicable, training metadata, adapted input, and generated output.
- The generated `.txt` release uses the SignalingTraj evaluator's expected station-index column and hour-of-day column. A run-local index map is derived from training-side station metadata; no user IDs are included.
- Evaluate with the shared SignalingTraj release, spatial near-duplicate, temporal exposure, and summary-table tools. Store reports under `SignalingTraj_exp/`.
- Keep generated artifacts and private data out of Git.
- The launcher processes selected operators and baselines sequentially and never creates or overwrites splits.

## Boundaries

- Do not modify SignalingTraj's proposed model or CoST-Diff baseline behavior beyond removing Markov references.
- Do not claim a run was trained or evaluated unless the split/data files are present and the commands complete.
- Preserve the provided MoveSim source and license; place experiment-specific adapters and outputs in the SignalingTraj baseline directory.

## Verification

- Inspect the diff and check Python syntax and shell syntax.
- Check that all SignalingTraj baseline runner paths point only to SignalingTraj split inputs and outputs.
- Check that CoST-Diff's baseline index, launcher, tests, and documentation contain no Markov integration.
- With data absent, verify CLI/help and preflight behavior and report that real model training/evaluation remains pending data availability.
