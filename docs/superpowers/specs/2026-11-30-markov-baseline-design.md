# Markov Baseline Design

## Goal

Add a reproducible first-order Markov trajectory-generation baseline under `SignalingTraj_exp/baselines/Markov`, using the CoST-Diff user-day data and the repository's existing split and evaluation interfaces.

## Data and split

- Load data through `CoST-Diff_exp/baselines/split_data.py::load_operator_data`.
- Fit all model statistics from `train.csv` only.
- Use `data.target_lengths` from holdout only to determine how many trajectories to generate at each length.
- Do not use user IDs to condition generation; do not store IDs in outputs.

## Model

- Estimate an empirical initial-station distribution from the first station of each training trajectory.
- Estimate global first-order transition probabilities from consecutive station pairs in training sequences.
- If generation reaches a station with no observed outgoing transition, sample the next station from the training station-frequency distribution.
- Sample inter-event gaps from positive consecutive time differences in training trajectories.
- Generate the requested station-sequence lengths exactly; output time values as elapsed minutes beginning at zero to match the shared evaluator's interface.

## Integration and outputs

- Provide a small model module and a command-line runner in `SignalingTraj_exp/baselines/Markov`.
- Reuse the existing operator loader, generated-sequence writer, length validator, and privacy evaluator rather than duplicating them.
- Keep run artifacts outside version control and document the command, supported operators, and split behavior.
- Add Markov to the baseline directory index. Do not modify unrelated model code.

## Verification

- Check the Python files parse.
- Check the runner's help output and a small synthetic input through model fitting and generation.
- Confirm generated lengths match requested lengths, station IDs stay in vocabulary, time values are finite and nondecreasing, and outputs include no user identifiers.
- Confirm Git status contains only the requested Markov files and baseline index changes before upload.
