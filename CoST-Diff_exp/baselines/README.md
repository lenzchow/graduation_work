# CoST-Diff Baselines on the Existing Split

These runners generate or train TrajSynVAE, ERTPP, MIRAGE, Markov, TimeGeo, and Hawkes from the existing CoST-Diff `train.csv`. Each baseline has an implementation under its own CoST-Diff directory and consumes CoST-Diff's station-index and temporal representation; SignalingTraj baseline runners are not called. They do not create or reshuffle splits. Training trajectories set the number and length distribution of generated trajectories. The holdout split is reserved for evaluation, and the custom evaluator compares generated trajectories with both train and holdout.

## Source split and columns

For each operator, input files are read from:

```text
privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff/<operator>/train.csv
privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff/<operator>/holdout.csv
```

Each CSV must contain `c_number`, `c_day`, `c_uli`, and `c_timestamp`. Rows are grouped by `(c_number, c_day)`, sorted by `c_timestamp`, mapped through CoST-Diff's `uli_index_dict.json`, and filtered to trajectory lengths 10–60. Source user identifiers are used only to group rows and are not saved in adapted artifacts or generated releases.

## Model input conversion

Each run saves a compressed, model-specific `adapted_train.npz` beside its checkpoint. Arrays are ragged and have matching `<field>_offsets` arrays, so the file records per-trajectory boundaries without padding. It contains only training-derived data and pseudonymous integer indices.

| Baseline | Native training representation |
| --- | --- |
| ERTPP | Station-index sequence and inter-event minutes (`L` station IDs, `L-1` gaps), plus training start minute distribution. |
| TrajSynVAE | Station IDs, time-of-day minutes, sojourn/gap minutes, and an internal train-user index per event. The original `main.py` split/preprocess path is bypassed. |
| MIRAGE | Station IDs shifted by one for padding, area-code mark IDs, GPS, hour-of-day, revisit flags, and `L+1` day-normalized intervals including the end-of-day survival interval. |
| Markov | CoST-Diff station-index sequence, empirical first-order transitions, and positive inter-event minutes. See [`markov/README.md`](markov/README.md). |
| TimeGeo | CoST-Diff station coordinates, training-derived home proxies, time-of-day activity, and inter-event minutes. This is a documented paper-inspired adaptation; see [`timegeo/README.md`](timegeo/README.md). |
| Hawkes | CoST-Diff station-index sequence and elapsed minutes in a separate sparse marked exponential-Hawkes reimplementation. See [`hawkes/README.md`](hawkes/README.md). |

All models learn from `train.csv` only. No holdout rows or identities are passed to a model. The training length histogram controls generation count and is recorded in each run's `training.json` or `adaptation.json`.

## Run the CoST-Diff baselines

From the repository root, after activating the environment containing PyTorch, NumPy, and the baseline dependencies:

```bash
chmod +x CoST-Diff_exp/baselines/run_split_baselines.sh
CUDA_VISIBLE_DEVICES=1 \
PYTHON_BIN="$(command -v python)" \
OPERATORS="operator0 operator1 operator3" \
BASELINES="ertpp trajsynvae mirage markov timegeo hawkes" \
bash CoST-Diff_exp/baselines/run_split_baselines.sh
```

With `CUDA_VISIBLE_DEVICES=1`, PyTorch sees that physical GPU as `cuda:0`; no `DEVICE` override is needed. The script processes operators and baselines sequentially, stops on the first error, and does not rerun preprocessing or split creation. To rerun only one baseline/operator, set for example `BASELINES=ertpp OPERATORS=operator0`.

Epoch and batch settings can be overridden with `ERTPP_EPOCHS`, `ERTPP_BATCH_SIZE`, `TRAJSYNVAE_EPOCHS`, `TRAJSYNVAE_BATCH_SIZE`, `TRAJSYNVAE_LATENT_SIZE`, `MIRAGE_EPOCHS`, `MIRAGE_VAE_EPOCHS`, `MIRAGE_BATCH_SIZE`, and `MIRAGE_GENERATE_BATCH_SIZE`. Classical baseline settings include `SEED`, `HAWKES_DECAY`, and `HAWKES_BRANCHING_RATIO`.

## Outputs

- Checkpoints, training history, adapted inputs, canonical generated sequences, and six-column CoST-Diff-compatible text files are written under `CoST-Diff_exp/baselines/<baseline>/runs/<operator>_<timestamp>/`. Markov, TimeGeo, and Hawkes each write to their own directory under `markov/`, `timegeo/`, and `hawkes/`.
- Baseline-specific release, spatial near-duplicate, and temporal comparison JSON reports are written directly under `CoST-Diff_exp/`.
- The combined two-header-row CSV and grouped-header Markdown table are written to `CoST-Diff_exp/CoST-Diff_privacy_table.csv` and `CoST-Diff_exp/CoST-Diff_privacy_table.md`.

The custom evaluator uses station-index/elapsed-minute outputs directly; it does not assume a baseline's native output matches the CoST-Diff text parser. It reports exact sequence matches, a black-box membership probe, transition-set near-duplicate scores, and inter-visit-gap similarity against train and holdout. These are empirical screens, not formal privacy guarantees. Condition-source association is not applicable to these unconditional baselines.
