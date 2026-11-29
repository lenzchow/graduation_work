# SignalingTraj Privacy-Evaluation Baselines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapt Markov, TimeGeo, and MoveSim to SignalingTraj data and privacy-evaluation workflows, and remove Markov from CoST-Diff.

**Architecture:** A SignalingTraj-only shared adapter loads user-day records and training-side station metadata, exposes exact holdout length quotas, writes evaluator-compatible release files, and records artifacts in per-model run directories. Each baseline keeps its own sampling/model logic; the launcher runs selected baselines and the existing SignalingTraj privacy tools. CoST-Diff no longer references Markov.

**Tech Stack:** Python, NumPy, PyTorch and existing `privacy_eval` scripts.

**Spec:** `docs/superpowers/specs/2026-11-30-signaling-baselines-design.md`

## Global Constraints

- Fit model parameters from SignalingTraj `train.csv` and training-side station metadata only.
- Use SignalingTraj `holdout.csv` only to obtain exact target trajectory-length counts.
- Do not condition generated data on source user IDs or write source user IDs into artifacts.
- Use the 50–200 eligible length range and SignalingTraj station-index/hour output format.
- Do not read CoST-Diff split or report paths from SignalingTraj baseline code.
- Do not modify SignalingTraj's proposed model or unrelated CoST-Diff baseline code.

---

### Task 1: Shared SignalingTraj baseline adapter and Markov correction

**Files:**
- Create: `SignalingTraj_exp/baselines/common.py`
- Modify: `SignalingTraj_exp/baselines/Markov/run_markov.py`
- Modify: `SignalingTraj_exp/baselines/Markov/README.md`
- Move: `CoST-Diff_exp/baselines/tests/test_markov.py` to `SignalingTraj_exp/baselines/tests/test_markov.py`
- Modify: `CoST-Diff_exp/baselines/README.md`
- Modify: `CoST-Diff_exp/baselines/run_split_baselines.sh`
- Modify: both baseline index READMEs

**Interfaces:** `load_signaling_operator(root, operator)` returns training-only indexed sequences/times, training station IDs/coordinates, target length quotas, and a run-local `index_uli_dict` mapping. `write_release(path, trajectories, station map)` writes columns required by `privacy_eval`.

- [ ] Validate required split and station-metadata files; fail with their exact expected paths when absent.
- [ ] Group each CSV by user-day and sort records by timestamp, then retain only indexed sequences/times and discard source keys.
- [ ] Rewrite Markov runner to use the SignalingTraj loader and output/reports under SignalingTraj.
- [ ] Remove Markov from CoST-Diff runner, docs, and tests; ensure CoST-Diff defaults remain ERTPP, TrajSynVAE, and MIRAGE.
- [ ] Update baseline documentation to state the SignalingTraj split boundary and run command.

### Task 2: TimeGeo baseline adapter

**Files:**
- Create: `SignalingTraj_exp/baselines/TimeGeo/run_timegeo.py`
- Modify: `SignalingTraj_exp/baselines/TimeGeo/timegeo.py` only as needed for configurable training-derived rhythm and region popularity.
- Modify: `SignalingTraj_exp/baselines/TimeGeo/README.md`

**Interfaces:** CLI accepts `--operator`, `--seed`, and simulation count options; it loads common data, fits aggregate TimeGeo statistics on train only, generates candidates, length-adapts candidates to holdout quotas, and writes the common release.

- [ ] Derive region coordinates, population weights, and weekly activity profile from training data only.
- [ ] Generate synthetic trajectories without mapping simulations to observed user IDs.
- [ ] Convert slot outputs to event sequences and apply deterministic seeded resampling/truncation for exact length quotas.
- [ ] Save run metadata and model-derived statistics without source identifiers.

### Task 3: MoveSim baseline adapter

**Files:**
- Create: `SignalingTraj_exp/baselines/MoveSim/run_movesim.py`
- Modify: `SignalingTraj_exp/baselines/MoveSim/code` only where needed for configurable vocabulary, device, seeds, and checkpoint/output paths.
- Modify: `SignalingTraj_exp/baselines/MoveSim/README.md`

**Interfaces:** CLI accepts `--operator`, `--seed`, epochs/batch size, and device; it trains on SignalingTraj sequences, generates candidates from the trained model, applies the shared length adapter, and writes the common release.

- [ ] Build the baseline vocabulary and spatial inputs from the SignalingTraj training split and training-side station table.
- [ ] Remove hard-coded original dataset paths/counts from the invoked path while preserving supplied upstream model files/license.
- [ ] Save checkpoints, adapted input, and training metadata under the run directory.
- [ ] Generate exact holdout length quotas with the requested deterministic seed.

### Task 4: SignalingTraj launcher, privacy reports, and documentation

**Files:**
- Create: `SignalingTraj_exp/baselines/run_baselines.sh`
- Modify: `SignalingTraj_exp/baselines/README.md`
- Modify: `privacy_eval/evaluate_release.py` and spatial evaluator only if needed to accept a run-local station-index map without changing default model behavior.

- [ ] Add sequential `BASELINES` and `OPERATORS` selection and a data preflight that never creates or overwrites splits.
- [ ] Run release, temporal, and spatial reports for each baseline and write summary artifacts under SignalingTraj.
- [ ] Document the required local split files, exact command, supported controls, and the absence of private data in Git.
- [ ] Run syntax, CLI-help, shell-syntax, diff-whitespace, and path-boundary checks; if data is absent, capture the preflight failure and do not claim real training/evaluation.
