# Markov Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible, first-order global Markov baseline for the existing CoST-Diff user-day split, alongside the other baselines in `SignalingTraj_exp/baselines/Markov`.

**Architecture:** A small NumPy-only model module estimates the initial station distribution, sparse first-order transition rows, global station fallback distribution, and empirical positive inter-event gaps from training trajectories. A command-line runner reuses the repository's split loader, output writer, length validator, and privacy evaluator; the existing launcher and baseline documentation expose the new option.

**Tech Stack:** Python 3, NumPy, existing repository baseline utilities.

**Spec:** `docs/superpowers/specs/2026-11-30-markov-baseline-design.md`

## Global Constraints

- Fit model statistics using training trajectories only.
- Use holdout only for target trajectory length counts.
- Do not condition generation on user IDs or write IDs to artifacts.
- Generate exact target lengths with nondecreasing elapsed-minute outputs starting at zero.
- Keep run artifacts outside version control.

---

### Task 1: Implement and validate the Markov model

**Files:**
- Create: `SignalingTraj_exp/baselines/Markov/markov.py`
- Test: `CoST-Diff_exp/baselines/tests/test_markov.py`

**Interfaces:**
- `fit_markov(train_sequences, train_times, vocabulary_size) -> MarkovModel`
- `generate_trajectories(model, target_lengths, rng, day_minutes=1440.0) -> list[tuple[list[int], list[float]]]`
- Model state contains sparse per-station transition distributions, initial-station probabilities, a global station-frequency fallback, and a positive empirical inter-event-gap pool. It contains no user IDs.

- [ ] **Step 1: Write focused tests for fitting and generation**

Test:
1. For sequences `[[0, 1, 0], [0, 2]]`, verify the initial distribution assigns probability 1 to station 0, transition 0 chooses 1 or 2 with empirical probability 1/2, and transition 1 chooses 0 with probability 1.
2. Fit a sequence whose final station has no outgoing edge; verify generation uses the global station-frequency fallback at that state.
3. Generate lengths `{2: 2, 4: 1}`; verify output lengths match, every station is in `[0, vocabulary_size)`, every time list begins at zero, times are finite and nondecreasing, and the fixed seed is reproducible.
4. Verify mismatched sequence/time counts, invalid station IDs, and absence of positive training gaps raise `ValueError`.

- [ ] **Step 2: Run the focused tests and confirm they fail before implementation**

Run: `python -m pytest CoST-Diff_exp/baselines/tests/test_markov.py -q`

Expected: import or missing-interface failures.

- [ ] **Step 3: Implement the minimal sparse empirical model**

Use `collections.Counter` to count initial stations, outgoing transitions, and station visits. Normalize counts to probabilities. Store each outgoing row as a pair of station IDs and probabilities. Store positive adjacent time differences as the gap pool. Validate input counts, non-empty trajectories, station ID bounds, and finite times.

- [ ] **Step 4: Implement seeded fixed-length sampling**

Use the supplied `numpy.random.Generator`. Sample initial stations from the empirical initial distribution, next stations from the current row, and gaps from the empirical gap pool. If a row is absent, use the global station-frequency distribution. Clip each sampled gap to the remaining day budget while reserving a minimum positive interval for remaining events.

- [ ] **Step 5: Run focused tests and syntax compilation**

Run:
- `python -m pytest CoST-Diff_exp/baselines/tests/test_markov.py -q`
- `python -m py_compile SignalingTraj_exp/baselines/Markov/markov.py`

Expected: all focused tests pass and compilation exits 0.

- [ ] **Step 6: Commit the model and tests**

```bash
git add SignalingTraj_exp/baselines/Markov/markov.py CoST-Diff_exp/baselines/tests/test_markov.py
git commit -m "Add first-order Markov baseline model"
```

### Task 2: Add the runner, launcher integration, and documentation

**Files:**
- Create: `SignalingTraj_exp/baselines/Markov/run_markov.py`
- Create: `SignalingTraj_exp/baselines/Markov/README.md`
- Modify: `SignalingTraj_exp/baselines/README.md`
- Modify: `CoST-Diff_exp/baselines/run_split_baselines.sh`
- Modify: `CoST-Diff_exp/baselines/README.md`

**Interfaces:**
- CLI: `python SignalingTraj_exp/baselines/Markov/run_markov.py --operator operator0 [--seed 42]`
- The runner imports `load_operator_data`, `validate_target_lengths`, and `write_generated` from `CoST-Diff_exp/baselines/split_data.py`; imports `evaluate_run` from `baseline_eval.py`; and uses the model from Task 1.
- The output run directory is `SignalingTraj_exp/baselines/Markov/runs/<operator>_<timestamp>/`.

- [ ] **Step 1: Write the runner**

Set repository root from the runner's path, add `CoST-Diff_exp/baselines` to `sys.path`, parse an operator and seed, load the existing split, fit only on training sequences and times, generate the holdout length histogram, validate it, write the canonical output, and call `evaluate_run("markov", ...)`. Save a `training.json` containing method, operator, seed, training count, generated count, and the statement that holdout supplied lengths only. Do not save user identifiers.

- [ ] **Step 2: Add a run entry to the existing launcher**

Add a `markov` branch to `CoST-Diff_exp/baselines/run_split_baselines.sh` that invokes the runner for the current operator. Include `markov` among supported names; no training hyperparameters are needed.

- [ ] **Step 3: Document the baseline and command**

Document the model, data split boundary, generated artifacts, and direct CLI command in the Markov README. Add Markov to both baseline indexes and to the CoST-Diff baseline table and launcher example.

- [ ] **Step 4: Verify runner wiring and repository cleanliness**

Run:
- `python SignalingTraj_exp/baselines/Markov/run_markov.py --help`
- `bash -n CoST-Diff_exp/baselines/run_split_baselines.sh`
- `git diff --check`
- `git status --short`

Expected: help lists supported operators, shell syntax and whitespace checks pass, and only the Markov files, focused test, and requested documentation/launcher edits are modified.

- [ ] **Step 5: Commit the runner and documentation**

```bash
git add SignalingTraj_exp/baselines/Markov CoST-Diff_exp/baselines/run_split_baselines.sh CoST-Diff_exp/baselines/README.md SignalingTraj_exp/baselines/README.md
git commit -m "Integrate Markov baseline with CoST-Diff evaluation"
```
