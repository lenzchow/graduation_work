#!/usr/bin/env python
"""Fit and smoke-generate a POI Markov, TimeGeo, or marked-Hawkes baseline."""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CoST-Diff_exp" / "baselines" / "markov"))
sys.path.insert(0, str(ROOT / "CoST-Diff_exp" / "baselines" / "timegeo"))
sys.path.insert(0, str(ROOT / "CoST-Diff_exp" / "baselines" / "hawkes"))
sys.path.insert(0, str(ROOT / "SignalingTraj_exp" / "baselines" / "Markov"))
sys.path.insert(0, str(ROOT / "SignalingTraj_exp" / "baselines" / "TimeGeo"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from poi_baseline_utils import sample_target_lengths, save_generated
from poi_data import load_prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--baseline", choices=("markov", "timegeo", "hawkes"), required=True)
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.data is None:
        profile = "signaling" if args.chapter == 3 else "costdiff"
        args.data = Path(__file__).resolve().parent / "data" / "istanbul_daily" / profile
    data = load_prepared(args.data)
    rng = np.random.default_rng(args.seed)
    target_lengths = sample_target_lengths(data.train, args.generate, args.seed)
    sequences = [row["poi_indices"] for row in data.train]
    start_minutes = [float(row["times_minutes"][0]) for row in data.train]
    elapsed = [[float(t) - float(row["times_minutes"][0]) for t in row["times_minutes"]]
               for row in data.train]
    times = [row["times_minutes"] for row in data.train]
    model_arrays = {}

    if args.baseline == "markov":
        from markov import fit_markov, generate_trajectories
        model = fit_markov(sequences, times, len(data.poi_ids))
        edge_rows = [(source, int(target), float(prob))
                     for source, (targets, probabilities) in model.transitions.items()
                     for target, prob in zip(targets, probabilities)]
        model_arrays = {
            "initial_stations": model.initial_stations,
            "initial_probabilities": model.initial_probabilities,
            "fallback_stations": model.fallback_stations,
            "fallback_probabilities": model.fallback_probabilities,
            "transition_edges": np.asarray([(s, t) for s, t, _ in edge_rows], dtype=np.int64),
            "transition_probabilities": np.asarray([p for _, _, p in edge_rows]),
            "positive_gaps_minutes": model.gap_pool,
        }
        generated = generate_trajectories(model, {n: target_lengths.count(n) for n in set(target_lengths)}, rng,
                                           day_minutes=1439.0)
        # The baseline API returns relative gaps from 00:00; start-time distribution is train-only.
        routes, clocks = [], []
        for route, rel_times in generated:
            gaps = np.diff(rel_times)
            if gaps.sum() > 1439.0:
                gaps = gaps * (1439.0 / gaps.sum())
            start = min(float(rng.choice(start_minutes)), max(0.0, 1439.0 - float(gaps.sum())))
            routes.append(route)
            clocks.append([start] + (start + np.cumsum(gaps)).tolist())
        model_note = "first-order POI transition model; start time sampled from training; inter-event gaps rescaled only when needed to remain in the fixed daily window"
    elif args.baseline == "timegeo":
        from timegeo import Time_geo
        random.seed(args.seed)
        np.random.seed(args.seed)
        population = np.bincount(np.concatenate(sequences), minlength=len(data.poi_ids)).astype(np.float64)
        population /= population.sum()
        weekly_activity = np.zeros(7 * 144, dtype=np.float64)
        anchor = datetime(2024, 1, 1)  # Monday; used only to encode the supplied weekday into localtime.
        start_times = []
        for row in data.train:
            weekday = int(row["weekday"])
            for minute in row["times_minutes"]:
                slot = weekday * 144 + int(float(minute) // 10)
                weekly_activity[slot] += 1
            start_dt = anchor + timedelta(days=weekday, minutes=float(row["times_minutes"][0]))
            start_times.append(time.mktime(start_dt.timetuple()) + start_dt.microsecond / 1e6)
        rhythm = weekly_activity / max(float(weekly_activity.max()), 1.0) * 0.003
        model = Time_geo(data.coords, population, p_t_raw=rhythm, pop_num=args.generate,
                         time_slot=10, simu_slot=144, start_times=start_times)
        routes, clocks = [], []
        for person in model.pop_info:
            trace = person["trace"]
            all_locations = trace[:, 0].astype(np.int64)
            relative_minutes = (trace[:, 1].astype(np.float64) - float(trace[0, 1])) / 60.0
            changes = np.r_[0, np.flatnonzero(all_locations[1:] != all_locations[:-1]) + 1]
            routes.append(all_locations[changes].astype(int).tolist())
            clocks.append(relative_minutes[changes].astype(float).tolist())
        model_arrays = {"coordinates": data.coords, "station_population": population,
                        "weekly_activity_10min": rhythm, "start_times_local_epoch": np.asarray(start_times)}
        model_note = "repository TimeGeo simulator on POI nodes; 10-minute daily slots, train-only weekly rhythm, POI popularity and coordinates; consecutive unchanged slots are collapsed to location-change events"
    else:
        from hawkes_model import fit_hawkes, generate_trajectories
        model = fit_hawkes(sequences, elapsed, len(data.poi_ids))
        edge_rows = [(source, int(target), float(prob))
                     for source, (targets, probabilities) in model.transitions.items()
                     for target, prob in zip(targets, probabilities)]
        model_arrays = {
            "baseline_station_ids": model.baseline_station_ids,
            "baseline_station_probabilities": model.baseline_station_probabilities,
            "transition_edges": np.asarray([(s, t) for s, t, _ in edge_rows], dtype=np.int64),
            "transition_probabilities": np.asarray([p for _, _, p in edge_rows]),
            "positive_gaps_minutes": model.positive_gaps,
            "hawkes_parameters": np.asarray([model.event_rate_per_minute,
                                               model.excitation_per_event,
                                               model.decay_per_minute]),
        }
        raw = generate_trajectories(model, {n: target_lengths.count(n) for n in set(target_lengths)}, rng)
        routes, clocks = [], []
        for route, rel_times in raw:
            gaps = np.diff(rel_times)
            if gaps.sum() > 1439.0:
                gaps = gaps * (1439.0 / gaps.sum())
            start = min(float(rng.choice(start_minutes)), max(0.0, 1439.0 - float(gaps.sum())))
            routes.append(route)
            clocks.append([start] + (start + np.cumsum(gaps)).tolist())
        model_note = "standalone marked exponential-Hawkes reimplementation; event intensity and marks fitted on training events and transitions"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "runs" / f"ch{args.chapter}_{args.baseline}_istanbul_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(run_dir / "model.npz", **model_arrays)
    save_generated(data, run_dir, routes, clocks, model=args.baseline,
                   chapter=args.chapter, seed=args.seed, notes={"implementation": model_note})
    print(f"{args.baseline} chapter {args.chapter}: fitted {len(data.train)} training trajectories; generated and validated {len(routes)} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
