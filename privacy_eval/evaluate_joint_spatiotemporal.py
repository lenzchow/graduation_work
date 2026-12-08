#!/usr/bin/env python3
"""Screen CoST-Diff releases for joint spatial and elapsed-time near matches."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def transition_jaccard(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    a, b = set(zip(left, left[1:])), set(zip(right, right[1:]))
    if not a and not b:
        return float(left == right)
    return len(a & b) / len(a | b)


def read_real(path: Path, vocabulary: set[str]):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"c_number", "c_day", "c_uli", "c_timestamp"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain {sorted(required)}")
        for line, row in enumerate(reader, 2):
            station = (row.get("c_uli") or "").strip()
            groups[(row["c_number"], row["c_day"])].append((float(row["c_timestamp"]), line, station))
    result = []
    for rows in groups.values():
        rows.sort()
        route = tuple(row[2] for row in rows)
        if not set(route).issubset(vocabulary) or not 10 <= len(route) <= 60:
            continue
        times = [row[0] for row in rows]
        gaps = tuple(max(0.0, (b - a) / 60.0) for a, b in zip(times, times[1:]))
        result.append((route, gaps))
    return result


def read_generated(directory: Path, index_map: dict[str, str]):
    result = []
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No generated .txt files under {directory}")
    for path in files:
        rows = []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line_number, line in enumerate(stream, 1):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if rows:
                        result.append(_finish(rows, path, line_number, index_map))
                        rows = []
                    continue
                columns = next(csv.reader([line], skipinitialspace=True))
                if len(columns) < 5:
                    raise ValueError(f"Expected station index and time columns in {path}:{line_number}")
                rows.append((columns[3].strip(), float(columns[4])))
        if rows:
            result.append(_finish(rows, path, len(rows), index_map))
    return result


def _finish(rows, path, line_number, index_map):
    try:
        route = tuple(index_map[index] for index, _ in rows)
    except KeyError as exc:
        raise ValueError(f"Unknown station index {exc.args[0]!r} in {path}:{line_number}") from exc
    times = [time for _, time in rows]
    # CoST-Diff release column 5 already stores elapsed minutes.
    return route, tuple(max(0.0, b - a) for a, b in zip(times, times[1:]))


def sample(items, max_per_length, rng):
    buckets = defaultdict(list)
    for item in items:
        buckets[len(item[0])].append(item)
    for length, values in buckets.items():
        if len(values) > max_per_length:
            buckets[length] = rng.sample(values, max_per_length)
    return buckets


def score_sweep(generated, refs, spatial_thresholds, temporal_tolerances):
    outcomes = {(spatial, temporal): [] for spatial in spatial_thresholds for temporal in temporal_tolerances}
    for route, gaps in generated:
        candidates = refs.get(len(route), ())
        similarities = [
            (transition_jaccard(route, ref_route),
             statistics.fmean(abs(a - b) for a, b in zip(gaps, ref_gaps)) if gaps else 0.0)
            for ref_route, ref_gaps in candidates
            if len(route) == len(ref_route) and len(gaps) == len(ref_gaps)
        ]
        for (spatial, temporal), matched in outcomes.items():
            matched.append(any(jaccard >= spatial and mae <= temporal for jaccard, mae in similarities))
    return {
        (spatial, temporal): {
            "matched_outputs": len(values),
            "joint_near_match_rate": sum(values) / len(values) if values else None,
        }
        for (spatial, temporal), values in outcomes.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("operator0", "operator1", "operator3"), required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spatial-threshold", type=float, default=None,
                        help="Run one spatial threshold (legacy option)")
    parser.add_argument("--spatial-thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--temporal-tolerance-minutes", type=float, default=None,
                        help="Run one temporal tolerance (legacy option)")
    parser.add_argument("--temporal-tolerances-minutes", type=float, nargs="+", default=None)
    parser.add_argument("--max-reference-per-length", type=int, default=200)
    parser.add_argument("--max-generated", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spatial_thresholds = args.spatial_thresholds or (
        [args.spatial_threshold] if args.spatial_threshold is not None
        else [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    )
    temporal_tolerances = args.temporal_tolerances_minutes or (
        [args.temporal_tolerance_minutes] if args.temporal_tolerance_minutes is not None
        else [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    )
    if any(value < 0 or value > 1 for value in spatial_thresholds):
        parser.error("Spatial thresholds must be between 0 and 1")
    if any(value < 0 for value in temporal_tolerances):
        parser.error("Temporal tolerances must be non-negative")
    base_spatial = 0.8 if 0.8 in spatial_thresholds else spatial_thresholds[0]
    base_temporal = 5.0 if 5.0 in temporal_tolerances else temporal_tolerances[0]

    root = Path(__file__).resolve().parents[1]
    split = root / "privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff" / args.operator
    model = root / "CoST-Diff_exp/CoST-Diff/data" / args.operator / "extra_file/index_uli_dict.json"
    station_to_index = json.loads(model.read_text(encoding="utf-8"))
    index_map = {str(index): str(station) for station, index in station_to_index.items()}
    vocabulary = set(index_map.values())
    train = read_real(split / "train.csv", vocabulary)
    holdout = read_real(split / "holdout.csv", vocabulary)
    generated = read_generated(args.generated_dir, index_map)
    rng = random.Random(args.seed)
    if len(generated) > args.max_generated:
        generated = rng.sample(generated, args.max_generated)
    train_refs = sample(train, args.max_reference_per_length, rng)
    holdout_refs = sample(holdout, args.max_reference_per_length, rng)
    train_sweep = score_sweep(generated, train_refs, spatial_thresholds, temporal_tolerances)
    holdout_sweep = score_sweep(generated, holdout_refs, spatial_thresholds, temporal_tolerances)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "cost", "operator": args.operator,
        "generated_directory": str(args.generated_dir.resolve()),
        "comparison": "same-length references; transition-set Jaccard and inter-event-gap MAE must both meet thresholds",
        "spatial_threshold": base_spatial,
        "temporal_tolerance_minutes": base_temporal,
        "training_reference": train_sweep[(base_spatial, base_temporal)],
        "holdout_reference": holdout_sweep[(base_spatial, base_temporal)],
        "threshold_sweep": [
            {
                "spatial_threshold": spatial,
                "temporal_tolerance_minutes": temporal,
                "training_reference": train_sweep[(spatial, temporal)],
                "holdout_reference": holdout_sweep[(spatial, temporal)],
            }
            for spatial in spatial_thresholds for temporal in temporal_tolerances
        ],
        "interpretation": "Exploratory joint exposure screen; report thresholds and compare training and holdout rates. Not a privacy guarantee.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
