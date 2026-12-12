#!/usr/bin/env python3
"""Evaluate POI releases with the thesis-aligned, train/holdout comparison metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from poi_data import load_prepared


METRIC_RESULT_FIELDS = (
    "created_utc", "chapter", "model", "dataset", "evaluation_unit",
    "generated_sequences", "mia_roc_auc", "mia_training_candidates", "mia_holdout_candidates",
    "exact_matching_training_count", "exact_matching_training_rate",
    "exact_matching_holdout_count", "exact_matching_holdout_rate",
    "near_duplicate_similarity", "near_duplicate_threshold", "near_duplicate_generated_scored",
    "near_duplicate_training_matched", "near_duplicate_training_mean",
    "near_duplicate_training_at_or_above_threshold_rate",
    "near_duplicate_holdout_matched", "near_duplicate_holdout_mean",
    "near_duplicate_holdout_at_or_above_threshold_rate",
    "generated_transitions", "unseen_transition_count", "unseen_transition_rate",
    "rare_transition_threshold_count", "rare_transition_count", "rare_transition_rate",
    "temporal_status", "temporal_reason",
    "temporal_training_matched_generated_sequences", "temporal_training_mean_nearest_gap_mae_minutes",
    "temporal_training_within_tolerance_rate",
    "temporal_holdout_matched_generated_sequences", "temporal_holdout_mean_nearest_gap_mae_minutes",
    "temporal_holdout_within_tolerance_rate", "temporal_tolerance_minutes",
    "condition_source_status", "condition_source_reason", "condition_source_paired_samples",
    "condition_source_exact_sequence_match_rate", "condition_source_mean_transition_jaccard",
    "condition_source_strict_top1_rate", "condition_source_top1_or_tied_rate",
    "condition_source_rankable_samples", "run_directory",
)


def metric_result_path(chapter: int) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    result_dirs = {
        3: Path("SignalingTraj_exp") / "SignalingTraj" / "results",
        4: Path("CoST-Diff_exp") / "CoST-Diff" / "results",
    }
    if chapter not in result_dirs:
        raise ValueError(f"Unsupported POI evaluation chapter: {chapter}")
    return project_root / result_dirs[chapter] / "privacy_risk_result.csv"


def _project_relative_path(value: str) -> str:
    path = Path(value).resolve()
    project_root = Path(__file__).resolve().parents[1]
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _metric_result_row(report: dict) -> dict:
    mia = report["black_box_membership_probe"]
    exact = report["exact_repetition"]
    near = report["spatial_near_duplicate_screen"]
    near_train = near["training_reference"]
    near_holdout = near["holdout_reference"]
    transition = report["transition_exposure"]
    temporal = report["temporal_exposure"]
    temporal_train = temporal.get("training_reference", {})
    temporal_holdout = temporal.get("holdout_reference", {})
    condition = report["condition_source_association"]
    return {
        "created_utc": report["created_utc"],
        "chapter": report["chapter"],
        "model": report["model"],
        "dataset": report["dataset"],
        "evaluation_unit": report["evaluation_unit"],
        "generated_sequences": report["data_counts"]["generated_sequences"],
        "mia_roc_auc": mia.get("roc_auc"),
        "mia_training_candidates": mia.get("training_candidates"),
        "mia_holdout_candidates": mia.get("holdout_candidates"),
        "exact_matching_training_count": exact.get("matching_training_count"),
        "exact_matching_training_rate": exact.get("matching_training_rate"),
        "exact_matching_holdout_count": exact.get("matching_holdout_count"),
        "exact_matching_holdout_rate": exact.get("matching_holdout_rate"),
        "near_duplicate_similarity": near.get("similarity"),
        "near_duplicate_threshold": near.get("threshold"),
        "near_duplicate_generated_scored": near.get("generated_scored"),
        "near_duplicate_training_matched": near_train.get("matched"),
        "near_duplicate_training_mean": near_train.get("mean"),
        "near_duplicate_training_at_or_above_threshold_rate": near_train.get("at_or_above_threshold_rate"),
        "near_duplicate_holdout_matched": near_holdout.get("matched"),
        "near_duplicate_holdout_mean": near_holdout.get("mean"),
        "near_duplicate_holdout_at_or_above_threshold_rate": near_holdout.get("at_or_above_threshold_rate"),
        "generated_transitions": transition.get("generated_transitions"),
        "unseen_transition_count": transition.get("unseen_in_training"),
        "unseen_transition_rate": transition.get("unseen_training_rate"),
        "rare_transition_threshold_count": transition.get("threshold_count"),
        "rare_transition_count": transition.get("seen_at_most_threshold_count"),
        "rare_transition_rate": transition.get("rare_training_transition_rate"),
        "temporal_status": temporal.get("status"),
        "temporal_reason": temporal.get("reason"),
        "temporal_training_matched_generated_sequences": temporal_train.get("matched_generated_sequences"),
        "temporal_training_mean_nearest_gap_mae_minutes": temporal_train.get("mean_nearest_gap_mae_minutes"),
        "temporal_training_within_tolerance_rate": temporal_train.get("within_tolerance_rate"),
        "temporal_holdout_matched_generated_sequences": temporal_holdout.get("matched_generated_sequences"),
        "temporal_holdout_mean_nearest_gap_mae_minutes": temporal_holdout.get("mean_nearest_gap_mae_minutes"),
        "temporal_holdout_within_tolerance_rate": temporal_holdout.get("within_tolerance_rate"),
        "temporal_tolerance_minutes": temporal_train.get("tolerance_minutes", temporal_holdout.get("tolerance_minutes")),
        "condition_source_status": condition.get("status"),
        "condition_source_reason": condition.get("reason"),
        "condition_source_paired_samples": condition.get("paired_samples"),
        "condition_source_exact_sequence_match_rate": condition.get("exact_sequence_match_rate"),
        "condition_source_mean_transition_jaccard": condition.get("mean_source_transition_jaccard"),
        "condition_source_strict_top1_rate": condition.get("strict_top1_rate"),
        "condition_source_top1_or_tied_rate": condition.get("top1_or_tied_rate"),
        "condition_source_rankable_samples": condition.get("rankable_samples"),
        "run_directory": _project_relative_path(report["generated_directory"]),
    }


def _upsert_metric_result(report: dict) -> Path:
    output_path = metric_result_path(int(report["chapter"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = _metric_result_row(report)
    rows = []
    if output_path.is_file():
        with output_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames and tuple(reader.fieldnames) != METRIC_RESULT_FIELDS:
                raise ValueError(f"Unexpected metric_result.csv columns in {output_path}")
            rows = list(reader)
    rows = [row for row in rows if not (
        row.get("chapter") == str(new_row["chapter"])
        and row.get("run_directory") == new_row["run_directory"]
    )]
    rows.append(new_row)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=output_path.parent,
                                     delete=False) as stream:
        temporary_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=METRIC_RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, output_path)
    return output_path


def read_generated(directory: Path, vocabulary_size: int) -> tuple[list[dict], dict]:
    path = directory / "generated.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No generated sequences in {path}")
    for index, row in enumerate(rows):
        route = row.get("poi_indices")
        if not isinstance(route, list) or not route:
            raise ValueError(f"Missing/non-list poi_indices at generated row {index}")
        if any(not isinstance(value, int) or value < 0 or value >= vocabulary_size for value in route):
            raise ValueError(f"Generated POI index outside training vocabulary at row {index}")
        original_ids = row.get("original_poi_ids")
        if original_ids is not None and len(original_ids) != len(route):
            raise ValueError(f"original_poi_ids length mismatch at generated row {index}")
        times = row.get("arrival_minutes")
        if times is not None:
            if len(times) != len(route):
                raise ValueError(f"arrival_minutes length mismatch at generated row {index}")
            numeric = [float(value) for value in times]
            if any(not math.isfinite(value) or value < 0 or value >= 1440 for value in numeric):
                raise ValueError(f"Generated event time outside [0, 1440) minutes at row {index}")
            if any(b < a for a, b in zip(numeric, numeric[1:])):
                raise ValueError(f"Generated event times are not monotonic at row {index}")
    manifest = {}
    for name in ("run.json", "training.json"):
        candidate = directory / name
        if candidate.is_file():
            manifest.update(json.loads(candidate.read_text(encoding="utf-8")))
    return rows, manifest


def valid_real_sequences(rows: list[dict], vocabulary_size: int) -> tuple[list[tuple[int, ...]], dict]:
    sequences = []
    oov_sequences = 0
    oov_events = 0
    total_events = 0
    for row in rows:
        route = row["poi_indices"]
        total_events += len(route)
        oov_events += sum(int(value) < 0 or int(value) >= vocabulary_size for value in route)
        if any(int(value) < 0 or int(value) >= vocabulary_size for value in route):
            oov_sequences += 1
            continue
        sequences.append(tuple(map(int, route)))
    return sequences, {
        "sequences_total": len(rows),
        "sequences_scored": len(sequences),
        "sequences_skipped_for_oov": oov_sequences,
        "events_total": total_events,
        "events_oov": oov_events,
    }


def transitions(sequence: tuple[int, ...]) -> set[tuple[int, int]]:
    if len(sequence) == 1:
        return {(-1, sequence[0])}
    return set(zip(sequence, sequence[1:]))


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    ranked = sorted([(value, 1) for value in positive] + [(value, 0) for value in negative])
    rank_sum = 0.0
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = ((i + 1) + j) / 2
        rank_sum += avg_rank * sum(label for _, label in ranked[i:j])
        i = j
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def limited_by_length(sequences: list[tuple[int, ...]], limit: int, rng: random.Random):
    result = defaultdict(list)
    for sequence in sequences:
        result[len(sequence)].append(sequence)
    for length, values in result.items():
        if len(values) > limit:
            result[length] = rng.sample(values, limit)
    return result


def nearest_transition_scores(
    queries: list[tuple[int, ...]], references: dict[int, list[tuple[int, ...]]],
    max_queries: int | None = None, rng: random.Random | None = None,
) -> list[float]:
    if max_queries is not None and len(queries) > max_queries:
        if rng is None:
            raise ValueError("rng is required when sampling queries")
        queries = rng.sample(queries, max_queries)
    scores = []
    ref_sets = {length: [transitions(item) for item in values] for length, values in references.items()}
    for sequence in queries:
        candidates = [
            candidate
            for length in range(max(1, len(sequence) - 1), len(sequence) + 2)
            for candidate in ref_sets.get(length, [])
        ]
        if candidates:
            query = transitions(sequence)
            scores.append(max(jaccard(query, candidate) for candidate in candidates))
    return scores


def nearest_generated_similarity(sequence: tuple[int, ...], generated_by_length: dict[int, list[set]]) -> float:
    query = transitions(sequence)
    candidates = [
        candidate
        for length in range(max(1, len(sequence) - 1), len(sequence) + 2)
        for candidate in generated_by_length.get(length, [])
    ]
    return max((jaccard(query, candidate) for candidate in candidates), default=0.0)


def mean_absolute_gap_error(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        return math.inf
    return statistics.fmean(abs(a - b) for a, b in zip(left, right)) if left else 0.0


def temporal_report(generated: list[dict], train_rows: list[dict], holdout_rows: list[dict], tolerance: float):
    by_length = {}
    generated_gaps = defaultdict(list)
    for row in generated:
        gaps = tuple(map(float, row["inter_event_gaps_minutes"])) if "inter_event_gaps_minutes" in row else tuple(
            b - a for a, b in zip(map(float, row["arrival_minutes"]), map(float, row["arrival_minutes"][1:]))
        )
        if len(row["poi_indices"]) > 1:
            generated_gaps[len(row["poi_indices"])].append(gaps)

    references = []
    for rows in (train_rows, holdout_rows):
        buckets = defaultdict(list)
        for row in rows:
            times = row.get("times_minutes")
            if times is not None and len(times) > 1:
                buckets[len(row["poi_indices"])].append(tuple(b - a for a, b in zip(times, times[1:])))
        references.append(buckets)

    output = []
    for label, refs in zip(("training_reference", "holdout_reference"), references):
        errors = []
        for length, sequences in generated_gaps.items():
            candidates = refs.get(length, [])
            if not candidates:
                continue
            for gaps in sequences:
                errors.append(min(mean_absolute_gap_error(gaps, reference) for reference in candidates))
        ordered = sorted(errors)
        output.append((label, {
            "matched_generated_sequences": len(errors),
            "mean_nearest_gap_mae_minutes": statistics.fmean(errors) if errors else None,
            "within_tolerance_rate": sum(value <= tolerance for value in errors) / len(errors) if errors else None,
            "tolerance_minutes": tolerance,
        }))
    return dict(output)


def evaluate(data_dir: Path, generated_dir: Path, chapter: int, output_dir: Path,
             seed: int = 42, max_candidates: int = 3000, max_generated_for_mia: int = 10000,
             max_reference_per_length: int = 1000, max_generated_near: int = 10000,
             near_threshold: float = 0.5, rare_threshold: int = 10,
             temporal_tolerance_minutes: float = 20.0) -> dict:
    data = load_prepared(data_dir)
    generated_rows, run_meta = read_generated(generated_dir, len(data.poi_ids))
    train, train_counts = valid_real_sequences(data.train, len(data.poi_ids))
    holdout, holdout_counts = valid_real_sequences(data.test, len(data.poi_ids))
    if not train or not holdout:
        raise ValueError(f"Need non-empty train and holdout sequences; got {len(train)}, {len(holdout)}")
    generated = [tuple(map(int, row["poi_indices"])) for row in generated_rows]
    train_set, holdout_set = set(train), set(holdout)
    train_transition_counts = Counter(edge for seq in train for edge in zip(seq, seq[1:]))
    generated_edges = [edge for seq in generated for edge in zip(seq, seq[1:])]
    unseen_edges = sum(train_transition_counts[edge] == 0 for edge in generated_edges)
    rare_edges = sum(train_transition_counts[edge] <= rare_threshold for edge in generated_edges)

    exact = {
        "generated_sequences": len(generated),
        "matching_training_count": sum(seq in train_set for seq in generated),
        "matching_holdout_count": sum(seq in holdout_set for seq in generated),
    }
    exact["matching_training_rate"] = exact["matching_training_count"] / len(generated)
    exact["matching_holdout_rate"] = exact["matching_holdout_count"] / len(generated)

    rng = random.Random(seed)
    generated_for_mia = generated if len(generated) <= max_generated_for_mia else rng.sample(generated, max_generated_for_mia)
    generated_by_length = defaultdict(list)
    for sequence in generated_for_mia:
        generated_by_length[len(sequence)].append(transitions(sequence))
    train_candidates = train if len(train) <= max_candidates else rng.sample(train, max_candidates)
    holdout_candidates = holdout if len(holdout) <= max_candidates else rng.sample(holdout, max_candidates)
    train_scores = [nearest_generated_similarity(seq, generated_by_length) for seq in train_candidates]
    holdout_scores = [nearest_generated_similarity(seq, generated_by_length) for seq in holdout_candidates]

    train_refs = limited_by_length(train, max_reference_per_length, rng)
    holdout_refs = limited_by_length(holdout, max_reference_per_length, rng)
    generated_for_near = generated if len(generated) <= max_generated_near else rng.sample(generated, max_generated_near)
    near_train = nearest_transition_scores(generated_for_near, train_refs)
    near_holdout = nearest_transition_scores(generated_for_near, holdout_refs)

    has_times = all("arrival_minutes" in row for row in generated_rows)
    temporal_flag = run_meta.get("time_metric_applicable")
    if temporal_flag is None:
        # Older POI smoke artifacts predate the explicit applicability flag.
        # CoST-Diff emits model-generated event times; MoveSim is explicitly
        # excluded by its current adapter because its times are sampled only
        # to supply the location generator's time-conditioning input.
        temporal_flag = run_meta.get("model") == "CoST-Diff" and has_times
    temporal_applicable = bool(temporal_flag)
    if chapter == 4 and temporal_applicable and has_times:
        temporal = temporal_report(generated_rows, data.train, data.test, temporal_tolerance_minutes)
        temporal_status = "computed"
    elif chapter == 3:
        temporal = {"status": "not_applicable", "reason": "Chapter 3 comparison uses location-sequence metrics; time exposure is not part of this evaluation set."}
        temporal_status = "not_applicable"
    else:
        temporal = {"status": "not_applicable", "reason": run_meta.get("time_metric_note", "The method did not generate model-derived event times.")}
        temporal_status = "not_applicable"
    if "status" not in temporal:
        temporal = {"status": temporal_status, **temporal}

    source_rows = []
    for row in generated_rows:
        if "source_sequence_index" in row:
            source_rows.append(row)
    if source_rows:
        source_exact, source_scores, strict_top1, tied_top1 = [], [], [], []
        source_length_mismatches = 0
        for row in source_rows:
            source_index = int(row["source_sequence_index"])
            if not 0 <= source_index < len(data.train):
                raise ValueError(f"Invalid condition source_sequence_index: {source_index}")
            source = tuple(map(int, data.train[source_index]["poi_indices"]))
            query = tuple(map(int, row["poi_indices"]))
            if len(source) != len(query):
                source_length_mismatches += 1
                continue
            source_set = transitions(source)
            source_score = jaccard(transitions(query), source_set)
            decoys = [tuple(map(int, item["poi_indices"])) for i, item in enumerate(data.train)
                      if i != source_index and len(item["poi_indices"]) == len(query)]
            if len(decoys) > max_candidates - 1:
                decoys = rng.sample(decoys, max_candidates - 1)
            decoy_scores = [jaccard(transitions(query), transitions(item)) for item in decoys]
            source_exact.append(query == source)
            source_scores.append(source_score)
            if decoy_scores:
                strict_top1.append(source_score > max(decoy_scores))
                tied_top1.append(source_score >= max(decoy_scores))
        condition_source = {
            "status": "computed" if source_length_mismatches == 0 else ("computed_partial" if source_scores else "not_computable"),
            "paired_samples": len(source_rows),
            "scored_pairs": len(source_scores),
            "length_mismatch_pairs": source_length_mismatches,
            "exact_sequence_match_rate": sum(source_exact) / len(source_exact) if source_exact else None,
            "mean_source_transition_jaccard": statistics.fmean(source_scores) if source_scores else None,
            "strict_top1_rate": sum(strict_top1) / len(strict_top1) if strict_top1 else None,
            "top1_or_tied_rate": sum(tied_top1) / len(tied_top1) if tied_top1 else None,
            "rankable_samples": len(strict_top1),
            "reference": "actual condition-source training record; decoys sampled from same-length training records",
        }
        if source_length_mismatches:
            condition_source["reason"] = "Generated and condition-source trajectories differ in length; mismatched pairs were excluded from source-association scores."
    else:
        condition_source = {"status": "not_applicable", "reason": "The generator did not receive or retain a paired condition-source record."}

    threshold_values = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Marionette Istanbul",
        "chapter": chapter,
        "model": run_meta.get("model", run_meta.get("baseline", "unknown")),
        "generated_directory": str(generated_dir.resolve()),
        "evaluation_unit": "POI-event trajectory",
        "trajectory_id_field": "poi_indices (training-vocabulary indices)",
        "time_unit": "minutes after the start of the supplied 24-hour window",
        "data_counts": {"training": train_counts, "holdout": holdout_counts,
                         "generated_sequences": len(generated_rows)},
        "exact_repetition": exact,
        "black_box_membership_probe": {
            "score": "maximum transition-set Jaccard against generated sequences of length L-1, L, or L+1",
            "training_candidates": len(train_scores), "holdout_candidates": len(holdout_scores),
            "generated_references": len(generated_for_mia), "roc_auc": auc(train_scores, holdout_scores),
            "interpretation_scope": "empirical black-box membership signal; not a formal privacy guarantee",
        },
        "spatial_near_duplicate_screen": {
            "similarity": "Jaccard of distinct consecutive POI transitions; comparison lengths L-1, L, L+1",
            "generated_scored": len(generated_for_near),
            "threshold": near_threshold,
            "training_reference": {"matched": len(near_train), "mean": statistics.fmean(near_train) if near_train else None,
                                   "at_or_above_threshold_rate": sum(x >= near_threshold for x in near_train) / len(near_train) if near_train else None},
            "holdout_reference": {"matched": len(near_holdout), "mean": statistics.fmean(near_holdout) if near_holdout else None,
                                  "at_or_above_threshold_rate": sum(x >= near_threshold for x in near_holdout) / len(near_holdout) if near_holdout else None},
            "threshold_sweep": [{"threshold": value,
                                 "training_rate": sum(x >= value for x in near_train) / len(near_train) if near_train else None,
                                 "holdout_rate": sum(x >= value for x in near_holdout) / len(near_holdout) if near_holdout else None}
                                for value in threshold_values],
        },
        "transition_exposure": {
            "generated_transitions": len(generated_edges),
            "unseen_in_training": sum(train_transition_counts[edge] == 0 for edge in generated_edges),
            "unseen_training_rate": unseen_edges / len(generated_edges) if generated_edges else None,
            "threshold_count": rare_threshold,
            "seen_at_most_threshold_count": rare_edges,
            "rare_training_transition_rate": rare_edges / len(generated_edges) if generated_edges else None,
        },
        "temporal_exposure": temporal,
        "condition_source_association": condition_source,
        "limitations": [
            "The Istanbul release has no persistent user identifier; these results do not support user-level membership or re-identification claims.",
            "Test trajectories containing POIs outside the training vocabulary are excluded from route-level comparisons and counted in data_counts.",
            "Transition-set similarity is a near-duplicate screening signal and ignores transition order multiplicity.",
        ],
    }
    project_root = Path(__file__).resolve().parents[1]
    report["privacy_risk_result_csv"] = metric_result_path(chapter).relative_to(project_root).as_posix()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flat_rows = []
    for section, values in report.items():
        if isinstance(values, dict):
            for key, value in values.items():
                if not isinstance(value, (dict, list)):
                    flat_rows.append((f"{section}.{key}", value))
    with (output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerows(flat_rows)
    _upsert_metric_result(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="chapter-specific prepared data directory (signaling or costdiff)")
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output_dir or args.generated_dir
    report = evaluate(args.data, args.generated_dir, args.chapter, output, seed=args.seed)
    print(json.dumps({"model": report["model"], "chapter": report["chapter"],
                      "generated": report["data_counts"]["generated_sequences"],
                      "mia_auc": report["black_box_membership_probe"]["roc_auc"],
                      "metrics_json": str(output / "metrics.json"),
                      "metrics_csv": str(output / "metrics.csv"),
                      "privacy_risk_result_csv": report["privacy_risk_result_csv"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
