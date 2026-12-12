#!/usr/bin/env python3
"""Evaluate POI releases with the thesis-aligned, train/holdout comparison metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from poi_data import load_prepared

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIVACY_EVAL_DIR = PROJECT_ROOT / "privacy_eval"
sys.path.insert(0, str(PRIVACY_EVAL_DIR))

# Reuse the established privacy evaluators' sequence-similarity, spatial, and
# temporal routines; this module adapts only the POI data and condition source.
from evaluate_release import auc, max_transition_jaccard, transition_set
from evaluate_spatial_near_duplicates import closest_scores, sample_references, summarize as summarize_spatial
from evaluate_temporal_exposure import nearest_errors, sample_by_length, summarize as summarize_temporal
from summarize_privacy_tables import build_table

TABLE_GROUP = "Marionette Istanbul"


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
    return transition_set(sequence)


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def temporal_report(generated: list[dict], train_rows: list[dict], holdout_rows: list[dict], tolerance: float):
    generated_gaps = []
    for row in generated:
        gaps = tuple(map(float, row["inter_event_gaps_minutes"])) if "inter_event_gaps_minutes" in row else tuple(
            b - a for a, b in zip(map(float, row["arrival_minutes"]), map(float, row["arrival_minutes"][1:]))
        )
        if len(row["poi_indices"]) > 1:
            generated_gaps.append((len(row["poi_indices"]), gaps))

    references = []
    for rows in (train_rows, holdout_rows):
        intervals = []
        for row in rows:
            times = row.get("times_minutes")
            if times is not None and len(times) > 1:
                intervals.append((len(row["poi_indices"]), tuple(b - a for a, b in zip(times, times[1:]))))
        references.append(sample_by_length(intervals, 1000, random.Random(42)))

    output = []
    for label, refs in zip(("training_reference", "holdout_reference"), references):
        errors = nearest_errors(generated_gaps, refs, 10000, random.Random(42))
        summary = summarize_temporal(errors, tolerance)
        output.append((label, {
            "matched_generated_sequences": summary["matched_count"],
            "mean_nearest_gap_mae_minutes": summary["mean_gap_mae_minutes"],
            "within_tolerance_rate": summary["within_tolerance_rate"],
            "tolerance_minutes": tolerance,
        }))
    return dict(output)


def privacy_table_method(value: str) -> str:
    key = value.strip().lower().replace("_", "").replace("-", "")
    if key in ("signaling", "signalingtraj"):
        return "signaling"
    if key in ("cost", "costdiff"):
        return "cost"
    return f"baseline_{key}"


def write_privacy_table_reports(report: dict) -> tuple[Path, Path, Path]:
    family = "signaling" if report["chapter"] == 3 else "cost"
    method = privacy_table_method(report["model"])
    if family == "signaling":
        result_root = PROJECT_ROOT / "SignalingTraj_exp" / "SignalingTraj" / "privacy_results"
    else:
        result_root = PROJECT_ROOT / "CoST-Diff_exp" / "CoST-Diff" / "privacy_results"
    common = {
        "model": family,
        "table_family": family,
        "table_method": method,
        "table_group": TABLE_GROUP,
        "dataset": report["dataset"],
        "generated_directory": report["generated_directory"],
    }

    exact = report["exact_repetition"]
    mia = report["black_box_membership_probe"]
    transition = report["transition_exposure"]
    release = {
        **common,
        "exact_repetition": {
            "generated_record_rate_matching_training": exact["matching_training_rate"],
            "generated_record_rate_matching_holdout": exact["matching_holdout_rate"],
        },
        "black_box_distance_mia_probe": {"roc_auc": mia["roc_auc"]},
        "transition_exposure": {
            "unseen_training_transition_rate": transition["unseen_training_rate"],
            "rare_training_transition_rate": transition["rare_training_transition_rate"],
            "rare_transition_threshold": transition["threshold_count"],
            "threshold_sweep": transition.get("threshold_sweep", []),
        },
    }
    near = report["spatial_near_duplicate_screen"]
    spatial = {
        **common,
        "near_duplicate_threshold": near["threshold"],
        "nearest_training_route": {
            "fraction_at_or_above_threshold": near["training_reference"]["fraction_at_or_above_threshold"],
            "matched_outputs": near["training_reference"]["matched_outputs"],
        },
        "nearest_holdout_route": {
            "fraction_at_or_above_threshold": near["holdout_reference"]["fraction_at_or_above_threshold"],
            "matched_outputs": near["holdout_reference"]["matched_outputs"],
        },
        "threshold_sweep": [
            {
                "threshold": item["threshold"],
                "nearest_training_route": {"fraction_at_or_above_threshold": item["training_rate"]},
                "nearest_holdout_route": {"fraction_at_or_above_threshold": item["holdout_rate"]},
            }
            for item in near["threshold_sweep"]
        ],
    }
    temporal = report["temporal_exposure"]
    if temporal.get("status") == "computed":
        temporal_note = ""
    elif report["chapter"] == 3:
        temporal_note = "本次位置序列评估未计算时间暴露"
    else:
        temporal_note = temporal.get("reason", "该方法未生成模型时间")
    temporal_table = {
        **common,
        "time_unit": "minutes",
        "status": temporal.get("status"),
        "table_note": temporal_note,
        "training_reference": {
            "within_tolerance_rate": temporal.get("training_reference", {}).get("within_tolerance_rate"),
            "tolerance_minutes": temporal.get("training_reference", {}).get("tolerance_minutes"),
        },
        "holdout_reference": {
            "within_tolerance_rate": temporal.get("holdout_reference", {}).get("within_tolerance_rate"),
            "tolerance_minutes": temporal.get("holdout_reference", {}).get("tolerance_minutes"),
        },
    }
    table_reports = {
        "release": release,
        "spatial_near_duplicates": spatial,
        "temporal": temporal_table,
    }
    if family == "cost":
        condition = report["condition_source_association"]
        table_reports["condition"] = {
            **common,
            "exact_source_sequence_match_rate": condition.get("exact_sequence_match_rate"),
            "condition_mapping_coverage": (
                condition.get("scored_pairs", 0) / condition["paired_samples"]
                if condition.get("paired_samples") else None
            ),
            "source_strict_top1_rate_against_sampled_same_length_decoys": condition.get("strict_top1_rate"),
            "source_top1_or_tied_rate_against_sampled_same_length_decoys": condition.get("top1_or_tied_rate"),
            "status": condition.get("status"),
            "table_note": condition.get("reason", ""),
        }

    result_root.mkdir(parents=True, exist_ok=True)
    report_paths = {}
    for kind, value in table_reports.items():
        path = result_root / f"poi_{method}_istanbul_{kind}.json"
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report_paths[kind] = path
    _markdown_path, table_csv, _sensitivity_csv, _ = build_table(PROJECT_ROOT, family)
    return table_csv, report_paths["release"], result_root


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
    train_scores = [max_transition_jaccard(seq, generated_by_length) for seq in train_candidates]
    holdout_scores = [max_transition_jaccard(seq, generated_by_length) for seq in holdout_candidates]

    train_refs = sample_references(train, max_reference_per_length, rng)
    holdout_refs = sample_references(holdout, max_reference_per_length, rng)
    generated_for_near = generated if len(generated) <= max_generated_near else rng.sample(generated, max_generated_near)
    near_train_scores = closest_scores(generated_for_near, train_refs)
    near_holdout_scores = closest_scores(generated_for_near, holdout_refs)
    near_train = summarize_spatial(near_train_scores, near_threshold)
    near_holdout = summarize_spatial(near_holdout_scores, near_threshold)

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
        unrankable_pairs = 0
        for row in source_rows:
            source_index = int(row["source_sequence_index"])
            if not 0 <= source_index < len(data.train):
                raise ValueError(f"Invalid condition source_sequence_index: {source_index}")
            source = tuple(map(int, data.train[source_index]["poi_indices"]))
            query = tuple(map(int, row["poi_indices"]))
            if len(source) != len(query):
                source_length_mismatches += 1
            source_exact.append(query == source)
            query_transitions = transitions(query)
            if not query_transitions:
                unrankable_pairs += 1
                continue
            source_set = transitions(source)
            source_score = jaccard(query_transitions, source_set)
            decoys = [tuple(map(int, item["poi_indices"])) for i, item in enumerate(data.train)
                      if i != source_index and len(item["poi_indices"]) == len(source)]
            if len(decoys) > max_candidates - 1:
                decoys = rng.sample(decoys, max_candidates - 1)
            decoy_scores = [jaccard(transitions(query), transitions(item)) for item in decoys]
            source_scores.append(source_score)
            if decoy_scores:
                strict_top1.append(source_score > max(decoy_scores))
                tied_top1.append(source_score >= max(decoy_scores))
        condition_source = {
            "status": "computed" if source_scores and not unrankable_pairs else ("computed_partial" if source_scores else "not_computable"),
            "paired_samples": len(source_rows),
            "scored_pairs": len(source_scores),
            "unrankable_pairs_without_transitions": unrankable_pairs,
            "length_mismatch_pairs": source_length_mismatches,
            "exact_sequence_match_rate": sum(source_exact) / len(source_exact) if source_exact else None,
            "mean_source_transition_jaccard": statistics.fmean(source_scores) if source_scores else None,
            "strict_top1_rate": sum(strict_top1) / len(strict_top1) if strict_top1 else None,
            "top1_or_tied_rate": sum(tied_top1) / len(tied_top1) if tied_top1 else None,
            "rankable_samples": len(strict_top1),
            "reference": "actual condition-source training record; decoys sampled to match its original length; Jaccard permits a truncated generated prefix",
        }
        if source_length_mismatches:
            condition_source["reason"] = "Some generated POI sequences were truncated at the time-window boundary; their retained prefixes were compared with the actual full source record and source-length decoys."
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
            "training_reference": near_train,
            "holdout_reference": near_holdout,
            "threshold_sweep": [{"threshold": value,
                                 "training_rate": summarize_spatial(near_train_scores, value)["fraction_at_or_above_threshold"],
                                 "holdout_rate": summarize_spatial(near_holdout_scores, value)["fraction_at_or_above_threshold"]}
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
    privacy_table_csv, _, _ = write_privacy_table_reports(report)
    report["privacy_table_csv"] = privacy_table_csv.relative_to(PROJECT_ROOT).as_posix()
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
                      "privacy_table_csv": report["privacy_table_csv"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
