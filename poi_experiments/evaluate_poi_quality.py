#!/usr/bin/env python3
"""Evaluate POI trajectory utility using the thesis Chapter 3/4 metrics."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from poi_data import load_prepared


RUN_FIELDS = (
    "created_utc", "chapter", "model", "dataset", "reference_split",
    "generated_sequences", "reference_sequences", "reference_oov_sequences_skipped",
    "daily_loc_jsd", "g_rank_jsd", "i_rank_jsd", "spatial_area_metric",
    "spatial_area_jsd", "move_jsd", "duration_jsd", "stay_mse",
    "metric_notes", "run_directory",
)
TABLE_FIELDS = {
    3: ("模型/方法", "DailyLoc", "G-rank", "I-rank", "Arealoc"),
    4: ("模型/方法", "DailyLoc", "G-rank", "Areacode", "Duration", "Move", "Stay"),
}


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p_sum, q_sum = p.sum(), q.sum()
    if p_sum <= 0 or q_sum <= 0:
        raise ValueError("JSD inputs must each have positive mass")
    p, q = p / p_sum, q / q_sum
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def read_rows(path: Path, vocabulary_size: int) -> tuple[list[dict], dict]:
    generated_path = path / "generated.jsonl"
    if not generated_path.is_file():
        raise FileNotFoundError(generated_path)
    rows = [json.loads(line) for line in generated_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No generated trajectories in {generated_path}")
    for index, row in enumerate(rows):
        sequence = row.get("poi_indices")
        if not isinstance(sequence, list) or not sequence:
            raise ValueError(f"Missing poi_indices in generated row {index}")
        if any(not isinstance(value, int) or value < 0 or value >= vocabulary_size for value in sequence):
            raise ValueError(f"Generated POI index outside training vocabulary at row {index}")
        times = row.get("arrival_minutes")
        if times is not None:
            if len(times) != len(sequence):
                raise ValueError(f"arrival_minutes length mismatch at generated row {index}")
            numeric = [float(value) for value in times]
            if any(not np.isfinite(value) or value < 0 or value >= 1440 for value in numeric):
                raise ValueError(f"Generated event time outside [0, 1440) minutes at row {index}")
            if any(right < left for left, right in zip(numeric, numeric[1:])):
                raise ValueError(f"Generated event times are not monotonic at row {index}")
    metadata = {}
    for name in ("run.json", "training.json"):
        metadata_path = path / name
        if metadata_path.is_file():
            metadata.update(json.loads(metadata_path.read_text(encoding="utf-8")))
    return rows, metadata


def valid_reference(rows: list[dict], vocabulary_size: int) -> tuple[list[dict], int]:
    valid = [row for row in rows if row["poi_indices"]
             and all(0 <= int(value) < vocabulary_size for value in row["poi_indices"])]
    return valid, len(rows) - len(valid)


def category_distribution(values: list[int], support: list[int] | None = None) -> np.ndarray:
    if support is None:
        support = sorted(set(values))
    counts = Counter(values)
    return np.asarray([counts[key] for key in support], dtype=np.float64)


def aligned_category_jsd(left: list[int], right: list[int]) -> float:
    support = sorted(set(left) | set(right))
    return jsd(category_distribution(left, support), category_distribution(right, support))


def histogram_jsd(left: np.ndarray, right: np.ndarray, bins: int, low: float, high: float) -> float:
    left_counts = np.histogram(left, bins=bins, range=(low, high))[0]
    right_counts = np.histogram(right, bins=bins, range=(low, high))[0]
    return jsd(left_counts, right_counts)


def costdiff_histogram_jsd(left: np.ndarray, right: np.ndarray, bins: int,
                           low: float, high: float) -> float:
    left_counts = np.histogram(left, bins=bins, range=(low, high))[0].astype(np.float64)
    right_counts = np.histogram(right, bins=bins, range=(low, high))[0].astype(np.float64)
    left_prob = left_counts / (left_counts.sum() + 1e-14)
    right_prob = right_counts / (right_counts.sum() + 1e-14)
    middle = 0.5 * (left_prob + right_prob)

    def entropy_to_middle(probability: np.ndarray) -> float:
        mask = probability > 0
        return float(np.sum(probability[mask] * np.log(probability[mask] / middle[mask])))

    # CoST-Diff's get_js_divergence scales the standard JSD by 0.1.
    return 0.05 * entropy_to_middle(left_prob) + 0.05 * entropy_to_middle(right_prob)


def daily_location_profile(sequences: list[list[int]]) -> np.ndarray:
    # Match the existing SignalingTraj/CoST-Diff metric implementation:
    # fraction of distinct POIs within each daily trajectory.
    return np.asarray([len(set(sequence)) / len(sequence) for sequence in sequences], dtype=np.float64)


def global_rank_values(sequences: list[list[int]], k: int = 100) -> np.ndarray:
    counts = Counter(poi for sequence in sequences for poi in sequence)
    total = sum(counts.values())
    ranked = sorted((value / total for value in counts.values()), reverse=True)[:k]
    ranked.extend([0] * (k - len(ranked)))
    return np.asarray(ranked, dtype=np.float64)


def individual_rank_values(sequences: list[list[int]], k: int = 100) -> np.ndarray:
    profiles = []
    for sequence in sequences:
        counts = sorted(Counter(sequence).values(), reverse=True)[:k]
        counts.extend([0] * (k - len(counts)))
        profile = np.asarray(counts, dtype=np.float64) / len(sequence)
        profiles.append(profile)
    result = np.mean(np.stack(profiles), axis=0)
    return result / result.sum()


def area_profile(sequences: list[list[int]], grid_ids: np.ndarray) -> np.ndarray:
    return [int(grid_ids[poi]) for sequence in sequences for poi in sequence]


def event_times(row: dict) -> np.ndarray:
    key = "arrival_minutes" if "arrival_minutes" in row else "times_minutes"
    return np.asarray(row[key], dtype=np.float64)


def event_times_hours(row: dict) -> np.ndarray:
    if "arrival_hours" in row:
        return np.asarray(row["arrival_hours"], dtype=np.float64)
    if "times_hours" in row:
        return np.asarray(row["times_hours"], dtype=np.float64)
    return event_times(row) / 60.0


def duration_sequences(rows: list[dict]) -> list[np.ndarray]:
    durations = []
    for row in rows:
        times = event_times(row)
        durations.append(np.append(np.diff(times), 0.0))
    return durations


def costdiff_jsd(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64) + 1e-8
    right = np.asarray(right, dtype=np.float64) + 1e-8
    middle = 0.5 * (left + right)
    return float(0.5 * np.sum(left * np.log(left / middle))
                 + 0.5 * np.sum(right * np.log(right / middle)))


def calculate_duration_jsd(real_rows: list[dict], generated_rows: list[dict], bins: int = 50) -> float | None:
    real = np.concatenate(duration_sequences(real_rows))
    generated = np.concatenate(duration_sequences(generated_rows))
    real = real[real > 0]
    generated = generated[generated > 0]
    if not real.size or not generated.size:
        return None
    low = float(real.min())
    high = float(np.percentile(real, 95))
    padding = (high - low) / 200.0
    limits = (low - padding, high + padding)
    if limits[0] == limits[1]:
        limits = (limits[0] - 0.5, limits[1] + 0.5)

    def distribution(values: np.ndarray) -> np.ndarray:
        counts = np.histogram(values, bins=bins, range=limits)[0].astype(np.float64)
        return counts / counts.sum() if counts.sum() else np.full(bins, 1.0 / bins)

    return costdiff_jsd(distribution(generated), distribution(real))


def move_time_distribution(rows: list[dict], slot_minutes: int = 10) -> np.ndarray | None:
    counts = np.zeros(1440 // slot_minutes, dtype=np.float64)
    event_count = 0
    for row in rows:
        times = event_times(row)
        slots = (times % 1440.0 // slot_minutes).astype(int)
        counts += np.bincount(slots, minlength=len(counts))
        event_count += len(slots)
    return counts / counts.sum() if event_count else None


def calculate_stay_mse(real_rows: list[dict], generated_rows: list[dict], slot_minutes: int = 10) -> float | None:
    def slot_means(rows: list[dict]) -> np.ndarray:
        buckets = [[] for _ in range(1440 // slot_minutes)]
        for row in rows:
            times_hours = event_times_hours(row)
            durations_hours = np.append(np.diff(times_hours), 0.0)
            # Keep durations in Istanbul's source unit (hours); convert only for 10-minute slot indexing.
            slots = (times_hours % 24.0 * 60.0 // slot_minutes).astype(int)
            for slot, duration in zip(slots, durations_hours):
                buckets[slot].append(float(duration))
        return np.asarray([np.mean(values) if values else 0.0 for values in buckets])

    real_means = slot_means(real_rows)
    generated_means = slot_means(generated_rows)
    return float(np.mean((real_means - generated_means) ** 2))


def project_relative(path: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def result_path(chapter: int) -> Path:
    root = Path(__file__).resolve().parents[1]
    model_dir = "SignalingTraj" if chapter == 3 else "CoST-Diff"
    return root / f"{model_dir}_exp" / model_dir / "results" / "metric_result.csv"


def model_label(value: str) -> str:
    key = value.strip().lower().replace("_", "").replace("-", "")
    labels = {
        "signaling": "SignalingTraj", "signalingtraj": "SignalingTraj",
        "cost": "CoST-Diff", "costdiff": "CoST-Diff",
        "markov": "Markov", "movesim": "MoveSim", "timegeo": "TimeGeo",
        "ertpp": "ERTPP", "trajsynvae": "TrajSynVAE", "mirage": "MIRAGE",
        "hawkes": "Hawkes", "rmtpp": "RMTPP",
        "diffrntraj": "Diff-RNTraj（POI图适配）", "cola": "COLA（单城适配）",
    }
    return labels.get(key, value)


def table_row(chapter: int, row: dict) -> dict:
    def value_or_na(value):
        return "N/A" if value is None or value == "" else value

    values = {
        "模型/方法": model_label(str(row["model"])),
        "DailyLoc": value_or_na(row["daily_loc_jsd"]),
        "G-rank": value_or_na(row["g_rank_jsd"]),
    }
    if chapter == 3:
        values.update({
            "I-rank": value_or_na(row["i_rank_jsd"]),
            "Arealoc": value_or_na(row["spatial_area_jsd"]),
        })
    else:
        values.update({
            "Areacode": value_or_na(row["spatial_area_jsd"]),
            "Duration": value_or_na(row["duration_jsd"]),
            "Move": value_or_na(row.get("move_jsd", row.get("move_interevent_jsd"))),
            "Stay": value_or_na(row["stay_mse"]),
        })
    return values


def upsert_result(path: Path, chapter: int, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = TABLE_FIELDS[chapter]
    latest = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames and tuple(reader.fieldnames) == fields:
                for item in reader:
                    latest[item["模型/方法"]] = {key: item.get(key, "") for key in fields}
            elif reader.fieldnames and "model" in reader.fieldnames and "daily_loc_jsd" in reader.fieldnames:
                for item in reader:
                    label = model_label(item.get("model", "unknown"))
                    legacy = {
                        "model": label,
                        "daily_loc_jsd": item.get("daily_loc_jsd"),
                        "g_rank_jsd": item.get("g_rank_jsd"),
                        "i_rank_jsd": item.get("i_rank_jsd"),
                        "spatial_area_jsd": item.get("spatial_area_jsd"),
                        "duration_jsd": item.get("duration_jsd"),
                        "move_jsd": item.get("move_jsd", item.get("move_interevent_jsd")),
                        "stay_mse": item.get("stay_mse"),
                    }
                    latest[label] = table_row(chapter, legacy)
            elif reader.fieldnames:
                raise ValueError(f"{path} contains an unknown metric schema; it was not changed")
    current = table_row(chapter, row)
    latest[current["模型/方法"]] = current
    existing = list(latest.values())
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
    os.replace(temporary, path)


def evaluate(data_dir: Path, run_dir: Path, chapter: int, output_dir: Path | None = None,
             update_result_table: bool = True) -> dict:
    data = load_prepared(data_dir)
    generated_rows, metadata = read_rows(run_dir, len(data.poi_ids))
    time_metric_applicable = bool(metadata.get(
        "time_metric_applicable",
        all(row.get("arrival_minutes") is not None for row in generated_rows),
    ))
    if time_metric_applicable and not all(row.get("arrival_minutes") is not None for row in generated_rows):
        raise ValueError("run metadata declares temporal output, but one or more generated trajectories lack arrival_minutes")
    reference_rows, skipped_oov = valid_reference(data.test, len(data.poi_ids))
    if not reference_rows:
        raise ValueError("No test trajectories remain after excluding trajectories containing POIs unseen in training")
    generated = [row["poi_indices"] for row in generated_rows]
    reference = [row["poi_indices"] for row in reference_rows]

    if chapter == 4:
        daily_jsd = costdiff_histogram_jsd(
            daily_location_profile(reference), daily_location_profile(generated), 100, 0.0, 1.0)
    else:
        daily_jsd = histogram_jsd(
            daily_location_profile(reference), daily_location_profile(generated), 10, 0.0, 1.0)
    global_real = global_rank_values(reference)
    global_generated = global_rank_values(generated)
    global_bin_upper = max(0.01, float(global_real.max()), float(global_generated.max()))
    individual_real = individual_rank_values(reference)
    individual_generated = individual_rank_values(generated)
    real_area = area_profile(reference, data.grid_ids)
    generated_area = area_profile(generated, data.grid_ids)
    if chapter == 4:
        global_jsd = costdiff_histogram_jsd(global_real, global_generated, 100, 0.0, 0.05)
        individual_jsd = costdiff_histogram_jsd(individual_real, individual_generated, 100, 0.0, 1.0)
        area_jsd = float(np.sqrt(aligned_category_jsd(real_area, generated_area)))
        global_bin_upper = 0.05
    else:
        global_jsd = histogram_jsd(global_real, global_generated, 100, 0.0, global_bin_upper)
        individual_jsd = histogram_jsd(individual_real, individual_generated, 100, 0.0, 1.0)
        area_jsd = aligned_category_jsd(real_area, generated_area)

    area_name = "Arealoc_1km_grid_proxy" if chapter == 3 else "Areacode_1km_grid_proxy"
    if chapter == 3:
        move_jsd = duration_jsd = stay_mse = None
        notes = ["I-rank is computed per trajectory; the source data has no persistent user ID.",
                 "Arealoc uses the derived 1-km POI grid because administrative area codes are unavailable.",
                 "Chapter 3 has no temporal quality metric."]
    else:
        real_move = move_time_distribution(reference_rows) if time_metric_applicable else None
        generated_move = move_time_distribution(generated_rows) if time_metric_applicable else None
        move_jsd = (costdiff_jsd(generated_move, real_move)
                    if real_move is not None and generated_move is not None else None)
        duration_jsd = (calculate_duration_jsd(reference_rows, generated_rows)
                        if time_metric_applicable else None)
        stay_mse = (calculate_stay_mse(reference_rows, generated_rows)
                    if time_metric_applicable else None)
        notes = ["I-rank is computed per trajectory; the source data has no persistent user ID.",
                 "DailyLoc uses 100 bins over [0, 1] and G-rank uses the top 100 global frequencies with 100 bins over [0, 0.05]; both use the CoST-Diff get_js_divergence scaling (0.1 times standard JSD).",
                 "Areacode uses the derived 1-km POI grid because administrative area codes are unavailable; its value is the Jensen-Shannon distance (square root of JSD), matching the CoST-Diff implementation.",
                 "Duration, Move and Stay follow the CoST-Diff evaluation convention: duration is next-event time minus current-event time (last event=0), Move is the 10-minute arrival-time distribution JSD, and Stay is the unrooted MSE (hour-squared) of mean duration by 10-minute arrival-time slot."]
        if not time_metric_applicable:
            notes.append("This method does not generate event times; all temporal quality metrics are not applicable.")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "chapter": chapter,
        "model": metadata.get("model", metadata.get("baseline", "unknown")),
        "dataset": "Marionette Istanbul",
        "reference_split": "test",
        "generated_sequences": len(generated_rows),
        "reference_sequences": len(reference_rows),
        "reference_oov_sequences_skipped": skipped_oov,
        "metrics": {
            "DailyLoc_JSD": daily_jsd,
            "G-rank_JSD": global_jsd,
            "I-rank_JSD_trajectory_level": individual_jsd,
            area_name: area_jsd,
            "Move_time_of_day_JSD": move_jsd,
            "Duration_JSD": duration_jsd,
            "Stay_MSE": stay_mse,
        },
        "metric_notes": notes,
        "daily_loc_formula": ("per-trajectory unique-POI fraction; 100 bins over [0, 1] and CoST-Diff get_js_divergence scaling (0.1 times standard JSD)"
                              if chapter == 4 else
                              "per-trajectory unique-POI fraction, matching the current metric implementation"),
        "rank_scope": "top 100 rank-frequency profiles",
        "g_rank_histogram_upper_bound": global_bin_upper,
        "spatial_area_resolution": "1-km derived grid",
        "time_semantics": ("CoST-Diff metric convention: per-event duration is next arrival minus current arrival (last event=0); "
                           "Move is the 10-minute arrival-time distribution JSD; Stay is 10-minute-slot mean-duration MSE in hours"
                           if chapter == 4 and time_metric_applicable else
                           "No event-time output; Chapter 4 temporal metrics are not applicable" if chapter == 4 else
                           "Chapter 3 has no temporal quality metrics"),
        "run_directory": str(run_dir.resolve()),
    }
    output_dir = output_dir or (run_dir / "utility_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        writer.writeheader()
        row = {
            "created_utc": report["created_utc"], "chapter": chapter, "model": report["model"],
            "dataset": report["dataset"], "reference_split": "test",
            "generated_sequences": len(generated_rows), "reference_sequences": len(reference_rows),
            "reference_oov_sequences_skipped": skipped_oov, "daily_loc_jsd": daily_jsd,
            "g_rank_jsd": global_jsd, "i_rank_jsd": individual_jsd,
            "spatial_area_metric": area_name, "spatial_area_jsd": area_jsd,
            "move_jsd": move_jsd, "duration_jsd": duration_jsd,
            "stay_mse": stay_mse, "metric_notes": "; ".join(notes),
            "run_directory": project_relative(run_dir),
        }
        writer.writerow(row)
    if update_result_table:
        upsert_result(result_path(chapter), chapter, row)
        report["metric_result_csv"] = project_relative(result_path(chapter))
    (output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--data", type=Path, default=None)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-dir", type=Path)
    target.add_argument("--suite-summary", type=Path,
                        help="re-evaluate existing run directories listed in a prior suite summary without retraining")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-table-upsert", action="store_true",
                        help="write per-run metrics without changing the chapter result table")
    args = parser.parse_args()
    data_dir = args.data or Path(__file__).resolve().parent / "data" / "istanbul_daily" / ("signaling" if args.chapter == 3 else "costdiff")
    if args.run_dir:
        run_dirs = [args.run_dir]
    else:
        summary = json.loads(args.suite_summary.read_text(encoding="utf-8"))
        if int(summary["chapter"]) != args.chapter:
            parser.error("suite summary chapter does not match --chapter")
        run_dirs = [Path(item["run_directory"]) for item in summary["methods"]
                    if item.get("run_directory") and (Path(item["run_directory"]) / "generated.jsonl").is_file()]
        if not run_dirs:
            parser.error("suite summary contains no existing generated run directories")
    outputs = []
    for run_dir in run_dirs:
        report = evaluate(data_dir, run_dir, args.chapter, args.output,
                          update_result_table=not args.no_table_upsert)
        outputs.append({"model": report["model"], "run_directory": report["run_directory"],
                        "metrics": report["metrics"],
                        "metric_result_csv": report.get("metric_result_csv")})
    print(json.dumps(outputs, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
