"""Shared train-only data and release adapters for SignalingTraj baselines."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

MIN_LENGTH = 50
MAX_LENGTH = 80


@dataclass
class SignalingData:
    operator: str
    split_dir: Path
    station_ids: list[str]
    coordinates: np.ndarray
    train_sequences: list[list[int]]
    train_times_minutes: list[list[float]]
    train_hours: list[list[float]]
    start_hours: np.ndarray
    target_lengths: dict[int, int]

    @property
    def vocabulary_size(self) -> int:
        return len(self.station_ids)

    @property
    def index_to_station(self) -> dict[str, str]:
        return {str(index): station for index, station in enumerate(self.station_ids)}


def _timestamp_seconds(raw: str, path: Path, line: int) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid c_timestamp in {path}:{line}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite c_timestamp in {path}:{line}: {raw!r}")
    return value / 1000.0 if abs(value) >= 1e11 else value


def _read_station_table(path: Path) -> tuple[list[str], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing training-side station table: {path}")
    rows: dict[str, tuple[float, float]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"c_uli", "c_lat", "c_lon"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            station = (row.get("c_uli") or "").strip()
            if not station:
                continue
            try:
                lat, lon = float(row["c_lat"]), float(row["c_lon"])
            except (TypeError, ValueError):
                lat, lon = math.nan, math.nan
            rows[station] = (lat, lon)
    station_ids = sorted(rows)
    if not station_ids:
        raise ValueError(f"No training stations found in {path}")
    return station_ids, np.asarray([rows[station] for station in station_ids], dtype=np.float64)


def _read_groups(path: Path, station_to_index: dict[str, int], indexed: bool):
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    groups: dict[tuple[str, str], list[tuple[float, int, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"c_number", "c_day", "c_uli", "c_timestamp"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            user = (row.get("c_number") or "").strip()
            day = (row.get("c_day") or "").strip()
            station = (row.get("c_uli") or "").strip()
            if not user or not day or not station:
                continue
            timestamp = _timestamp_seconds(row.get("c_timestamp", ""), path, line_number)
            groups[(user, day)].append((timestamp, line_number, station))

    output = []
    for records in groups.values():
        records.sort(key=lambda item: (item[0], item[1]))
        if not MIN_LENGTH <= len(records) <= MAX_LENGTH:
            continue
        if indexed and any(station not in station_to_index for _, _, station in records):
            continue
        times = [record[0] for record in records]
        sequence = [station_to_index[record[2]] for record in records] if indexed else []
        hours = [datetime.fromtimestamp(value).hour + datetime.fromtimestamp(value).minute / 60
                 for value in times]
        output.append((sequence, [value / 60 for value in times], hours))
    return output


def load_signaling_operator(root: Path, operator: str) -> SignalingData:
    """Read the SignalingTraj split; training records supply generation length quotas."""
    split_dir = root / "privacy_eval/local/splits/SignalingTraj_exp/SignalingTraj" / operator
    expected = (split_dir / "train.csv", split_dir / "holdout.csv",
                split_dir / "base_station_train.csv")
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required SignalingTraj split files are missing:\n  " + "\n  ".join(missing))

    station_ids, coordinates = _read_station_table(expected[2])
    station_to_index = {station: index for index, station in enumerate(station_ids)}
    train = _read_groups(expected[0], station_to_index, indexed=True)
    holdout = _read_groups(expected[1], station_to_index, indexed=False)
    target_lengths = dict(Counter(len(sequence) for sequence, _, _ in train))
    if not train:
        raise ValueError(f"No eligible SignalingTraj training trajectories (length {MIN_LENGTH}–{MAX_LENGTH}) in {expected[0]}")
    if not target_lengths:
        raise ValueError(f"No eligible SignalingTraj holdout trajectories (length {MIN_LENGTH}–{MAX_LENGTH}) in {expected[1]}")

    return SignalingData(
        operator=operator,
        split_dir=split_dir,
        station_ids=station_ids,
        coordinates=coordinates,
        train_sequences=[sequence for sequence, _, _ in train],
        train_times_minutes=[times for _, times, _ in train],
        train_hours=[hours for _, _, hours in train],
        start_hours=np.asarray([hours[0] for _, _, hours in train], dtype=np.float64),
        target_lengths=target_lengths,
    )


def resample_trajectory(
    stations: list[int] | np.ndarray,
    hours: list[float] | np.ndarray,
    target_length: int,
) -> tuple[list[int], list[float]]:
    """Nearest-neighbor length adaptation that preserves temporal order."""
    if len(stations) == 0 or len(stations) != len(hours):
        raise ValueError("Candidate station and time sequences must have the same nonzero length")
    if target_length < 1:
        raise ValueError("target_length must be positive")
    indices = np.rint(np.linspace(0, len(stations) - 1, target_length)).astype(int)
    return [int(stations[index]) for index in indices], [float(hours[index]) for index in indices]


def match_length_quotas(candidates, target_lengths: dict[int, int], rng: np.random.Generator):
    """Resample candidates to exactly fill the training-derived length histogram."""
    candidates = [(list(stations), list(hours)) for stations, hours in candidates
                  if len(stations) and len(stations) == len(hours)]
    if not candidates:
        raise ValueError("The baseline generated no usable candidate trajectories")
    output = []
    for length, amount in sorted(target_lengths.items()):
        for _ in range(amount):
            stations, hours = candidates[int(rng.integers(len(candidates)))]
            output.append(resample_trajectory(stations, hours, int(length)))
    return output


def write_release(run_dir: Path, trajectories: list[tuple[list[int], list[float]]], data: SignalingData) -> Path:
    """Write the five-column release consumed by the SignalingTraj privacy evaluators."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "index_uli_dict.json").write_text(
        json.dumps(data.index_to_station, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    generated_dir = run_dir / "generated"
    generated_dir.mkdir(exist_ok=True)
    output_path = generated_dir / "0.txt"
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        for stations, hours in trajectories:
            if len(stations) != len(hours):
                raise ValueError("Generated station/time sequence length mismatch")
            previous_hour = None
            for station, hour in zip(stations, hours):
                if not 0 <= int(station) < data.vocabulary_size:
                    raise ValueError(f"Generated station index out of range: {station}")
                current_hour = float(hour) % 24
                if not math.isfinite(current_hour):
                    raise ValueError(f"Generated non-finite hour value: {hour}")
                if previous_hour is not None:
                    while current_hour < previous_hour:
                        current_hour += 24
                stream.write(f"0,0,0,{int(station)},{current_hour:.6f}\n")
                previous_hour = current_hour
            stream.write("#\n")
    return generated_dir


def require_coordinates(data: SignalingData) -> None:
    if not np.isfinite(data.coordinates).all():
        raise ValueError("TimeGeo and MoveSim require finite c_lat/c_lon values in base_station_train.csv")


def evaluate_baseline(root: Path, baseline: str, data: SignalingData, run_dir: Path,
                      generated_dir: Path, stamp: str) -> None:
    """Run the common SignalingTraj privacy checks and refresh its summary table."""
    report_root = root / "SignalingTraj_exp"
    index_map = run_dir / "index_uli_dict.json"
    commands = (
        ("evaluate_release.py", "release"),
        ("evaluate_temporal_exposure.py", "temporal"),
        ("evaluate_spatial_near_duplicates.py", "spatial_near_duplicates"),
    )
    for script, kind in commands:
        command = [
            sys.executable, str(root / "privacy_eval" / script),
            "--model", "signaling", "--operator", data.operator,
            "--generated-dir", str(generated_dir),
            "--output", str(report_root / f"baseline_{baseline}_{data.operator}_{kind}_{stamp}.json"),
        ]
        if kind in ("release", "spatial_near_duplicates"):
            command.extend(("--index-map", str(index_map)))
        subprocess.run(command, check=True, cwd=root)
    subprocess.run(
        [sys.executable, str(root / "privacy_eval/summarize_privacy_tables.py"),
         "--root", str(root), "--model", "signaling"],
        check=True, cwd=root,
    )
