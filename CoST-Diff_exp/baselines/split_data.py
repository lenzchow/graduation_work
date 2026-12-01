"""Read the existing CoST-Diff user-day train/holdout split for baseline runs."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class OperatorData:
    train_sequences: list[list[int]]
    train_times: list[list[float]]
    train_users: list[str]
    train_start_minutes: list[float]
    target_lengths: dict[int, int]
    index_to_station: dict[str, str]
    index_to_areacode: dict[str, str]
    index_to_lat_lon: dict[str, tuple[float, float]]

    @property
    def vocabulary_size(self) -> int:
        return max(map(int, self.index_to_station)) + 1


def _read_split(path: Path, station_to_index: dict[str, int], min_length: int,
                max_length: int) -> list[tuple[str, list[int], list[float], float]]:
    groups: dict[tuple[str, str], list[tuple[float, int, int]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"c_number", "c_day", "c_uli", "c_timestamp"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row_number, row in enumerate(reader, start=2):
            user, day = (row.get("c_number") or "").strip(), (row.get("c_day") or "").strip()
            station = (row.get("c_uli") or "").strip()
            if not user or not day or not station:
                continue
            if station not in station_to_index:
                continue
            try:
                timestamp = float(row["c_timestamp"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid c_timestamp at {path}:{row_number}") from exc
            if not math.isfinite(timestamp):
                raise ValueError(f"Non-finite c_timestamp at {path}:{row_number}")
            groups[(user, day)].append((timestamp, row_number, station_to_index[station]))

    sequences = []
    for (user, _day), rows in groups.items():
        rows.sort(key=lambda item: (item[0], item[1]))
        if not min_length <= len(rows) <= max_length:
            continue
        timestamps = [row[0] for row in rows]
        # Preserve elapsed inter-event time, with the first event at minute zero.
        elapsed = [(timestamp - timestamps[0]) / 60.0 for timestamp in timestamps]
        first = datetime.fromtimestamp(timestamps[0])
        start_minute = first.hour * 60 + first.minute + first.second / 60.0
        sequences.append((user, [row[2] for row in rows], elapsed, start_minute))
    return sequences


def load_operator_data(repo_root: Path, operator: str, min_length: int = 10,
                       max_length: int = 60) -> OperatorData:
    if operator not in {"operator0", "operator1", "operator3"}:
        raise ValueError(f"Unsupported operator: {operator}")
    model_root = repo_root / "CoST-Diff_exp/CoST-Diff"
    split_dir = repo_root / "privacy_eval/local/splits/CoST-Diff_exp/CoST-Diff" / operator
    extra = model_root / "data" / operator / "extra_file"
    station_to_index = {str(k): int(v) for k, v in json.loads(
        (extra / "uli_index_dict.json").read_text(encoding="utf-8")
    ).items()}
    index_to_station = {str(k): str(v) for k, v in json.loads(
        (extra / "index_uli_dict.json").read_text(encoding="utf-8")
    ).items()}
    index_to_areacode = {str(k): str(v) for k, v in json.loads(
        (extra / "index_areacode_dict.json").read_text(encoding="utf-8")
    ).items()}
    index_to_lat_lon = {
        str(k): (float(v[0]), float(v[1])) for k, v in json.loads(
            (extra / "index_lat_lon_dict.json").read_text(encoding="utf-8")
        ).items()
    }
    if not station_to_index or not index_to_station:
        raise ValueError(f"Empty CoST-Diff station index maps under {extra}")
    expected_indices = set(range(len(index_to_station)))
    if set(map(int, index_to_station)) != expected_indices:
        raise ValueError(f"Station indices must be contiguous from zero under {extra}")
    if any(index_to_station.get(str(index)) != station for station, index in station_to_index.items()):
        raise ValueError(f"Forward and reverse station maps disagree under {extra}")
    missing_metadata = (expected_indices - set(map(int, index_to_areacode))) | (
        expected_indices - set(map(int, index_to_lat_lon))
    )
    if missing_metadata:
        raise ValueError(f"Missing station metadata for indices under {extra}: {sorted(missing_metadata)}")

    train_rows = _read_split(split_dir / "train.csv", station_to_index, min_length, max_length)
    holdout_rows = _read_split(split_dir / "holdout.csv", station_to_index, min_length, max_length)
    if not train_rows or not holdout_rows:
        raise ValueError(f"No eligible trajectories: train={len(train_rows)}, holdout={len(holdout_rows)}")
    return OperatorData(
        train_sequences=[sequence for _, sequence, _, _ in train_rows],
        train_times=[times for _, _, times, _ in train_rows],
        train_users=[user for user, _, _, _ in train_rows],
        train_start_minutes=[start for _, _, _, start in train_rows],
        target_lengths=dict(Counter(map(len, (sequence for _, sequence, _, _ in train_rows)))),
        index_to_station=index_to_station,
        index_to_areacode=index_to_areacode,
        index_to_lat_lon=index_to_lat_lon,
    )


def write_generated(directory: Path, trajectories: Iterable[tuple[list[int], list[float]]],
                    data: OperatorData) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    trajectories = [(list(map(int, seq)), list(map(float, times))) for seq, times in trajectories]
    path = directory / "0.txt"
    with path.open("w", encoding="utf-8", newline="") as stream:
        for trajectory_number, (sequence, times) in enumerate(trajectories):
            if not sequence or len(sequence) != len(times):
                raise ValueError("Generated station and timestamp sequences must have equal non-zero lengths")
            if any(not math.isfinite(timestamp) for timestamp in times):
                raise ValueError("Generated timestamps must be finite")
            if any(right < left for left, right in zip(times, times[1:])):
                raise ValueError("Generated timestamps must be non-decreasing")
            stream.write(f"#, trajectory num :{trajectory_number}\n")
            for position, (station_index, timestamp) in enumerate(zip(sequence, times)):
                key = str(station_index)
                if key not in data.index_to_station:
                    raise ValueError(f"Generated station index out of vocabulary: {station_index}")
                if key not in data.index_to_areacode or key not in data.index_to_lat_lon:
                    raise ValueError(f"Missing station metadata for index {station_index}")
                stay = 0.0 if position == len(sequence) - 1 else max(0.0, times[position + 1] - timestamp)
                area = data.index_to_areacode[key]
                lat, lon = data.index_to_lat_lon[key]
                stream.write(", ".join(map(str, [area, lat, lon, station_index, timestamp, stay])) + "\n")
    return len(trajectories)


def validate_target_lengths(trajectories, target_lengths: dict[int, int]) -> None:
    actual = dict(Counter(len(sequence) for sequence, _ in trajectories))
    if actual != target_lengths:
        raise RuntimeError(f"Generated length histogram {actual} does not match training-derived targets {target_lengths}")


def save_ragged_npz(path: Path, fields: dict[str, list]) -> None:
    """Persist model-ready variable-length arrays without source identifiers."""
    payload = {}
    lengths = {name: len(values) for name, values in fields.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Ragged fields must contain the same number of sequences: {lengths}")
    payload["sequence_count"] = np.asarray(next(iter(lengths.values()), 0), dtype=np.int64)
    for name, sequences in fields.items():
        arrays = [np.asarray(sequence) for sequence in sequences]
        offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(array) for array in arrays])
        payload[f"{name}_offsets"] = offsets
        payload[name] = np.concatenate(arrays, axis=0) if arrays else np.asarray([])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
