"""Shared, train-only POI preparation for the Istanbul supplementary runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PoiData:
    root: Path
    train: list[dict]
    test: list[dict]
    embeddings: np.ndarray
    transition: np.ndarray
    node_features: np.ndarray
    poi_ids: list[int]
    coords: np.ndarray
    category_ids: np.ndarray
    grid_ids: np.ndarray
    category_count: int
    grid_count: int


def load_prepared(root: Path) -> PoiData:
    root = Path(root)
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    train = [json.loads(line) for line in (root / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [json.loads(line) for line in (root / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    arrays = np.load(root / "poi_arrays.npz")
    return PoiData(
        root=root,
        train=train,
        test=test,
        embeddings=arrays["embeddings"].astype(np.float32),
        transition=arrays["transition"].astype(np.float32),
        node_features=arrays["node_features"].astype(np.float32),
        poi_ids=metadata["poi_ids"],
        coords=arrays["coords"].astype(np.float32),
        category_ids=arrays["category_ids"].astype(np.int64),
        grid_ids=arrays["grid_ids"].astype(np.int64),
        category_count=int(metadata["category_count"]),
        grid_count=int(metadata["grid_count"]),
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def batch_by_length(records: list[dict], batch_size: int, max_sequences: int | None = None):
    buckets: dict[int, list[dict]] = {}
    for row in records:
        if min(row["poi_indices"]) < 0:
            continue
        buckets.setdefault(len(row["poi_indices"]), []).append(row)
    emitted = 0
    for length in sorted(buckets):
        rows = buckets[length]
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            if max_sequences is not None:
                remaining = max_sequences - emitted
                if remaining <= 0:
                    return
                batch = batch[:remaining]
            if batch:
                yield length, batch
                emitted += len(batch)


def slot_for_minute(minute: float) -> int:
    if 7 * 60 <= minute < 9 * 60:
        return 1
    if 17 * 60 <= minute < 20 * 60:
        return 2
    return 0
