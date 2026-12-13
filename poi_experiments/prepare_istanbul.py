#!/usr/bin/env python
"""Prepare a model-specific Marionette Istanbul daily POI dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from poi_data import write_jsonl


def source_directory(source: Path, cache: Path) -> Path:
    if source.is_dir():
        if (source / "Istanbul_train.pkl").is_file():
            return source
        matches = list(source.rglob("Istanbul_train.pkl"))
        if len(matches) == 1:
            return matches[0].parent
        raise FileNotFoundError(f"Could not uniquely find Istanbul_train.pkl under {source}")
    if not zipfile.is_zipfile(source):
        raise ValueError(f"Expected an extracted dataset directory or ZIP archive: {source}")
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            target = (cache / info.filename).resolve()
            if cache.resolve() not in target.parents and target != cache.resolve():
                raise ValueError(f"Unsafe ZIP member: {info.filename}")
        archive.extractall(cache)
    matches = list(cache.rglob("Istanbul_train.pkl"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one Istanbul_train.pkl in {source}")
    return matches[0].parent


def load_torch_pickle(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or "sequences" not in value:
        raise ValueError(f"Unexpected Marionette data object in {path}")
    return value


def normalize_adj(n: int, edges: set[tuple[int, int]], device: torch.device) -> torch.Tensor:
    undirected = set(edges)
    undirected.update((v, u) for u, v in edges)
    undirected.update((i, i) for i in range(n))
    pairs = np.asarray(sorted(undirected), dtype=np.int64)
    idx = torch.as_tensor(pairs.T, dtype=torch.long, device=device)
    values = torch.ones(len(pairs), dtype=torch.float32, device=device)
    adjacency = torch.sparse_coo_tensor(idx, values, (n, n), device=device).coalesce()
    degree = torch.zeros(n, dtype=torch.float32, device=device)
    degree.index_add_(0, idx[0], values)
    inv = degree.clamp_min(1).rsqrt()
    normalized_values = inv[idx[0]] * values * inv[idx[1]]
    return torch.sparse_coo_tensor(idx, normalized_values, (n, n), device=device).coalesce()


class IdentityFeatureVGAE(nn.Module):
    """VGAE with an implicit POI identity one-hot and optional node attributes."""

    def __init__(self, n_nodes: int, attr_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.identity_projection = nn.Parameter(torch.empty(n_nodes, hidden_dim))
        self.attr_projection = nn.Linear(attr_dim, hidden_dim, bias=False) if attr_dim else None
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, output_dim)
        self.logvar = nn.Linear(hidden_dim, output_dim)
        nn.init.xavier_uniform_(self.identity_projection)

    def encode(self, adjacency: torch.Tensor, attrs: torch.Tensor):
        # Multiplying a one-hot identity matrix by a learned weight is the
        # identity_projection lookup above; no dense N-by-N identity is built.
        h = self.identity_projection
        if self.attr_projection is not None:
            h = h + self.attr_projection(attrs)
        h = torch.sparse.mm(adjacency, h)
        h = F.relu(self.hidden(h))
        h = torch.sparse.mm(adjacency, h)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)


def train_vgae(n: int, attrs: np.ndarray, edges: set[tuple[int, int]], epochs: int,
               output_dim: int, seed: int, device: torch.device):
    torch.manual_seed(seed)
    model = IdentityFeatureVGAE(n, attrs.shape[1], max(64, output_dim), output_dim).to(device)
    adjacency = normalize_adj(n, edges, device)
    attr_tensor = torch.as_tensor(attrs, dtype=torch.float32, device=device)
    positives = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    if not positives:
        raise ValueError("VGAE needs at least one non-self training transition")
    pos = torch.as_tensor(positives, dtype=torch.long, device=device)
    positive_set = set(positives)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    history = []
    n_negative = len(positives)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        mu, logvar = model.encode(adjacency, attr_tensor)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        negs = set()
        while len(negs) < n_negative:
            u = int(rng.integers(n))
            v = int(rng.integers(n))
            edge = (min(u, v), max(u, v))
            if u != v and edge not in positive_set:
                negs.add(edge)
        neg = torch.as_tensor(sorted(negs), dtype=torch.long, device=device)
        pos_logits = (z[pos[:, 0]] * z[pos[:, 1]]).sum(dim=-1)
        neg_logits = (z[neg[:, 0]] * z[neg[:, 1]]).sum(dim=-1)
        recon = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        recon += F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))
        loss = recon + kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
        print(f"VGAE epoch={epoch + 1}/{epochs} loss={history[-1]:.5f}", flush=True)
    model.eval()
    with torch.no_grad():
        embedding, _ = model.encode(adjacency, attr_tensor)
    return model, embedding.cpu().numpy().astype(np.float32), history


def summarize(records: list[dict], train_pois: set[int]) -> dict:
    lengths = np.asarray([len(row["poi_indices"]) for row in records], dtype=np.int64)
    events = [poi for row in records for poi in row["original_poi_ids"]]
    oov_events = sum(poi not in train_pois for poi in events)
    oov_pois = len(set(events) - train_pois)
    return {
        "sequences": len(records),
        "events": len(events),
        "length_min_median_mean_max": [int(lengths.min()), float(np.median(lengths)), float(lengths.mean()), int(lengths.max())],
        "unique_pois": len(set(events)),
        "test_only_pois": oov_pois,
        "test_only_events": oov_events,
        "test_only_event_rate": oov_events / max(1, len(events)),
    }


def main(default_profile: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Marionette Istanbul directory or V1.0.0 ZIP")
    if default_profile is None:
        parser.add_argument("--profile", choices=("signaling", "costdiff"), required=True,
                            help="select the model-specific POI features and conditions")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--vgae-epochs", type=int, default=50)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed for the shared trajectory-level train/test split")
    parser.add_argument("--train-fraction", type=float, default=0.8,
                        help="fraction of the combined source trajectories assigned to training")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-pickle-source", action="store_true",
                        help="allow loading the official Marionette pickle files, which use Python pickle serialization")
    args = parser.parse_args()
    profile = default_profile or args.profile
    if not args.trust_pickle_source:
        parser.error("Marionette files use Python pickle serialization; verify the source and pass --trust-pickle-source")
    if args.vgae_epochs < 1 or args.embedding_dim < 2:
        parser.error("vgae-epochs must be positive and embedding-dim must be at least 2")
    if not 0.0 < args.train_fraction < 1.0:
        parser.error("train-fraction must be strictly between 0 and 1")

    output = args.output or (Path(__file__).resolve().parent / "data" / "istanbul_daily" / profile)
    src = source_directory(args.source, output.parent / ".cache" / "istanbul")
    raw_train = load_torch_pickle(src / "Istanbul_train.pkl")
    raw_test = load_torch_pickle(src / "Istanbul_test.pkl")
    source_train = raw_train["sequences"]
    source_test = raw_test["sequences"]
    source_pool = ([(row, "Istanbul_train.pkl", index) for index, row in enumerate(source_train)]
                   + [(row, "Istanbul_test.pkl", index) for index, row in enumerate(source_test)])
    permutation = np.random.default_rng(args.split_seed).permutation(len(source_pool))
    train_count = int(round(len(source_pool) * args.train_fraction))
    train_pool_indices = sorted(permutation[:train_count].tolist())
    test_pool_indices = sorted(permutation[train_count:].tolist())
    train_entries = [source_pool[index] for index in train_pool_indices]
    test_entries = [source_pool[index] for index in test_pool_indices]
    original_train = [entry[0] for entry in train_entries]
    original_test = [entry[0] for entry in test_entries]
    train_pois = sorted({int(poi) for row in original_train for poi in row["checkins"]})
    poi_to_index = {poi: index for index, poi in enumerate(train_pois)}
    categories = dict(raw_test.get("poi_category", {}))
    categories.update(raw_train.get("poi_category", {}))
    gps = dict(raw_test.get("poi_gps", {}))
    gps.update(raw_train.get("poi_gps", {}))
    train_counts = Counter(int(poi) for row in original_train for poi in row["checkins"])

    coords = []
    raw_categories = []
    for poi in train_pois:
        coordinate = gps.get(poi, gps.get(str(poi)))
        if isinstance(coordinate, str):
            lat, lon = map(float, coordinate.split(","))
        else:
            lat, lon = map(float, coordinate)
        coords.append((lat, lon))
        raw_categories.append(int(categories.get(poi, categories.get(str(poi)))))
    coords = np.asarray(coords, dtype=np.float32)
    category_values = sorted(set(raw_categories))
    category_to_index = {value: index for index, value in enumerate(category_values)}
    category_ids = np.asarray([category_to_index[value] for value in raw_categories], dtype=np.int64)

    lat0, lon0 = coords.mean(axis=0)
    grid_x = np.floor((coords[:, 0] - coords[:, 0].min()) * 111.32).astype(np.int64)
    grid_y = np.floor((coords[:, 1] - coords[:, 1].min()) * 111.32 * math.cos(math.radians(float(lat0)))).astype(np.int64)
    grid_pairs = list(zip(grid_x.tolist(), grid_y.tolist()))
    grid_values = sorted(set(grid_pairs))
    grid_to_index = {pair: index + 1 for index, pair in enumerate(grid_values)}
    grid_ids = np.asarray([grid_to_index[pair] for pair in grid_pairs], dtype=np.int64)
    lat_scale = max(float(coords[:, 0].max() - coords[:, 0].min()), 1e-6)
    lon_scale = max(float(coords[:, 1].max() - coords[:, 1].min()), 1e-6)
    coords_scaled = np.column_stack(((coords[:, 0] - coords[:, 0].mean()) / lat_scale,
                                     (coords[:, 1] - coords[:, 1].mean()) / lon_scale)).astype(np.float32)
    count_scaled = np.log1p(np.asarray([train_counts[poi] for poi in train_pois], dtype=np.float32))
    count_scaled /= max(float(count_scaled.max()), 1.0)
    cat_onehot = np.eye(len(category_values), dtype=np.float32)[category_ids]
    grid_xy = np.column_stack((grid_x / max(int(grid_x.max()), 1), grid_y / max(int(grid_y.max()), 1))).astype(np.float32)
    if profile == "signaling":
        # SignalingTraj is spatial-only: its node identity and train transition graph
        # define the VGAE input; no time-condition features enter this embedding.
        attrs = np.empty((len(train_pois), 0), dtype=np.float32)
        embedding_method = "train-only VGAE on POI identity one-hot (implemented as a learned identity table) and the POI transition graph"
    else:
        # CoST-Diff uses POI geometry/category/grid both for its node representation
        # and as separate start-location conditions in train_costdiff.py.
        attrs = np.column_stack((coords_scaled, cat_onehot, count_scaled, grid_xy)).astype(np.float32)
        embedding_method = "train-only VGAE on POI identity plus normalized coordinates, category one-hot, log visit count, 1-km grid coordinates, and the POI transition graph"

    def convert(rows: list[tuple[dict, str, int]], split: str) -> list[dict]:
        converted = []
        for sequence_index, (row, source_file, source_sequence_index) in enumerate(rows):
            original_ids = [int(poi) for poi in row["checkins"]]
            times_hours = np.asarray(row["arrival_times"], dtype=np.float64)
            times = times_hours * 60.0
            if len(original_ids) != len(times):
                raise ValueError(f"{split} sequence {sequence_index} has mismatched POIs and times")
            if np.any(~np.isfinite(times)) or np.any(times < 0) or np.any(times >= 1440 + 1e-6):
                raise ValueError(f"{split} sequence {sequence_index} is outside the 24-hour window")
            weekday_raw = int(np.asarray(row["condition1"]).reshape(-1)[0])
            weekday = weekday_raw - 25
            if not 0 <= weekday <= 6:
                raise ValueError(f"Unexpected Marionette condition1 weekday: {weekday_raw}")
            indices = [poi_to_index.get(poi, -1) for poi in original_ids]
            record = {
                "split": split,
                "sequence_index": sequence_index,
                "source_partition_file": source_file,
                "source_partition_sequence_index": source_sequence_index,
                "poi_indices": indices,
                "original_poi_ids": original_ids,
                "times_hours": times_hours.tolist(),
                "times_minutes": times.tolist(),
                "weekday": weekday,
                "coordinates": [list(map(float, gps.get(poi, gps.get(str(poi))).split(","))) if isinstance(gps.get(poi, gps.get(str(poi))), str) else list(map(float, gps.get(poi, gps.get(str(poi))))) for poi in original_ids],
                "categories": [int(categories.get(poi, categories.get(str(poi)))) for poi in original_ids],
                "inter_event_gaps_minutes": np.diff(times).tolist(),
            }
            if profile == "costdiff":
                record.update({
                    "workday": int(weekday < 5),
                    "slots": [1 if 420 <= value < 540 else 2 if 1020 <= value < 1200 else 0 for value in times],
                })
            converted.append(record)
        return converted

    train_records = convert(train_entries, "train")
    test_records = convert(test_entries, "test")
    if len(train_records) != len(original_train) or len(test_records) != len(original_test):
        raise RuntimeError("Preprocessing must preserve every source sequence")
    edge_counts = Counter()
    for row in train_records:
        ids = row["poi_indices"]
        for source, target in zip(ids, ids[1:]):
            if source >= 0 and target >= 0:
                edge_counts[(source, target)] += 1
    transition_edges = set(edge_counts)
    n_nodes = len(train_pois)
    transition = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for (source, target), count in edge_counts.items():
        transition[source, target] = float(count)
    transition[range(n_nodes), range(n_nodes)] = np.maximum(transition[range(n_nodes), range(n_nodes)], 1.0)

    device = torch.device(args.device)
    model, embeddings, history = train_vgae(n_nodes, attrs, transition_edges, args.vgae_epochs,
                                             args.embedding_dim, args.seed, device)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "train.jsonl", train_records)
    write_jsonl(output / "test.jsonl", test_records)
    (output / "poi_index_mapping.json").write_text(json.dumps({
        "index_base": 0,
        "poi_to_index": {str(poi): index for index, poi in enumerate(train_pois)},
        "index_to_poi": train_pois,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "poi_transition_edges.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_index", "target_index", "transition_count"))
        writer.writerows((source, target, count)
                         for (source, target), count in sorted(edge_counts.items()))
    np.savez_compressed(output / "poi_arrays.npz", embeddings=embeddings, transition=transition,
                        node_features=attrs, coords=coords, category_ids=category_ids, grid_ids=grid_ids)
    torch.save(model.state_dict(), output / "vgae.pt")
    manifest = {
        "dataset": "Marionette Istanbul",
        "preprocessing_profile": profile,
        "source_files": ["Istanbul_train.pkl", "Istanbul_test.pkl"],
        "source_loader": "torch.load(weights_only=False); explicit --trust-pickle-source required",
        "data_split": {"unit": "trajectory", "policy": "random re-split of concatenated source train and test sequences",
                       "seed": args.split_seed, "requested_train_fraction": args.train_fraction,
                       "actual_train_fraction": len(original_train) / len(source_pool),
                       "actual_test_fraction": len(original_test) / len(source_pool),
                       "source_pool_sequences": len(source_pool), "source_train_sequences": len(source_train),
                       "source_test_sequences": len(source_test), "train_sequences": len(original_train),
                       "test_sequences": len(original_test)},
        "window": "fixed 24-hour sequence supplied by dataset; active first-to-last span varies",
        "source_has_user_id": False,
        "source_has_calendar_date": False,
        "source_has_weekday": True,
        "timezone_claim": "dataset arrival_times are hours within a day; no timezone/date field is retained",
        "event_semantics": "inter-check-in time gaps; dwell duration is unavailable and is not inferred",
        "vocabulary_policy": "POIs observed in the training split only; test-only POIs are encoded as -1 and excluded from model inputs",
        "sequence_policy": "preserve every source sequence; no trajectory deduplication or length filtering",
        "sequence_counts": {"source_pool": len(source_pool), "train_output": len(train_records),
                            "test_output": len(test_records)},
        "artifacts": {"poi_index_mapping": "poi_index_mapping.json",
                      "training_transition_edge_list": "poi_transition_edges.csv",
                      "transition_matrix_and_node_features": "poi_arrays.npz",
                      "node_embedding_checkpoint": "vgae.pt"},
        "poi_ids": train_pois,
        "category_values": category_values,
        "category_count": len(category_values),
        "grid_cell_size_km": 1.0,
        "grid_count": len(grid_values),
        "embedding": {"method": embedding_method, "input_attribute_dimension": int(attrs.shape[1]), "dimension": args.embedding_dim, "epochs": args.vgae_epochs, "loss_first_last": [history[0], history[-1]]},
        "model_conditions": ("POI identity and transition graph only; source times and weekday are retained for Chapter 3 baselines, not used by SignalingTraj." if profile == "signaling" else "POI identity/transition embedding plus start POI coordinates, category and grid IDs, start event time, weekday, and per-event time slot."),
        "train_summary": summarize(train_records, set(train_pois)),
        "test_summary": summarize(test_records, set(train_pois)),
        "train_unique_transition_edges": len(edge_counts),
        "test_oov_sequences": sum(any(value < 0 for value in row["poi_indices"]) for row in test_records),
        "limitations": ["No persistent user identifier is present, so this release cannot support user-level split or user-level risk claims.", "No exact calendar date/timezone or dwell duration is present; weekday is the supplied 25-31 category and gaps are event intervals."],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("train_summary", "test_summary", "train_unique_transition_edges", "test_oov_sequences")}, ensure_ascii=False, indent=2))
    print(f"prepared POI data: {output}")


if __name__ == "__main__":
    main()
