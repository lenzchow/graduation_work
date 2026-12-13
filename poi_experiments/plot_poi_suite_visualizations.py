#!/usr/bin/env python3
"""Create Chapter 4 POI heatmaps, hourly distributions, and sample routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from poi_data import load_prepared
from run_poi_suite import CHAPTER_METHODS


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_generated(run_dir: Path) -> list[dict]:
    path = run_dir / "generated.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--suite-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    suite = json.loads(args.suite_summary.read_text(encoding="utf-8"))
    expected = CHAPTER_METHODS[4]
    run_dirs = {item["method"]: Path(item["run_directory"])
                for item in suite.get("methods", [])
                if item.get("run_directory") and Path(item["run_directory"]).is_dir()}
    missing = [method for method in expected if method not in run_dirs
               or not (run_dirs[method] / "generated.jsonl").is_file()]
    if missing:
        parser.error("suite summary is missing generated results for: " + ", ".join(missing))

    data = load_prepared(args.data)
    reference = [row for row in data.test if row.get("poi_indices")]
    if not reference:
        parser.error("the prepared test split contains no trajectories")
    generated = {method: read_generated(run_dirs[method]) for method in expected}
    output = args.output_dir or ROOT / "CoST-Diff_exp" / "CoST-Diff" / "results"
    output.mkdir(parents=True, exist_ok=True)

    def density(rows: list[dict]) -> np.ndarray:
        ids = np.asarray([int(poi) for row in rows for poi in row["poi_indices"]], dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(data.poi_ids))]
        cells = data.grid_ids[ids]
        counts = np.bincount(cells, minlength=data.grid_count + 1).astype(np.float64)
        return counts / counts.sum() if counts.sum() else counts

    centers = np.zeros((data.grid_count + 1, 2), dtype=np.float64)
    for grid_id in range(1, data.grid_count + 1):
        points = data.coords[data.grid_ids == grid_id]
        if len(points):
            centers[grid_id] = points.mean(axis=0)

    method_labels = {
        "costdiff": "CoST-Diff", "ertpp": "ERTTP", "trajsynvae": "TrajSynVAE",
        "mirage": "MIRAGE", "markov": "Markov", "timegeo": "TimeGeo",
        "hawkes": "Hawkes", "rmtpp": "RMTPP", "diff_rntraj": "Diff-RNTraj (POI)",
        "cola": "COLA (single-city)",
    }
    panels = [("Real test", density(reference))]
    panels.extend((method_labels.get(method, method), density(rows)) for method, rows in generated.items())
    vmax = max(float(values.max()) for _, values in panels)
    valid_grid_ids = np.unique(data.grid_ids[data.grid_ids > 0])
    valid_centers = centers[valid_grid_ids]
    x_min, y_min = valid_centers[:, 1].min(), valid_centers[:, 0].min()
    x_max, y_max = valid_centers[:, 1].max(), valid_centers[:, 0].max()
    x_pad = max((x_max - x_min) * 0.04, 0.002)
    y_pad = max((y_max - y_min) * 0.04, 0.002)
    cmap = "inferno"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 9, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.4), constrained_layout=True, squeeze=False)
    image = None
    for axis, (label, values) in zip(axes.flat, panels):
        mask = (values > 0)
        image = axis.scatter(centers[mask, 1], centers[mask, 0], c=values[mask],
                             s=16 + 1200 * values[mask], marker="s", cmap=cmap,
                             vmin=0, vmax=vmax, linewidths=0)
        axis.set_title(label, fontsize=8)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.set_xlim(x_min - x_pad, x_max + x_pad)
        axis.set_ylim(y_min - y_pad, y_max + y_pad)
        axis.grid(color="#dddddd", linewidth=0.5, alpha=0.7)
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    if image is not None:
        fig.colorbar(image, ax=axes, label="Share of check-in events", shrink=0.82)
    heatmap_path = output / "poi_istanbul_ch4_spatial_heatmaps.png"
    fig.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    def event_minutes(row: dict) -> np.ndarray | None:
        for key in ("arrival_minutes", "times_minutes"):
            if key in row and row[key] is not None:
                return np.asarray(row[key], dtype=np.float64)
        return None

    real_hours = np.concatenate([np.asarray(row["times_minutes"], dtype=np.float64) / 60.0
                                 for row in reference])
    edges = np.arange(25, dtype=np.float64)
    real_hist = np.histogram(real_hours, bins=edges)[0].astype(np.float64)
    real_hist /= max(real_hist.sum(), 1.0)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.plot(np.arange(24) + 0.5, real_hist, color="#222222", linewidth=2.0,
            linestyle="-", marker="o", markersize=3.5, label="Real test")
    temporal_methods = []
    spatial_only = []
    palette = plt.get_cmap("tab10")
    for index, (method, rows) in enumerate(generated.items()):
        available = [event_minutes(row) for row in rows]
        available = [values for values in available if values is not None and values.size]
        if not available:
            spatial_only.append(method)
            continue
        times = np.concatenate(available)
        hours = times / 60.0
        hist = np.histogram(hours, bins=edges)[0].astype(np.float64)
        hist /= max(hist.sum(), 1.0)
        ax.plot(np.arange(24) + 0.5, hist, linewidth=1.1, color=palette(index % 10),
                alpha=0.9, label=method_labels.get(method, method))
        temporal_methods.append(method)
    ax.set(xlim=(0, 24), xticks=np.arange(0, 25, 2), xlabel="Hour of day",
           ylabel="Share of check-in events", title="Hourly check-in distribution")
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=True, fontsize=8)
    hourly_path = output / "poi_istanbul_ch4_hourly_distribution.png"
    fig.savefig(hourly_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    def representative(rows: list[dict]) -> dict:
        valid = [row for row in rows if row.get("poi_indices")]
        return min(valid, key=lambda row: abs(len(row["poi_indices"]) - np.median(
            [len(item["poi_indices"]) for item in valid])))

    examples = [("Real test", representative(reference))]
    examples.extend((method_labels.get(method, method), representative(rows))
                    for method, rows in generated.items() if rows)
    all_coords = np.concatenate([data.coords[np.asarray(row["poi_indices"], dtype=np.int64)]
                                 for _, row in examples])
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)
    x_pad = max((x_max - x_min) * 0.04, 0.002)
    y_pad = max((y_max - y_min) * 0.04, 0.002)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8.4), constrained_layout=True, squeeze=False)
    for axis, (label, row) in zip(axes.flat, examples):
        ids = np.asarray(row["poi_indices"], dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(data.poi_ids))]
        coords = data.coords[ids]
        axis.plot(coords[:, 1], coords[:, 0], color="#3a6ea5", linewidth=1.0, alpha=0.75)
        axis.scatter(coords[:, 1], coords[:, 0], c=np.arange(len(coords)), cmap="viridis",
                     s=11, edgecolors="white", linewidths=0.25)
        axis.set_title(f"{label} (n={len(coords)})", fontsize=8)
        axis.set_xlim(x_min - x_pad, x_max + x_pad)
        axis.set_ylim(y_min - y_pad, y_max + y_pad)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.grid(color="#dddddd", linewidth=0.5, alpha=0.7)
    for axis in axes.flat[len(examples):]:
        axis.set_visible(False)
    path_path = output / "poi_istanbul_ch4_trajectory_examples.png"
    fig.savefig(path_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    report = {"dataset": str(args.data.resolve()), "suite_summary": str(args.suite_summary.resolve()),
              "methods": list(expected), "reference_sequences": len(reference),
              "spatial_heatmaps": str(heatmap_path), "hourly_distribution": str(hourly_path),
              "trajectory_examples": str(path_path), "temporal_methods": temporal_methods,
              "no_generated_time_field": spatial_only,
              "spatial_normalization": "event counts normalized to proportions within each dataset",
              "hourly_bin_width": "1 hour", "trajectory_example_selection": "sequence nearest the median generated length"}
    (output / "poi_istanbul_ch4_visualization_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
