#!/usr/bin/env python3
"""Plot Chapter 4 POI spatial heatmaps and hourly check-in distributions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from poi_data import load_prepared


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data = load_prepared(args.data)
    generated_path = args.run_dir / "generated.jsonl"
    generated = [json.loads(line) for line in generated_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reference = [row for row in data.test if row["poi_indices"] and min(row["poi_indices"]) >= 0]
    if not generated or not reference:
        parser.error("both generated trajectories and valid test trajectories are required")

    def grid_counts(rows: list[dict], ids_key: str) -> np.ndarray:
        ids = [int(poi) for row in rows for poi in row[ids_key]]
        grids = data.grid_ids[np.asarray(ids, dtype=np.int64)]
        return np.bincount(grids, minlength=data.grid_count + 1).astype(np.float64)

    real_grid = grid_counts(reference, "poi_indices")
    generated_grid = grid_counts(generated, "poi_indices")
    real_density = real_grid / max(real_grid.sum(), 1.0)
    generated_density = generated_grid / max(generated_grid.sum(), 1.0)
    centers = np.zeros((data.grid_count + 1, 2), dtype=np.float64)
    for grid_id in range(1, data.grid_count + 1):
        points = data.coords[data.grid_ids == grid_id]
        if len(points):
            centers[grid_id] = points.mean(axis=0)
    maximum = max(float(real_density.max()), float(generated_density.max()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, density, title in zip(axes, (real_density, generated_density), ("Held-out test", "Generated")):
        mask = density > 0
        values = density[mask]
        axis.scatter(centers[mask, 1], centers[mask, 0], c=values, s=18 + 1600 * values,
                     marker="s", cmap="hot", vmin=0, vmax=maximum, linewidths=0)
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.grid(alpha=0.2)
    fig.colorbar(axes[1].collections[0], ax=axes, label="Event proportion", shrink=0.8)
    fig.suptitle("POI spatial heatmap by derived 1-km grid")

    fig2, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    real_times = np.concatenate([np.asarray(row["times_minutes"], dtype=np.float64) for row in reference])
    generated_has_time = all(row.get("arrival_minutes") is not None for row in generated)
    if generated_has_time:
        gen_times = np.concatenate([np.asarray(row["arrival_minutes"], dtype=np.float64) for row in generated])
        bins = np.arange(0, 24 * 60 + 60, 60)
        real_hist = np.histogram(real_times, bins=bins)[0].astype(np.float64)
        gen_hist = np.histogram(gen_times, bins=bins)[0].astype(np.float64)
        ax.plot(np.arange(24) + 0.5, real_hist / max(real_hist.sum(), 1), label="Held-out test")
        ax.plot(np.arange(24) + 0.5, gen_hist / max(gen_hist.sum(), 1), label="Generated")
        ax.set_xticks(np.arange(0, 24, 2))
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Event proportion")
        ax.legend()
        ax.grid(alpha=0.2)
    else:
        ax.text(0.5, 0.5, "No generated time field; hourly plot unavailable", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title("Hourly check-in event distribution")

    output = args.output or args.run_dir / "visualization"
    output.mkdir(parents=True, exist_ok=True)
    spatial_path = output / "poi_spatial_heatmap.png"
    temporal_path = output / "poi_hourly_distribution.png"
    fig.savefig(spatial_path, dpi=180)
    fig2.savefig(temporal_path, dpi=180)
    plt.close(fig)
    plt.close(fig2)
    report = {"run_directory": str(args.run_dir.resolve()), "valid_test_sequences": len(reference),
              "generated_sequences": len(generated), "spatial_file": str(spatial_path),
              "temporal_file": str(temporal_path), "temporal_plot_available": generated_has_time,
              "time_unit": "minutes within the 24-hour window; displayed by hour"}
    (output / "visualization.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
