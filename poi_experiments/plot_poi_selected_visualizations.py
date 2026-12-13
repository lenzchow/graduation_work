#!/usr/bin/env python3
"""Plot Istanbul spatial and hourly distributions for selected Chapter 4 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from poi_data import load_prepared


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = {"costdiff": "CoST-Diff", "mirage": "MIRAGE", "ertpp": "ERTPP"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_run(method: str, runs_dir: Path, train_count: int, generated_count: int,
               vocabulary_size: int, min_epochs: int, diffusion_steps: int) -> tuple[Path, list[dict]]:
    candidates = []
    for run_json in runs_dir.glob("*/run.json"):
        try:
            info = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        if method == "costdiff":
            matches = (
                info.get("model") == "CoST-Diff"
                and info.get("variant", "full") == "full"
                and int(info.get("epochs", 0)) >= min_epochs
                and int(info.get("diffusion_steps", 0)) == diffusion_steps
                and int(info.get("vocabulary_size", -1)) == vocabulary_size
                and int(info.get("generated_sequences", -1)) == generated_count
            )
        else:
            matches = (
                info.get("baseline") == method
                and int(info.get("chapter", -1)) == 4
                and int(info.get("train_trajectories", -1)) == train_count
                and int(info.get("generated_trajectories", -1)) == generated_count
            )
            training_path = run_json.parent / "training.json"
            if training_path.is_file():
                try:
                    training = json.loads(training_path.read_text(encoding="utf-8"))
                    matches = matches and int(training.get("epochs", 0)) >= min_epochs
                except (OSError, ValueError):
                    matches = False
            else:
                matches = False

        generated_path = run_json.parent / "generated.jsonl"
        if not matches or not generated_path.is_file():
            continue
        try:
            rows = read_jsonl(generated_path)
        except (OSError, ValueError):
            continue
        if len(rows) == generated_count:
            candidates.append((run_json.stat().st_mtime, run_json.parent, rows))

    if not candidates:
        requirement = (f"{min_epochs} epochs, {diffusion_steps} diffusion steps, "
                       f"vocabulary size {vocabulary_size}, and {generated_count} generated trajectories"
                      ) if method == "costdiff" else (
                       f"chapter 4, {train_count} training trajectories, at least {min_epochs} epochs, "
                       f"and {generated_count} generated trajectories"
                      )
        raise FileNotFoundError(f"No complete {METHODS[method]} run found ({requirement}).")

    _, run_dir, rows = max(candidates, key=lambda item: item[0])
    return run_dir, rows


def coordinates(rows: list[dict], generated: bool) -> np.ndarray:
    point_arrays = []
    keys = ("coordinates_lat_lon", "coordinates") if generated else ("coordinates",)
    for row in rows:
        values = next((row.get(key) for key in keys if row.get(key) is not None), None)
        if values is None:
            continue
        points = np.asarray(values, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 2:
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                point_arrays.append(points)
    if not point_arrays:
        raise ValueError("No valid latitude/longitude coordinates found in trajectory records.")
    return np.concatenate(point_arrays, axis=0)


def event_times(rows: list[dict], generated: bool) -> np.ndarray:
    key = "arrival_minutes" if generated else "times_minutes"
    values = [np.asarray(row[key], dtype=np.float64)
              for row in rows if row.get(key) is not None]
    if not values:
        raise ValueError(f"No {key} values found; the hourly distribution cannot be plotted.")
    minutes = np.concatenate(values)
    minutes = minutes[np.isfinite(minutes) & (minutes >= 0) & (minutes < 1440)]
    if not len(minutes):
        raise ValueError(f"No in-window values found in {key}.")
    return minutes


def plot_spatial(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> Path:
    panels = [("(a) Real trajectories", coordinates(reference, generated=False))]
    panels.extend((f"({letter}) {METHODS[method]}", coordinates(generated[method], generated=True))
                  for letter, method in zip(("b", "c", "d"), METHODS))

    all_points = np.concatenate([points for _, points in panels], axis=0)
    lat_min, lon_min = all_points.min(axis=0)
    lat_max, lon_max = all_points.max(axis=0)
    lat_pad = max((lat_max - lat_min) * 0.02, 0.001)
    lon_pad = max((lon_max - lon_min) * 0.02, 0.001)
    lat_min, lat_max = lat_min - lat_pad, lat_max + lat_pad
    lon_min, lon_max = lon_min - lon_pad, lon_max + lon_pad

    bins = 120
    lat_edges = np.linspace(lat_min, lat_max, bins + 1)
    lon_edges = np.linspace(lon_min, lon_max, bins + 1)
    densities = []
    for _, points in panels:
        counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=(lat_edges, lon_edges))
        density = gaussian_filter(counts.astype(np.float64), sigma=1.2)
        density /= max(float(density.sum()), 1.0)
        densities.append(density)

    vmax = max(float(density.max()) for density in densities)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 10, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    images = []
    for axis, (title, _), density in zip(axes.flat, panels, densities):
        image = axis.imshow(density.T, origin="lower",
                            extent=(lon_min, lon_max, lat_min, lat_max),
                            cmap="jet", vmin=0, vmax=vmax,
                            interpolation="bilinear", aspect="auto")
        images.append(image)
        axis.set_title(title)
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.grid(color="white", linewidth=0.4, alpha=0.35)

    fig.colorbar(images[0], ax=axes, label="Share of check-in events", shrink=0.88)
    path = output / "poi_istanbul_ch4_spatial_heatmaps_selected.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hourly(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> Path:
    series = [("Real trajectories", event_times(reference, generated=False))]
    series.extend((METHODS[method], event_times(generated[method], generated=True)) for method in METHODS)
    edges = np.arange(25)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 10, "axes.linewidth": 0.8})
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for label, minutes in series:
        counts, _ = np.histogram(minutes / 60.0, bins=edges)
        share = counts / max(int(counts.sum()), 1)
        axis.plot(np.arange(24) + 0.5, share, marker="o", markersize=3, label=label)
    axis.set(xlim=(0, 24), xticks=np.arange(0, 25, 2), xlabel="Hour of day",
             ylabel="Share of check-in events", title="Hourly check-in distribution")
    axis.grid(color="#dddddd", linewidth=0.6)
    axis.legend()

    path = output / "poi_istanbul_ch4_hourly_distribution_selected.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "CoST-Diff_exp" / "CoST-Diff" / "results")
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--diffusion-steps", type=int, default=800)
    args = parser.parse_args()

    data = load_prepared(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    run_paths = {}
    for method in METHODS:
        run_dir, rows = select_run(method, args.runs_dir, len(data.train), len(data.test),
                                  len(data.poi_ids), args.min_epochs, args.diffusion_steps)
        generated[method] = rows
        run_paths[method] = str(run_dir.resolve())
        print(f"{METHODS[method]}: {run_dir} ({len(rows)} trajectories)")

    reference = [row for row in data.test if row.get("coordinates") and row.get("times_minutes")]
    if not reference:
        parser.error("the prepared test split has no usable trajectory coordinates and times")

    spatial_path = plot_spatial(reference, generated, args.output_dir)
    hourly_path = plot_hourly(reference, generated, args.output_dir)
    summary = {
        "dataset": str(args.data.resolve()),
        "reference_split": "test",
        "reference_trajectories": len(reference),
        "models": run_paths,
        "spatial_heatmap": str(spatial_path.resolve()),
        "hourly_distribution": str(hourly_path.resolve()),
        "normalization": "event proportions within each panel",
    }
    summary_path = args.output_dir / "poi_istanbul_ch4_selected_visualizations_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
