#!/usr/bin/env python3
"""Plot selected Istanbul Chapter 4 results in the thesis figure style."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import gaussian_filter

from poi_data import load_prepared


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = {"costdiff": "CoST-Diff", "mirage": "MIRAGE", "ertpp": "ERTPP"}
HEAT_COLORS = ["#1a237e", "#2196f3", "#00e5ff", "#7cff00", "#ffb300", "#d50000"]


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
            points = points[(np.abs(points[:, 0]) <= 90) & (np.abs(points[:, 1]) <= 180)]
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


def project_lat_lon(points: np.ndarray) -> np.ndarray:
    latitude = np.clip(points[:, 0], -85.0, 85.0)
    longitude = points[:, 1]
    latitude_rad = np.deg2rad(latitude)
    x = np.deg2rad(longitude)
    y = np.log(np.tan(np.pi / 4 + latitude_rad / 2))
    return np.column_stack((x, y))


def load_osm_features(bounds: list[list[float]]) -> tuple[list[dict], str]:
    south, west = bounds[0]
    north, east = bounds[1]
    query = f"""[out:json][timeout:90];
(
  way[\"highway\"~\"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|service|living_street|pedestrian)$\"]({south},{west},{north},{east});
  way[\"natural\"~\"^(water|coastline)$\"]({south},{west},{north},{east});
  way[\"waterway\"~\"^(river|canal|stream)$\"]({south},{west},{north},{east});
  way[\"landuse\"~\"^(grass|forest|recreation_ground|reservoir)$\"]({south},{west},{north},{east});
  way[\"leisure\"~\"^(park|garden|nature_reserve)$\"]({south},{west},{north},{east});
);
out geom;"""
    cache_key = hashlib.sha256(",".join(f"{value:.4f}" for row in bounds for value in row).encode()).hexdigest()[:16]
    cache_path = Path.home() / ".cache" / "poi_experiments" / f"istanbul_osm_features_{cache_key}.json"
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        request = Request(
            "https://overpass-api.de/api/interpreter",
            data=urlencode({"data": query}).encode("utf-8"),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "POIChapterVisualization/1.0 (academic static figure)",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=150) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                "Could not retrieve the bounded OpenStreetMap feature extract from Overpass. "
                "Check server network access and rerun; the successful response is cached for later runs."
            ) from exc
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    elements = data.get("elements", [])
    if not elements:
        raise RuntimeError("The OpenStreetMap extract contains no basemap features for the selected area.")
    return elements, str(cache_path)


def draw_osm_base(axis, features: list[dict], bounds_xy: tuple[float, float, float, float]) -> None:
    axis.set_facecolor("#f0eee7")
    land = []
    water = []
    water_lines = []
    roads: dict[str, list[np.ndarray]] = defaultdict(list)
    road_group = {
        "motorway": "motorway", "trunk": "motorway",
        "primary": "primary", "secondary": "secondary",
        "tertiary": "tertiary",
    }
    local_roads = {"residential", "unclassified", "service", "living_street", "pedestrian"}
    land_kinds = {"park", "garden", "nature_reserve", "grass", "forest", "recreation_ground", "wood"}

    for feature in features:
        tags = feature.get("tags", {})
        geometry = feature.get("geometry", [])
        if len(geometry) < 2:
            continue
        lat_lon = np.asarray([[point["lat"], point["lon"]] for point in geometry], dtype=np.float64)
        projected = project_lat_lon(lat_lon)
        is_closed = len(geometry) >= 4 and np.allclose(projected[0], projected[-1])

        land_kind = tags.get("leisure") or tags.get("landuse") or tags.get("natural")
        if is_closed and land_kind in land_kinds:
            land.append(projected)
        elif (is_closed and (tags.get("natural") == "water" or tags.get("landuse") == "reservoir")):
            water.append(projected)

        if tags.get("waterway") or tags.get("natural") == "coastline":
            water_lines.append(projected)
        highway = tags.get("highway")
        if highway in local_roads:
            roads["local"].append(projected)
        elif highway in road_group:
            roads[road_group[highway]].append(projected)

    if land:
        axis.add_collection(PolyCollection(land, facecolors="#d7e4cf", edgecolors="none", zorder=0.2))
    if water:
        axis.add_collection(PolyCollection(water, facecolors="#a9d3e2", edgecolors="none", zorder=0.3))
    if water_lines:
        axis.add_collection(LineCollection(water_lines, colors="#91c5d8", linewidths=1.0, zorder=0.6))

    road_style = {
        "local": ("#fffdf8", 0.48),
        "tertiary": ("#fffdf8", 0.76),
        "secondary": ("#f0d797", 1.05),
        "primary": ("#f0b879", 1.35),
        "motorway": ("#de9ca1", 1.65),
    }
    for name, (color, width) in road_style.items():
        if roads[name]:
            axis.add_collection(LineCollection(roads[name], colors=color, linewidths=width, zorder=0.8))

    x_min, x_max, y_min, y_max = bounds_xy
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(y_min, y_max)
    axis.set_aspect("equal", adjustable="box")
    axis.set_axis_off()


def plot_spatial(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> tuple[Path, dict]:
    panels = [("(a) Real trajectories", coordinates(reference, generated=False))]
    panels.extend((f"({letter}) {METHODS[method]}", coordinates(generated[method], generated=True))
                  for letter, method in zip(("b", "c", "d"), METHODS))

    all_points = np.concatenate([points for _, points in panels], axis=0)
    lat_min, lon_min = all_points.min(axis=0)
    lat_max, lon_max = all_points.max(axis=0)
    lat_pad = max((lat_max - lat_min) * 0.03, 0.001)
    lon_pad = max((lon_max - lon_min) * 0.03, 0.001)
    bounds = [[float(lat_min - lat_pad), float(lon_min - lon_pad)],
              [float(lat_max + lat_pad), float(lon_max + lon_pad)]]
    osm_features, cache_path = load_osm_features(bounds)

    projected_sets = [project_lat_lon(points) for _, points in panels]
    x_min, y_min = project_lat_lon(np.asarray(bounds, dtype=np.float64)).min(axis=0)
    x_max, y_max = project_lat_lon(np.asarray(bounds, dtype=np.float64)).max(axis=0)
    extent = (float(x_min), float(x_max), float(y_min), float(y_max))
    x_edges = np.linspace(x_min, x_max, 241)
    y_edges = np.linspace(y_min, y_max, 241)
    densities = []
    for points in projected_sets:
        density, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=(y_edges, x_edges))
        density = gaussian_filter(density.astype(np.float64), sigma=1.35)
        density /= max(float(density.sum()), 1.0)
        densities.append(density)
    nonzero_values = np.concatenate([density[density > 0] for density in densities])
    cap = max(float(np.percentile(nonzero_values, 99.5)), 1e-12)
    heat_cmap = LinearSegmentedColormap.from_list("trajectory_heat", HEAT_COLORS)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
    })
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.7))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.055,
                        wspace=0.035, hspace=0.14)
    for axis, (label, _), density in zip(axes.flat, panels, densities):
        draw_osm_base(axis, osm_features, extent)
        intensity = np.clip(density / cap, 0, 1)
        rgba = heat_cmap(np.power(intensity, 0.6))
        rgba[..., 3] = np.where(density > 0, 0.88 * np.power(intensity, 0.45), 0.0)
        axis.imshow(rgba, origin="lower", extent=extent, interpolation="bilinear",
                    aspect="equal", zorder=1.5)
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.text(0.5, -0.035, label, transform=axis.transAxes,
                  ha="center", va="top", fontsize=14)

    fig.text(0.985, 0.008, "© OpenStreetMap contributors (ODbL)",
             ha="right", va="bottom", fontsize=7, color="#333333")
    path = output / "poi_istanbul_ch4_spatial_heatmaps_selected.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path, {
        "common_bounds_lat_lon": bounds,
        "spatial_density_cap": cap,
        "basemap_source": "OpenStreetMap ways via Overpass API",
        "basemap_feature_cache": cache_path,
    }


def plot_hourly(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> dict[str, str]:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 14,
        "axes.linewidth": 0.8,
    })
    reference_minutes = event_times(reference, generated=False)
    reference_share = np.histogram(reference_minutes / 60.0, bins=np.arange(25))[0].astype(float)
    reference_share /= reference_share.sum()
    hours = np.arange(24)
    width = 0.34
    paths = {}

    for letter, (method, method_name) in zip(("a", "b", "c"), METHODS.items()):
        generated_minutes = event_times(generated[method], generated=True)
        generated_share = np.histogram(generated_minutes / 60.0, bins=np.arange(25))[0].astype(float)
        generated_share /= generated_share.sum()

        fig, axis = plt.subplots(figsize=(10, 5.5))
        axis.bar(hours - width / 2, reference_share, width=width, color="#2878d0", label="Real Data")
        axis.bar(hours + width / 2, generated_share, width=width, color="#ff7f24", label="Synthesis Data")
        axis.set_xlim(-0.7, 24.7)
        axis.set_xticks(np.arange(0, 25, 2))
        axis.set_xlabel("Time (hour)")
        axis.set_ylabel("Trajectory Point Count")
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        axis.grid(axis="y", linestyle="--", linewidth=0.7, color="#c9c9c9", alpha=0.8)
        axis.set_axisbelow(True)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2,
                    frameon=False, fontsize=17, handlelength=1.7, columnspacing=2.0)
        axis.text(0.5, -0.23, f"({letter}) {method_name}", transform=axis.transAxes,
                  ha="center", va="top", fontsize=17)
        fig.subplots_adjust(left=0.13, right=0.985, top=0.82, bottom=0.22)

        filename = f"poi_istanbul_ch4_hourly_distribution_{method}.png"
        path = output / filename
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths[method] = str(path.resolve())
    return paths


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

    spatial_path, heatmap_config = plot_spatial(reference, generated, args.output_dir)
    hourly_paths = plot_hourly(reference, generated, args.output_dir)
    summary = {
        "dataset": str(args.data.resolve()),
        "reference_split": "test",
        "reference_trajectories": len(reference),
        "models": run_paths,
        "spatial_heatmap": str(spatial_path.resolve()),
        "hourly_distributions": hourly_paths,
        "normalization": "hourly event proportions within each real/generated series; shared spatial bounds and weight scale",
        "heatmap_style": "OpenStreetMap vector base, shared map bounds, Gaussian-smoothed 241x241 event density, shared 99.5th-percentile cap, gamma=0.6",
        **heatmap_config,
    }
    summary_path = args.output_dir / "poi_istanbul_ch4_selected_visualizations_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
