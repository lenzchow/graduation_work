#!/usr/bin/env python3
"""Plot selected Istanbul Chapter 4 results in the thesis figure style."""

from __future__ import annotations

import argparse
import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
from threading import Thread

import folium
import matplotlib.pyplot as plt
import numpy as np
from folium.plugins import HeatMap
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from poi_data import load_prepared


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = {"costdiff": "CoST-Diff", "mirage": "MIRAGE", "ertpp": "ERTPP"}
HEAT_GRADIENT = {
    0.00: "#1a237e",
    0.20: "#2196f3",
    0.40: "#00e5ff",
    0.60: "#7cff00",
    0.80: "#ffb300",
    1.00: "#d50000",
}
COORDINATE_DECIMALS = 5
WEIGHT_CLIP_PERCENTILE = 99.0
WEIGHT_GAMMA = 0.6
BOUND_PERCENTILES = (2.0, 98.0)
BOUND_PADDING_FRACTION = 0.02
HEAT_RADIUS = 14
HEAT_BLUR = 12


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


def coordinate_weights(points: np.ndarray) -> list[list[float]]:
    rounded = np.round(points, COORDINATE_DECIMALS)
    unique, counts = np.unique(rounded, axis=0, return_counts=True)
    return [[float(point[0]), float(point[1]), int(count)]
            for point, count in zip(unique, counts)]


def normalize_weights(panel_weights: dict[str, list[list[float]]]) -> tuple[dict[str, list[list[float]]], float]:
    all_counts = np.asarray([point[2] for points in panel_weights.values() for point in points], dtype=np.float64)
    cap = max(float(np.percentile(all_counts, WEIGHT_CLIP_PERCENTILE)), 1.0)
    normalized = {
        label: [[lat, lon, float(min(weight, cap) / cap) ** WEIGHT_GAMMA]
                for lat, lon, weight in points]
        for label, points in panel_weights.items()
    }
    return normalized, cap


def render_spatial_pdf(html_path: Path, pdf_path: Path) -> None:
    from playwright.async_api import async_playwright

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

    async def render() -> bytes:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                page = await browser.new_page(
                    viewport={"width": 1400, "height": 990}, device_scale_factor=3,
                    user_agent="GraduationWorkPOIVisualization/1.0 (+https://github.com/lenzchow/graduation_work)",
                )
                await page.goto(
                    f"http://127.0.0.1:{server.server_port}/{html_path.name}",
                    wait_until="domcontentloaded", timeout=30000,
                )
                frames = page.frames[1:]

                async def wait_for_basemap(frame) -> None:
                    try:
                        await frame.wait_for_function(
                            """() => {
                                const tiles = Array.from(document.querySelectorAll('img.leaflet-tile'));
                                const loaded = tiles.filter(tile => tile.complete && tile.naturalWidth > 0).length;
                                return tiles.length >= 4 && loaded >= Math.ceil(tiles.length * 0.9);
                            }""",
                            timeout=60000,
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            "OpenStreetMap background tiles did not load from tile.openstreetmap.org. "
                            "Check the server's outbound HTTPS access; the HTML maps were saved."
                        ) from exc

                await asyncio.gather(*(wait_for_basemap(frame) for frame in frames))
                for frame in frames:
                    await frame.add_style_tag(content=".leaflet-control-attribution{display:none!important}")
                await page.wait_for_timeout(1000)
                return await page.screenshot(type="png", full_page=True, animations="disabled")
            finally:
                await browser.close()

    try:
        handler = partial(QuietHandler, directory=str(html_path.resolve().parent))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            screenshot = asyncio.run(render())
            image = plt.imread(BytesIO(screenshot))
            figure = plt.figure(figsize=(11.6929, 8.2677), frameon=False)
            axis = figure.add_axes([0, 0, 1, 1])
            axis.imshow(image, interpolation="nearest", aspect="auto")
            axis.set_axis_off()
            figure.savefig(pdf_path, format="pdf", dpi=360, bbox_inches=None, pad_inches=0)
            plt.close(figure)
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join()
    except Exception as exc:
        raise RuntimeError(
            f"Could not capture the Folium heatmap with its basemap and export it to PDF: {exc}"
        ) from exc


def plot_spatial(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> tuple[Path, dict]:
    panels = [("real", "(a) Real trajectories", coordinates(reference, generated=False))]
    panels.extend((method, f"({letter}) {METHODS[method]}", coordinates(generated[method], generated=True))
                  for letter, method in zip(("b", "c", "d"), METHODS))

    reference_points = panels[0][2]
    lower = np.percentile(reference_points, BOUND_PERCENTILES[0], axis=0)
    upper = np.percentile(reference_points, BOUND_PERCENTILES[1], axis=0)
    lat_min, lon_min = lower
    lat_max, lon_max = upper
    lat_pad = max((lat_max - lat_min) * BOUND_PADDING_FRACTION, 0.001)
    lon_pad = max((lon_max - lon_min) * BOUND_PADDING_FRACTION, 0.001)
    bounds = [[float(lat_min - lat_pad), float(lon_min - lon_pad)],
              [float(lat_max + lat_pad), float(lon_max + lon_pad)]]
    spatial_visibility = {}
    for key, _, points in panels:
        inside = (
            (points[:, 0] >= bounds[0][0]) & (points[:, 0] <= bounds[1][0])
            & (points[:, 1] >= bounds[0][1]) & (points[:, 1] <= bounds[1][1])
        )
        spatial_visibility[key] = {
            "events_total": int(len(points)),
            "events_in_view": int(inside.sum()),
            "events_outside_view": int((~inside).sum()),
            "outside_view_fraction": float((~inside).mean()),
        }
    raw_weights = {key: coordinate_weights(points) for key, _, points in panels}
    normalized, cap = normalize_weights(raw_weights)
    map_dir = output / "poi_istanbul_spatial_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    panel_files = []
    for key, label, _ in panels:
        map_path = map_dir / f"{key}.html"
        map_view = folium.Map(location=[(bounds[0][0] + bounds[1][0]) / 2,
                                        (bounds[0][1] + bounds[1][1]) / 2],
                              tiles=None, zoom_control=False, control_scale=False,
                              width="100%", height="100%", prefer_canvas=True)
        folium.TileLayer(
            tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr='© OpenStreetMap contributors <a href="https://www.openstreetmap.org/copyright">ODbL</a>',
            name="OpenStreetMap",
        ).add_to(map_view)
        HeatMap(normalized[key], radius=HEAT_RADIUS, blur=HEAT_BLUR,
                max_zoom=14, min_opacity=0.15, max=1.0,
                gradient=HEAT_GRADIENT).add_to(map_view)
        map_view.fit_bounds(bounds)
        map_view.save(map_path)
        panel_files.append((label, map_path.name if map_path.parent == output else
                            map_path.relative_to(output).as_posix()))

    cards = "\n".join(
        f'<section><iframe src="{filename}" title="{label}"></iframe><div class="caption">{label}</div></section>'
        for label, filename in panel_files
    )
    composite_html = output / "poi_istanbul_ch4_spatial_heatmaps_selected.html"
    composite_html.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><style>"
        "html,body{margin:0;width:100%;height:100%;background:white;font-family:'Times New Roman',serif;}"
        ".grid{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;"
        "gap:10px 14px;padding:10px;height:calc(100vh - 36px);box-sizing:border-box;}"
        "section{min-width:0;min-height:0;display:flex;flex-direction:column;}"
        "iframe{display:block;width:100%;flex:1;min-height:0;border:0;}"
        ".caption{text-align:center;font-size:18px;line-height:1.15;padding:2px 0 3px;}"
        ".credit{text-align:right;font:10px Arial,sans-serif;padding:0 10px 3px;}"
        "@page{size:A4 landscape;margin:8mm;}"
        "@media print{.grid{height:calc(100vh - 28px);padding:0;gap:6px 9px;}"
        ".caption{font-size:12pt;padding:1px 0 2px;}.credit{font-size:7pt;padding:0;}}"
        "</style></head><body><div class=\"grid\">"
        f"{cards}</div><div class=\"credit\">© OpenStreetMap contributors — openstreetmap.org/copyright</div></body></html>",
        encoding="utf-8",
    )
    path = output / "poi_istanbul_ch4_spatial_heatmaps_selected.pdf"
    render_spatial_pdf(composite_html, path)
    return path, {
        "common_bounds_lat_lon": bounds,
        "common_bounds_percentiles": list(BOUND_PERCENTILES),
        "common_bounds_padding_fraction": BOUND_PADDING_FRACTION,
        "common_bounds_policy": "derived from real reference event coordinates at the configured per-axis percentiles and shared by all four panels; bounds affect display only and do not alter trajectory records or metrics",
        "events_inside_common_view": spatial_visibility,
        "spatial_weight_clip_count": cap,
        "spatial_weight_clip_percentile": WEIGHT_CLIP_PERCENTILE,
        "spatial_weight_gamma": WEIGHT_GAMMA,
        "coordinate_rounding_decimals": COORDINATE_DECIMALS,
        "heat_radius": HEAT_RADIUS,
        "heat_blur": HEAT_BLUR,
        "basemap_source": "OpenStreetMap tiles; four panels share the same map bounds",
        "spatial_pdf_export": "browser screenshot captured after at least 90% of visible OpenStreetMap tiles load; embedded as a 360-dpi A4 landscape raster page",
        "spatial_html": str(composite_html.resolve()),
    }


def plot_hourly(reference: list[dict], generated: dict[str, list[dict]], output: Path) -> tuple[Path, Path]:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 0.8,
    })
    reference_minutes = event_times(reference, generated=False)
    reference_counts = np.histogram(reference_minutes / 60.0, bins=np.arange(25))[0]
    reference_counts = reference_counts / reference_counts.sum()
    generated_minutes = event_times(generated["costdiff"], generated=True)
    generated_counts = np.histogram(generated_minutes / 60.0, bins=np.arange(25))[0]
    generated_counts = generated_counts / generated_counts.sum()
    hours = np.arange(24)

    fig, axis = plt.subplots(figsize=(8.4, 4.6))
    width = 0.34
    axis.bar(hours - width / 2, reference_counts, width=width, color="#2874e8",
             label="Real Data", zorder=3)
    axis.bar(hours + width / 2, generated_counts, width=width, color="#ff7f24",
             label="Synthesis Data", zorder=3)
    axis.set_xlim(-0.75, 24.25)
    axis.set_xticks(np.arange(0, 25, 2))
    axis.set_xlabel("Time (hour)")
    axis.set_ylabel("Trajectory Point Count")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    axis.grid(axis="y", linestyle="--", linewidth=0.6, color="#c9c9c9", alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2,
                frameon=False, fontsize=13, handlelength=1.8, columnspacing=2.0)
    fig.text(0.5, 0.025, "(c) SP3", ha="center", va="bottom", fontsize=14)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.84, bottom=0.21)

    path = output / "poi_istanbul_ch4_hourly_distribution_selected.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight")
    svg_buffer = StringIO()
    fig.savefig(svg_buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = svg_buffer.getvalue()
    svg = svg[svg.find("<svg"):]
    html_path = output / "poi_istanbul_ch4_hourly_distribution_selected.html"
    html_path.write_text(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Hourly trajectory-point distribution</title>"
        "<style>html,body{margin:0;padding:12px;background:white;}svg{display:block;width:100%;height:auto;}"
        "</style></head><body>" + svg + "</body></html>",
        encoding="utf-8",
    )
    return path, html_path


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
    hourly_path, hourly_html_path = plot_hourly(reference, generated, args.output_dir)
    summary = {
        "dataset": str(args.data.resolve()),
        "reference_split": "test",
        "reference_trajectories": len(reference),
        "models": run_paths,
        "spatial_heatmap": str(spatial_path.resolve()),
        "spatial_heatmap_html": str((args.output_dir / "poi_istanbul_ch4_spatial_heatmaps_selected.html").resolve()),
        "hourly_distribution": str(hourly_path.resolve()),
        "hourly_distribution_html": str(hourly_html_path.resolve()),
        "hourly_measure": "per-dataset normalized trajectory-point proportions in each one-hour bin (0-23); real test trajectories vs CoST-Diff",
        "heatmap_style": "Folium HeatMap; unique rounded POI coordinates weighted by event counts; no operator ROI, grid, or point cap; shared real-reference 2nd-98th percentile bounds with 2% padding and shared 99th-percentile weight cap; gamma=0.6",
        **heatmap_config,
    }
    summary_path = args.output_dir / "poi_istanbul_ch4_selected_visualizations_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
