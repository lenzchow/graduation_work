#!/usr/bin/env python3
"""Run the Chapter 4 RDCL-depth and diffusion-step sensitivity sweeps."""

from __future__ import annotations

import csv
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from poi_data import load_prepared


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def plot_hyperparameter_curves(results: list[dict], rdcl_values: list[int], diffusion_values: list[int],
                              base_rdcl: int, base_diffusion: int, output: Path) -> None:
    lookup = {(row["rdcl_layers"], row["diffusion_steps"]): row for row in results}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 10, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.4), constrained_layout=True)

    def draw_panel(ax, x_values, pairs, xlabel, title, legend_location):
        daily = np.asarray([lookup.get(pair, {}).get("DailyLoc_JSD", np.nan) for pair in pairs], dtype=float)
        duration = np.asarray([lookup.get(pair, {}).get("Duration_JSD", np.nan) for pair in pairs], dtype=float)
        line_daily, = ax.plot(x_values, daily, color="#249b34", marker="o", linewidth=1.5,
                              markersize=4.5, label="DailyLoc")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("DailyLoc", color="#249b34")
        ax.tick_params(axis="y", colors="#249b34")
        ax.grid(axis="both", color="#dddddd", linewidth=0.6)
        ax.set_title(title, pad=4, fontsize=11)
        ax2 = ax.twinx()
        line_duration, = ax2.plot(x_values, duration, color="#e3262e", marker="^", linewidth=1.5,
                                  markersize=4.5, label="Duration")
        ax2.set_ylabel("Duration", color="#e3262e")
        ax2.tick_params(axis="y", colors="#e3262e")
        ax.legend([line_daily, line_duration], ["DailyLoc", "Duration"], loc=legend_location,
                  frameon=True, framealpha=0.9, facecolor="white", edgecolor="#cccccc")
        for target_axis, values in ((ax, daily), (ax2, duration)):
            finite = values[np.isfinite(values)]
            if finite.size:
                span = float(finite.max() - finite.min())
                pad = span * 0.12 if span else max(abs(float(finite[0])) * 0.05, 1e-4)
                target_axis.set_ylim(float(finite.min()) - pad, float(finite.max()) + pad)
        ax.set_xticks(x_values)

    draw_panel(axes[0], rdcl_values, [(r, base_diffusion) for r in rdcl_values],
               "R", "Istanbul", "upper left")
    draw_panel(axes[1], diffusion_values, [(base_rdcl, t) for t in diffusion_values],
               "T", "Istanbul", "upper right")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "istanbul_daily" / "costdiff")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="central CoST-Diff results directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rdcl-values", type=int, nargs="+")
    parser.add_argument("--diffusion-values", type=int, nargs="+")
    parser.add_argument("--base-rdcl", type=int, default=None)
    parser.add_argument("--base-diffusion", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--generate", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_prepared(args.data)
    results_dir = args.results_dir or ROOT / "CoST-Diff_exp" / "CoST-Diff" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    smoke = args.profile == "smoke"
    rdcl_values = args.rdcl_values or ([1, 2] if smoke else [6, 8, 10, 12, 15])
    diffusion_values = args.diffusion_values or ([4, 8] if smoke else [300, 500, 800, 1000])
    base_rdcl = args.base_rdcl or (1 if smoke else 10)
    base_diffusion = args.base_diffusion or (8 if smoke else 800)
    epochs = args.epochs or (1 if smoke else 25)
    batch_size = args.batch_size or (4 if smoke else 64)
    max_train = args.max_train if args.max_train is not None else (16 if smoke else 0)
    generate = args.generate or (4 if smoke else len(data.test))
    if min(rdcl_values + diffusion_values + [base_rdcl, base_diffusion]) < 1:
        parser.error("RDCL and diffusion-step values must be positive")

    cases = []
    for rdcl in rdcl_values:
        cases.append((rdcl, base_diffusion))
    for steps in diffusion_values:
        cases.append((base_rdcl, steps))
    cases = list(dict.fromkeys(cases))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = HERE / "runs" / f"costdiff_hyperparams_{args.profile}_{stamp}"
    (suite_dir / "logs").mkdir(parents=True)
    results, failures = [], []
    child_env = os.environ.copy()
    if args.device == "cpu":
        child_env.setdefault("OMP_NUM_THREADS", "1")
        child_env.setdefault("MKL_NUM_THREADS", "1")
    for rdcl, steps in cases:
        key = f"R{rdcl}_T{steps}"
        before = set((HERE / "runs").glob("costdiff_full_istanbul_*"))
        train_command = [sys.executable, str(HERE / "train_costdiff.py"),
                         "--data", str(args.data), "--variant", "full",
                         "--rdcl-layers", str(rdcl), "--diffusion-steps", str(steps),
                         "--epochs", str(epochs), "--batch-size", str(batch_size),
                         "--max-train", str(max_train), "--generate", str(generate),
                         "--seed", str(args.seed), "--device", args.device]
        train_log = suite_dir / "logs" / f"{key}.log"
        with train_log.open("w", encoding="utf-8") as log:
            trained = subprocess.run(train_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env=child_env)
        new_runs = sorted(set((HERE / "runs").glob("costdiff_full_istanbul_*")) - before)
        if trained.returncode or not new_runs:
            failures.append({"case": key, "stage": "train_generate", "returncode": trained.returncode,
                             "log": str(train_log)})
            print(f"FAIL {key}: training/generation; see {train_log}", flush=True)
            continue
        run_dir = new_runs[-1]
        metrics_dir = suite_dir / "metrics" / key
        eval_log = suite_dir / "logs" / f"{key}_evaluate.log"
        evaluate_command = [sys.executable, str(HERE / "evaluate_poi_quality.py"),
                            "--chapter", "4", "--data", str(args.data), "--run-dir", str(run_dir),
                            "--output", str(metrics_dir), "--no-table-upsert"]
        with eval_log.open("w", encoding="utf-8") as log:
            evaluated = subprocess.run(evaluate_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env=child_env)
        if evaluated.returncode:
            failures.append({"case": key, "stage": "quality_evaluation", "returncode": evaluated.returncode,
                             "log": str(eval_log)})
            print(f"FAIL {key}: quality evaluation; see {eval_log}", flush=True)
            continue
        report = json.loads((metrics_dir / "metrics.json").read_text(encoding="utf-8"))
        results.append({"rdcl_layers": rdcl, "diffusion_steps": steps,
                        "run_directory": str(run_dir), **report["metrics"]})
        print(f"PASS {key}: generated={report['generated_sequences']} metrics saved", flush=True)

    csv_path = results_dir / f"poi_istanbul_ch4_hyperparameters_{args.profile}.csv"
    fields = ["rdcl_layers", "diffusion_steps", "run_directory", "DailyLoc_JSD", "G-rank_JSD",
              "I-rank_JSD_trajectory_level", "Areacode_1km_grid_proxy", "Duration_JSD",
              "Move_time_of_day_JSD", "Stay_MSE"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    if results:
        plot_path = results_dir / f"poi_istanbul_ch4_hyperparameters_{args.profile}.png"
        plot_hyperparameter_curves(results, rdcl_values, diffusion_values, base_rdcl, base_diffusion, plot_path)
    else:
        plot_path = None

    summary = {"profile": args.profile, "data": str(args.data), "device": args.device,
               "seed": args.seed,
               "base_rdcl_layers": base_rdcl, "base_diffusion_steps": base_diffusion,
               "rdcl_values": rdcl_values, "diffusion_values": diffusion_values,
               "results": results, "failures": failures, "metrics_csv": str(csv_path),
               "plot": str(plot_path) if plot_path else None,
               "privacy_evaluation": "not run; this is a generation-quality hyperparameter analysis"}
    (suite_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (results_dir / f"poi_istanbul_ch4_hyperparameters_{args.profile}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Hyperparameter summary: {suite_dir / 'summary.json'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
