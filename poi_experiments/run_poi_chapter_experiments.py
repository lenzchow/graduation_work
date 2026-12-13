#!/usr/bin/env python3
"""Run the remaining Istanbul experiments for thesis Chapter 3 or 4."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_poi_suite import CHAPTER_METHODS


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = {
    3: ROOT / "SignalingTraj_exp" / "SignalingTraj" / "results",
    4: ROOT / "CoST-Diff_exp" / "CoST-Diff" / "results",
}


def call(command: list[str], log_path: Path, cwd: Path = ROOT) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if any(command[index] == "--device" and index + 1 < len(command)
           and command[index + 1] == "cpu" for index in range(len(command))):
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    return result.returncode, str(log_path)


def valid_suite(data_dir: Path, profile: str) -> Path | None:
    for path in sorted((HERE / "runs").glob(f"suite_ch4_{profile}_*/summary.json"),
                       key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            if summary.get("chapter") != 4 or summary.get("profile") != profile:
                continue
            if Path(summary.get("dataset", "")).resolve() != data_dir.resolve():
                continue
            methods = {item.get("method"): item for item in summary.get("methods", [])}
            if any(method not in methods for method in CHAPTER_METHODS[4]):
                continue
            if any(not methods[method].get("run_directory")
                   or not (Path(methods[method]["run_directory"]) / "generated.jsonl").is_file()
                   for method in CHAPTER_METHODS[4]):
                continue
            if profile == "full":
                costdiff_run = Path(methods["costdiff"]["run_directory"])
                costdiff_manifest = json.loads((costdiff_run / "run.json").read_text(encoding="utf-8"))
                if int(costdiff_manifest.get("diffusion_steps", -1)) != 800:
                    continue
            return path
        except (OSError, ValueError, TypeError):
            continue
    return None


def write_downstream_heatmap(results_dir: Path, model_order: tuple[str, ...], profile: str) -> Path:
    csv_path = results_dir / f"poi_istanbul_ch4_downstream_{profile}.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ratios = sorted({int(row["real_data_percentage"]) for row in rows
                     if row["training_source"] == "synthetic_plus_real"})
    matrix_rows = [row for row in rows if row["training_source"] == "synthetic_plus_real"]
    if not ratios or not matrix_rows:
        raise ValueError(f"No synthetic-augmentation records found in {csv_path}")
    lookup = {(row["model"], int(row["real_data_percentage"])): row for row in matrix_rows}

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 9, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), constrained_layout=True, squeeze=False)
    image = None
    for axis, metric, title in zip(axes[0], ("Top1_accuracy", "Top5_accuracy", "Top10_accuracy"),
                                  ("Top-1", "Top-5", "Top-10")):
        values = np.full((len(model_order), len(ratios)), np.nan, dtype=np.float64)
        for row_index, model in enumerate(model_order):
            for column_index, ratio in enumerate(ratios):
                row = lookup.get((model, ratio))
                if row and row.get(metric) not in (None, "", "nan", "NaN"):
                    values[row_index, column_index] = float(row[metric])
        image = axis.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=1,
                            interpolation="nearest")
        axis.set_title(title)
        axis.set_xticks(np.arange(len(ratios)), [f"{ratio}%" for ratio in ratios])
        axis.set_yticks(np.arange(len(model_order)), model_order)
        axis.set_xlabel("Real data added")
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                if np.isfinite(values[y, x]):
                    color = "white" if values[y, x] < 0.52 else "black"
                    axis.text(x, y, f"{values[y, x]:.2f}", ha="center", va="center",
                              color=color, fontsize=7)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Next-POI accuracy", shrink=0.84)
    path = results_dir / f"poi_istanbul_ch4_downstream_heatmap_{profile}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def run_ablation(chapter: int, profile: str, data_dir: Path, results_dir: Path,
                 device: str, epochs: int | None, batch_size: int, log_dir: Path) -> dict:
    command = [sys.executable, str(HERE / "run_poi_ablation.py"), "--chapter", str(chapter),
               "--profile", profile, "--data", str(data_dir), "--results-dir", str(results_dir),
               "--device", device, "--batch-size", str(batch_size)]
    if epochs is not None and epochs > 0:
        command += ["--epochs", str(epochs)]
    code, log = call(command, log_dir / f"chapter{chapter}_ablation.log")
    return {"returncode": code, "log": log,
            "csv": str(results_dir / f"poi_istanbul_ch{chapter}_ablation_{profile}.csv")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--downstream-epochs", type=int, default=10)
    parser.add_argument("--downstream-batch-size", type=int, default=256)
    args = parser.parse_args()

    chapter = args.chapter
    default_split = "signaling" if chapter == 3 else "costdiff"
    data_dir = args.data or HERE / "data" / "istanbul_daily" / default_split
    results_dir = RESULTS[chapter]
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    execution_dir = HERE / "runs" / f"chapter{chapter}_experiments_{args.profile}_{stamp}"
    execution_dir.mkdir(parents=True, exist_ok=False)

    summary = {"chapter": chapter, "profile": args.profile, "data": str(data_dir.resolve()),
               "device": args.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "results_directory": str(results_dir.resolve()), "steps": {}, "failures": []}
    ablation = run_ablation(chapter, args.profile, data_dir, results_dir, args.device,
                            args.epochs, args.batch_size, execution_dir / "logs")
    summary["steps"]["ablation"] = ablation
    if ablation["returncode"]:
        summary["failures"].append("ablation")

    if chapter == 4:
        suite_summary = valid_suite(data_dir, args.profile)
        if suite_summary is None:
            command = [sys.executable, str(HERE / "run_poi_suite.py"), "--chapter", "4",
                       "--profile", args.profile, "--data", str(data_dir), "--device", args.device,
                       "--batch-size", str(args.batch_size), "--diffusion-steps", "800",
                       "--skip-privacy-evaluation"]
            if args.profile == "full":
                command += ["--epochs", str(args.epochs)]
            log = execution_dir / "logs" / "chapter4_model_suite.log"
            code, log_path = call(command, log)
            summary["steps"]["model_suite"] = {"returncode": code, "log": log_path,
                                                "privacy_evaluation": "skipped"}
            suite_summary = valid_suite(data_dir, args.profile)
            if code or suite_summary is None:
                summary["failures"].append("model_suite")
        else:
            summary["steps"]["model_suite"] = {"returncode": 0, "suite_summary": str(suite_summary),
                                                "reused_existing_generated_runs": True}

        hparam_command = [sys.executable, str(HERE / "run_costdiff_hyperparams.py"),
                          "--profile", args.profile, "--data", str(data_dir),
                          "--results-dir", str(results_dir), "--device", args.device,
                          "--batch-size", str(args.batch_size)]
        if args.profile == "full":
            hparam_command += ["--epochs", str(args.epochs)]
        hparam_code, hparam_log = call(hparam_command, execution_dir / "logs" / "chapter4_hyperparameters.log")
        summary["steps"]["hyperparameters"] = {
            "returncode": hparam_code, "log": hparam_log,
            "csv": str(results_dir / f"poi_istanbul_ch4_hyperparameters_{args.profile}.csv"),
            "plot": str(results_dir / f"poi_istanbul_ch4_hyperparameters_{args.profile}.png")}
        if hparam_code:
            summary["failures"].append("hyperparameters")

        if suite_summary is not None:
            suite = json.loads(suite_summary.read_text(encoding="utf-8"))
            methods = {item["method"]: item for item in suite["methods"]}
            aggregate_rows = []
            downstream_failures = []
            for method in CHAPTER_METHODS[4]:
                run_dir = Path(methods[method]["run_directory"])
                output = results_dir / "poi_istanbul_downstream" / method
                command = [sys.executable, str(HERE / "run_poi_downstream.py"),
                           "--data", str(data_dir), "--run-dir", str(run_dir), "--output", str(output),
                           "--profile", args.profile, "--device", args.device,
                           "--batch-size", str(args.downstream_batch_size)]
                if args.profile == "full":
                    command += ["--epochs", str(args.downstream_epochs)]
                downstream_log = execution_dir / "logs" / f"downstream_{method}.log"
                code, log_path = call(command, downstream_log)
                if code:
                    downstream_failures.append({"method": method, "log": log_path})
                    continue
                with (output / "next_poi_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        aggregate_rows.append({"model": method, "generated_run": str(run_dir), **row})
            downstream_path = results_dir / f"poi_istanbul_ch4_downstream_{args.profile}.csv"
            if aggregate_rows:
                fields = ["model", "generated_run", "real_data_percentage", "training_source",
                          "training_trajectories", "generated_training_trajectories",
                          "real_training_trajectories", "Top1_accuracy", "Top5_accuracy",
                          "Top10_accuracy", "evaluated_events"]
                with downstream_path.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(aggregate_rows)
            summary["steps"]["downstream"] = {"models_completed": sorted({row["model"] for row in aggregate_rows}),
                                               "failures": downstream_failures,
                                               "csv": str(downstream_path), "real_data_proportions": [0, 5, 10, 20, 50, 100],
                                               "metrics": ["Top1_accuracy", "Top5_accuracy", "Top10_accuracy"]}
            if downstream_failures or len({row["model"] for row in aggregate_rows}) != len(CHAPTER_METHODS[4]):
                summary["failures"].append("downstream")
            else:
                heatmap = write_downstream_heatmap(results_dir, CHAPTER_METHODS[4], args.profile)
                summary["steps"]["downstream"]["heatmap"] = str(heatmap)

            visual_command = [sys.executable, str(HERE / "plot_poi_suite_visualizations.py"),
                              "--data", str(data_dir), "--suite-summary", str(suite_summary),
                              "--output-dir", str(results_dir)]
            code, visual_log = call(visual_command, execution_dir / "logs" / "chapter4_visualization.log")
            summary["steps"]["visualization"] = {"returncode": code, "log": visual_log,
                                                   "suite_summary": str(suite_summary)}
            if code:
                summary["failures"].append("visualization")
        else:
            summary["failures"].append("downstream_and_visualization_no_complete_model_suite")

    summary_path = results_dir / f"poi_istanbul_ch{chapter}_experiments_{args.profile}_summary.json"
    summary["execution_directory"] = str(execution_dir.resolve())
    (execution_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
