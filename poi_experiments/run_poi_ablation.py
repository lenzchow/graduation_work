#!/usr/bin/env python3
"""Train, generate, and evaluate the Chapter 3 or Chapter 4 POI ablations."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from poi_data import load_prepared


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
VARIANTS = {
    3: ("full", "embed", "graph", "node2vec"),
    4: ("full", "node2vec", "lstm", "transformer", "context", "kl_loss"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="central results directory; defaults to the chapter model's results folder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--generate", type=int, default=None)
    parser.add_argument("--diffusion-steps", type=int, default=None)
    parser.add_argument("--rdcl-layers", type=int, default=None)
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()

    if args.variants and any(v not in VARIANTS[args.chapter] for v in args.variants):
        parser.error(f"variants for Chapter {args.chapter}: {', '.join(VARIANTS[args.chapter])}")
    data_dir = args.data or HERE / "data" / "istanbul_daily" / ("signaling" if args.chapter == 3 else "costdiff")
    data = load_prepared(data_dir)
    results_dir = args.results_dir or ROOT / ("SignalingTraj_exp/SignalingTraj/results" if args.chapter == 3
                                               else "CoST-Diff_exp/CoST-Diff/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    diffusion_steps = args.diffusion_steps or (8 if args.profile == "smoke" else (500 if args.chapter == 3 else 800))
    rdcl_layers = args.rdcl_layers or (1 if args.profile == "smoke" else 10)
    epochs = args.epochs or (1 if args.profile == "smoke" else 25)
    batch_size = args.batch_size or (4 if args.profile == "smoke" else 64)
    max_train = args.max_train if args.max_train is not None else (16 if args.profile == "smoke" else 0)
    generate = args.generate or (4 if args.profile == "smoke" else len(data.test))
    variants = args.variants or VARIANTS[args.chapter]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = HERE / "runs" / f"ablation_ch{args.chapter}_{args.profile}_{stamp}"
    (suite_dir / "logs").mkdir(parents=True)
    results, failures = [], []
    trainer = HERE / ("train_signaling.py" if args.chapter == 3 else "train_costdiff.py")
    prefix = "signaling" if args.chapter == 3 else "costdiff"

    for variant in variants:
        before = set((HERE / "runs").glob(f"{prefix}_{variant}_istanbul_*"))
        command = [sys.executable, str(trainer), "--data", str(data_dir),
                   "--variant", variant, "--epochs", str(epochs),
                   "--batch-size", str(batch_size), "--max-train", str(max_train),
                   "--generate", str(generate), "--diffusion-steps", str(diffusion_steps),
                   "--device", args.device]
        if args.chapter == 4:
            command += ["--rdcl-layers", str(rdcl_layers)]
        log_path = suite_dir / "logs" / f"{variant}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        new_runs = sorted(set((HERE / "runs").glob(f"{prefix}_{variant}_istanbul_*")) - before)
        if completed.returncode or not new_runs:
            failures.append({"variant": variant, "stage": "train_generate", "returncode": completed.returncode,
                             "log": str(log_path)})
            print(f"FAIL {variant}: training/generation; see {log_path}", flush=True)
            continue
        run_dir = new_runs[-1]
        metric_dir = suite_dir / "metrics" / variant
        eval_command = [sys.executable, str(HERE / "evaluate_poi_quality.py"),
                        "--chapter", str(args.chapter), "--data", str(data_dir),
                        "--run-dir", str(run_dir), "--output", str(metric_dir), "--no-table-upsert"]
        with (suite_dir / "logs" / f"{variant}_evaluate.log").open("w", encoding="utf-8") as log:
            evaluated = subprocess.run(eval_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if evaluated.returncode:
            failures.append({"variant": variant, "stage": "quality_evaluation", "returncode": evaluated.returncode,
                             "log": str(suite_dir / "logs" / f"{variant}_evaluate.log")})
            print(f"FAIL {variant}: quality evaluation", flush=True)
            continue
        report = json.loads((metric_dir / "metrics.json").read_text(encoding="utf-8"))
        results.append({"variant": variant, "run_directory": str(run_dir), "metrics": report["metrics"]})
        print(f"PASS {variant}: trained, generated={report['generated_sequences']}, quality metrics saved", flush=True)

    fields = ["variant", "run_directory", "DailyLoc_JSD", "G-rank_JSD"]
    fields += (["I-rank_JSD_trajectory_level", "Arealoc_1km_grid_proxy"] if args.chapter == 3 else
               ["I-rank_JSD_trajectory_level", "Areacode_1km_grid_proxy", "Duration_JSD", "Move_time_of_day_JSD", "Stay_MSE"])
    csv_path = results_dir / f"poi_istanbul_ch{args.chapter}_ablation_{args.profile}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in results:
            row = {"variant": item["variant"], "run_directory": item["run_directory"], **item["metrics"]}
            writer.writerow({field: row.get(field) for field in fields})
    summary = {"chapter": args.chapter, "profile": args.profile, "data": str(data_dir),
               "device": args.device, "variants": list(variants), "results": results, "failures": failures,
               "diffusion_steps": diffusion_steps,
               "rdcl_layers": rdcl_layers if args.chapter == 4 else None,
               "quality_csv": str(csv_path),
               "privacy_evaluation": "not run; this suite is for chapter generation-quality ablation"}
    (suite_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (results_dir / f"poi_istanbul_ch{args.chapter}_ablation_{args.profile}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Ablation summary: {suite_dir / 'summary.json'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
