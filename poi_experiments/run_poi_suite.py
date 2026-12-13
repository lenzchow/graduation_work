#!/usr/bin/env python3
"""Run POI train/generate/evaluate workflows for one thesis chapter."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_poi_quality import evaluate as evaluate_quality
from evaluate_poi_release import evaluate as evaluate_privacy
from poi_data import load_prepared


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
CHAPTER_METHODS = {
    3: ("signaling", "markov", "movesim", "timegeo"),
    4: ("costdiff", "ertpp", "trajsynvae", "mirage", "markov", "timegeo", "hawkes",
        "rmtpp", "diff_rntraj", "cola"),
}
UNAVAILABLE_CH4 = {}
ADAPTATION_CH4 = {
    "rmtpp": "PyTorch adaptation of the checked-in RMTPP mark/time likelihood with generative sampling",
    "diff_rntraj": "spatial-only POI-node diffusion adaptation; road-specific features and loss are not included",
    "cola": "spatial-only single-city POI sequence adaptation; cross-city meta-learning is not evaluated",
}
SPATIAL_ONLY_CH4 = ("diff_rntraj", "cola")


def build_command(method: str, chapter: int, profile: str, data_dir: Path,
                  device: str, epochs: int | None, batch_size: int,
                  generated_count: int, diffusion_steps: int,
                  training_count: int) -> list[str]:
    py = sys.executable
    common = [py]
    data_arg = ["--data", str(data_dir)]
    if profile == "smoke":
        if method == "signaling":
            return common + [str(HERE / "train_signaling.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "8", "--generate", str(generated_count), "--diffusion-steps", "4", "--device", device]
        if method == "costdiff":
            return common + [str(HERE / "train_costdiff.py"), *data_arg, "--epochs", "1", "--batch-size", "2", "--max-train", "4", "--generate", str(generated_count), "--diffusion-steps", "4", "--device", device]
        if method == "movesim":
            return common + [str(HERE / "run_movesim.py"), *data_arg, "--epochs", "1", "--batch-size", "2", "--max-batches", "2", "--generate", str(generated_count), "--window", "5", "--device", device]
        if method == "ertpp":
            return common + [str(HERE / "run_ertpp.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "16", "--generate", str(generated_count), "--device", device]
        if method == "rmtpp":
            return common + [str(HERE / "run_rmtpp_poi.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "16", "--generate", str(generated_count), "--device", device]
        if method == "diff_rntraj":
            return common + [str(HERE / "run_diff_rntraj_poi.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "16", "--generate", str(generated_count), "--diffusion-steps", "4", "--device", device]
        if method == "cola":
            return common + [str(HERE / "run_cola_poi.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "16", "--generate", str(generated_count), "--device", device]
        if method == "trajsynvae":
            return common + [str(HERE / "run_trajsynvae.py"), *data_arg, "--epochs", "1", "--batch-size", "4", "--max-train", "4", "--generate", str(generated_count), "--latent-size", "8", "--device", device]
        if method == "mirage":
            return common + [str(HERE / "run_mirage.py"), *data_arg, "--epochs", "1", "--vae-epochs", "1", "--batch-size", "4", "--max-train", "8", "--generate", str(generated_count), "--device", device]
        return common + [str(HERE / "run_classic_baseline.py"), *data_arg,
                         "--chapter", str(chapter), "--baseline", method, "--generate", str(generated_count)]

    if method == "signaling":
        args = ["--epochs", str(epochs), "--batch-size", str(batch_size), "--max-train", "0",
                "--generate", str(generated_count), "--diffusion-steps", str(diffusion_steps), "--device", device]
        return common + [str(HERE / "train_signaling.py"), *data_arg, *args]
    if method == "costdiff":
        args = ["--epochs", str(epochs), "--batch-size", str(batch_size), "--max-train", "0",
                "--generate", str(generated_count), "--diffusion-steps", str(diffusion_steps), "--device", device]
        return common + [str(HERE / "train_costdiff.py"), *data_arg, *args]
    if method == "movesim":
        batches = max(1, math.ceil(training_count / batch_size))
        args = ["--epochs", str(epochs), "--batch-size", str(batch_size), "--max-batches", str(batches),
                "--generate", str(generated_count), "--window", "5", "--device", device]
        return common + [str(HERE / "run_movesim.py"), *data_arg, *args]
    if method == "ertpp":
        return common + [str(HERE / "run_ertpp.py"), *data_arg, "--epochs", str(epochs),
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count), "--device", device]
    if method == "rmtpp":
        return common + [str(HERE / "run_rmtpp_poi.py"), *data_arg, "--epochs", str(epochs),
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count), "--device", device]
    if method == "diff_rntraj":
        return common + [str(HERE / "run_diff_rntraj_poi.py"), *data_arg, "--epochs", str(epochs),
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count),
                         "--diffusion-steps", str(diffusion_steps), "--device", device]
    if method == "cola":
        return common + [str(HERE / "run_cola_poi.py"), *data_arg, "--epochs", str(epochs),
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count), "--device", device]
    if method == "trajsynvae":
        return common + [str(HERE / "run_trajsynvae.py"), *data_arg, "--epochs", str(epochs),
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count), "--device", device]
    if method == "mirage":
        return common + [str(HERE / "run_mirage.py"), *data_arg, "--epochs", str(epochs), "--vae-epochs", "5",
                         "--batch-size", str(batch_size), "--max-train", "0", "--generate", str(generated_count), "--device", device]
    return common + [str(HERE / "run_classic_baseline.py"), *data_arg,
                     "--chapter", str(chapter), "--baseline", method, "--generate", str(generated_count)]


def check_environment(device: str) -> dict:
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_requested": device,
    }
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but this PyTorch build cannot access CUDA")
        report["device_name"] = torch.cuda.get_device_name(torch.device(device))
    return report


def list_methods(chapter: int) -> None:
    print(f"Chapter {chapter} POI methods:")
    print("  runnable: " + ", ".join(CHAPTER_METHODS[chapter]))
    if chapter == 4:
        for method, reason in UNAVAILABLE_CH4.items():
            print(f"  not POI-runnable: {method}: {reason}")
        for method, note in ADAPTATION_CH4.items():
            print(f"  adapted: {method}: {note}")
        print("  spatial-only: " + ", ".join(SPATIAL_ONLY_CH4))


def run_matches(path: Path, method: str, chapter: int) -> bool:
    manifest_path = path / "run.json"
    if not manifest_path.is_file() or not (path / "generated.jsonl").is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if method == "signaling":
        return manifest.get("model") == "SignalingTraj"
    if method == "costdiff":
        return manifest.get("model") == "CoST-Diff"
    return manifest.get("baseline") == method and manifest.get("chapter") == chapter


def validate_method_sources(methods: list[str], parser: argparse.ArgumentParser) -> None:
    source_files = {
        "diff_rntraj": HERE.parent / "CoST-Diff_exp" / "baselines" / "diff_rntraj" / "models" / "diff_module.py",
        "cola": HERE.parent / "CoST-Diff_exp" / "baselines" / "cola" / "cola.py",
    }
    missing = [method for method in methods if method in source_files and not source_files[method].is_file()]
    if missing:
        submodules = [
            "CoST-Diff_exp/baselines/diff_rntraj" if method == "diff_rntraj" else "CoST-Diff_exp/baselines/cola"
            for method in missing
        ]
        parser.error(
            "missing upstream baseline source for " + ", ".join(missing) + ". Initialize with: "
            "git submodule update --init --recursive -- " + " ".join(submodules)
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, choices=(3, 4), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--methods", nargs="+", choices=sorted(set(sum((list(v) for v in CHAPTER_METHODS.values()), []))))
    parser.add_argument("--data", type=Path, default=None,
                        help="defaults to the chapter-specific SignalingTraj or CoST-Diff preprocessing output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, help="required for --profile full")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--generate", type=int, help="defaults to 4 for smoke and the holdout count for full")
    parser.add_argument("--diffusion-steps", type=int, default=500)
    parser.add_argument("--skip-privacy-evaluation", action="store_true",
                        help="run training, generation and utility metrics only")
    parser.add_argument("--list", action="store_true", help="list runnable and incompatible methods")
    args = parser.parse_args()
    if args.list:
        list_methods(args.chapter)
        return 0
    methods = args.methods or list(CHAPTER_METHODS[args.chapter])
    invalid = sorted(set(methods) - set(CHAPTER_METHODS[args.chapter]))
    if invalid:
        parser.error(f"methods not available for chapter {args.chapter}: {', '.join(invalid)}")
    validate_method_sources(methods, parser)
    if args.profile == "full" and (args.epochs is None or args.epochs < 1):
        parser.error("--profile full requires a positive --epochs value; confirm the selected epoch count before formal runs")
    if args.batch_size < 1 or args.diffusion_steps < 1:
        parser.error("batch-size and diffusion-steps must be positive")

    if args.data is None:
        profile = "signaling" if args.chapter == 3 else "costdiff"
        args.data = HERE / "data" / "istanbul_daily" / profile

    data = load_prepared(args.data)
    environment = check_environment(args.device)
    generated_count = args.generate if args.generate is not None else (4 if args.profile == "smoke" else len(data.test))
    if generated_count < 1:
        parser.error("generate count must be positive")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = RUNS / f"suite_ch{args.chapter}_{args.profile}_{stamp}"
    (suite_dir / "logs").mkdir(parents=True)
    summary = {
        "chapter": args.chapter,
        "profile": args.profile,
        "dataset": str(args.data.resolve()),
        "environment": environment,
        "methods": [],
        "excluded_methods": UNAVAILABLE_CH4 if args.chapter == 4 else {},
        "adaptation_notes": ADAPTATION_CH4 if args.chapter == 4 else {},
        "spatial_only_methods": list(SPATIAL_ONLY_CH4) if args.chapter == 4 else [],
        "formal_run": args.profile == "full",
    }
    for method in methods:
        before = {path.resolve() for path in RUNS.iterdir() if path.is_dir()}
        command = build_command(method, args.chapter, args.profile, args.data.resolve(), args.device,
                                args.epochs, args.batch_size, generated_count, args.diffusion_steps,
                                len(data.train))
        log_path = suite_dir / "logs" / f"{method}.log"
        started = time.monotonic()
        try:
            result = subprocess.run(command, cwd=HERE.parent, text=True, capture_output=True)
            log_path.write_text(result.stdout + ("\n--- STDERR ---\n" + result.stderr if result.stderr else ""), encoding="utf-8")
            if result.returncode != 0:
                raise RuntimeError(f"training/generation exited {result.returncode}; see {log_path}")
            new_dirs = [path for path in RUNS.iterdir() if path.is_dir() and path.resolve() not in before
                        and run_matches(path, method, args.chapter)]
            if not new_dirs:
                raise RuntimeError("training/generation exited successfully but created no canonical generated.jsonl")
            run_dir = max(new_dirs, key=lambda path: path.stat().st_mtime)
            quality_dir = run_dir / "utility_evaluation"
            quality = evaluate_quality(args.data, run_dir, args.chapter, quality_dir)
            privacy_dir = run_dir / "privacy_evaluation"
            privacy = None
            privacy_error = None
            if not args.skip_privacy_evaluation:
                try:
                    privacy = evaluate_privacy(args.data, run_dir, args.chapter, privacy_dir)
                except Exception as exc:
                    privacy_error = str(exc)
            condition_status = privacy["condition_source_association"]["status"] if privacy else (
                "not_run" if args.skip_privacy_evaluation else "failed")
            privacy_complete = args.skip_privacy_evaluation or (
                privacy is not None and condition_status in ("computed", "not_applicable"))
            item = {
                "method": method,
                "status": "passed" if privacy_complete else "partial",
                "command": command,
                "run_directory": str(run_dir.resolve()),
                "generated_sequences": quality["generated_sequences"],
                "utility_metrics": quality["metrics"],
                "utility_metrics_json": str((quality_dir / "metrics.json").resolve()),
                "utility_metrics_csv": str((quality_dir / "metrics.csv").resolve()),
                "metric_result_csv": quality["metric_result_csv"],
                "privacy_status": "skipped" if args.skip_privacy_evaluation else (
                    "computed" if privacy is not None else "failed"),
                "privacy_error": privacy_error,
                "mia_roc_auc": privacy["black_box_membership_probe"]["roc_auc"] if privacy else None,
                "temporal_status": privacy["temporal_exposure"]["status"] if privacy else "failed",
                "condition_source_status": condition_status,
                "condition_source_length_mismatches": privacy["condition_source_association"].get("length_mismatch_pairs") if privacy else None,
                "privacy_metrics_json": str((privacy_dir / "metrics.json").resolve()) if privacy else None,
                "privacy_metrics_csv": str((privacy_dir / "metrics.csv").resolve()) if privacy else None,
                "privacy_table_csv": privacy["privacy_table_csv"] if privacy else None,
                "log": str(log_path.resolve()),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }
            status = "PASS" if item["status"] == "passed" else "PARTIAL"
            quality_text = ", ".join(
                f"{name}={value if value is not None else 'N/A'}"
                for name, value in quality["metrics"].items()
            )
            print(f"{status} {method}: generated={item['generated_sequences']} "
                  f"quality [{quality_text}] "
                  f"privacy={item['privacy_status']} MIA-AUC={item['mia_roc_auc']} "
                  f"condition-source={condition_status} "
                  f"quality-csv={item['metric_result_csv']} "
                  f"privacy-table={item['privacy_table_csv']}")
            if privacy_error:
                print(f"  privacy evaluation error: {privacy_error}")
        except Exception as exc:
            item = {"method": method, "status": "failed", "command": command,
                    "log": str(log_path.resolve()), "error": str(exc),
                    "elapsed_seconds": round(time.monotonic() - started, 2)}
            print(f"FAIL {method}: {exc}")
        summary["methods"].append(item)

    summary_path = suite_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Suite summary: {summary_path.resolve()}")
    return 1 if any(item["status"] != "passed" for item in summary["methods"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
