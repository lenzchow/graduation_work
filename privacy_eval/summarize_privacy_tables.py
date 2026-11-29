#!/usr/bin/env python3
"""Collect privacy-evaluation JSON reports into one table per trajectory generator.

Baseline report filenames should begin with "baseline_<name>_operatorX_".
Keep each report in the corresponding model's privacy_results directory; the
legacy privacy_eval/local/reports directory is also imported automatically.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

OPERATORS = ("operator0", "operator1", "operator3")
FAMILIES = {
    "cost": ("CoST-Diff_exp/CoST-Diff", "CoST-Diff"),
    "signaling": ("SignalingTraj_exp/SignalingTraj", "SignalingTraj"),
}


def load_report(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def report_type(report: dict) -> str | None:
    if "exact_source_sequence_match_rate" in report:
        return "condition"
    if "nearest_training_route" in report and "nearest_holdout_route" in report:
        return "spatial"
    if "training_reference" in report and "holdout_reference" in report and "time_unit" in report:
        return "temporal"
    if "exact_repetition" in report and "black_box_distance_mia_probe" in report:
        return "release"
    return None


def operator_for(path: Path, report: dict) -> str | None:
    operator = report.get("operator")
    if operator in OPERATORS:
        return operator
    match = re.search(r"_(operator[013])(?:_|$)", path.stem)
    return match.group(1) if match else None


def method_for(path: Path, report: dict) -> str | None:
    if report.get("method"):
        return str(report["method"])
    match = re.search(r"_(operator[013])(?:_|$)", path.stem)
    if not match:
        return None
    return path.stem[:match.start()]


def belongs_to_family(path: Path, report: dict, family: str) -> bool:
    if report.get("model") == family:
        return True
    return method_for(path, report) == family


def collect_reports(root: Path, family: str, result_dir: Path) -> dict:
    legacy_dir = root / "privacy_eval/local/reports"
    if legacy_dir.is_dir():
        for source in legacy_dir.glob("*.json"):
            report = load_report(source)
            if report is None or report_type(report) is None:
                continue
            if operator_for(source, report) not in OPERATORS:
                continue
            if not belongs_to_family(source, report, family):
                continue
            target = result_dir / source.name
            if source.resolve() != target.resolve():
                if not target.exists() or source.stat().st_mtime > target.stat().st_mtime:
                    shutil.copy2(source, target)

    selected = {}
    for path in result_dir.glob("*.json"):
        report = load_report(path)
        if report is None:
            continue
        kind = report_type(report)
        operator = operator_for(path, report)
        method = method_for(path, report)
        if kind is None or operator not in OPERATORS or not method:
            continue
        key = (method, operator, kind)
        if key not in selected or path.stat().st_mtime > selected[key][0]:
            selected[key] = (path.stat().st_mtime, report)
    return {key: item[1] for key, item in selected.items()}


def pct(value) -> str:
    return "N/A" if value is None else f"{100 * float(value):.2f}%"


def num(value, digits: int = 4) -> str:
    return "N/A" if value is None else f"{float(value):.{digits}f}"


def release_lines(report: dict, family: str) -> list[str]:
    exact = report.get("exact_repetition", {})
    mia = report.get("black_box_distance_mia_probe", {})
    lines = [
        "精确重复（发布结果）：训练集匹配率 "
        + pct(exact.get("generated_record_rate_matching_training"))
        + "；留出集匹配率 "
        + pct(exact.get("generated_record_rate_matching_holdout")),
        "黑盒成员推断（距离探针）：ROC-AUC "
        + num(mia.get("roc_auc")),
    ]
    if family == "signaling":
        exposure = report.get("transition_exposure", {})
        lines.append(
            "转移暴露：训练中未见转移率 "
            + pct(exposure.get("unseen_training_transition_rate"))
            + "；低频转移率（阈值≤"
            + str(exposure.get("rare_transition_threshold", "—"))
            + "） "
            + pct(exposure.get("rare_training_transition_rate"))
        )
    return lines


def spatial_lines(report: dict) -> list[str]:
    threshold = num(report.get("near_duplicate_threshold"), 2)
    lines = [f"空间近重复（转移 Jaccard 阈值 {threshold}）"]
    for label, key in (("训练集", "nearest_training_route"), ("留出集", "nearest_holdout_route")):
        values = report.get(key, {})
        lines.append(
            f"  {label}：均值 "
            + num(values.get("mean_max_transition_jaccard"))
            + "；阈值命中率 "
            + pct(values.get("fraction_at_or_above_threshold"))
        )
    return lines


def temporal_lines(report: dict) -> list[str]:
    threshold = report.get("near_duplicate_threshold_minutes_per_interval", 5.0)
    lines = [f"时间暴露（间隔误差阈值 {threshold} 分钟）"]
    for label, key in (("训练集", "training_reference"), ("留出集", "holdout_reference")):
        values = report.get(key, {})
        lines.append(
            f"  {label}：阈值内比例 "
            + pct(values.get("within_tolerance_rate"))
            + "；平均间隔误差 "
            + num(values.get("mean_gap_mae_minutes"), 2)
            + " 分钟"
        )
    return lines


def condition_lines(report: dict) -> list[str]:
    return [
        "条件来源关联：完全匹配率 "
        + pct(report.get("exact_source_sequence_match_rate"))
        + "；严格 Top-1 "
        + pct(report.get("source_strict_top1_rate_against_sampled_same_length_decoys"))
        + "；含并列 Top-1 "
        + pct(report.get("source_top1_or_tied_rate_against_sampled_same_length_decoys"))
    ]


def cell_for(method: str, operator: str, family: str, reports: dict) -> str:
    lines = []
    release = reports.get((method, operator, "release"))
    spatial = reports.get((method, operator, "spatial"))
    if family == "cost":
        temporal = reports.get((method, operator, "temporal"))
        condition = reports.get((method, operator, "condition"))
        lines.extend(release_lines(release, family) if release else [
            "精确重复与黑盒成员推断：待评估"
        ])
        lines.extend(spatial_lines(spatial) if spatial else ["空间近重复：待评估"])
        lines.extend(temporal_lines(temporal) if temporal else ["时间暴露：待评估"])
        lines.extend(condition_lines(condition) if condition else ["条件来源关联：待评估"])
    else:
        lines.extend(release_lines(release, family) if release else [
            "精确重复、黑盒成员推断与转移暴露：待评估"
        ])
        lines.extend(spatial_lines(spatial) if spatial else ["空间近重复：待评估"])
    return "<br>".join(lines)


def display_method(method: str, family: str) -> str:
    if method == family:
        return FAMILIES[family][1]
    return method.replace("_", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", choices=FAMILIES, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    relative_root, display_name = FAMILIES[args.model]
    result_dir = root / relative_root / "privacy_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    reports = collect_reports(root, args.model, result_dir)

    methods = sorted({method for method, _, _ in reports}, key=lambda value: (value != args.model, value))
    if not methods:
        methods = [args.model]
    if not any(method.lower().startswith("baseline") for method in methods):
        methods.append("Baseline（待评估）")

    headers = ["模型/方法", *OPERATORS]
    rows = []
    for method in methods:
        cells = []
        for operator in OPERATORS:
            if method == "Baseline（待评估）":
                cells.append("待评估")
            else:
                cells.append(cell_for(method, operator, args.model, reports))
        rows.append([display_method(method, args.model), *cells])

    markdown = [
        f"# {display_name} 隐私风险评估汇总",
        "",
        "每个 operator 列汇总该数据划分下已实现的评估指标；“待评估”表示尚无对应报告。"
        "指标为经验性风险检查，不构成形式化隐私保证。",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    markdown.extend("| " + " | ".join(row) + " |" for row in rows)

    table_name = f"{display_name}_privacy_table"
    (result_dir / f"{table_name}.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    with (result_dir / f"{table_name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows([[row[0], *[cell.replace("<br>", "\n") for cell in row[1:]]] for row in rows])

    print(f"Markdown table: {result_dir / (table_name + '.md')}")
    print(f"CSV table: {result_dir / (table_name + '.csv')}")
    print(f"Reports indexed: {len(reports)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
