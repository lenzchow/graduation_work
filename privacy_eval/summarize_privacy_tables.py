#!/usr/bin/env python3
"""Aggregate evaluation reports into per-model operator-by-metric tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

OPERATORS = ("operator0", "operator1", "operator3")
FAMILIES = {
    "cost": {
        "directory": "CoST-Diff_exp",
        "label": "CoST-Diff",
        "metrics": (
            "exact_repetition",
            "black_box_mia",
            "spatial_near_duplicates",
            "temporal_exposure",
            "joint_spatiotemporal",
            "condition_source_association",
        ),
    },
    "signaling": {
        "directory": "SignalingTraj_exp",
        "label": "SignalingTraj",
        "metrics": (
            "exact_repetition",
            "black_box_mia",
            "spatial_near_duplicates",
            "temporal_exposure",
            "transition_exposure",
        ),
    },
}
METRIC_LABELS = {
    "exact_repetition": "精确重复",
    "black_box_mia": "黑盒 MIA",
    "spatial_near_duplicates": "空间近重复",
    "temporal_exposure": "时间暴露",
    "joint_spatiotemporal": "联合时空近重复",
    "condition_source_association": "条件来源关联",
    "transition_exposure": "转移暴露",
}


def load_report(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def report_type(report: dict) -> str | None:
    if "joint_near_match_rate" in report.get("training_reference", {}):
        return "joint"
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


def method_for(path: Path, report: dict, family: str) -> str | None:
    match = re.search(r"_(operator[013])(?:_|$)", path.stem)
    if match:
        prefix = path.stem[:match.start()]
        if prefix.startswith("baseline_"):
            return prefix
        if prefix in ("cost", "signaling"):
            return prefix
    model = report.get("model")
    return model if model in ("cost", "signaling") else family


def pct(value) -> str:
    return "N/A" if value is None else f"{100 * float(value):.2f}%"


def num(value, digits: int = 4) -> str:
    return "N/A" if value is None else f"{float(value):.{digits}f}"


def metric_value(metric: str, method: str, operator: str, family: str, reports: dict) -> str:
    if method == "Baseline（待评估）":
        return "待评估"

    release = reports.get((method, operator, "release"))
    spatial = reports.get((method, operator, "spatial"))
    temporal = reports.get((method, operator, "temporal"))
    joint = reports.get((method, operator, "joint"))
    condition = reports.get((method, operator, "condition"))

    if metric == "exact_repetition":
        if not release:
            return "待评估"
        exact = release.get("exact_repetition", {})
        return (
            f"训练集匹配率 {pct(exact.get('generated_record_rate_matching_training'))}；"
            f"留出集匹配率 {pct(exact.get('generated_record_rate_matching_holdout'))}"
        )

    if metric == "black_box_mia":
        if not release:
            return "待评估"
        mia = release.get("black_box_distance_mia_probe", {})
        return f"ROC-AUC {num(mia.get('roc_auc'))}"

    if metric == "spatial_near_duplicates":
        if not spatial:
            return "待评估"
        threshold = num(spatial.get("near_duplicate_threshold"), 2)
        train = spatial.get("nearest_training_route", {})
        holdout = spatial.get("nearest_holdout_route", {})
        return (
            f"阈值 {threshold}；训练集命中率 {pct(train.get('fraction_at_or_above_threshold'))}；"
            f"留出集命中率 {pct(holdout.get('fraction_at_or_above_threshold'))}"
        )

    if metric == "temporal_exposure":
        if family == "signaling" and method == "signaling":
            return "不适用（SignalingTraj生成结果不含时间）"
        if not temporal:
            return "待评估"
        train = temporal.get("training_reference", {})
        holdout = temporal.get("holdout_reference", {})
        return (
            f"训练集阈值内比例 {pct(train.get('within_tolerance_rate'))}；"
            f"留出集阈值内比例 {pct(holdout.get('within_tolerance_rate'))}"
        )

    if metric == "joint_spatiotemporal":
        if not joint:
            return "待评估"
        train = joint.get("training_reference", {})
        holdout = joint.get("holdout_reference", {})
        return (
            f"阈值 J≥{num(joint.get('spatial_threshold'), 2)}、时间 MAE≤{num(joint.get('temporal_tolerance_minutes'), 1)}分钟；"
            f"训练集联合命中率 {pct(train.get('joint_near_match_rate'))}；"
            f"留出集联合命中率 {pct(holdout.get('joint_near_match_rate'))}"
        )

    if metric == "condition_source_association":
        if method.startswith("baseline_"):
            return "不适用（baseline 无条件来源输入）"
        if not condition:
            return "待评估"
        return (
            f"映射覆盖率 {pct(condition.get('condition_mapping_coverage'))}；"
            f"严格 Top-1 {pct(condition.get('source_strict_top1_rate_against_sampled_same_length_decoys'))}；"
            f"含并列 Top-1 {pct(condition.get('source_top1_or_tied_rate_against_sampled_same_length_decoys'))}"
        )

    if metric == "transition_exposure":
        if not release:
            return "待评估"
        exposure = release.get("transition_exposure", {})
        return (
            f"训练中未见转移率 {pct(exposure.get('unseen_training_transition_rate'))}；"
            f"低频转移率（≤{exposure.get('rare_transition_threshold', '—')}） "
            f"{pct(exposure.get('rare_training_transition_rate'))}"
        )

    return "N/A"


def report_matches_family(report: dict, method: str, family: str) -> bool:
    if report.get("model") == family:
        return True
    return method == family or method.startswith("baseline_")


def collect_reports(root: Path, family: str, result_dir: Path) -> dict:
    candidates = [
        root / "privacy_eval/local/reports",
        result_dir,
        root / FAMILIES[family]["directory"] / (
            "CoST-Diff/privacy_results" if family == "cost" else "SignalingTraj/privacy_results"
        ),
    ]
    selected: dict[tuple[str, str, str], tuple[float, dict]] = {}

    for candidate_dir in candidates:
        if not candidate_dir.is_dir():
            continue
        for path in candidate_dir.glob("*.json"):
            report = load_report(path)
            if report is None:
                continue
            kind = report_type(report)
            operator = operator_for(path, report)
            method = method_for(path, report, family)
            if kind is None or operator not in OPERATORS or not method:
                continue
            if not report_matches_family(report, method, family):
                continue
            key = (method, operator, kind)
            modified = path.stat().st_mtime
            if key not in selected or modified > selected[key][0]:
                selected[key] = (modified, report)
                target = result_dir / path.name
                if path.resolve() != target.resolve():
                    shutil.copy2(path, target)

    return {key: item[1] for key, item in selected.items()}


def build_table(root: Path, family: str) -> tuple[Path, Path, int]:
    config = FAMILIES[family]
    result_dir = root / config["directory"]
    result_dir.mkdir(parents=True, exist_ok=True)
    reports = collect_reports(root, family, result_dir)

    methods = sorted(
        {method for method, _, _ in reports},
        key=lambda value: (value != family, value),
    )
    if family not in methods:
        methods.insert(0, family)
    if not any(method.startswith("baseline_") for method in methods):
        methods.append("Baseline（待评估）")

    metrics = config["metrics"]
    output_rows = []
    for method in methods:
        row = [config["label"] if method == family else (
            "Baseline（待评估）" if method == "Baseline（待评估）" else method.removeprefix("baseline_").replace("_", " ")
        )]
        for operator in OPERATORS:
            for metric in metrics:
                row.append(metric_value(metric, method, operator, family, reports))
        output_rows.append(row)

    # CSV uses two header rows to preserve the operator > metric hierarchy.
    first_header = ["模型/方法"]
    second_header = [""]
    for operator in OPERATORS:
        first_header.extend([operator] + [""] * (len(metrics) - 1))
        second_header.extend(METRIC_LABELS[metric] for metric in metrics)

    table_name = f'{config["label"]}_privacy_table'
    csv_path = result_dir / f"{table_name}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(first_header)
        writer.writerow(second_header)
        writer.writerows(output_rows)

    # HTML gives Markdown viewers real grouped headers with colspan.
    html = [
        f'# {config["label"]} 隐私风险评估汇总',
        "",
        "列按“运营商—评估指标”两层组织；“待评估”表示尚无对应报告。指标是经验性风险检查，不构成形式化隐私保证。",
        "",
        "<table>",
        "<thead>",
        "<tr><th rowspan=\"2\">模型/方法</th>",
    ]
    for operator in OPERATORS:
        html.append(f'<th colspan="{len(metrics)}">{operator}</th>')
    html.extend(["</tr>", "<tr>"])
    for _operator in OPERATORS:
        html.extend(f"<th>{METRIC_LABELS[metric]}</th>" for metric in metrics)
    html.extend(["</tr>", "</thead>", "<tbody>"])
    for row in output_rows:
        html.append("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>")
    html.extend(["</tbody>", "</table>", ""])
    md_path = result_dir / f"{table_name}.md"
    md_path.write_text("\n".join(html), encoding="utf-8")

    return md_path, csv_path, len(reports)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", choices=FAMILIES, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    md_path, csv_path, count = build_table(root, args.model)
    print(f"Markdown table: {md_path}")
    print(f"CSV table: {csv_path}")
    print(f"Reports indexed: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
