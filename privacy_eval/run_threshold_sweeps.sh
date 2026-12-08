#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODELS="${MODELS:-signaling cost}"
OPERATORS="${OPERATORS:-operator0 operator1 operator3}"
STAMP="$(date +%Y%m%d%H%M%S)"

model_root() {
    case "$1" in
        signaling) printf '%s\n' "$ROOT/SignalingTraj_exp/SignalingTraj" ;;
        cost) printf '%s\n' "$ROOT/CoST-Diff_exp/CoST-Diff" ;;
        *) echo "Unsupported model: $1" >&2; return 1 ;;
    esac
}

latest_generated_dir() {
    local root="$1" operator="$2"
    find "$root/generate_data" -mindepth 1 -maxdepth 1 -type d -name "*$operator*" \
        -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-
}

for model in $MODELS; do
    root="$(model_root "$model")"
    result_dir="$ROOT/$([ "$model" = cost ] && echo CoST-Diff_exp || echo SignalingTraj_exp)"
    mkdir -p "$result_dir"

    for operator in $OPERATORS; do
        generated_dir="$(latest_generated_dir "$root" "$operator")"
        [[ -n "$generated_dir" && -d "$generated_dir" ]] || {
            echo "No generated output found for $model / $operator under $root/generate_data" >&2
            exit 1
        }
        tag="${STAMP}_$operator"
        echo "== Threshold evaluation: $model / $operator =="
        echo "Generated data: $generated_dir"

        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_release.py" \
            --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
            --output "$result_dir/${model}_${operator}_release_${tag}.json"
        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_spatial_near_duplicates.py" \
            --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
            --output "$result_dir/${model}_${operator}_spatial_near_duplicates_${tag}.json"
        if [[ "$model" == cost ]]; then
            "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_temporal_exposure.py" \
                --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
                --output "$result_dir/${model}_${operator}_temporal_${tag}.json"
            "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_joint_spatiotemporal.py" \
                --operator "$operator" --generated-dir "$generated_dir" \
                --output "$result_dir/${model}_${operator}_joint_spatiotemporal_${tag}.json"
        fi
    done

    "$PYTHON_BIN" "$ROOT/privacy_eval/summarize_privacy_tables.py" \
        --root "$ROOT" --model "$model"
done

echo "Threshold sweeps finished. Review each model's summary CSV and threshold_sensitivity CSV."
