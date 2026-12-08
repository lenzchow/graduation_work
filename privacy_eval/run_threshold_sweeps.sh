#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODELS="${MODELS:-signaling cost}"
OPERATORS="${OPERATORS:-operator0 operator1 operator3}"
BASELINES="${BASELINES:-markov timegeo movesim ertpp trajsynvae mirage}"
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

baseline_root() {
    case "$1:$2" in
        signaling:markov) printf '%s\n' "$ROOT/SignalingTraj_exp/baselines/Markov" ;;
        signaling:timegeo) printf '%s\n' "$ROOT/SignalingTraj_exp/baselines/TimeGeo" ;;
        signaling:movesim) printf '%s\n' "$ROOT/SignalingTraj_exp/baselines/MoveSim" ;;
        cost:ertpp) printf '%s\n' "$ROOT/CoST-Diff_exp/baselines/ertpp" ;;
        cost:trajsynvae) printf '%s\n' "$ROOT/CoST-Diff_exp/baselines/TrajSynVAE" ;;
        cost:mirage) printf '%s\n' "$ROOT/CoST-Diff_exp/baselines/mirage" ;;
        *) return 1 ;;
    esac
}

latest_baseline_generated_dir() {
    local baseline_dir="$1" operator="$2"
    [[ -d "$baseline_dir/runs" ]] || return 0
    find "$baseline_dir/runs" -mindepth 2 -maxdepth 2 -type d \
        -path "*/${operator}_*/generated" -printf '%T@ %p\n' |
        sort -nr | head -n 1 | cut -d' ' -f2-
}

evaluate_release_set() {
    local model="$1" operator="$2" method="$3" generated_dir="$4" index_map="${5:-}"
    local result_dir tag output_prefix
    if [[ "$model" == cost ]]; then
        result_dir="$ROOT/CoST-Diff_exp"
    else
        result_dir="$ROOT/SignalingTraj_exp"
    fi
    tag="${STAMP}_${operator}"
    output_prefix="${method}_${operator}"
    echo "== Threshold evaluation: $model / $method / $operator =="
    echo "Generated data: $generated_dir"

    local map_args=()
    [[ -z "$index_map" ]] || map_args+=(--index-map "$index_map")
    "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_release.py" \
        --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
        "${map_args[@]}" --output "$result_dir/${output_prefix}_release_${tag}.json"
    "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_spatial_near_duplicates.py" \
        --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
        "${map_args[@]}" --output "$result_dir/${output_prefix}_spatial_near_duplicates_${tag}.json"
    if [[ "$model" == cost || "$method" == baseline_* ]]; then
        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_temporal_exposure.py" \
            --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
            --output "$result_dir/${output_prefix}_temporal_${tag}.json"
    fi
    if [[ "$model" == cost ]]; then
        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_joint_spatiotemporal.py" \
            --operator "$operator" --generated-dir "$generated_dir" \
            --output "$result_dir/${output_prefix}_joint_spatiotemporal_${tag}.json"
    fi
}

# Require one existing generated run for every selected model, operator, and
# applicable baseline before writing any new reports or summary tables.
for model in $MODELS; do
    root="$(model_root "$model")"
    for operator in $OPERATORS; do
        generated_dir="$(latest_generated_dir "$root" "$operator")"
        [[ -n "$generated_dir" && -d "$generated_dir" ]] || {
            echo "No generated output found for $model / $operator under $root/generate_data" >&2
            exit 1
        }
        for baseline in $BASELINES; do
            if ! baseline_dir="$(baseline_root "$model" "$baseline")"; then
                continue
            fi
            baseline_generated="$(latest_baseline_generated_dir "$baseline_dir" "$operator")"
            [[ -n "$baseline_generated" && -d "$baseline_generated" ]] || {
                echo "Missing generated run for $model / $baseline / $operator under $baseline_dir/runs" >&2
                exit 1
            }
            if [[ "$model" == signaling ]]; then
                index_map="$(dirname "$baseline_generated")/index_uli_dict.json"
                [[ -s "$index_map" ]] || {
                    echo "Missing baseline station index map: $index_map" >&2
                    exit 1
                }
            fi
        done
    done
done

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
        evaluate_release_set "$model" "$operator" "$model" "$generated_dir"

        for baseline in $BASELINES; do
            if ! baseline_dir="$(baseline_root "$model" "$baseline")"; then
                continue
            fi
            baseline_generated="$(latest_baseline_generated_dir "$baseline_dir" "$operator")"
            if [[ -z "$baseline_generated" || ! -d "$baseline_generated" ]]; then
                echo "Missing generated run for $model / $baseline / $operator under $baseline_dir/runs" >&2
                exit 1
            fi
            baseline_index_map=""
            if [[ "$model" == signaling ]]; then
                candidate_map="$(dirname "$baseline_generated")/index_uli_dict.json"
                [[ -s "$candidate_map" ]] && baseline_index_map="$candidate_map"
            fi
            evaluate_release_set "$model" "$operator" "baseline_${baseline}" \
                "$baseline_generated" "$baseline_index_map"
        done
    done

    "$PYTHON_BIN" "$ROOT/privacy_eval/summarize_privacy_tables.py" \
        --root "$ROOT" --model "$model"
done

echo "Threshold sweeps finished for selected models and baselines. Review each model's summary CSV and threshold_sensitivity CSV."
