#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-signaling cost}"
OPERATORS="${OPERATORS:-operator0 operator1 operator3}"
EMBED_MODE="${EMBED_MODE:-vgae}"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_DIR="$ROOT/privacy_eval/local/reports"
LOG_DIR="$ROOT/privacy_eval/local/logs"
mkdir -p "$REPORT_DIR" "$LOG_DIR"

command -v "$PYTHON_BIN" >/dev/null || {
    echo "Python executable not found: $PYTHON_BIN (set PYTHON_BIN if needed)." >&2
    exit 1
}

model_root() {
    case "$1" in
        signaling) printf '%s\n' "$ROOT/SignalingTraj_exp/SignalingTraj" ;;
        cost) printf '%s\n' "$ROOT/CoST-Diff_exp/CoST-Diff" ;;
        *) printf 'Unknown model: %s\n' "$1" >&2; return 2 ;;
    esac
}

split_model() {
    case "$1" in signaling) printf 'SignalingTraj_exp/SignalingTraj\n' ;; cost) printf 'CoST-Diff_exp/CoST-Diff\n' ;; esac
}

ensure_preprocessed() {
    local model="$1" root
    root="$(model_root "$model")"
    local missing=0

    for operator in $OPERATORS; do
        local data="$root/data/$operator"
        local required=(
            "$data/graph/graph_A.csv"
            "$data/graph/road_embed_$EMBED_MODE.txt"
            "$data/extra_file/uli_index_dict.json"
            "$data/extra_file/index_uli_dict.json"
            "$data/extra_file/index_areacode_dict.json"
            "$data/extra_file/index_lat_lon_dict.json"
            "$data/gen_all/index_seqs.bin"
            "$data/gen_all/length_distri.npy"
        )
        if [[ "$model" == "cost" ]]; then
            required+=(
                "$data/extra_file/bs_feat.npy"
                "$data/gen_all/slot_seqs.bin"
                "$data/gen_all/seq_cond.bin"
            )
        fi
        for artifact in "${required[@]}"; do
            if [[ ! -s "$artifact" ]]; then
                echo "Missing training artifact: $artifact"
                missing=1
            fi
        done
        local split_dir="$ROOT/privacy_eval/local/splits/$(split_model "$model")/$operator"
        if ! "$PYTHON_BIN" - "$split_dir/train.csv" "$data/gen_all/preprocess_manifest.json" <<'PY' >/dev/null 2>&1
import hashlib
import json
import pathlib
import sys
source = pathlib.Path(sys.argv[1])
manifest = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
digest = hashlib.sha256(source.read_bytes()).hexdigest()
raise SystemExit(0 if manifest.get("training_split_sha256") == digest else 1)
PY
        then
            echo "Preprocessing artifacts are missing or stale for $model / $operator"
            missing=1
        fi
    done

    if (( missing )); then
        echo "== Preparing $model graph, embeddings, and model inputs from the existing splits =="
        "$PYTHON_BIN" "$root/preprocess_data/preprocess.py"
    else
        echo "== Reusing existing $model preprocessing artifacts =="
    fi

    for operator in $OPERATORS; do
        local data="$root/data/$operator"
        [[ -s "$data/graph/graph_A.csv" && -s "$data/graph/road_embed_$EMBED_MODE.txt" && \
           -s "$data/gen_all/index_seqs.bin" && -s "$data/gen_all/length_distri.npy" ]] || {
            echo "Preprocessing did not produce the required artifacts for $model / $operator under $data." >&2
            exit 1
        }
    done
}

preflight_python() {
    local root="$1"
    "$PYTHON_BIN" - "$root" <<'PY'
import ast
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
paths = sorted(root.rglob("*.py"))
if not paths:
    print(f"No Python source files found under {root}", file=sys.stderr)
    raise SystemExit(1)
failed = False
for path in paths:
    try:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        print(f"Python syntax preflight failed: {path}: {exc}", file=sys.stderr)
        failed = True
if failed:
    raise SystemExit(1)
print(f"Python syntax preflight passed ({len(paths)} files): {root}")
PY
}

latest_generated_dir() {
    local root="$1" operator="$2"
    find "$root/generate_data" -mindepth 1 -maxdepth 1 -type d -name "*$operator*" \
        -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-
}

# Validate every selected model and existing split before starting an expensive
# training run. This runner deliberately does not regenerate or overwrite splits.
for model in $MODELS; do
    root="$(model_root "$model")"
    echo "== Preflight $model source tree =="
    preflight_python "$root"
    for operator in $OPERATORS; do
        split_dir="$ROOT/privacy_eval/local/splits/$(split_model "$model")/$operator"
        [[ -s "$split_dir/train.csv" && -s "$split_dir/holdout.csv" ]] || {
            echo "Missing split files under $split_dir; this runner does not create or alter splits." >&2
            exit 1
        }
        "$PYTHON_BIN" "$ROOT/privacy_eval/audit_split.py" \
            --train "$split_dir/train.csv" --holdout "$split_dir/holdout.csv" \
            --grouping user-day --output "$REPORT_DIR/${model}_${operator}_split_audit.json"
    done
done

# Build graphs, embeddings, and model input files from the already-created
# training/holdout splits. Do not rerun or overwrite the split files here.
for model in $MODELS; do
    ensure_preprocessed "$model"
done

for model in $MODELS; do
    root="$(model_root "$model")"
    case "$model" in
        signaling) RESULT_DIR="$ROOT/SignalingTraj_exp" ;;
        cost) RESULT_DIR="$ROOT/CoST-Diff_exp" ;;
    esac
    mkdir -p "$RESULT_DIR"
    for operator in $OPERATORS; do
        split_dir="$ROOT/privacy_eval/local/splits/$(split_model "$model")/$operator"
        echo "== $model / $operator: split and preprocessing artifacts are ready; begin training =="

        if [[ "$model" == "signaling" ]]; then
            graph_report="$RESULT_DIR/signaling_${operator}_graph.json"
            "$PYTHON_BIN" "$ROOT/privacy_eval/audit_signaling_graph.py" \
                --model-root "$root" --operator "$operator" \
                --embedding "$root/data/$operator/graph/road_embed_$EMBED_MODE.txt" \
                --output "$graph_report"
        fi

        run_tag="$(date +%Y%m%d%H%M%S)"
        log="$LOG_DIR/${model}_${operator}_${run_tag}.log"
        echo "== Training $model / $operator =="
        (
            cd "$root"
            "$PYTHON_BIN" multi_main.py --dataset "$operator" --embed_mode "$EMBED_MODE"
            "$PYTHON_BIN" generate_data.py --dataset "$operator" --embed_mode "$EMBED_MODE"
        ) 2>&1 | tee "$log"

        generated_dir="$(latest_generated_dir "$root" "$operator")"
        [[ -n "$generated_dir" && -d "$generated_dir" ]] || {
            echo "Could not locate generated output under $root/generate_data" >&2
            exit 1
        }
        report_tag="$(date +%Y%m%d%H%M%S)"
        echo "Evaluating output: $generated_dir"
        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_release.py" \
            --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
            --output "$RESULT_DIR/${model}_${operator}_release_${report_tag}.json"
        if [[ "$model" == "cost" ]]; then
            "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_temporal_exposure.py" \
                --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
                --output "$RESULT_DIR/${model}_${operator}_temporal_${report_tag}.json"
            "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_joint_spatiotemporal.py" \
                --operator "$operator" --generated-dir "$generated_dir" \
                --output "$RESULT_DIR/${model}_${operator}_joint_spatiotemporal_${report_tag}.json"
        fi
        "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_spatial_near_duplicates.py" \
            --model "$model" --operator "$operator" --generated-dir "$generated_dir" \
            --output "$RESULT_DIR/${model}_${operator}_spatial_near_duplicates_${report_tag}.json"

        if [[ "$model" == "cost" ]]; then
            time_tag="${generated_dir##*curTime}"
            manifest="$ROOT/privacy_eval/local/condition_sources/${operator}_${time_tag}.jsonl"
            [[ -s "$manifest" ]] || {
                echo "Missing CoST-Diff condition-source manifest: $manifest" >&2
                echo "This output predates source tracking or generation failed to write its manifest." >&2
                exit 1
            }
            "$PYTHON_BIN" "$ROOT/privacy_eval/evaluate_condition_source.py" \
                --generated-dir "$generated_dir" --manifest "$manifest" \
                --index-seqs "$root/data/$operator/gen_all/index_seqs.bin" \
                --output "$RESULT_DIR/cost_${operator}_condition_source_${report_tag}.json"
        fi
    done
    "$PYTHON_BIN" "$ROOT/privacy_eval/summarize_privacy_tables.py" --root "$ROOT" --model "$model"
done

echo "Training, generation, release checks, and summary tables finished. Results and tables are in each experiment directory."
