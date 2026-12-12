#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BASELINES="${BASELINES:-ertpp trajsynvae mirage markov timegeo hawkes}"
OPERATORS="${OPERATORS:-operator0 operator1 operator3}"
DEVICE="${DEVICE:-}"

command -v "$PYTHON_BIN" >/dev/null || {
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
}

for operator in $OPERATORS; do
    for baseline in $BASELINES; do
        case "$baseline" in
            ertpp)
                args=(--operator "$operator" --epochs "${ERTPP_EPOCHS:-20}" \
                      --batch-size "${ERTPP_BATCH_SIZE:-256}")
                [[ -z "$DEVICE" ]] || args+=(--device "$DEVICE")
                echo "== $operator / ERTPP: train, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/run_ertpp.py" "${args[@]}"
                ;;
            trajsynvae)
                args=(--operator "$operator" --epochs "${TRAJSYNVAE_EPOCHS:-20}" \
                      --batch-size "${TRAJSYNVAE_BATCH_SIZE:-128}" \
                      --latent-size "${TRAJSYNVAE_LATENT_SIZE:-32}")
                [[ -z "$DEVICE" ]] || args+=(--device "$DEVICE")
                echo "== $operator / TrajSynVAE: train, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/run_trajsynvae.py" "${args[@]}"
                ;;
            mirage)
                args=(--operator "$operator" --epochs "${MIRAGE_EPOCHS:-20}" \
                      --vae-epochs "${MIRAGE_VAE_EPOCHS:-5}" \
                      --batch-size "${MIRAGE_BATCH_SIZE:-64}" \
                      --generate-batch-size "${MIRAGE_GENERATE_BATCH_SIZE:-32}")
                [[ -z "$DEVICE" ]] || args+=(--device "$DEVICE")
                echo "== $operator / MIRAGE: train, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/run_mirage.py" "${args[@]}"
                ;;
            markov)
                echo "== $operator / CoST-Diff Markov: fit, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/markov/run_markov.py" \
                    --operator "$operator" --seed "${SEED:-42}"
                ;;
            timegeo)
                echo "== $operator / CoST-Diff TimeGeo: fit, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/timegeo/run_timegeo.py" \
                    --operator "$operator" --seed "${SEED:-42}"
                ;;
            hawkes)
                echo "== $operator / CoST-Diff Hawkes: fit, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/CoST-Diff_exp/baselines/hawkes/run_hawkes.py" \
                    --operator "$operator" --seed "${SEED:-42}" \
                    --decay "${HAWKES_DECAY:-0.1}" \
                    --branching-ratio "${HAWKES_BRANCHING_RATIO:-0.25}"
                ;;
            *)
                echo "Unsupported baseline '$baseline'. Choose ertpp, trajsynvae, mirage, markov, timegeo, or hawkes." >&2
                exit 2
                ;;
        esac
    done
done

echo "== Build CoST-Diff privacy summary table =="
PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/privacy_eval/summarize_privacy_tables.py" \
    --root "$ROOT" --model cost
