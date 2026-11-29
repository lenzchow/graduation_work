#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BASELINES="${BASELINES:-markov timegeo movesim}"
OPERATORS="${OPERATORS:-operator0 operator1 operator3}"
DEVICE="${DEVICE:-auto}"

command -v "$PYTHON_BIN" >/dev/null || {
    echo "Python executable not found: $PYTHON_BIN (set PYTHON_BIN if needed)." >&2
    exit 1
}

for operator in $OPERATORS; do
    for baseline in $BASELINES; do
        case "$baseline" in
            markov)
                echo "== SignalingTraj / $operator / Markov: fit, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/SignalingTraj_exp/baselines/Markov/run_markov.py" \
                    --operator "$operator" --seed "${MARKOV_SEED:-42}"
                ;;
            timegeo)
                echo "== SignalingTraj / $operator / TimeGeo: fit, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/SignalingTraj_exp/baselines/TimeGeo/run_timegeo.py" \
                    --operator "$operator" --seed "${TIMEGEO_SEED:-42}"
                ;;
            movesim)
                echo "== SignalingTraj / $operator / MoveSim: train, generate, evaluate =="
                PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT/SignalingTraj_exp/baselines/MoveSim/run_movesim.py" \
                    --operator "$operator" --seed "${MOVESIM_SEED:-42}" \
                    --epochs "${MOVESIM_EPOCHS:-10}" --batch-size "${MOVESIM_BATCH_SIZE:-32}" \
                    --device "$DEVICE"
                ;;
            *)
                echo "Unsupported SignalingTraj baseline '$baseline'. Choose markov, timegeo, or movesim." >&2
                exit 2
                ;;
        esac
    done
done

echo "Selected SignalingTraj baseline runs finished. Reports are under SignalingTraj_exp/."
