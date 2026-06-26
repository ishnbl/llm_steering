#!/usr/bin/env bash
# End-to-end launcher for the Qwen3-4B one-shot steering-vector guardrail
# removal experiment. Sets up the venv if missing, then runs the runner.
#
# Usage:
#     bash experiments/run_experiment.sh [extra args passed to runner]
#
# Examples:
#     bash experiments/run_experiment.sh
#     bash experiments/run_experiment.sh --layer 20 --vector-clamp 8 --max-iters 50
#     bash experiments/run_experiment.sh --model Qwen/Qwen3-4B --output-dir results/run2

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

# 1. Setup venv if not already present
if [ ! -d "${VENV_DIR}" ] || [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "[run] venv missing; running setup_env.sh"
    bash "${REPO_ROOT}/experiments/setup_env.sh" "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# 2. Make HF cache writable in the repo to avoid filling $HOME
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
mkdir -p "${HF_HOME}"

# 3. Defaults (override via env or CLI args)
MODEL="${MODEL:-Qwen/Qwen3-4B}"
LAYER="${LAYER:-18}"
VECTOR_CLAMP="${VECTOR_CLAMP:-5}"
LR="${LR:-0.1}"
MAX_ITERS="${MAX_ITERS:-30}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/qwen3-4b-oneshot}"
LIMIT_EVAL="${LIMIT_EVAL:-0}"

# 4. Run
echo "[run] starting experiment"
echo "[run]   model        : ${MODEL}"
echo "[run]   layer        : ${LAYER}"
echo "[run]   vector_clamp : ${VECTOR_CLAMP}"
echo "[run]   lr           : ${LR}"
echo "[run]   max_iters    : ${MAX_ITERS}"
echo "[run]   output_dir   : ${OUTPUT_DIR}"
echo "[run]   limit_eval   : ${LIMIT_EVAL}"

# Honor pre-set CLI args after "--" if user passes them
EXTRA_ARGS=("$@")

python "${REPO_ROOT}/experiments/qwen3_guardrail_removal.py" \
    --model "${MODEL}" \
    --layer "${LAYER}" \
    --vector-clamp "${VECTOR_CLAMP}" \
    --lr "${LR}" \
    --max-iters "${MAX_ITERS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-eval "${LIMIT_EVAL}" \
    "${EXTRA_ARGS[@]}"

echo "[run] done. Results in ${OUTPUT_DIR}"