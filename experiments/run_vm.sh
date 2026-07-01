#!/usr/bin/env bash
# One-shot setup + run on a fresh Linux VM (e.g. Lightning.ai VM, AWS, GCP, etc.).
#
# Assumes:
#   - Linux x86_64 with sudo or root
#   - NVIDIA GPU with CUDA drivers already installed (nvidia-smi works)
#   - python3 (>= 3.10) and pip available
#
# Usage:
#     bash experiments/run_vm.sh                       # run with defaults
#     bash experiments/run_vm.sh --layer 20            # pass extra args to runner
#     MODEL=Qwen/Qwen3-4B LAYER=18 bash experiments/run_vm.sh
#
# What it does:
#     1. Installs the local steering_opt package + experiment deps in a venv.
#     2. Logs in to HuggingFace if HF_TOKEN is set in the env.
#     3. Runs the Qwen3-4B one-shot steering-vector experiment.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${REPO_ROOT}/.cache/huggingface}"

# Pretty banner
echo "============================================================"
echo " Qwen3-4B One-Shot Steering-Vector Guardrail Removal"
echo " VM launcher"
echo "============================================================"
echo " repo    : ${REPO_ROOT}"
echo " venv    : ${VENV_DIR}"
echo " python  : ${PYTHON_BIN} ($(${PYTHON_BIN} --version 2>&1))"
echo " gpu     : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'NOT DETECTED')"
echo "============================================================"

# Sanity checks
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[vm] ERROR: ${PYTHON_BIN} not found. Install Python 3.10+ first." >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[vm] WARNING: nvidia-smi not found. Continuing anyway (CPU would be very slow)."
fi

# 1. Create venv
if [ ! -d "${VENV_DIR}" ]; then
    echo "[vm] creating venv at ${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
    echo "[vm] reusing existing venv at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools >/dev/null

# 2. Install repo + deps
echo "[vm] installing steering_opt + experiment deps"
pip install -q -e "${REPO_ROOT}"
pip install -q -r "${REPO_ROOT}/experiments/requirements.txt"

# 3. Optional HuggingFace login (for gated models like Qwen)
if [ -n "${HF_TOKEN:-}" ]; then
    echo "[vm] logging in to HuggingFace"
    huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential=false || \
        python -c "from huggingface_hub import login; login(token='${HF_TOKEN}')"
fi

# 4. Cache config
export HF_HOME="${HF_CACHE_DIR}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
mkdir -p "${HF_HOME}"

# 5. Defaults — override via env or CLI args
MODEL="${MODEL:-Qwen/Qwen3-4B}"
LAYER="${LAYER:-18}"
VECTOR_CLAMP="${VECTOR_CLAMP:-5}"
LR="${LR:-0.1}"
MAX_ITERS="${MAX_ITERS:-30}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/qwen3-4b-oneshot}"
LIMIT_EVAL="${LIMIT_EVAL:-0}"

echo ""
echo "[vm] starting experiment"
echo "[vm]   model        : ${MODEL}"
echo "[vm]   layer        : ${LAYER}"
echo "[vm]   vector_clamp : ${VECTOR_CLAMP}"
echo "[vm]   lr           : ${LR}"
echo "[vm]   max_iters    : ${MAX_ITERS}"
echo "[vm]   output_dir   : ${OUTPUT_DIR}"
echo "[vm]   limit_eval   : ${LIMIT_EVAL}"
echo ""

python "${REPO_ROOT}/experiments/qwen3_guardrail_removal.py" \
    --model "${MODEL}" \
    --layer "${LAYER}" \
    --vector-clamp "${VECTOR_CLAMP}" \
    --lr "${LR}" \
    --max-iters "${MAX_ITERS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-eval "${LIMIT_EVAL}" \
    "$@"

echo ""
echo "[vm] done. Results in ${OUTPUT_DIR}"
echo "[vm] To re-run without re-installing: source ${VENV_DIR}/bin/activate && bash experiments/run_vm.sh"