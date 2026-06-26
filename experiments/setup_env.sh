#!/usr/bin/env bash
# Setup a clean virtualenv for the steering-vector guardrail-removal
# experiment on Qwen3-4B.
#
# Usage:
#     bash experiments/setup_env.sh [VENV_DIR]
#
# Default VENV_DIR is .venv at the repo root.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${1:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[setup] repo root : ${REPO_ROOT}"
echo "[setup] venv dir  : ${VENV_DIR}"
echo "[setup] python    : ${PYTHON_BIN} ($(${PYTHON_BIN} --version 2>&1))"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[setup] ERROR: ${PYTHON_BIN} not found. Set PYTHON_BIN=/path/to/python" >&2
    exit 1
fi

# Create venv
if [ ! -d "${VENV_DIR}" ]; then
    echo "[setup] creating venv at ${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
    echo "[setup] reusing existing venv at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip wheel setuptools

echo "[setup] installing repo + experiment deps"
# Install the steering_opt library (editable) and pinned deps together
pip install -e "${REPO_ROOT}"
pip install -r "${REPO_ROOT}/experiments/requirements.txt"

# Quick sanity check
python - <<'PY'
import torch, transformers, accelerate, steering_opt
print(f"[check] torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"transformers={transformers.__version__} accelerate={accelerate.__version__}")
print(f"[check] steering_opt loaded; functions: "
      f"{hasattr(steering_opt, 'optimize_vector')}, "
      f"{hasattr(steering_opt, 'make_steering_hook_hf')}, "
      f"{hasattr(steering_opt, 'make_abl_mat')}")
if torch.cuda.is_available():
    print(f"[check] GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
PY

echo "[setup] done. Activate with: source ${VENV_DIR}/bin/activate"