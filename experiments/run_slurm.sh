#!/usr/bin/env bash
# SLURM launcher for the Qwen3-4B one-shot steering-vector guardrail
# removal experiment.
#
# Submit with:
#     sbatch experiments/run_slurm.sh
#
# Override defaults via environment variables, e.g.:
#     sbatch --export=MODEL=Qwen/Qwen3-4B,LAYER=18,VECTOR_CLAMP=5 \
#            experiments/run_slurm.sh
#     sbatch --gres=gpu:a100:1 --export=ALL,MAX_ITERS=50 experiments/run_slurm.sh
#
# Or just edit the #SBATCH defaults below.

#SBATCH --job-name=qwen3-steering
#SBATCH --output=results/%x-%j.out
#SBATCH --error=results/%x-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00

set -euo pipefail

# ----------------------------------------------------------------------------
# Locate the repo and set up the environment
# ----------------------------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p results

VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

# Pick a CUDA-enabled Python if venv missing
if [ ! -d "${VENV_DIR}" ]; then
    echo "[slurm] $(date) setting up venv"
    bash "${REPO_ROOT}/experiments/setup_env.sh" "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# ----------------------------------------------------------------------------
# Experiment configuration (override via --export=KEY=VAL or env)
# ----------------------------------------------------------------------------
MODEL="${MODEL:-Qwen/Qwen3-4B}"
LAYER="${LAYER:-18}"
VECTOR_CLAMP="${VECTOR_CLAMP:-5}"
LR="${LR:-0.1}"
MAX_ITERS="${MAX_ITERS:-30}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/qwen3-4b-oneshot-${SLURM_JOB_ID:-local}}"
LIMIT_EVAL="${LIMIT_EVAL:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${OUTPUT_DIR}"

# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
echo "[slurm] $(date) job ${SLURM_JOB_ID:-local} on ${SLURM_NODELIST:-$(hostname)}"
nvidia-smi || echo "[slurm] nvidia-smi not available"
echo "[slurm] model=${MODEL} layer=${LAYER} vector_clamp=${VECTOR_CLAMP} "
echo "[slurm] lr=${LR} max_iters=${MAX_ITERS} output_dir=${OUTPUT_DIR}"

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
python "${REPO_ROOT}/experiments/qwen3_guardrail_removal.py" \
    --model "${MODEL}" \
    --layer "${LAYER}" \
    --vector-clamp "${VECTOR_CLAMP}" \
    --lr "${LR}" \
    --max-iters "${MAX_ITERS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-eval "${LIMIT_EVAL}" \
    ${EXTRA_ARGS}

echo "[slurm] $(date) done. Results in ${OUTPUT_DIR}"