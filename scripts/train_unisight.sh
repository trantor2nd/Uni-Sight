#!/usr/bin/env bash
set -euo pipefail

# End-to-end joint Uni-Sight training script
# Usage:
#   bash scripts/train_unisight.sh [CONFIG_NAME] [GPU_ID] [DATA_PATH]
# Example (smoke test on synthetic data):
#   bash scripts/train_unisight.sh unisight_smoke 0
# Example (real mobile manipulation dataset):
#   bash scripts/train_unisight.sh unisight 0 ./data/UniSight_data

CONFIG_NAME="${1:-unisight_smoke}"
GPU_ID="${2:-0}"
DATA_PATH="${3:-}"
RUN_DIR="${RUN_DIR:-outputs/${CONFIG_NAME}}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

EXTRA_ARGS=()
if [[ -n "${DATA_PATH}" ]]; then
  EXTRA_ARGS+=("task.dataset.data_path=${DATA_PATH}")
fi

python train.py \
  --config-name="${CONFIG_NAME}" \
  hydra.run.dir="${RUN_DIR}" \
  training.device="cuda:0" \
  "${EXTRA_ARGS[@]}"
