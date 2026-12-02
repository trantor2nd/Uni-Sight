#!/usr/bin/env bash
set -euo pipefail

# Uni-Sight LiDAR-guided DDIM inference & benchmark script
# Usage:
#   bash scripts/eval_unisight.sh [CONFIG_NAME] [CHECKPOINT_PATH] [GPU_ID]

CONFIG_NAME="${1:-unisight_smoke}"
CKPT_PATH="${2:-outputs/unisight_smoke/checkpoints/latest.ckpt}"
GPU_ID="${3:-0}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

python eval.py \
  --config-name="${CONFIG_NAME}" \
  training.device="cuda:0" \
  +checkpoint_path="${CKPT_PATH}"
