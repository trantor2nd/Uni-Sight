#!/usr/bin/env bash
set -euo pipefail

# Two-stage Uni-Sight training script (Section 4.3.2):
#   Stage 1: Train multi-domain encoders + fusion adapter + base diffusion U-Net u_theta
#   Stage 2: Freeze u_theta and train LiDAR PyramidCNN + Transformer Decoder g(f_L, f_u, t)
#
# Usage:
#   bash scripts/train_two_stage.sh [TASK] [GPU_ID] [DATA_PATH]

TASK="${1:-synthetic_demo}"
GPU_ID="${2:-0}"
DATA_PATH="${3:-}"
OUT_ROOT="${OUT_ROOT:-outputs/two_stage_${TASK}}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

EXTRA_ARGS=()
if [[ -n "${DATA_PATH}" ]]; then
  EXTRA_ARGS+=("task.dataset.data_path=${DATA_PATH}")
fi

echo "[Stage 1] Training base Uni-Sight diffusion U-Net..."
python train.py \
  --config-name=unisight_stage1_base \
  task="${TASK}" \
  hydra.run.dir="${OUT_ROOT}/stage1_base" \
  training.device="cuda:0" \
  "${EXTRA_ARGS[@]}"

STAGE1_CKPT="${OUT_ROOT}/stage1_base/checkpoints/latest.ckpt"

echo "[Stage 2] Freezing base U-Net and training LiDAR-guided constraint decoder g(f_L, f_u, t)..."
python train.py \
  --config-name=unisight_stage2_lidar \
  task="${TASK}" \
  hydra.run.dir="${OUT_ROOT}/stage2_lidar" \
  training.device="cuda:0" \
  training.pretrained_base_ckpt="${STAGE1_CKPT}" \
  "${EXTRA_ARGS[@]}"
