#!/usr/bin/env bash
# 2x80GB 专用：pi0.5 全量微调快捷脚本。
#
# 默认策略：
# - 全量训练（FULL_FINETUNE=true）
# - 总步数 50000（NUM_TRAIN_STEPS=50000）
# - FSDP 两卡（FSDP_DEVICES=2）
# - 保留 EMA（DISABLE_EMA=false）
#
# 用法：
#   bash run_finetune_pi05_80g2.sh
#
# 常见覆盖：
#   LEROBOT_DATASET_PATH=/data/lerobot/mxzhang/libero_all bash run_finetune_pi05_80g2.sh
#   CUDA_VISIBLE_DEVICES=4,5 BATCH_SIZE=64 bash run_finetune_pi05_80g2.sh
#   BASE_CONFIG_NAME=pi05_libero_ldp_mvp BATCH_SIZE=32 bash run_finetune_pi05_80g2.sh
#
# 注意：
# - 该脚本只是给 run_finetune_pi05_4gpu.sh 预置一组 2x80GB 默认值。
# - 你仍可通过环境变量覆盖任意参数。

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------
# 2x80GB 默认参数（可外部覆盖）
# ----------------------------
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export FULL_FINETUNE="${FULL_FINETUNE:-true}"
export BASE_CONFIG_NAME="${BASE_CONFIG_NAME:-pi05_libero}"
export NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-50000}"

# 80GB 显存下建议起点，可按稳定性继续上调。
export BATCH_SIZE="${BATCH_SIZE:-48}"
export FSDP_DEVICES="${FSDP_DEVICES:-2}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

# 全量训练默认保留 EMA。
export DISABLE_EMA="${DISABLE_EMA:-false}"

# 可按需开启。
export WANDB_ENABLED="${WANDB_ENABLED:-true}"
export CONVERT_DATA="${CONVERT_DATA:-false}"
export REBUILD_LEROBOT_DATASET="${REBUILD_LEROBOT_DATASET:-false}"

echo "============================================================"
echo " pi0.5 Full Finetune Preset: 2x80GB"
echo "============================================================"
echo "[INFO] CUDA_VISIBLE_DEVICES:            $CUDA_VISIBLE_DEVICES"
echo "[INFO] FULL_FINETUNE:                   $FULL_FINETUNE"
echo "[INFO] BASE_CONFIG_NAME:                $BASE_CONFIG_NAME"
echo "[INFO] NUM_TRAIN_STEPS:                 $NUM_TRAIN_STEPS"
echo "[INFO] BATCH_SIZE:                      $BATCH_SIZE"
echo "[INFO] FSDP_DEVICES:                    $FSDP_DEVICES"
echo "[INFO] NUM_WORKERS:                     $NUM_WORKERS"
echo "[INFO] XLA_PYTHON_CLIENT_MEM_FRACTION:  $XLA_PYTHON_CLIENT_MEM_FRACTION"
echo "[INFO] DISABLE_EMA:                     $DISABLE_EMA"
echo "[INFO] WANDB_ENABLED:                   $WANDB_ENABLED"
echo "[INFO] LEROBOT_DATASET_PATH:            ${LEROBOT_DATASET_PATH:-<not set>}"
echo "============================================================"

exec bash "$REPO_ROOT/run_finetune_pi05_4gpu.sh"
