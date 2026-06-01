#!/usr/bin/env bash
# Legacy wrapper: delegates to the finetune script (default GPUs: 1,4).
#
# Detached tmux (survives terminal close):
#   bash run_finetune_pi05_libero_goal_modified_bg.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,4}"
export EXP_NAME="${EXP_NAME:-pi05_libero_goal_modified}"
export ALIAS_NAME="${ALIAS_NAME:-pi05_libero_goal_modified}"
# BATCH_SIZE and BASE_CONFIG_NAME are set by run_finetune_pi05_4gpu.sh (LoRA default on 2 GPUs).

exec bash "$REPO_ROOT/run_finetune_pi05_4gpu.sh"
