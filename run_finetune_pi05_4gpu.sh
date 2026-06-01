#!/usr/bin/env bash
# One-click pi0.5 LIBERO finetuning on 2 GPUs (1,4).
#
# Default (2 GPUs): LoRA fine-tuning (pi05_libero_lora) — fits 24GB 4090s.
# Full fine-tuning needs 4+ GPUs; set FULL_FINETUNE=true to force (may OOM on 2 GPUs).
#
# Usage:
#   bash run_finetune_pi05_4gpu.sh
#
# Optional overrides:
#   FULL_FINETUNE=true bash run_finetune_pi05_4gpu.sh   # full finetune (needs 4 GPUs)
#   CUDA_VISIBLE_DEVICES=0,1,3,4 FULL_FINETUNE=true bash run_finetune_pi05_4gpu.sh
#   EXP_NAME=my_run WANDB_ENABLED=true bash run_finetune_pi05_4gpu.sh
#   LEROBOT_DATASET_PATH=/data/lerobot/mxzhang/libero_all FULL_FINETUNE=true bash run_finetune_pi05_4gpu.sh
#   NUM_TRAIN_STEPS=50000 FULL_FINETUNE=true bash run_finetune_pi05_4gpu.sh
#   CONVERT_DATA=true bash run_finetune_pi05_4gpu.sh
#   BATCH_SIZE=8 bash run_finetune_pi05_4gpu.sh
#
# Memory: full pi0.5 finetune needs XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 (see README).
# OOM at init_train_state is unrelated to batch size; 0.6 is too tight on 24GB GPUs.

set -euo pipefail

# Ensure uv is available (conda env or ~/.local/bin).
if [[ -d "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/uv" ]]; then
  export PATH="${CONDA_PREFIX}/bin:$PATH"
elif [[ -x "/home/mxzhang/miniconda3/envs/openpi_env/bin/uv" ]]; then
  export PATH="/home/mxzhang/miniconda3/envs/openpi_env/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] uv not found in PATH. Activate openpi_env first:"
  echo "  source /home/mxzhang/miniconda3/envs/openpi_env/bin/activate"
  exit 1
fi

# ----------------------------
# GPU / JAX runtime
# ----------------------------
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,4}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

NUM_GPUS="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c . || true)"
export FSDP_DEVICES="${FSDP_DEVICES:-$NUM_GPUS}"

# 2-GPU 24GB: full pi0.5 finetune needs ~19 GiB/GPU (OOM). Default to LoRA.
FULL_FINETUNE="${FULL_FINETUNE:-false}"
if [[ "$FULL_FINETUNE" == "true" ]]; then
  BASE_CONFIG_NAME="${BASE_CONFIG_NAME:-pi05_libero}"
  BATCH_SIZE="${BATCH_SIZE:-16}"
  NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-50000}"
else
  BASE_CONFIG_NAME="${BASE_CONFIG_NAME:-pi05_libero_lora}"
  BATCH_SIZE="${BATCH_SIZE:-32}"
  NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-30000}"
fi

# Optional proxy (uncomment if needed)
# export ALL_PROXY="http://127.0.0.1:59527"
# export http_proxy="http://127.0.0.1:59527"
# export https_proxy="http://127.0.0.1:59527"
# export HF_ENDPOINT="https://hf-mirror.com"

# ----------------------------
# Paths
# ----------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DATA_DIR="${RAW_DATA_DIR:-/data2/mxzhang/workspace/workspace2/datasets}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-$REPO_ROOT/openpi-assets/checkpoints/pi05_libero}"
CHECKPOINT_BASE_DIR="${CHECKPOINT_BASE_DIR:-$REPO_ROOT/openpi-assets/checkpoints}"
ASSETS_BASE_DIR="${ASSETS_BASE_DIR:-$REPO_ROOT/openpi-assets/assets}"
LEROBOT_HOME="${LEROBOT_HOME:-$REPO_ROOT/openpi-assets/lerobot}"
LEROBOT_REPO_ID="${LEROBOT_REPO_ID:-mxzhang/libero_goal_modified}"
LEROBOT_DATASET_PATH="${LEROBOT_DATASET_PATH:-}"

if [[ -n "$LEROBOT_DATASET_PATH" ]]; then
  if [[ "$LEROBOT_DATASET_PATH" != /* ]]; then
    LEROBOT_DATASET_PATH="$REPO_ROOT/$LEROBOT_DATASET_PATH"
  fi
  LEROBOT_DATASET_PATH="$(python3 -c "import pathlib; print(pathlib.Path('$LEROBOT_DATASET_PATH').resolve())")"
  if [[ ! -d "$LEROBOT_DATASET_PATH" ]]; then
    echo "[ERROR] LEROBOT_DATASET_PATH does not exist: $LEROBOT_DATASET_PATH"
    exit 1
  fi

  if [[ "$LEROBOT_DATASET_PATH" == "$LEROBOT_HOME/"* ]]; then
    LEROBOT_REPO_ID="${LEROBOT_DATASET_PATH#$LEROBOT_HOME/}"
  else
    # Fallback: infer [home]/[org]/[dataset] from the last two path parts.
    LEROBOT_HOME="$(dirname "$(dirname "$LEROBOT_DATASET_PATH")")"
    LEROBOT_REPO_ID="$(basename "$(dirname "$LEROBOT_DATASET_PATH")")/$(basename "$LEROBOT_DATASET_PATH")"
  fi
fi
export HF_LEROBOT_HOME="$LEROBOT_HOME"
LEROBOT_DATASET_DIR="$LEROBOT_HOME/$LEROBOT_REPO_ID"

# Training config
EXP_NAME="${EXP_NAME:-pi05_libero_2gpu_$(date +%Y%m%d_%H%M%S)}"
ALIAS_NAME="${ALIAS_NAME:-pi05_libero_goal_modified}"
DISABLE_EMA="${DISABLE_EMA:-true}"
NUM_WORKERS="${NUM_WORKERS:-0}"
WANDB_ENABLED="${WANDB_ENABLED:-false}"
CONVERT_DATA="${CONVERT_DATA:-false}"
REBUILD_LEROBOT_DATASET="${REBUILD_LEROBOT_DATASET:-false}"

cd "$REPO_ROOT"

_is_lerobot_complete() {
  [[ -f "$LEROBOT_DATASET_DIR/meta/tasks.jsonl" ]] || return 1
  [[ -f "$LEROBOT_DATASET_DIR/meta/info.json" ]] || return 1
  local episodes
  episodes="$(python3 -c "import json; print(json.load(open('$LEROBOT_DATASET_DIR/meta/info.json')).get('total_episodes', 0))" 2>/dev/null || echo 0)"
  [[ "$episodes" -gt 0 ]]
}

_lerobot_dataset_stats() {
  python3 -c "
import json
info = json.load(open('$LEROBOT_DATASET_DIR/meta/info.json'))
print(f\"episodes={info.get('total_episodes', 0)}, frames={info.get('total_frames', 0)}, tasks={info.get('total_tasks', 0)}\")
" 2>/dev/null || echo "unknown"
}

SKIP_DATA_CONVERSION=true
if [[ "${CONVERT_DATA}" == "true" || "${REBUILD_LEROBOT_DATASET}" == "true" ]]; then
  SKIP_DATA_CONVERSION=false
fi

if [[ "$FULL_FINETUNE" == "true" && "$NUM_GPUS" -le 2 ]]; then
  echo "[WARN] FULL_FINETUNE on $NUM_GPUS GPU(s) likely OOM on 24GB cards (~19 GiB/GPU with 2-way FSDP)."
  echo "[WARN] Prefer LoRA (default) or use 4 GPUs: CUDA_VISIBLE_DEVICES=0,1,3,4 FULL_FINETUNE=true ..."
fi

echo "============================================================"
echo " openpi pi0.5 LIBERO Finetuning (2-GPU: 1,4)"
echo "============================================================"
echo "[INFO] Repo root:                  $REPO_ROOT"
echo "[INFO] CUDA_VISIBLE_DEVICES:       $CUDA_VISIBLE_DEVICES"
echo "[INFO] Visible GPU count:          $NUM_GPUS"
echo "[INFO] FSDP devices:               $FSDP_DEVICES"
echo "[INFO] FULL_FINETUNE:              $FULL_FINETUNE"
echo "[INFO] XLA_PYTHON_CLIENT_MEM_FRACTION: $XLA_PYTHON_CLIENT_MEM_FRACTION"
echo "[INFO] PRETRAINED_CKPT:            $PRETRAINED_CKPT"
echo "[INFO] LeRobot dataset:            $LEROBOT_DATASET_DIR"
echo "[INFO] BASE_CONFIG_NAME:           $BASE_CONFIG_NAME"
echo "[INFO] EXP_NAME:                   $EXP_NAME"
echo "[INFO] BATCH_SIZE:                 $BATCH_SIZE"
echo "[INFO] NUM_TRAIN_STEPS:            $NUM_TRAIN_STEPS"
echo "[INFO] DISABLE_EMA:                $DISABLE_EMA"
echo "[INFO] NUM_WORKERS:                $NUM_WORKERS"
echo "[INFO] WANDB_ENABLED:              $WANDB_ENABLED"
echo "[INFO] SKIP_DATA_CONVERSION:       $SKIP_DATA_CONVERSION"
echo "============================================================"

if [[ ! -d "$PRETRAINED_CKPT/params" ]]; then
  echo "[ERROR] Pretrained checkpoint not found: $PRETRAINED_CKPT/params"
  echo "[HINT]  Download pi05_libero first, or set PRETRAINED_CKPT."
  exit 1
fi

if [[ "$SKIP_DATA_CONVERSION" == "true" ]]; then
  if ! _is_lerobot_complete; then
    echo "[ERROR] Pre-converted LeRobot dataset not found or incomplete:"
    echo "        $LEROBOT_DATASET_DIR"
    echo "[HINT]  Run with CONVERT_DATA=true to convert from local TFDS:"
    echo "        CONVERT_DATA=true bash run_finetune_pi05_4gpu.sh"
    exit 1
  fi
  echo "[INFO] Using pre-converted dataset ($(_lerobot_dataset_stats))"
else
  if ! uv run python -c "import tensorflow" >/dev/null 2>&1; then
    echo "[INFO] tensorflow not found, installing tensorflow-cpu..."
    uv pip install "tensorflow-cpu==2.15.0"
  fi
  if [[ ! -d "$RAW_DATA_DIR/libero_goal_no_noops" ]]; then
    echo "[ERROR] Raw TFDS dataset not found: $RAW_DATA_DIR/libero_goal_no_noops"
    exit 1
  fi
  echo "[INFO] Will convert TFDS -> LeRobot before training."
fi

if [[ "$BATCH_SIZE" -lt "$NUM_GPUS" ]] || (( BATCH_SIZE % NUM_GPUS != 0 )); then
  ADJUSTED_BATCH_SIZE=$(( (BATCH_SIZE / NUM_GPUS) * NUM_GPUS ))
  if [[ "$ADJUSTED_BATCH_SIZE" -le 0 ]]; then
    echo "[ERROR] BATCH_SIZE=$BATCH_SIZE is too small for $NUM_GPUS GPUs."
    exit 1
  fi
  echo "[WARN] Adjusting BATCH_SIZE from $BATCH_SIZE to $ADJUSTED_BATCH_SIZE (must be divisible by $NUM_GPUS)."
  BATCH_SIZE="$ADJUSTED_BATCH_SIZE"
fi

WANDB_FLAG="--args.no-wandb-enabled"
if [[ "${WANDB_ENABLED}" == "true" ]]; then
  WANDB_FLAG="--args.wandb-enabled"
fi

SKIP_CONVERT_FLAG="--args.skip-data-conversion"
REBUILD_FLAG=""
RAW_ARGS=()
if [[ "${REBUILD_LEROBOT_DATASET}" == "true" || "${CONVERT_DATA}" == "true" ]]; then
  SKIP_CONVERT_FLAG=""
  RAW_ARGS=(--args.raw-data-dir "$RAW_DATA_DIR" --args.raw-dataset-name "libero_goal_no_noops")
  if [[ "${REBUILD_LEROBOT_DATASET}" == "true" ]]; then
    REBUILD_FLAG="--args.rebuild-lerobot-dataset"
  fi
fi

EMA_FLAG=""
if [[ "${DISABLE_EMA}" == "true" ]]; then
  EMA_FLAG="--args.disable-ema"
fi

uv run python scripts/finetune_pi05_libero_goal_modified.py \
  --args.lerobot-home "$LEROBOT_HOME" \
  --args.lerobot-repo-id "$LEROBOT_REPO_ID" \
  --args.pretrained-checkpoint-dir "$PRETRAINED_CKPT" \
  --args.base-config-name "$BASE_CONFIG_NAME" \
  --args.exp-name "$EXP_NAME" \
  --args.checkpoint-base-dir "$CHECKPOINT_BASE_DIR" \
  --args.assets-base-dir "$ASSETS_BASE_DIR" \
  --args.sibling-alias-name "$ALIAS_NAME" \
  --args.batch-size "$BATCH_SIZE" \
  --args.num-train-steps "$NUM_TRAIN_STEPS" \
  --args.fsdp-devices "$FSDP_DEVICES" \
  --args.num-workers "$NUM_WORKERS" \
  --args.overwrite \
  $WANDB_FLAG \
  $EMA_FLAG \
  $SKIP_CONVERT_FLAG \
  $REBUILD_FLAG \
  "${RAW_ARGS[@]}" \
  --args.xla-mem-fraction "$XLA_PYTHON_CLIENT_MEM_FRACTION" \
  --args.cuda-visible-devices "$CUDA_VISIBLE_DEVICES"

echo ""
echo "[DONE] Finetune completed."
echo "[DONE] Run dir: $CHECKPOINT_BASE_DIR/$BASE_CONFIG_NAME/$EXP_NAME"
echo "[DONE] Alias:   $CHECKPOINT_BASE_DIR/$ALIAS_NAME"
echo ""
echo "To serve the trained policy (example, step 20000):"
echo "  uv run scripts/serve_policy.py policy:checkpoint \\"
echo "    --policy.config=$BASE_CONFIG_NAME \\"
echo "    --policy.dir=$CHECKPOINT_BASE_DIR/$BASE_CONFIG_NAME/$EXP_NAME/20000"
