#!/usr/bin/env bash
# Parallel LIBERO eval: one checkpoint per GPU, then merge success-rate table.
#
# Default: steps 20000/25000/29999 on GPUs 0/1/4, ports 8765/8766/8767.
#
# Usage:
#   bash run_libero_eval_compare_parallel.sh
#
# Custom GPUs / steps:
#   EVAL_STEPS=20000,25000,29999 GPUS=0,1,4 PORTS=8765,8766,8767 \
#   bash run_libero_eval_compare_parallel.sh
#
# Quick smoke test:
#   NUM_TRIALS_PER_TASK=5 bash run_libero_eval_compare_parallel.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Ensure uv is available (same as run_libero_eval_compare.sh).
if [[ -d "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/uv" ]]; then
  export PATH="${CONDA_PREFIX}/bin:$PATH"
elif [[ -x "/home/mxzhang/miniconda3/envs/openpi_env/bin/uv" ]]; then
  export PATH="/home/mxzhang/miniconda3/envs/openpi_env/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] uv not found. Activate openpi_env first."
  exit 1
fi

# ----------------------------
# Config (override via env)
# ----------------------------
POLICY_CONFIG="${POLICY_CONFIG:-pi05_libero_lora}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$REPO_ROOT/openpi-assets/checkpoints/pi05_libero_lora/my_lora_0529}"
EVAL_STEPS="${EVAL_STEPS:-20000,25000,29999}"
GPUS="${GPUS:-0,1,4}"
PORTS="${PORTS:-8765,8766,8767}"
TASK_SUITE="${TASK_SUITE:-libero_goal}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SEED="${SEED:-7}"
SERVER_XLA_MEM="${SERVER_XLA_MEM:-0.4}"
MUJOCO_GL="${MUJOCO_GL:-egl}"
LIBERO_VENV="${LIBERO_VENV:-$REPO_ROOT/examples/libero/.venv}"
SETUP_LIBERO_VENV="${SETUP_LIBERO_VENV:-false}"

TS="$(date +%Y%m%d_%H%M%S)_$$"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/logs/libero_eval_compare_parallel_${TS}}"
SUMMARY_FILE="$RESULTS_DIR/summary.txt"
COMPARE_SCRIPT="$REPO_ROOT/run_libero_eval_compare.sh"

IFS=',' read -r -a STEPS_ARRAY <<< "$EVAL_STEPS"
IFS=',' read -r -a GPUS_ARRAY <<< "$GPUS"
IFS=',' read -r -a PORTS_ARRAY <<< "$PORTS"

_log() { echo "[INFO] $*" >&2; }
_err() { echo "[ERROR] $*" >&2; }

_trim() {
  echo "$1" | xargs
}

_ensure_libero_venv_once() {
  if [[ -x "$LIBERO_VENV/bin/python" ]]; then
    return 0
  fi
  if [[ "$SETUP_LIBERO_VENV" != "true" ]]; then
    _err "LIBERO venv not found: $LIBERO_VENV"
    echo "[HINT] SETUP_LIBERO_VENV=true bash run_libero_eval_compare_parallel.sh"
    exit 1
  fi
  _log "Setting up LIBERO venv (once, before parallel workers)..."
  SETUP_LIBERO_VENV=true CHECKPOINT_DIR="$CHECKPOINT_DIR" EVAL_STEPS="${STEPS_ARRAY[0]}" \
    bash "$COMPARE_SCRIPT"
}

_validate_inputs() {
  local n_steps=${#STEPS_ARRAY[@]}
  local n_gpus=${#GPUS_ARRAY[@]}
  local n_ports=${#PORTS_ARRAY[@]}

  if [[ "$n_steps" -lt 1 ]]; then
    _err "EVAL_STEPS is empty."
    exit 1
  fi
  if [[ "$n_steps" -ne "$n_gpus" || "$n_steps" -ne "$n_ports" ]]; then
    _err "EVAL_STEPS, GPUS, and PORTS must have the same number of comma-separated entries."
    echo "       EVAL_STEPS ($n_steps): $EVAL_STEPS"
    echo "       GPUS      ($n_gpus): $GPUS"
    echo "       PORTS     ($n_ports): $PORTS"
    exit 1
  fi

  if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    _err "Checkpoint directory not found: $CHECKPOINT_DIR"
    exit 1
  fi

  if [[ ! -x "$COMPARE_SCRIPT" && ! -f "$COMPARE_SCRIPT" ]]; then
    _err "Missing script: $COMPARE_SCRIPT"
    exit 1
  fi

  local i step gpu port ckpt
  for i in "${!STEPS_ARRAY[@]}"; do
    step="$(_trim "${STEPS_ARRAY[$i]}")"
    gpu="$(_trim "${GPUS_ARRAY[$i]}")"
    port="$(_trim "${PORTS_ARRAY[$i]}")"
    STEPS_ARRAY[$i]="$step"
    GPUS_ARRAY[$i]="$gpu"
    PORTS_ARRAY[$i]="$port"
    ckpt="$CHECKPOINT_DIR/$step"
    if [[ ! -d "$ckpt" ]]; then
      _err "Checkpoint not found: $ckpt"
      exit 1
    fi
  done
}

_launch_worker() {
  local step="$1"
  local gpu="$2"
  local port="$3"
  local worker_dir="$RESULTS_DIR/worker_${step}"
  local launcher_log="$worker_dir/launcher.log"

  mkdir -p "$worker_dir"
  _log "Launch worker: step=$step GPU=$gpu PORT=$port -> $worker_dir"

  # Must not capture this function via $() — background jobs started in a
  # command-substitution subshell are reparented and cannot be waited on.
  (
    export CHECKPOINT_DIR="$CHECKPOINT_DIR"
    export POLICY_CONFIG="$POLICY_CONFIG"
    export EVAL_STEPS="$step"
    export SERVER_GPU="$gpu"
    export PORT="$port"
    export TASK_SUITE="$TASK_SUITE"
    export NUM_TRIALS_PER_TASK="$NUM_TRIALS_PER_TASK"
    export SEED="$SEED"
    export SERVER_XLA_MEM="$SERVER_XLA_MEM"
    export MUJOCO_GL="$MUJOCO_GL"
    export LIBERO_VENV="$LIBERO_VENV"
    export RESULTS_DIR="$worker_dir"
    bash "$COMPARE_SCRIPT"
  ) >"$launcher_log" 2>&1 &
  LAST_WORKER_PID=$!
}

_parse_worker_result() {
  local step="$1"
  local worker_dir="$RESULTS_DIR/worker_${step}"
  local eval_log="$worker_dir/eval_${step}.log"
  local rate episodes

  if [[ ! -f "$eval_log" ]]; then
    _err "Missing eval log for step=$step: $eval_log"
    return 1
  fi

  rate="$(grep -F "Total success rate:" "$eval_log" | tail -1 | awk '{print $NF}')"
  episodes="$(grep -F "Total episodes:" "$eval_log" | tail -1 | awk '{print $NF}')"
  if [[ -z "$rate" || -z "$episodes" ]]; then
    _err "Could not parse results for step=$step from $eval_log"
    return 1
  fi

  WORKER_RATE[$step]="$rate"
  WORKER_EPISODES[$step]="$episodes"
  WORKER_GPU[$step]="${WORKER_GPU_LAUNCH[$step]}"
  WORKER_PORT[$step]="${WORKER_PORT_LAUNCH[$step]}"
}

_print_merged_summary() {
  local best_step="" best_rate="-1"
  local step rate pct gpu port

  mkdir -p "$RESULTS_DIR"
  {
    echo "LIBERO Parallel Eval Comparison Summary"
    echo "======================================="
    echo "Time:            $(date -Iseconds)"
    echo "Task suite:      $TASK_SUITE"
    echo "Policy config:   $POLICY_CONFIG"
    echo "Checkpoint dir:  $CHECKPOINT_DIR"
    echo "Trials / task:   $NUM_TRIALS_PER_TASK"
    echo "Seed:            $SEED"
    echo "GPUs:            ${GPUS_ARRAY[*]}"
    echo "Ports:           ${PORTS_ARRAY[*]}"
    echo ""
    printf "%-10s %-14s %-10s %-8s %-8s\n" "Step" "Success Rate" "Episodes" "GPU" "Port"
    printf "%-10s %-14s %-10s %-8s %-8s\n" "----" "------------" "--------" "----" "----"
  } | tee "$SUMMARY_FILE"

  for step in "${STEPS_ARRAY[@]}"; do
    rate="${WORKER_RATE[$step]:-}"
    episodes="${WORKER_EPISODES[$step]:-}"
    gpu="${WORKER_GPU[$step]:-${WORKER_GPU_LAUNCH[$step]:-}}"
    port="${WORKER_PORT[$step]:-${WORKER_PORT_LAUNCH[$step]:-}}"
    if [[ -z "$rate" || -z "$episodes" ]]; then
      printf "%-10s %-14s %-10s %-8s %-8s\n" "$step" "FAILED" "-" "$gpu" "$port" | tee -a "$SUMMARY_FILE"
      continue
    fi
    pct="$(python3 -c "print(f'{float('$rate') * 100:.2f}%')")"
    printf "%-10s %-14s %-10s %-8s %-8s\n" "$step" "$pct" "$episodes" "$gpu" "$port" | tee -a "$SUMMARY_FILE"

    if python3 -c "import sys; sys.exit(0 if float('$rate') > float('$best_rate') else 1)"; then
      best_rate="$rate"
      best_step="$step"
    fi
  done

  if [[ -z "$best_step" ]]; then
    {
      echo ""
      echo "No successful worker results to recommend."
    } | tee -a "$SUMMARY_FILE"
    echo ""
    _log "Merged summary saved to: $SUMMARY_FILE"
    return
  fi

  gpu="${WORKER_GPU[$best_step]:-${WORKER_GPU_LAUNCH[$best_step]}}"
  port="${WORKER_PORT[$best_step]:-${WORKER_PORT_LAUNCH[$best_step]}}"
  {
    echo ""
    echo "Recommended for deployment: step $best_step ($(python3 -c "print(f'{float('$best_rate') * 100:.2f}%')") success rate)"
    echo ""
    echo "Serve command:"
    echo "  CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_MEM_FRACTION=$SERVER_XLA_MEM \\"
    echo "  uv run scripts/serve_policy.py --port=$port policy:checkpoint \\"
    echo "    --policy.config=$POLICY_CONFIG \\"
    echo "    --policy.dir=$CHECKPOINT_DIR/$best_step"
    echo ""
    echo "Worker artifacts:"
    for step in "${STEPS_ARRAY[@]}"; do
      echo "  step $step -> $RESULTS_DIR/worker_${step}"
    done
  } | tee -a "$SUMMARY_FILE"

  echo ""
  _log "Merged summary saved to: $SUMMARY_FILE"
}

# ----------------------------
# Main
# ----------------------------
echo "============================================================"
echo " LIBERO Eval Compare (parallel, one checkpoint per GPU)"
echo "============================================================"
_log "Repo:            $REPO_ROOT"
_log "Checkpoint dir:  $CHECKPOINT_DIR"
_log "Steps:           ${STEPS_ARRAY[*]}"
_log "GPUs:            ${GPUS_ARRAY[*]}"
_log "Ports:           ${PORTS_ARRAY[*]}"
_log "Task suite:      $TASK_SUITE"
_log "Trials / task:   $NUM_TRIALS_PER_TASK"
_log "Results dir:     $RESULTS_DIR"
echo "============================================================"

_validate_inputs
_ensure_libero_venv_once
mkdir -p "$RESULTS_DIR"

declare -A WORKER_RATE
declare -A WORKER_EPISODES
declare -A WORKER_GPU
declare -A WORKER_PORT
declare -A WORKER_GPU_LAUNCH
declare -A WORKER_PORT_LAUNCH

PIDS=()
FAILED=0
LAST_WORKER_PID=""

for i in "${!STEPS_ARRAY[@]}"; do
  step="${STEPS_ARRAY[$i]}"
  gpu="${GPUS_ARRAY[$i]}"
  port="${PORTS_ARRAY[$i]}"
  WORKER_GPU_LAUNCH[$step]="$gpu"
  WORKER_PORT_LAUNCH[$step]="$port"
  _launch_worker "$step" "$gpu" "$port"
  PIDS+=("$LAST_WORKER_PID")
  _log "Worker started: step=$step pid=$LAST_WORKER_PID"
done

echo ""
_log "Waiting for ${#PIDS[@]} workers to finish..."

for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  step="${STEPS_ARRAY[$i]}"
  if wait "$pid"; then
    _log "Worker finished OK: step=$step pid=$pid"
  else
    _err "Worker failed: step=$step pid=$pid (see $RESULTS_DIR/worker_${step}/launcher.log)"
    FAILED=1
  fi
done

echo ""
for step in "${STEPS_ARRAY[@]}"; do
  if ! _parse_worker_result "$step"; then
    FAILED=1
  fi
done

_print_merged_summary

if [[ "$FAILED" -ne 0 ]]; then
  _err "One or more workers failed."
  exit 1
fi
