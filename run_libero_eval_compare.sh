#!/usr/bin/env bash
# One-click LIBERO eval: start policy server → eval checkpoints → print success-rate table.
#
# Default: compare steps 20000 vs 29999 on libero_goal for my_lora_0529 (LoRA).
#
# Usage:
#   bash run_libero_eval_compare.sh
#
# Quick smoke test (5 trials/task, ~10x faster):
#   NUM_TRIALS_PER_TASK=5 bash run_libero_eval_compare.sh
#
# Custom checkpoint / steps:
#   CHECKPOINT_DIR=openpi-assets/checkpoints/pi05_libero_lora/my_lora_0529 \
#   EVAL_STEPS=20000,25000,29999 bash run_libero_eval_compare.sh
#
# First-time LIBERO env setup (slow, once):
#   SETUP_LIBERO_VENV=true bash run_libero_eval_compare.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Ensure uv is available.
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
EVAL_STEPS="${EVAL_STEPS:-20000,29999}"
TASK_SUITE="${TASK_SUITE:-libero_goal}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SEED="${SEED:-7}"
PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"

SERVER_GPU="${SERVER_GPU:-1}"
SERVER_XLA_MEM="${SERVER_XLA_MEM:-0.4}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-600}"
MUJOCO_GL="${MUJOCO_GL:-egl}"

LIBERO_VENV="${LIBERO_VENV:-$REPO_ROOT/examples/libero/.venv}"
SETUP_LIBERO_VENV="${SETUP_LIBERO_VENV:-false}"

TS="$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/logs/libero_eval_compare_${TS}}"
SUMMARY_FILE="$RESULTS_DIR/summary.txt"

SERVER_PID=""
IFS=',' read -r -a STEPS_ARRAY <<< "$EVAL_STEPS"

declare -A STEP_SUCCESS_RATE
declare -A STEP_EPISODES
declare -A STEP_EVAL_LOG

# ----------------------------
# Helpers
# ----------------------------
_log() { echo "[INFO] $*"; }
_warn() { echo "[WARN] $*" >&2; }
_err() { echo "[ERROR] $*" >&2; }

_cleanup_server() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    _log "Stopping policy server (pid=$SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  pkill -f "scripts/serve_policy.py.*--port=$PORT" 2>/dev/null || true
  SERVER_PID=""
  for _ in $(seq 1 30); do
    if ! _port_is_open; then
      return 0
    fi
    sleep 1
  done
  _warn "Port $PORT still appears in use after stopping server."
}

trap _cleanup_server EXIT INT TERM

_port_is_open() {
  python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('$HOST', $PORT)); s.close()" 2>/dev/null
}

_ensure_port_free() {
  if _port_is_open; then
    _err "Port $HOST:$PORT is already in use (likely not our policy server)."
    echo "[HINT] Port 8000 is often occupied by other services. Default is now 8765."
    echo "[HINT] Pick a free port: PORT=8766 bash run_libero_eval_compare.sh"
    echo "[HINT] Check occupant: ss -tlnp | grep ':$PORT'"
    exit 1
  fi
}

_wait_for_websocket_server() {
  local server_log="$1"
  local server_pid="${2:-}"
  _log "Waiting for WebSocket server ws://$HOST:$PORT (timeout ${SERVER_READY_TIMEOUT}s; loading checkpoint can take minutes)..."
  uv run python - "$HOST" "$PORT" "$SERVER_READY_TIMEOUT" "$server_log" "$server_pid" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
port = int(sys.argv[2])
timeout = int(sys.argv[3])
server_log = sys.argv[4]
server_pid = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else ""

def port_open() -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False

def server_process_alive() -> bool:
    if not server_pid:
        return True
    try:
        import os

        os.kill(int(server_pid), 0)
        return True
    except OSError:
        return False

def server_log_ready() -> bool:
    try:
        with open(server_log, encoding="utf-8", errors="ignore") as f:
            return "Creating server" in f.read()
    except FileNotFoundError:
        return False

def server_log_failed() -> str | None:
    try:
        with open(server_log, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except FileNotFoundError:
        return None
    for marker in ("Unrecognized options", "Traceback (most recent call last)", "[ERROR]"):
        if marker in text:
            return text
    return None

for i in range(timeout):
    if not server_process_alive():
        print("[ERROR] Policy server process exited before becoming ready.", file=sys.stderr)
        failed = server_log_failed()
        if failed:
            print(failed, file=sys.stderr)
        sys.exit(1)
    failed = server_log_failed()
    if failed and i > 3:
        print("[ERROR] Policy server failed during startup:", file=sys.stderr)
        print(failed, file=sys.stderr)
        sys.exit(1)
    if not port_open():
        time.sleep(1)
        continue
    if not server_log_ready():
        if i % 30 == 0:
            print("[INFO] Checkpoint still loading...", flush=True)
        time.sleep(1)
        continue
    try:
        import websockets.sync.client as ws

        conn = ws.connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
            open_timeout=5,
        )
        conn.close()
        print("[INFO] WebSocket policy server is ready.", flush=True)
        sys.exit(0)
    except Exception as exc:
        if i % 15 == 0:
            print(f"[INFO] WebSocket not ready yet: {exc!r}", flush=True)
        time.sleep(1)

print("[ERROR] Timed out waiting for WebSocket policy server.", file=sys.stderr)
failed = server_log_failed()
if failed:
    print(failed, file=sys.stderr)
sys.exit(1)
PY
}

_setup_libero_venv() {
  if [[ -x "$LIBERO_VENV/bin/python" ]]; then
    return 0
  fi
  if [[ "$SETUP_LIBERO_VENV" != "true" ]]; then
    _err "LIBERO venv not found: $LIBERO_VENV"
    echo "[HINT] Run once:"
    echo "  SETUP_LIBERO_VENV=true bash run_libero_eval_compare.sh"
    echo "Or manually:"
    echo "  uv venv --python 3.8 examples/libero/.venv"
    echo "  source examples/libero/.venv/bin/activate"
    echo "  uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \\"
    echo "    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match"
    echo "  uv pip install -e packages/openpi-client -e third_party/libero"
    exit 1
  fi

  _log "Setting up LIBERO venv (first time, may take several minutes)..."
  uv venv --python 3.8 "$LIBERO_VENV"
  # shellcheck disable=SC1091
  source "$LIBERO_VENV/bin/activate"
  uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
  uv pip install -e packages/openpi-client
  uv pip install -e third_party/libero
  deactivate 2>/dev/null || true
  _log "LIBERO venv ready: $LIBERO_VENV"
}

_ensure_libero_client_deps() {
  # openpi-client needs websockets>=11 (sync client). LIBERO venv stays on Python 3.8,
  # so do not require websockets>=14.1 (needs Python>=3.9). Port 8765 avoids the old 8000 conflict.
  # shellcheck disable=SC1091
  source "$LIBERO_VENV/bin/activate"
  if python -c "import websockets.sync.client" 2>/dev/null; then
    deactivate 2>/dev/null || true
    return 0
  fi
  _log "Installing websockets>=11.0 for openpi-client (Python 3.8 compatible)..."
  uv pip install "websockets>=11.0,<14"
  deactivate 2>/dev/null || true
}

_validate_checkpoint() {
  local step="$1"
  local ckpt_path="$CHECKPOINT_DIR/$step"
  if [[ ! -d "$ckpt_path" ]]; then
    _err "Checkpoint not found: $ckpt_path"
    exit 1
  fi
}

_start_server() {
  local step="$1"
  local server_log="$RESULTS_DIR/server_${step}.log"
  _validate_checkpoint "$step"

  _ensure_port_free
  _log "Starting server for step=$step (GPU=$SERVER_GPU, config=$POLICY_CONFIG, port=$PORT)..."
  CUDA_VISIBLE_DEVICES="$SERVER_GPU" \
  XLA_PYTHON_CLIENT_MEM_FRACTION="$SERVER_XLA_MEM" \
  uv run scripts/serve_policy.py \
    --port="$PORT" \
    policy:checkpoint \
    --policy.config="$POLICY_CONFIG" \
    --policy.dir="$CHECKPOINT_DIR/$step" \
    >"$server_log" 2>&1 &
  SERVER_PID=$!
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    _err "Failed to start policy server. See $server_log"
    exit 1
  fi
  _wait_for_websocket_server "$server_log" "$SERVER_PID"
}

_run_eval() {
  local step="$1"
  local video_dir="$RESULTS_DIR/videos_${step}"
  local eval_log="$RESULTS_DIR/eval_${step}.log"
  STEP_EVAL_LOG[$step]="$eval_log"

  _log "Running LIBERO eval: suite=$TASK_SUITE, step=$step, trials/task=$NUM_TRIALS_PER_TASK"
  mkdir -p "$video_dir"

  # shellcheck disable=SC1091
  source "$LIBERO_VENV/bin/activate"
  export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT/third_party/libero"
  export MUJOCO_GL="$MUJOCO_GL"

  set +e
  python "$REPO_ROOT/examples/libero/main.py" \
    --args.host "$HOST" \
    --args.port "$PORT" \
    --args.task-suite-name "$TASK_SUITE" \
    --args.num-trials-per-task "$NUM_TRIALS_PER_TASK" \
    --args.seed "$SEED" \
    --args.video-out-path "$video_dir" \
    2>&1 | tee "$eval_log"
  local eval_rc=${PIPESTATUS[0]}
  set -e
  deactivate 2>/dev/null || true

  if [[ "$eval_rc" -ne 0 ]]; then
    _err "Eval failed for step=$step (exit=$eval_rc). See $eval_log"
    if [[ "$MUJOCO_GL" == "egl" ]]; then
      _warn "Try: MUJOCO_GL=glx bash run_libero_eval_compare.sh"
    fi
    exit "$eval_rc"
  fi
}

_parse_eval_result() {
  local step="$1"
  local eval_log="${STEP_EVAL_LOG[$step]}"
  local rate episodes
  rate="$(grep -F "Total success rate:" "$eval_log" | tail -1 | awk '{print $NF}')"
  episodes="$(grep -F "Total episodes:" "$eval_log" | tail -1 | awk '{print $NF}')"
  if [[ -z "$rate" || -z "$episodes" ]]; then
    _err "Could not parse results from $eval_log"
    exit 1
  fi
  STEP_SUCCESS_RATE[$step]="$rate"
  STEP_EPISODES[$step]="$episodes"
}

_print_summary() {
  local best_step="" best_rate="-1"
  local step rate pct

  mkdir -p "$RESULTS_DIR"
  {
    echo "LIBERO Eval Comparison Summary"
    echo "=============================="
    echo "Time:            $(date -Iseconds)"
    echo "Task suite:      $TASK_SUITE"
    echo "Policy config:   $POLICY_CONFIG"
    echo "Checkpoint dir:  $CHECKPOINT_DIR"
    echo "Trials / task:   $NUM_TRIALS_PER_TASK"
    echo "Seed:            $SEED"
    echo ""
    printf "%-10s %-14s %-10s\n" "Step" "Success Rate" "Episodes"
    printf "%-10s %-14s %-10s\n" "----" "------------" "--------"
  } | tee "$SUMMARY_FILE"

  for step in "${STEPS_ARRAY[@]}"; do
    step="$(echo "$step" | xargs)"
    [[ -z "$step" ]] && continue
    rate="${STEP_SUCCESS_RATE[$step]}"
    episodes="${STEP_EPISODES[$step]}"
    pct="$(python3 -c "print(f'{float('$rate') * 100:.2f}%')")"
    printf "%-10s %-14s %-10s\n" "$step" "$pct" "$episodes" | tee -a "$SUMMARY_FILE"

    if python3 -c "import sys; sys.exit(0 if float('$rate') > float('$best_rate') else 1)"; then
      best_rate="$rate"
      best_step="$step"
    fi
  done

  {
    echo ""
    echo "Recommended for deployment: step $best_step (${best_rate} success rate)"
    echo ""
    echo "Serve command:"
    echo "  CUDA_VISIBLE_DEVICES=$SERVER_GPU XLA_PYTHON_CLIENT_MEM_FRACTION=$SERVER_XLA_MEM \\"
    echo "  uv run scripts/serve_policy.py --port=$PORT policy:checkpoint \\"
    echo "    --policy.config=$POLICY_CONFIG \\"
    echo "    --policy.dir=$CHECKPOINT_DIR/$best_step"
    echo ""
    echo "Artifacts:"
    echo "  $RESULTS_DIR"
  } | tee -a "$SUMMARY_FILE"

  echo ""
  _log "Summary saved to: $SUMMARY_FILE"
}

# ----------------------------
# Main
# ----------------------------
echo "============================================================"
echo " LIBERO Eval Compare (auto server + multi-checkpoint)"
echo "============================================================"
_log "Repo:            $REPO_ROOT"
_log "Checkpoint dir:  $CHECKPOINT_DIR"
_log "Steps:           ${STEPS_ARRAY[*]}"
_log "Task suite:      $TASK_SUITE"
_log "Trials / task:   $NUM_TRIALS_PER_TASK"
_log "Results dir:     $RESULTS_DIR"
_log "Server GPU:      $SERVER_GPU"
_log "Server port:     $PORT"
echo "============================================================"

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
  _err "Checkpoint directory not found: $CHECKPOINT_DIR"
  echo "[HINT] CHECKPOINT_DIR=openpi-assets/checkpoints/pi05_libero_lora/my_lora_0529 bash $0"
  exit 1
fi

for step in "${STEPS_ARRAY[@]}"; do
  step="$(echo "$step" | xargs)"
  [[ -z "$step" ]] && continue
  _validate_checkpoint "$step"
done

_setup_libero_venv
_ensure_libero_client_deps
mkdir -p "$RESULTS_DIR"

for step in "${STEPS_ARRAY[@]}"; do
  step="$(echo "$step" | xargs)"
  [[ -z "$step" ]] && continue

  echo ""
  echo "------------------------------------------------------------"
  echo " Evaluating checkpoint step: $step"
  echo "------------------------------------------------------------"

  _cleanup_server
  _start_server "$step"
  _run_eval "$step"
  _cleanup_server
  _parse_eval_result "$step"
done

_print_summary
