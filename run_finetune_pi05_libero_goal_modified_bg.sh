#!/usr/bin/env bash
# Launch pi0.5 LIBERO finetune in a detached tmux session (survives terminal close).
#
# Usage:
#   bash run_finetune_pi05_libero_goal_modified_bg.sh          # start
#   bash run_finetune_pi05_libero_goal_modified_bg.sh attach   # re-attach
#   bash run_finetune_pi05_libero_goal_modified_bg.sh status   # show session + log
#   bash run_finetune_pi05_libero_goal_modified_bg.sh logs     # tail -f log
#   bash run_finetune_pi05_libero_goal_modified_bg.sh stop     # kill tmux session
#
# Pass training env vars as usual before start, e.g.:
#   EXP_NAME=my_run WANDB_ENABLED=true bash run_finetune_pi05_libero_goal_modified_bg.sh
#   CUDA_VISIBLE_DEVICES=1,4 FULL_FINETUNE=false bash run_finetune_pi05_libero_goal_modified_bg.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

TMUX_SESSION="${TMUX_SESSION:-pi05_finetune}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs}"
mkdir -p "$LOG_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/pi05_finetune_${TS}.log}"
LATEST_LOG_LINK="${LOG_DIR}/pi05_finetune_latest.log"
SESSION_INFO_FILE="${LOG_DIR}/pi05_finetune_session.env"

# Env vars forwarded into the tmux training job (set before calling this script).
FORWARD_VARS=(
  CUDA_VISIBLE_DEVICES
  XLA_PYTHON_CLIENT_MEM_FRACTION
  FSDP_DEVICES
  FULL_FINETUNE
  BASE_CONFIG_NAME
  EXP_NAME
  ALIAS_NAME
  BATCH_SIZE
  DISABLE_EMA
  NUM_WORKERS
  WANDB_ENABLED
  CONVERT_DATA
  REBUILD_LEROBOT_DATASET
  PRETRAINED_CKPT
  LEROBOT_HOME
  LEROBOT_REPO_ID
  LEROBOT_DATASET_PATH
  NUM_TRAIN_STEPS
)

_session_exists() {
  tmux has-session -t "$TMUX_SESSION" 2>/dev/null
}

_cmd_attach() {
  if ! _session_exists; then
    echo "[ERROR] tmux session not found: $TMUX_SESSION"
    echo "[HINT]  Start first: bash run_finetune_pi05_libero_goal_modified_bg.sh"
    exit 1
  fi
  echo "[INFO] Attaching to tmux session: $TMUX_SESSION"
  echo "[HINT] Detach without stopping training: Ctrl+b then d"
  exec tmux attach -t "$TMUX_SESSION"
}

_cmd_status() {
  if _session_exists; then
    echo "[RUNNING] tmux session: $TMUX_SESSION"
    tmux list-panes -t "$TMUX_SESSION" -F "  pane #{pane_index}: #{pane_current_command} (pid #{pane_pid})" 2>/dev/null || true
  else
    echo "[STOPPED] tmux session: $TMUX_SESSION (not found)"
  fi
  if [[ -f "$SESSION_INFO_FILE" ]]; then
    echo "[INFO] Last session metadata:"
    sed 's/^/  /' "$SESSION_INFO_FILE"
  fi
  if [[ -L "$LATEST_LOG_LINK" && -f "$LATEST_LOG_LINK" ]]; then
    echo "[INFO] Latest log: $LATEST_LOG_LINK"
    echo "[INFO] Last 5 lines:"
    tail -n 5 "$LATEST_LOG_LINK" | sed 's/^/  /'
  fi
}

_cmd_logs() {
  local log_path="$LATEST_LOG_LINK"
  if [[ -n "${1:-}" ]]; then
    log_path="$1"
  elif [[ ! -f "$log_path" ]]; then
    log_path="$(ls -t "$LOG_DIR"/pi05_finetune_*.log 2>/dev/null | head -1 || true)"
  fi
  if [[ -z "$log_path" || ! -f "$log_path" ]]; then
    echo "[ERROR] No log file found under $LOG_DIR"
    exit 1
  fi
  echo "[INFO] tail -f $log_path"
  exec tail -f "$log_path"
}

_cmd_stop() {
  if ! _session_exists; then
    echo "[INFO] Session already stopped: $TMUX_SESSION"
    rm -f "$SESSION_INFO_FILE"
    exit 0
  fi
  echo "[INFO] Stopping tmux session: $TMUX_SESSION"
  tmux kill-session -t "$TMUX_SESSION"
  rm -f "$SESSION_INFO_FILE"
  echo "[DONE] Session killed."
}

_build_export_prefix() {
  local line=""
  local var
  for var in "${FORWARD_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      # shellcheck disable=SC2163
      line+="export ${var}=$(printf '%q' "${!var}"); "
    fi
  done
  printf '%s' "$line"
}

_cmd_start() {
  if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] tmux not found. Install: sudo apt install tmux"
    exit 1
  fi

  if _session_exists; then
    echo "[ERROR] tmux session already running: $TMUX_SESSION"
    echo "[HINT]  Attach:  bash run_finetune_pi05_libero_goal_modified_bg.sh attach"
    echo "[HINT]  Stop:    bash run_finetune_pi05_libero_goal_modified_bg.sh stop"
    echo "[HINT]  Or use another name: TMUX_SESSION=my_run bash run_finetune_pi05_libero_goal_modified_bg.sh"
    exit 1
  fi

  local export_prefix
  export_prefix="$(_build_export_prefix)"

  {
    echo "session=$TMUX_SESSION"
    echo "started_at=$TS"
    echo "log_file=$LOG_FILE"
    echo "repo_root=$REPO_ROOT"
    for var in "${FORWARD_VARS[@]}"; do
      if [[ -n "${!var:-}" ]]; then
        echo "${var}=${!var}"
      fi
    done
  } >"$SESSION_INFO_FILE"

  ln -sfn "$(basename "$LOG_FILE")" "$LATEST_LOG_LINK"

  # Run inside tmux: tee logs to file; keep pane open on failure for inspection.
  local inner_cmd
  inner_cmd=$(cat <<EOF
set -euo pipefail
cd '$REPO_ROOT'
${export_prefix}
echo '============================================================'
echo ' pi0.5 finetune (tmux)  session=$TMUX_SESSION'
echo ' log: $LOG_FILE'
echo ' detach: Ctrl+b then d'
echo '============================================================'
bash '$REPO_ROOT/run_finetune_pi05_libero_goal_modified.sh' 2>&1 | tee -a '$LOG_FILE'
ec=\${PIPESTATUS[0]}
echo ''
if [[ \$ec -eq 0 ]]; then
  echo '[DONE] Training finished successfully.'
else
  echo "[ERROR] Training exited with code \$ec"
fi
echo 'Press Enter to close this pane (training already stopped)...'
read -r _
exit \$ec
EOF
)

  tmux new-session -d -s "$TMUX_SESSION" -c "$REPO_ROOT" "bash -lc $(printf '%q' "$inner_cmd")"

  sleep 1
  if ! _session_exists; then
    echo "[ERROR] Failed to create tmux session. Check log: $LOG_FILE"
    exit 1
  fi

  echo "[STARTED] Detached tmux session: $TMUX_SESSION"
  echo "[INFO] log file:     $LOG_FILE"
  echo "[INFO] latest log:   $LATEST_LOG_LINK"
  echo "[INFO] attach:       bash run_finetune_pi05_libero_goal_modified_bg.sh attach"
  echo "[INFO] tail log:     bash run_finetune_pi05_libero_goal_modified_bg.sh logs"
  echo "[INFO] status:       bash run_finetune_pi05_libero_goal_modified_bg.sh status"
  echo "[INFO] stop:         bash run_finetune_pi05_libero_goal_modified_bg.sh stop"
  echo "[INFO] tmux attach:  tmux attach -t $TMUX_SESSION"
  echo "[INFO] tmux detach:  Ctrl+b then d"
}

ACTION="${1:-start}"
case "$ACTION" in
  start) _cmd_start ;;
  attach|a) _cmd_attach ;;
  status|st) _cmd_status ;;
  logs|log|tail) shift || true; _cmd_logs "${1:-}" ;;
  stop|kill) _cmd_stop ;;
  -h|--help|help)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *)
    echo "[ERROR] Unknown action: $ACTION"
    echo "[HINT]  Use: start | attach | status | logs | stop"
    exit 1
    ;;
esac
