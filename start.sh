#!/usr/bin/env bash
# LongCat-Video-API service manager (Linux + NVIDIA CUDA).
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# This ignored optional file contains local environment overrides.
if [[ -f "$SCRIPT_DIR/longcat.local.sh" ]]; then
  source "$SCRIPT_DIR/longcat.local.sh"
fi
export LONGCAT_PROJECT_DIR="${LONGCAT_PROJECT_DIR:-$SCRIPT_DIR}"
export LONGCAT_DATA_DIR="${LONGCAT_DATA_DIR:-$LONGCAT_PROJECT_DIR/api_data}"
export LONGCAT_GPU="${LONGCAT_GPU:-0}"
export LONGCAT_PORT="${LONGCAT_PORT:-11536}"
export LONGCAT_HOST="${LONGCAT_HOST:-127.0.0.1}"
export LONGCAT_ATTENTION_BACKEND="${LONGCAT_ATTENTION_BACKEND:-fa2}"
export LONGCAT_EXECUTION_MODE="${LONGCAT_EXECUTION_MODE:-resident}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$LONGCAT_DATA_DIR/compile_cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$LONGCAT_DATA_DIR/compile_cache/triton}"
PROJECT_DIR="$LONGCAT_PROJECT_DIR"
DATA_DIR="$LONGCAT_DATA_DIR"
RUN_DIR="$DATA_DIR/run"
LOG_FILE="$DATA_DIR/api_server.log"
PID_FILE="$RUN_DIR/longcat_api.pid"
LOCK_FILE="$RUN_DIR/start.lock"
PORT="$LONGCAT_PORT"
GPU="$LONGCAT_GPU"
BACKEND="$LONGCAT_ATTENTION_BACKEND"
MODE="$LONGCAT_EXECUTION_MODE"
SERVICE_SCRIPT="$PROJECT_DIR/api_service/start_api.sh"

# Run synchronous validation before starting a background service.
if [[ "${1:-start}" == check ]]; then
  exec bash "$SERVICE_SCRIPT" --check
fi
if [[ "${1:-start}" == start || "${1:-}" == restart ]]; then
  bash "$SERVICE_SCRIPT" --check
fi

mkdir -p "$RUN_DIR"
command -v flock >/dev/null 2>&1 || { echo '[ERROR] flock is required (util-linux)' >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo '[ERROR] curl is required' >&2; exit 1; }
# Serialize start/stop/restart/status, and never pass this lock to the service.
exec 9>"$LOCK_FILE"
flock -x 9

pid_read() {
  [[ -s "$PID_FILE" ]] || return 1
  local p
  p="$(cat "$PID_FILE")"
  [[ "$p" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "$p"
}

alive() {
  local p="$1" state
  kill -0 "$p" 2>/dev/null || return 1
  state="$(ps -o stat= -p "$p" 2>/dev/null || true)"
  [[ "$state" != Z* ]]
}

# Prevent stale PID files from pointing at and stopping unrelated processes.
is_our_api() {
  local p="$1" cmd
  alive "$p" || return 1
  [[ -r "/proc/$p/cmdline" ]] || return 1
  cmd="$(tr '\0' ' ' < "/proc/$p/cmdline")"
  [[ "$cmd" == *'uvicorn'* && "$cmd" == *'avatar_api.app:app'* ]]
}

health() {
  curl --noproxy '*' -fsS --max-time 2 \
    "http://127.0.0.1:$PORT/healthz" 2>/dev/null
}

start() {
  local p i
  if p="$(pid_read)" && alive "$p"; then
    if is_our_api "$p"; then
      echo "[OK] Already running: PID=$p, GPU=$GPU, port=$PORT"
      return 0
    fi
    echo "[ERROR] PID file references another live process ($p). Not touching it." >&2
    return 1
  fi
  rm -f "$PID_FILE"
  [[ -f "$SERVICE_SCRIPT" ]] || { echo "[ERROR] Not found: $SERVICE_SCRIPT" >&2; return 1; }
  mkdir -p "$DATA_DIR"
  echo "[INFO] Starting LongCat Avatar API (GPU=$GPU, FA=$BACKEND, port=$PORT)"
  # start_api.sh ends with `exec python -m uvicorn`, preserving this PID.
  # Close FD 9 in child so the management lock is not retained by the server.
  LONGCAT_PROJECT_DIR="$PROJECT_DIR" LONGCAT_DATA_DIR="$DATA_DIR" \
  LONGCAT_GPU="$GPU" LONGCAT_PORT="$PORT" LONGCAT_ATTENTION_BACKEND="$BACKEND" LONGCAT_EXECUTION_MODE="$MODE" \
  nohup bash "$SERVICE_SCRIPT" >>"$LOG_FILE" 2>&1 </dev/null 9>&- &
  p=$!
  printf '%s\n' "$p" > "$PID_FILE"
  for ((i=0; i<180; i++)); do
    if ! alive "$p"; then
      rm -f "$PID_FILE"
      echo '[ERROR] API process exited during startup. Last 60 log lines:' >&2
      tail -n 60 "$LOG_FILE" >&2 || true
      return 1
    fi
    if is_our_api "$p"; then
      local reply
      reply="$(health || true)"
      if [[ -n "$reply" ]]; then
        if [[ "$MODE" == 'isolated' ]] || grep -Eq '"model_loaded"[[:space:]]*:[[:space:]]*true' <<<"$reply"; then
          echo "[OK] API ready. PID=$p mode=$MODE URL=http://127.0.0.1:$PORT/docs"
          return 0
        fi
      fi
    fi
    sleep 1
  done
  echo "[WARN] API process alive but resident model not ready after 180s (PID=$p)." >&2
  echo "[INFO] Inspect: tail -n 100 '$LOG_FILE'" >&2
  return 1
}

stop() {
  local p i
  if ! p="$(pid_read)"; then
    echo '[OK] Not running (no PID file)'
    return 0
  fi
  if ! alive "$p"; then
    rm -f "$PID_FILE"
    echo '[OK] Not running (stale PID removed)'
    return 0
  fi
  if ! is_our_api "$p"; then
    echo "[ERROR] PID=$p does not match the LongCat API. Not sending any signal." >&2
    return 1
  fi
  echo "[INFO] Stopping API PID=$p (graceful SIGTERM)"
  echo '[INFO] Active generation, if any, will be interrupted by the API worker.'
  kill -TERM "$p"
  for ((i=0; i<65; i++)); do
    if ! alive "$p"; then
      rm -f "$PID_FILE"
      echo '[OK] API stopped'
      return 0
    fi
    sleep 1
  done
  echo "[ERROR] Timed out waiting for API to stop (PID=$p)." >&2
  echo '[ERROR] Deliberately not sending SIGKILL; it can orphan GPU inference processes.' >&2
  echo "[INFO] Check logs: $LOG_FILE" >&2
  return 1
}

status() {
  local p
  if p="$(pid_read)" && is_our_api "$p"; then
    echo "[RUNNING] PID=$p GPU=$GPU port=$PORT backend=$BACKEND mode=$MODE"
    if health; then echo; else echo '[WARN] Health endpoint not responding'; fi
    return 0
  fi
  if p="$(pid_read)" && alive "$p"; then
    echo "[WARN] PID file contains unrelated process $p (do not kill it)" >&2
    return 1
  fi
  echo '[STOPPED] LongCat Avatar API is not running under this script'
  return 3
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop && start ;;
  status) status ;;
  logs)
    flock -u 9
    [[ -f "$LOG_FILE" ]] || { echo "[ERROR] No log yet: $LOG_FILE" >&2; exit 1; }
    tail -n 100 -F "$LOG_FILE"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs|check}"
    exit 2
    ;;
esac
