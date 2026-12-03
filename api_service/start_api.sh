#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ -f "$PROJECT_ROOT/longcat.local.sh" ]]; then
  source "$PROJECT_ROOT/longcat.local.sh"
fi
export LONGCAT_PROJECT_DIR="${LONGCAT_PROJECT_DIR:-$PROJECT_ROOT}"
export LONGCAT_DATA_DIR="${LONGCAT_DATA_DIR:-$LONGCAT_PROJECT_DIR/api_data}"
export LONGCAT_GPU="${LONGCAT_GPU:-0}"
export LONGCAT_PORT="${LONGCAT_PORT:-11536}"
export LONGCAT_HOST="${LONGCAT_HOST:-127.0.0.1}"
export LONGCAT_ATTENTION_BACKEND="${LONGCAT_ATTENTION_BACKEND:-fa2}"
export LONGCAT_EXECUTION_MODE="${LONGCAT_EXECUTION_MODE:-resident}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$LONGCAT_GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

# Respect an active environment, or select an explicit/local virtual environment.
VENV_DIR="${LONGCAT_VENV:-}"
if [[ -z "$VENV_DIR" && -z "${VIRTUAL_ENV:-}" && -d "$LONGCAT_PROJECT_DIR/.venv" ]]; then
  VENV_DIR="$LONGCAT_PROJECT_DIR/.venv"
fi
if [[ -n "$VENV_DIR" ]]; then
  [[ -f "$VENV_DIR/bin/activate" ]] || { echo "[ERROR] Virtualenv missing: $VENV_DIR/bin/activate" >&2; exit 2; }
  source "$VENV_DIR/bin/activate"
fi
command -v python >/dev/null 2>&1 || { echo '[ERROR] Python missing. See README.md installation steps.' >&2; exit 2; }
cd "$LONGCAT_PROJECT_DIR"
python "$SCRIPT_DIR/preflight.py" --project "$LONGCAT_PROJECT_DIR"
if [[ "${1:-}" == --check ]]; then exit 0; fi

# ONNX Runtime uses CUDA libraries shipped with the selected Python environment.
while IFS= read -r nvidia_lib; do
  if [[ -d "$nvidia_lib" ]]; then
    export LD_LIBRARY_PATH="$nvidia_lib:${LD_LIBRARY_PATH:-}"
  fi
done < <(python -c 'import pathlib,site; roots=site.getsitepackages()+[site.getusersitepackages()]; print("\n".join(str(p) for root in roots for p in (pathlib.Path(root)/"nvidia").glob("*/lib")))')

python "$SCRIPT_DIR/fa3_compat.py" apply \
  --project "$LONGCAT_PROJECT_DIR" --backend "$LONGCAT_ATTENTION_BACKEND"
echo "[LongCat API] attention=$LONGCAT_ATTENTION_BACKEND mode=$LONGCAT_EXECUTION_MODE gpu=$LONGCAT_GPU URL=http://$LONGCAT_HOST:$LONGCAT_PORT/docs"
exec python -m uvicorn avatar_api.app:app \
  --app-dir "$SCRIPT_DIR" --host "$LONGCAT_HOST" --port "$LONGCAT_PORT" --workers 1
