#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${BASE_DIR}/.cache/uv"
export UV_PYTHON_INSTALL_DIR="${BASE_DIR}/.cache/uv-python"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

if [[ ! -x "${BASE_DIR}/.venv/bin/python" ]]; then
  echo "[error] Virtual environment not found. Run ./setup.sh first." >&2
  exit 1
fi

exec "${BASE_DIR}/.venv/bin/python" "${BASE_DIR}/ComfyUI/main.py" \
  --listen 127.0.0.1 \
  --port 8188 \
  --fast \
  --reserve-vram 0.5 \
  "$@"
