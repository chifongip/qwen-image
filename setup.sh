#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${BASE_DIR}/.cache/uv"
export UV_PYTHON_INSTALL_DIR="${BASE_DIR}/.cache/uv-python"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

DIT_QUANT="Q4_K_M"
SKIP_MODELS=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dit)
      DIT_QUANT="${2:?Missing value for --dit}"
      shift 2
      ;;
    --skip-models)
      SKIP_MODELS=true
      shift
      ;;
    -h|--help)
      echo "Usage: ./setup.sh [--dit Q4_K_M|Q5_K_M|Q6_K|Q8_0] [--skip-models]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

for cmd in uv git; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[error] Required command '${cmd}' not found in PATH." >&2
    exit 1
  fi
done

COMFY_DIR="${BASE_DIR}/ComfyUI"
GGUF_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-GGUF"

if [[ ! -d "${COMFY_DIR}/.git" ]]; then
  echo "[1/5] Cloning ComfyUI..."
  git clone https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
else
  echo "[1/5] ComfyUI already cloned."
fi

if [[ ! -d "${GGUF_DIR}/.git" ]]; then
  echo "[2/5] Cloning ComfyUI-GGUF..."
  git clone https://github.com/city96/ComfyUI-GGUF.git "${GGUF_DIR}"
else
  echo "[2/5] ComfyUI-GGUF already cloned."
fi

echo "[3/5] Setting up uv virtual environment and Python dependencies..."
if [[ ! -x "${BASE_DIR}/.venv/bin/python" ]]; then
  uv venv "${BASE_DIR}/.venv" --python 3.12
fi

uv pip install --python "${BASE_DIR}/.venv/bin/python" \
  -r "${COMFY_DIR}/requirements.txt" \
  -r "${GGUF_DIR}/requirements.txt" \
  "huggingface-hub[hf_xet]"

# Ensure ComfyUI-GGUF allows 'qwen_image21' architecture tag
"${BASE_DIR}/.venv/bin/python" - <<PY
from pathlib import Path

loader = Path("${GGUF_DIR}/loader.py")
text = loader.read_text(encoding="utf-8")
if '"qwen_image21"' not in text:
    old = '"qwen_image"}'
    new = '"qwen_image", "qwen_image21"}'
    if old not in text:
        raise RuntimeError(f"Expected pattern {old!r} not found in {loader}")
    loader.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("[patch] Added 'qwen_image21' to ComfyUI-GGUF IMG_ARCH_LIST.")
else:
    print("[patch] ComfyUI-GGUF already supports 'qwen_image21'.")
PY

echo "[4/5] Installing GGUF-adapted workflows (--dit ${DIT_QUANT}) into ComfyUI..."
UI_WORKFLOWS="${COMFY_DIR}/user/default/workflows"
mkdir -p "${UI_WORKFLOWS}"
"${BASE_DIR}/.venv/bin/python" - <<PY
from pathlib import Path

src_dir = Path("${BASE_DIR}") / "workflows"
dst_dir = Path("${UI_WORKFLOWS}")
quant = "${DIT_QUANT}"

for wf in sorted(src_dir.glob("*-GGUF-Q4_K_M.json")):
    target_name = wf.name.replace("-GGUF-Q4_K_M.json", f"-GGUF-{quant}.json")
    dst_path = dst_dir / target_name
    if dst_path.exists():
        continue
    text = wf.read_text(encoding="utf-8")
    if quant != "Q4_K_M":
        text = text.replace("Q4_K_M", quant)
    dst_path.write_text(text, encoding="utf-8")
    print(f"[workflow] Installed {dst_path.name}")
PY

if [[ "${SKIP_MODELS}" == "false" ]]; then
  echo "[5/5] Downloading minimal required models (--dit ${DIT_QUANT})..."
  "${BASE_DIR}/.venv/bin/python" "${BASE_DIR}/scripts/download_models.py" --dit "${DIT_QUANT}"
else
  echo "[5/5] Skipping model downloads (--skip-models)."
fi

echo
echo "Setup complete!"
echo "  Start ComfyUI UI : ./run_comfyui.sh"
echo "  Run CLI test     : .venv/bin/python scripts/test_generate.py --launch"
