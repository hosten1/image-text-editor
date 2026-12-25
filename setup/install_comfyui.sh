#!/usr/bin/env bash
# Install ComfyUI with its own venv inside the project
# Supports macOS (MPS/CPU) and Linux (CUDA/CPU).
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFYUI_DIR="$BASE_DIR/ComfyUI"
OS_NAME="$(uname -s)"
DONE_MARKER="$COMFYUI_DIR/.setup_complete"

info()    { echo -e "\033[1;34m[ComfyUI]\033[0m $*"; }
success() { echo -e "\033[1;32m[ComfyUI]\033[0m $*"; }
warn()    { echo -e "\033[1;33m[ComfyUI]\033[0m $*"; }

if [ -f "$DONE_MARKER" ] && [ -d "$COMFYUI_DIR/venv" ]; then
    info "ComfyUI already installed at $COMFYUI_DIR — skipping."
    exit 0
fi

if [ ! -f "$COMFYUI_DIR/main.py" ]; then
    info "Cloning ComfyUI..."
    git clone --depth=1 https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
fi

if [ ! -x "$COMFYUI_DIR/venv/bin/python" ]; then
    info "Creating ComfyUI venv..."
    PYTHON_BIN=""
    for cand in python3.12 python3.11 python3.13 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$cand")"; break; fi
    done
    [ -n "$PYTHON_BIN" ] || { echo "No Python found."; exit 1; }
    "$PYTHON_BIN" -m venv "$COMFYUI_DIR/venv"
fi
# shellcheck disable=SC1091
source "$COMFYUI_DIR/venv/bin/activate"

pip install --upgrade pip wheel -q

# Detect GPU / RTX 50xx
if [ "$OS_NAME" = "Darwin" ]; then
    info "macOS: installing PyTorch 2.6.0 (MPS/CPU)..."
    pip install "torch==2.6.0" "torchvision==0.21.0" -q
elif nvidia-smi &>/dev/null; then
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    if echo "$GPU" | grep -qiE "RTX 50"; then
        info "RTX 50-series: installing PyTorch 2.7.0 cu128..."
        pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
            --index-url https://download.pytorch.org/whl/cu128 -q
    else
        pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
            --index-url https://download.pytorch.org/whl/cu124 -q
    fi
else
    pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 -q
fi

pip install -r "$COMFYUI_DIR/requirements.txt" -q

# ── Copy our workflow to ComfyUI's user workflows dir ────────
mkdir -p "$COMFYUI_DIR/user/default/workflows"
cp "$BASE_DIR/workflows/sd_inpaint.json" \
   "$COMFYUI_DIR/user/default/workflows/sd_inpaint.json" 2>/dev/null || true

# ── Install useful custom nodes ──────────────────────────────
CUSTOM_NODES="$COMFYUI_DIR/custom_nodes"
mkdir -p "$CUSTOM_NODES"

info "Installing ComfyUI-Manager..."
git clone --depth=1 \
    https://github.com/ltdrdata/ComfyUI-Manager.git \
    "$CUSTOM_NODES/ComfyUI-Manager" 2>/dev/null || true

deactivate

# ── Symlink model dirs so both tools share models ────────────
MODELS_DIR="$BASE_DIR/models"
mkdir -p "$MODELS_DIR/checkpoints" "$MODELS_DIR/vae" "$MODELS_DIR/loras"

# Symlink ComfyUI model dirs → project models dir
for d in checkpoints vae loras; do
    rm -rf "$COMFYUI_DIR/models/$d"
    ln -sfn "$MODELS_DIR/$d" "$COMFYUI_DIR/models/$d"
done

touch "$DONE_MARKER"
success "ComfyUI installed at $COMFYUI_DIR"
