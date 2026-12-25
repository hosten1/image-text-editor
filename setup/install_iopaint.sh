#!/usr/bin/env bash
# Standalone IOPaint install (called from install.sh but usable alone)
# Supports macOS (MPS/CPU) and Linux (CUDA/CPU).
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS_NAME="$(uname -s)"

info()    { echo -e "\033[1;34m[IOPaint]\033[0m $*"; }
success() { echo -e "\033[1;32m[IOPaint]\033[0m $*"; }
warn()    { echo -e "\033[1;33m[IOPaint]\033[0m $*";  }

# On macOS arm64 IOPaint's pinned Pillow==9.5.0 needs Python <= 3.11.
find_python() {
    local cand
    for cand in ${PYTHON_BIN:-} python3.12 python3.11 python3.13 python3.10 python3; do
        [ -n "$cand" ] || continue
        command -v "$cand" >/dev/null 2>&1 || continue
        if "$cand" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" 2>/dev/null; then
            command -v "$cand"; return 0
        fi
    done
    return 1
}

PYTHON_BIN="$(find_python || true)"
[ -n "$PYTHON_BIN" ] || { echo "No Python 3.10–3.13 found."; exit 1; }

if [ -d "$BASE_DIR/venv_iopaint" ]; then
    info "IOPaint venv already exists — reinstalling packages..."
else
    "$PYTHON_BIN" -m venv "$BASE_DIR/venv_iopaint"
fi

# shellcheck disable=SC1091
source "$BASE_DIR/venv_iopaint/bin/activate"
pip install --upgrade pip wheel -q

# Torch install (version depends on GPU / OS)
if [ "$OS_NAME" = "Darwin" ]; then
    info "macOS: installing PyTorch (MPS/CPU)..."
    pip install torch torchvision -q
elif nvidia-smi &>/dev/null; then
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    CUDA_VER=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9.]+" | head -1)
    info "GPU: $GPU  CUDA: $CUDA_VER"

    if echo "$GPU" | grep -qiE "RTX 50"; then
        warn "RTX 50-series (Blackwell) detected."
        warn "Installing PyTorch nightly with CUDA 12.8..."
        pip install --pre torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/nightly/cu128 -q
    elif echo "$CUDA_VER" | grep -qE "^12\.[4-9]|^1[3-9]\."; then
        pip install torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cu124 -q
    else
        pip install torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cu118 -q
    fi
else
    warn "No GPU detected — installing CPU PyTorch."
    pip install torch torchvision torchaudio -q
fi

info "Installing IOPaint..."
pip install iopaint -q

success "IOPaint version: $(iopaint --version 2>/dev/null || python -c 'import iopaint; print(getattr(iopaint, "__version__", "unknown"))')"
deactivate
