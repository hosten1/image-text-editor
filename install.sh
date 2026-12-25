#!/usr/bin/env bash
# ============================================================
#  Image Text Editor — Master Install Script
#  Supports: macOS (Apple Silicon / Intel) and Linux (CUDA / CPU)
#
#  Env options:
#    PYTHON_BIN=/path/to/python3.12   force a Python interpreter (uses existing Pythons only)
#    SKIP_COMFYUI=1                   skip the optional ComfyUI install
#    DOWNLOAD_SD_MODEL=1              also download the 4 GB SD1.5 inpainting model
#    INSTALL_TESSERACT=0              skip the optional brew install of tesseract
# ============================================================
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$BASE_DIR/install.log"

info()    { echo -e "\033[1;34m[INFO]\033[0m $*" | tee -a "$LOG"; }
success() { echo -e "\033[1;32m[OK]\033[0m $*"   | tee -a "$LOG"; }
warn()    { echo -e "\033[1;33m[WARN]\033[0m $*"  | tee -a "$LOG"; }
error()   { echo -e "\033[1;31m[ERR]\033[0m $*"   | tee -a "$LOG"; exit 1; }

OS_NAME="$(uname -s)"      # Darwin / Linux
ARCH_NAME="$(uname -m)"    # arm64 / x86_64

echo "================================================================"
echo "  Image Text Editor – Full Install"
echo "  $(date)"
echo "================================================================" | tee "$LOG"

info "Platform: $OS_NAME ($ARCH_NAME)"

# ── 1. System deps ───────────────────────────────────────────
info "Checking system dependencies..."

# Pick an existing Python that PyTorch / IOPaint support.
# Prefer 3.12 (best wheel coverage) > 3.11 > 3.13 > 3.10.
# NOTE: this script never installs a new Python — it uses what you already have.
find_python() {
    local cand
    for cand in \
        ${PYTHON_BIN:-} \
        python3.12 python3.11 python3.13 python3.10 \
        python3; do
        [ -n "$cand" ] || continue
        command -v "$cand" >/dev/null 2>&1 || continue
        if "$cand" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" 2>/dev/null; then
            command -v "$cand"
            return 0
        fi
    done
    return 1
}

if [ "$OS_NAME" = "Darwin" ]; then
    # macOS: Homebrew instead of apt. Never use sudo.
    if ! command -v brew >/dev/null 2>&1; then
        warn "Homebrew not found. Install it from https://brew.sh first if a dependency is missing."
    fi

    PYTHON_BIN="$(find_python || true)"
    [ -n "${PYTHON_BIN:-}" ] || error "No Python 3.10–3.13 found in PATH. Install one (e.g. brew install python@3.12) or pass PYTHON_BIN=/path/to/python3.12."

    # Optional but useful: tesseract for pixel-accurate word replacement.
    if [ "${INSTALL_TESSERACT:-1}" = "1" ] && ! command -v tesseract >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
        info "Installing tesseract (OCR for replace-word) via Homebrew..."
        brew install tesseract >>"$LOG" 2>&1 || warn "tesseract install failed — OCR word detection will fall back to Gemini/none."
    fi
else
    MISSING=()
    for cmd in python3 git curl; do
        command -v "$cmd" >/dev/null 2>&1 || MISSING+=("$cmd")
    done
    if [ ${#MISSING[@]} -gt 0 ]; then
        warn "Missing: ${MISSING[*]}. Installing via apt..."
        sudo apt-get update -qq
        sudo apt-get install -y python3 python3-pip python3-venv git curl \
            libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
            libopencv-dev ffmpeg fonts-liberation fonts-dejavu-core
    fi
    if ! command -v tesseract >/dev/null 2>&1; then
        warn "tesseract not found — optional OCR step will be skipped (apt install tesseract-ocr)."
    fi
    PYTHON_BIN="$(find_python || true)"
    [ -n "${PYTHON_BIN:-}" ] || error "No Python 3.10–3.13 found."
fi

PYTHON_VER="$("$PYTHON_BIN" --version | awk '{print $2}')"
info "Python: $PYTHON_VER ($PYTHON_BIN)"

# ── 2. GPU / PyTorch build selection ─────────────────────────
# NOTE: torch >= 2.10 removed torch.jit.load, which IOPaint 1.6 needs to load
# its LaMa/ZITS/MAT models — so pin a known-good torch on CPU/MPS builds.
if [ "$OS_NAME" = "Darwin" ]; then
    info "macOS detected — no CUDA; using PyTorch 2.6.0 (MPS/CPU)."
    TORCH_PKG="torch==2.6.0 torchvision==0.21.0"
else
    info "Checking CUDA..."
    if command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_VER=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9.]+" || true)
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        success "GPU: $GPU_NAME | CUDA: $CUDA_VER"

        # RTX 50xx (Blackwell) requires CUDA ≥ 12.8
        if echo "$GPU_NAME" | grep -qiE "RTX 50"; then
            warn "RTX 50-series detected. Blackwell GPU requires CUDA 12.8+."
            warn "If torch install fails, run: setup/fix_rtx50.sh"
            TORCH_INDEX="https://download.pytorch.org/whl/cu128"
            TORCH_PKG="torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url $TORCH_INDEX"
        else
            TORCH_INDEX="https://download.pytorch.org/whl/cu124"
            TORCH_PKG="torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url $TORCH_INDEX"
        fi
    else
        warn "nvidia-smi not found — will use CPU mode (slow)."
        TORCH_PKG="torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0"
    fi
fi

# ── 3. Create virtualenvs ────────────────────────────────────
info "Creating Python virtual environments..."

create_venv() {
    local dir="$1"
    if [ -x "$dir/bin/python" ]; then
        info "$(basename "$dir") already exists — reusing."
        return 0
    fi
    "$PYTHON_BIN" -m venv "$dir"
}

# IOPaint venv
create_venv "$BASE_DIR/venv_iopaint"

# App (Flask) venv
create_venv "$BASE_DIR/venv_app"

# ── 4. Install IOPaint ───────────────────────────────────────
info "Installing IOPaint + PyTorch into venv_iopaint (large download, be patient)..."
# shellcheck disable=SC1091
source "$BASE_DIR/venv_iopaint/bin/activate"

pip install --upgrade pip wheel -q

# Install PyTorch first (large, version-sensitive)
eval "pip install $TORCH_PKG -q" || {
    warn "Pinned PyTorch install failed — falling back to default build."
    if [ "$OS_NAME" = "Darwin" ]; then
        pip install torch torchvision -q || pip install torch -q
    else
        pip install torch torchvision torchaudio -q || pip install torch -q
    fi
}

pip install iopaint -q

success "IOPaint installed: $(iopaint --version 2>/dev/null || echo 'version unknown')"
python -c "import torch, iopaint; print(f'  torch={torch.__version__}  jit.load={hasattr(torch.jit, \"load\")}  mps={getattr(torch.backends, \"mps\", None) is not None and torch.backends.mps.is_available()}  cuda={torch.cuda.is_available()}')" | tee -a "$LOG"
deactivate

# ── 5. Install Flask app deps ────────────────────────────────
info "Installing Flask app dependencies..."
# shellcheck disable=SC1091
source "$BASE_DIR/venv_app/bin/activate"
pip install --upgrade pip -q
pip install -r "$BASE_DIR/app/requirements.txt" -q
success "Flask app deps installed."
deactivate

# ── 6. Install ComfyUI (optional) ────────────────────────────
if [ "${SKIP_COMFYUI:-0}" = "1" ]; then
    warn "Skipping ComfyUI install (SKIP_COMFYUI=1)."
else
    info "Installing ComfyUI (optional SD backend)..."
    if bash "$BASE_DIR/setup/install_comfyui.sh"; then
        success "ComfyUI ready."
    else
        warn "ComfyUI install failed — continuing without it (IOPaint works standalone)."
    fi
fi

# ── 7. Download models ───────────────────────────────────────
info "Preparing models folder..."
if bash "$BASE_DIR/setup/download_models.sh"; then
    success "Model setup finished."
else
    warn "Model setup incomplete — IOPaint will download its models on first run."
fi

# ── 8. Make scripts executable ──────────────────────────────
chmod +x "$BASE_DIR/install.sh" "$BASE_DIR/run.sh" "$BASE_DIR/stop.sh"
chmod +x "$BASE_DIR/setup/"*.sh

echo ""
echo "================================================================"
success "Installation complete!"
echo "================================================================"
echo ""
echo "  Next steps:"
echo "   1. Run:  ./run.sh"
echo "   2. Open: http://localhost:5000  (run.sh picks a free port if 5000 is busy)"
echo ""
echo "  First-time model download may take a few minutes."
echo "================================================================"
