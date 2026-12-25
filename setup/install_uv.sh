#!/usr/bin/env bash
# Install path using `uv` — no sudo needed, no system python3-venv.
set -eo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"

UV="$HOME/.local/bin/uv"
PY="${PYTHON_BIN:-$(command -v python3.12 || command -v python3.11 || command -v python3.13 || command -v python3.10 || command -v python3)}"

ts() { date +%H:%M:%S; }
log() { echo "[$(ts)] $*" | tee -a install.log; }

if [ ! -x "$UV" ]; then
    log "FATAL: uv not found at $UV"; exit 1
fi

log "=== uv install starting ==="
log "uv:     $($UV --version)"
log "python: $($PY --version)"

# ── 1. Create venvs ──────────────────────────────────────────
for venv in venv_iopaint venv_app; do
    if [ ! -d "$venv" ]; then
        log "Creating $venv with $($PY --version)..."
        $UV venv "$venv" --python "$PY" 2>&1 | tail -3 | tee -a install.log
    fi
done

# ── 2. IOPaint venv ──────────────────────────────────────────
OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Darwin" ]; then
    log "=== Installing PyTorch (MPS/CPU) + IOPaint ==="
    VIRTUAL_ENV="$BASE_DIR/venv_iopaint" $UV pip install \
        "torch==2.6.0" "torchvision==0.21.0" \
        2>&1 | tail -5 | tee -a install.log

    log "=== Installing IOPaint ==="
    VIRTUAL_ENV="$BASE_DIR/venv_iopaint" $UV pip install \
        iopaint \
        2>&1 | tail -5 | tee -a install.log
else
    log "=== Installing PyTorch (stable cu124) + torch ecosystem ==="
    log "    This is a ~3 GB download, may take 5-10 minutes."

    VIRTUAL_ENV="$BASE_DIR/venv_iopaint" $UV pip install \
        torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu124 \
        2>&1 | tail -5 | tee -a install.log

    log "=== Installing IOPaint ==="
    VIRTUAL_ENV="$BASE_DIR/venv_iopaint" $UV pip install \
        iopaint \
        2>&1 | tail -5 | tee -a install.log
fi

log "=== Verifying IOPaint + device ==="
"$BASE_DIR/venv_iopaint/bin/python" -c "
import torch
print(f'    torch={torch.__version__}')
print(f'    cuda_available={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'    device={torch.cuda.get_device_name(0)}')
if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
    print('    mps_available=True')
import iopaint
print(f'    iopaint module loaded OK')
" 2>&1 | tee -a install.log

# ── 3. Flask app venv ────────────────────────────────────────
log "=== Installing Flask app deps ==="
VIRTUAL_ENV="$BASE_DIR/venv_app" $UV pip install \
    -r app/requirements.txt \
    2>&1 | tail -5 | tee -a install.log

# ── 4. ComfyUI ───────────────────────────────────────────────
if [ "${SKIP_COMFYUI:-0}" != "1" ] && [ ! -d "ComfyUI" ]; then
    log "=== Cloning ComfyUI ==="
    git clone --depth=1 https://github.com/comfyanonymous/ComfyUI.git ComfyUI \
        2>&1 | tail -3 | tee -a install.log

    log "=== ComfyUI venv + deps ==="
    $UV venv ComfyUI/venv --python "$PY" 2>&1 | tail -2 | tee -a install.log

    VIRTUAL_ENV="$BASE_DIR/ComfyUI/venv" $UV pip install \
        torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu124 \
        2>&1 | tail -3 | tee -a install.log

    VIRTUAL_ENV="$BASE_DIR/ComfyUI/venv" $UV pip install \
        -r ComfyUI/requirements.txt \
        2>&1 | tail -3 | tee -a install.log

    # Symlink shared model dirs
    mkdir -p models/{checkpoints,vae,loras}
    for d in checkpoints vae loras; do
        rm -rf "ComfyUI/models/$d"
        ln -sfn "$BASE_DIR/models/$d" "ComfyUI/models/$d"
    done
fi

log "=== Install complete ==="
log "Skipped: apt packages (sudo needed) and SD inpainting model (4 GB)."
log "Next: ./run.sh"
