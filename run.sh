#!/usr/bin/env bash
# ============================================================
#  Image Text Editor — Start All Services
#  Works on macOS and Linux.
#
#  Env options:
#    IOPAINT_MODEL=mat| lama | zits | sd-inpainting   (default: mat)
#                  or sd-local / <name>.safetensors   (local SD 1.5 checkpoint
#                  placed in models/iopaint_cache/stable_diffusion/)
#    IOPAINT_DEVICE=cuda|mps|cpu                      (default: auto)
#    IOPAINT_PORT=8080
#    PORT=5000                                        (auto-picks a free port if busy)
# ============================================================
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDS_FILE="$BASE_DIR/temp/.pids"
mkdir -p "$BASE_DIR/temp"
OS_NAME="$(uname -s)"

info()    { echo -e "\033[1;34m[INFO]\033[0m $*"; }
success() { echo -e "\033[1;32m[OK]\033[0m $*";   }
warn()    { echo -e "\033[1;33m[WARN]\033[0m $*";  }

# ── Check venvs ──────────────────────────────────────────────
if [ ! -d "$BASE_DIR/venv_iopaint" ] || [ ! -d "$BASE_DIR/venv_app" ]; then
    echo "Virtual environments not found. Run ./install.sh first."
    exit 1
fi

echo "================================================================"
echo "  Image Text Editor — Starting Services"
echo "================================================================"
echo ""

# ── Helper: is a TCP port already accepting connections? ─────
port_in_use() {
    python3 - "$1" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
finally:
    s.close()
PY
}

# ── Pick a free port for the Flask UI ────────────────────────
# On macOS, port 5000 is commonly taken by AirPlay Receiver.
FLASK_PORT="${PORT:-5000}"
if port_in_use "$FLASK_PORT"; then
    FOUND_PORT=""
    for candidate in 5001 5002 5050 5003 5004 5005 8000 8888; do
        if ! port_in_use "$candidate"; then FOUND_PORT="$candidate"; break; fi
    done
    if [ -n "$FOUND_PORT" ]; then
        warn "Port $FLASK_PORT is already in use (on macOS often AirPlay Receiver) — using $FOUND_PORT instead."
        FLASK_PORT="$FOUND_PORT"
    else
        warn "Port $FLASK_PORT is already in use and no fallback port was free — Flask may fail to bind."
    fi
fi

# ── Start IOPaint server ─────────────────────────────────────
IOPAINT_PORT="${IOPAINT_PORT:-8080}"
MODEL_CACHE="$BASE_DIR/models/iopaint_cache"
mkdir -p "$MODEL_CACHE"
LOCAL_SD_DIR="$MODEL_CACHE/stable_diffusion"

# macOS: default to LaMa (fast, small) since MAT is very slow on CPU.
if [ -z "${IOPAINT_MODEL:-}" ]; then
    if [ "$OS_NAME" = "Darwin" ]; then IOPAINT_MODEL="lama"; else IOPAINT_MODEL="mat"; fi
fi

# Local single-file SD checkpoint (e.g. sd-local or v1-5-pruned-emaonly.safetensors)
IS_LOCAL_SD=0
if [ "$IOPAINT_MODEL" = "sd-local" ]; then
    IOPAINT_MODEL=""
    for f in "$LOCAL_SD_DIR"/*.safetensors; do
        [ -e "$f" ] && IOPAINT_MODEL="$(basename "$f")" && break
    done
    if [ -z "$IOPAINT_MODEL" ]; then
        warn "sd-local requested but no .safetensors found in $LOCAL_SD_DIR — falling back to lama."
        IOPAINT_MODEL="lama"
    fi
fi
case "$IOPAINT_MODEL" in
    *.safetensors|*.ckpt)
        IS_LOCAL_SD=1
        if [ ! -e "$LOCAL_SD_DIR/$IOPAINT_MODEL" ] && [ ! -e "$IOPAINT_MODEL" ]; then
            warn "Local SD model '$IOPAINT_MODEL' not found in $LOCAL_SD_DIR — run setup/setup_local_sd.sh first."
        fi
        ;;
esac

if port_in_use "$IOPAINT_PORT"; then
    warn "Port $IOPAINT_PORT is already in use (maybe IOPaint is already running)."
fi

info "Starting IOPaint ($IOPAINT_MODEL) on port $IOPAINT_PORT..."

# shellcheck disable=SC1091
source "$BASE_DIR/venv_iopaint/bin/activate"

# Detect best available device: cuda > mps (Apple Silicon) > cpu
if [ -n "${IOPAINT_DEVICE:-}" ]; then
    DEVICE="$IOPAINT_DEVICE"
elif python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    DEVICE="cuda"
elif python -c "import torch; raise SystemExit(0 if (getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()) else 1)" 2>/dev/null; then
    DEVICE="mps"
else
    DEVICE="cpu"
fi

if [ "$DEVICE" = "mps" ]; then
    # IOPaint 1.6 explicitly runs these erase models on CPU even when mps is requested
    # (see MPS_UNSUPPORT_MODELS in iopaint/const.py). Be honest about it up front.
    case " $IOPAINT_MODEL " in
        *" lama "*|*" ldm "*|*" zits "*|*" mat "*|*" fcf "*|*" cv2 "*|*" manga "*)
            info "Apple Silicon detected, but IOPaint runs '$IOPAINT_MODEL' on CPU (MPS is only used for SD diffusion models)."
            DEVICE="cpu"
            ;;
        *)
            success "Using Apple Silicon GPU (MPS)"
            ;;
    esac
fi

if [ "$DEVICE" = "cuda" ]; then
    success "Using GPU (CUDA)"
elif [ "$DEVICE" = "mps" ]; then
    :
elif [ "$OS_NAME" = "Darwin" ]; then
    info "Using CPU (Apple Silicon) — first run downloads the model, then inpaint takes a few seconds per image."
else
    warn "Using CPU (slow)"
fi

start_iopaint() {
    local dev="$1"
    local extra=()
    if [ "$IS_LOCAL_SD" -eq 1 ]; then
        # Local single-file checkpoints: never hit the network, and skip the
        # separate NSFW checker model (we only erase/redraw text regions).
        export HF_HUB_OFFLINE=1
        extra+=(--disable-nsfw-checker --local-files-only)
        info "Local SD checkpoint: $IOPAINT_MODEL (offline mode)"
    fi
    nohup iopaint start \
        --model="$IOPAINT_MODEL" \
        --port="$IOPAINT_PORT" \
        --host="127.0.0.1" \
        --model-dir="$MODEL_CACHE" \
        --device="$dev" \
        "${extra[@]}" \
        > "$BASE_DIR/temp/iopaint.log" 2>&1 &
    IOPAINT_PID=$!
    echo "iopaint:$IOPAINT_PID" > "$PIDS_FILE"
}

start_iopaint "$DEVICE"
deactivate

# ── Optionally start ComfyUI ─────────────────────────────────
COMFYUI_DIR="$BASE_DIR/ComfyUI"
if [ -d "$COMFYUI_DIR" ] && [ -f "$COMFYUI_DIR/main.py" ]; then
    info "Starting ComfyUI on port 8188..."
    (
        cd "$COMFYUI_DIR"
        COMFY_PY="$COMFYUI_DIR/venv/bin/python"
        [ -x "$COMFY_PY" ] || COMFY_PY="$(command -v python3)"
        COMFY_ARGS=(main.py --port 8188
            --output-directory "$BASE_DIR/output"
            --input-directory "$BASE_DIR/input")
        # --cuda-device only makes sense on NVIDIA/Linux
        if [ "$OS_NAME" != "Darwin" ] && command -v nvidia-smi &>/dev/null; then
            COMFY_ARGS+=(--cuda-device 0)
        fi
        nohup "$COMFY_PY" "${COMFY_ARGS[@]}" \
            > "$BASE_DIR/temp/comfyui.log" 2>&1 &
        echo "comfyui:$!" >> "$PIDS_FILE"
    )
    success "ComfyUI started (log: temp/comfyui.log)"
else
    warn "ComfyUI not found — skipping (optional; run setup/install_comfyui.sh to install)"
fi

# ── Wait for IOPaint to be ready ─────────────────────────────
info "Waiting for IOPaint to be ready (first run downloads the model)..."
IOPAINT_READY=0
for i in $(seq 1 150); do
    if ! kill -0 "$IOPAINT_PID" 2>/dev/null; then
        break
    fi
    if curl -s "http://127.0.0.1:$IOPAINT_PORT/" &>/dev/null; then
        IOPAINT_READY=1
        break
    fi
    sleep 2
    printf "."
done
echo ""

# If MPS crashed the server (some IOPaint models don't support it), retry on CPU.
if [ "$IOPAINT_READY" -eq 0 ] && [ "$DEVICE" = "mps" ]; then
    warn "IOPaint did not start with MPS — retrying on CPU..."
    # shellcheck disable=SC1091
    source "$BASE_DIR/venv_iopaint/bin/activate"
    start_iopaint "cpu"
    deactivate
    for i in $(seq 1 150); do
        if ! kill -0 "$IOPAINT_PID" 2>/dev/null; then break; fi
        if curl -s "http://127.0.0.1:$IOPAINT_PORT/" &>/dev/null; then
            IOPAINT_READY=1
            DEVICE="cpu"
            break
        fi
        sleep 2
        printf "."
    done
    echo ""
fi

if [ "$IOPAINT_READY" -eq 1 ]; then
    success "IOPaint is ready (device: $DEVICE)."
else
    warn "IOPaint is not responding yet. Check logs: tail -n 50 temp/iopaint.log"
    if ! kill -0 "$IOPAINT_PID" 2>/dev/null; then
        warn "IOPaint exited during startup — last log lines:"
        tail -n 12 "$BASE_DIR/temp/iopaint.log" 2>/dev/null || true
    fi
fi

# ── Start Flask app ───────────────────────────────────────────
info "Starting Flask app on port $FLASK_PORT..."
# shellcheck disable=SC1091
source "$BASE_DIR/venv_app/bin/activate"

export FLASK_ENV=development
export BASE_DIR="$BASE_DIR"
export PORT="$FLASK_PORT"
export IOPAINT_URL="http://127.0.0.1:$IOPAINT_PORT"
export COMFYUI_URL="http://127.0.0.1:8188"
export UPLOAD_FOLDER="$BASE_DIR/temp"
export OUTPUT_FOLDER="$BASE_DIR/output"
export MODELS_FOLDER="$BASE_DIR/models"

nohup python3 "$BASE_DIR/app/app.py" \
    > "$BASE_DIR/temp/flask.log" 2>&1 &

FLASK_PID=$!
echo "flask:$FLASK_PID" >> "$PIDS_FILE"
deactivate

sleep 2

if ! kill -0 "$FLASK_PID" 2>/dev/null; then
    warn "Flask app exited immediately. Check logs: tail -n 50 temp/flask.log"
fi

echo ""
echo "================================================================"
success "All services started!"
echo "================================================================"
echo ""
echo "  Main Editor UI  -> http://localhost:$FLASK_PORT"
echo "  IOPaint API     -> http://localhost:$IOPAINT_PORT"
[ -d "$COMFYUI_DIR" ] && echo "  ComfyUI         -> http://localhost:8188"
echo ""
echo "  Logs:  tail -f temp/flask.log"
echo "         tail -f temp/iopaint.log"
echo ""
echo "  Stop:  ./stop.sh"
echo "================================================================"

# Open browser
sleep 1
if [ "$OS_NAME" = "Darwin" ]; then
    open "http://localhost:$FLASK_PORT" >/dev/null 2>&1 || true
elif command -v xdg-open &>/dev/null; then
    xdg-open "http://localhost:$FLASK_PORT" &>/dev/null || true
fi
