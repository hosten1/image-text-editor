#!/usr/bin/env bash
# Download AI models for inpainting
# Models are shared between IOPaint (auto-download) and ComfyUI (manual)
#
# Env options:
#   DOWNLOAD_SD_MODEL=1   also download the ~4 GB SD 1.5 inpainting checkpoint
#                         (optional — IOPaint's LaMa/MAT models work without it)
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$BASE_DIR/models"
CKPT_DIR="$MODELS_DIR/checkpoints"
OS_NAME="$(uname -s)"

info()    { echo -e "\033[1;34m[Models]\033[0m $*"; }
success() { echo -e "\033[1;32m[Models]\033[0m $*"; }
warn()    { echo -e "\033[1;33m[Models]\033[0m $*"; }

mkdir -p "$CKPT_DIR" "$MODELS_DIR/vae" "$MODELS_DIR/loras" "$MODELS_DIR/iopaint_cache"

# ── IOPaint models ────────────────────────────────────────────
# IOPaint downloads its models automatically on first start into
# models/iopaint_cache (run.sh passes --model-dir):
#   lama     → good for seamless background fill  (~200 MB)
#   mat      → good for complex backgrounds       (~700 MB)
#   zits     → good for thin text strokes         (~400 MB)
#   sd-inpainting → full Stable Diffusion 1.5 inpaint (~4 GB)
#
# We pre-download LaMa here because it is the macOS default and the
# GitHub release is unreachable on some networks (we fall back to a mirror).

LAMA_FILE="$MODELS_DIR/iopaint_cache/torch/hub/checkpoints/big-lama.pt"
LAMA_MD5="e3aa4aaa15225a33ec84f9f4bc47e500"
LAMA_URL="${LAMA_MODEL_URL:-https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt}"

file_md5() {
    if command -v md5sum >/dev/null 2>&1; then
        md5sum "$1" | awk '{print $1}'
    else
        md5 -q "$1"          # macOS
    fi
}

download_file() {
    local url="$1" out="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -L --fail --connect-timeout 10 --max-time 1800 -o "$out" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget --tries=1 --timeout=20 -O "$out" "$url"
    else
        return 1
    fi
}

if [ "${SKIP_LAMA_DOWNLOAD:-0}" = "1" ]; then
    info "Skipping LaMa pre-download (SKIP_LAMA_DOWNLOAD=1)."
elif [ -f "$LAMA_FILE" ] && [ "$(file_md5 "$LAMA_FILE")" = "$LAMA_MD5" ]; then
    success "LaMa model already present."
else
    mkdir -p "$(dirname "$LAMA_FILE")"
    info "Pre-downloading LaMa model (~200 MB)..."
    LAMA_TMP="$LAMA_FILE.part"
    LAMA_OK=0

    # Local path override?
    if [ -f "$LAMA_URL" ]; then
        cp "$LAMA_URL" "$LAMA_TMP" 2>/dev/null || true
        if [ "$(file_md5 "$LAMA_TMP" 2>/dev/null || true)" = "$LAMA_MD5" ]; then
            mv "$LAMA_TMP" "$LAMA_FILE"; LAMA_OK=1
        fi
    else
        for url in "$LAMA_URL" "https://gh-proxy.com/$LAMA_URL"; do
            rm -f "$LAMA_TMP"
            info "Trying: $url"
            if download_file "$url" "$LAMA_TMP" && [ "$(file_md5 "$LAMA_TMP")" = "$LAMA_MD5" ]; then
                mv "$LAMA_TMP" "$LAMA_FILE"
                LAMA_OK=1
                break
            fi
            warn "Download failed or checksum mismatch: $url"
        done
    fi

    if [ "$LAMA_OK" = "1" ]; then
        success "LaMa model ready: $LAMA_FILE"
    else
        rm -f "$LAMA_TMP"
        warn "LaMa pre-download failed — IOPaint will retry on first run."
        warn "You can also set LAMA_MODEL_URL=/path/to/big-lama.pt ./run.sh"
    fi
fi

# ── ComfyUI: SD 1.5 Inpainting checkpoint (optional) ─────────
SD_INPAINT_FILE="$CKPT_DIR/sd-v1-5-inpainting.ckpt"
SD_INPAINT_URL="https://huggingface.co/runwayml/stable-diffusion-inpainting/resolve/main/sd-v1-5-inpainting.ckpt"

if [ "${DOWNLOAD_SD_MODEL:-0}" != "1" ]; then
    if [ -f "$SD_INPAINT_FILE" ]; then
        success "SD 1.5 Inpainting already present."
    else
        info "Skipping optional SD 1.5 Inpainting checkpoint (~4 GB)."
        info "To download it later:  DOWNLOAD_SD_MODEL=1 bash setup/download_models.sh"
    fi
elif [ ! -f "$SD_INPAINT_FILE" ]; then
    info "Downloading SD 1.5 Inpainting (~4 GB)..."
    warn "Tip: This is optional. IOPaint's 'lama' mode works without it."

    if command -v aria2c &>/dev/null; then
        aria2c -x 8 -s 8 -d "$CKPT_DIR" -o "sd-v1-5-inpainting.ckpt" "$SD_INPAINT_URL"
    elif command -v wget &>/dev/null; then
        wget --progress=bar:force -O "$SD_INPAINT_FILE" "$SD_INPAINT_URL"
    elif command -v curl &>/dev/null; then
        curl -L --fail --progress-bar -o "$SD_INPAINT_FILE" "$SD_INPAINT_URL"
    else
        warn "No downloader (aria2c / wget / curl) found — skipping SD model."
    fi

    if [ -f "$SD_INPAINT_FILE" ]; then
        success "SD Inpainting model downloaded."
    else
        warn "SD Inpainting download failed — IOPaint's lama/mat modes still work."
    fi
else
    success "SD 1.5 Inpainting already present."
fi

echo ""
success "Model setup complete."
echo ""
echo "  Available IOPaint models (set IOPAINT_MODEL env var before run.sh):"
echo "    mat            — detailed backgrounds (default)"
echo "    lama           — fast, great for text removal"
echo "    zits           — thin strokes"
echo "    sd-inpainting  — Stable Diffusion (needs the ~4 GB model above)"
echo ""
echo "  Example:  IOPAINT_MODEL=lama ./run.sh"
