#!/usr/bin/env bash
# ============================================================
#  Register a local Stable Diffusion 1.5 checkpoint with IOPaint.
#
#  Usage:
#    ./setup/setup_local_sd.sh [path/to/model.safetensors]
#
#  If no path is given, it searches common Stable Diffusion WebUI
#  locations (and the LOCAL_SD_PATH env var).
#
#  What it does:
#    1. Symlinks the checkpoint into
#       models/iopaint_cache/stable_diffusion/<name>.safetensors
#    2. Downloads the CLIP tokenizer (small text files, ~1.5 MB) into
#       IOPaint's HuggingFace cache, which IOPaint needs to recognise
#       single-file SD checkpoints offline.
#
#  Then start with:
#    IOPAINT_MODEL=sd-local ./run.sh
# ============================================================
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_CACHE="$BASE_DIR/models/iopaint_cache"
SD_DIR="$MODEL_CACHE/stable_diffusion"
HF_HUB="$MODEL_CACHE/huggingface/hub/models--openai--clip-vit-large-patch14"
CLIP_SHA="dummy0000000000000000000000000000000000"

info()    { echo -e "\033[1;34m[INFO]\033[0m $*"; }
success() { echo -e "\033[1;32m[OK]\033[0m $*";   }
warn()    { echo -e "\033[1;33m[WARN]\033[0m $*";  }

SRC="${1:-${LOCAL_SD_PATH:-}}"
if [ -z "$SRC" ]; then
    for cand in \
        "$HOME/Documents/luoyongmeng/works/stable-diffusion-webui/models/Stable-diffusion/v1-5-pruned-emaonly.safetensors" \
        "$HOME/stable-diffusion-webui/models/Stable-diffusion/v1-5-pruned-emaonly.safetensors" \
        "$HOME/ComfyUI/models/checkpoints/v1-5-pruned-emaonly.safetensors" \
        "$BASE_DIR/models/stable_diffusion/v1-5-pruned-emaonly.safetensors"; do
        if [ -f "$cand" ]; then SRC="$cand"; break; fi
    done
fi
if [ -z "$SRC" ] || [ ! -f "$SRC" ]; then
    warn "No SD 1.5 checkpoint found."
    echo "Usage: $0 /path/to/v1-5-pruned-emaonly.safetensors"
    exit 1
fi

mkdir -p "$SD_DIR"
DEST="$SD_DIR/$(basename "$SRC")"
if [ "$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")" != "$DEST" ]; then
    ln -sfn "$SRC" "$DEST"
fi
success "Checkpoint linked: $DEST -> $SRC"

# ── CLIP tokenizer for IOPaint's single-file SD loader ───────
SNAP="$HF_HUB/snapshots/$CLIP_SHA"
mkdir -p "$HF_HUB/refs" "$SNAP"
FILES="vocab.json merges.txt tokenizer_config.json special_tokens_map.json config.json preprocessor_config.json"
for f in $FILES; do
    if [ -s "$SNAP/$f" ]; then continue; fi
    ok=0
    for base in "https://hf-mirror.com/openai/clip-vit-large-patch14/resolve/main" \
                "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main"; do
        if curl -fsSL --max-time 90 -o "$SNAP/$f" "$base/$f"; then ok=1; break; fi
    done
    if [ "$ok" -ne 1 ]; then
        warn "Failed to download $f — check your network/proxy."
        rm -f "$SNAP/$f"
        exit 1
    fi
done
printf "%s" "$CLIP_SHA" > "$HF_HUB/refs/main"
success "CLIP tokenizer cached: $SNAP"

echo ""
echo "Start the app with the local SD 1.5 model:"
echo "  IOPAINT_MODEL=sd-local ./run.sh"
echo "(or: IOPAINT_MODEL=$(basename "$SRC") ./run.sh)"
