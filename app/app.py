"""
Image Text Editor — Flask Backend
Orchestrates: image upload → mask → IOPaint inpaint → text overlay → save
"""

import os
import io
import uuid
import json
import logging
from pathlib import Path

# Load .env file (Groq API key, etc) before anything else
try:
    from dotenv import load_dotenv
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    load_dotenv(_PROJECT_ROOT / ".env")
except ImportError:
    pass
from flask import Flask, request, jsonify, send_file, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from inpaint import IOPaintClient
from text_overlay import TextOverlay
from comfyui_client import ComfyUIClient
from font_sampler import FontSampler
from auto_detector import AutoTextDetector
from blender import NaturalBlender
from batch_processor import BatchProcessor, DESKTOP
from deskew import deskew_image
from i18n import tr, current_lang

# ── Config ────────────────────────────────────────────────────
BASE_DIR    = Path(os.environ.get("BASE_DIR", Path(__file__).parent.parent))
UPLOAD_DIR  = BASE_DIR / "temp"
OUTPUT_DIR  = BASE_DIR / "output"
INPUT_DIR   = BASE_DIR / "input"

IOPAINT_URL  = os.environ.get("IOPAINT_URL",  "http://127.0.0.1:8080")
COMFYUI_URL  = os.environ.get("COMFYUI_URL",  "http://127.0.0.1:8188")

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

for d in (UPLOAD_DIR, OUTPUT_DIR, INPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── App ───────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

iopaint   = IOPaintClient(IOPAINT_URL)
text_tool = TextOverlay()
comfyui   = ComfyUIClient(COMFYUI_URL)
sampler   = FontSampler()
detector  = AutoTextDetector()
blender   = NaturalBlender()
batch_proc= BatchProcessor(
    iopaint_url = IOPAINT_URL,
    work_dir    = BASE_DIR / "temp" / "_batch",
    log_path    = DESKTOP / "text_replacement_log.json",
)


# ── Localized error messages ──────────────────────────────────
# key: (中文, English)
_ERRORS = {
    "no_image_field":       ("缺少图片字段", "Missing image field"),
    "unsupported_file":     ("不支持的文件类型", "Unsupported file type"),
    "not_found":            ("未找到", "Not found"),
    "missing_session_mask": ("缺少 session_id 或 mask_data_url", "Missing session_id or mask_data_url"),
    "missing_source":       ("未找到源图片", "Source image not found"),
    "invalid_mask":         ("遮罩数据无效：{e}", "Invalid mask data: {e}"),
    "inpaint_failed":       ("背景修复失败：{e}", "Inpainting failed: {e}"),
    "missing_session":      ("缺少 session_id", "Missing session_id"),
    "text_overlay_failed":  ("文字叠加失败：{e}", "Text overlay failed: {e}"),
    "no_saveable":          ("没有可保存的图片", "No image available to save"),
    "missing_session_layer": ("缺少 session_id 或 text_layer_data_url", "Missing session_id or text_layer_data_url"),
    "no_base_image":        ("没有底图——请先上传图片", "No base image — upload an image first"),
    "invalid_text_layer":   ("文字图层数据无效：{e}", "Invalid text layer data: {e}"),
    "upload_first":         ("请先上传图片", "Upload an image first"),
    "invalid_mask_short":   ("遮罩无效：{e}", "Invalid mask: {e}"),
    "comfyui_failed":       ("ComfyUI 背景修复失败：{e}", "ComfyUI inpainting failed: {e}"),
    "sampling_failed":      ("文字采样失败：{e}", "Text sampling failed: {e}"),
    "detect_failed":        ("文字识别失败：{e}", "Text detection failed: {e}"),
    "missing_replacements": ("缺少 replacements 列表", "Missing replacements list"),
    "missing_boxes":        ("缺少 boxes 列表", "Missing boxes list"),
    "missing_text":         ("缺少 text 参数", "Missing text parameter"),
    "batch_missing_input":  ("需要提供 replacement_text 或 replacement_map", "replacement_text or replacement_map is required"),
    "folder_missing_path":  ("文件夹不存在：{folder}", "Folder not found: {folder}"),
    "batch_failed":         ("批量处理失败：{e}", "Batch processing failed: {e}"),
    "log_read_failed":      ("无法读取日志：{e}", "Could not read log: {e}"),
    "folder_missing":       ("文件夹不存在", "Folder not found"),
    "no_image_file":        ("没有图片文件", "No image file"),
    "invalid_pairs_json":   ("pairs JSON 格式无效：{e}", "Invalid pairs JSON: {e}"),
    "no_pairs":             ("未提供查找/替换内容", "No find/replace pairs provided"),
    "image_read_failed":    ("无法读取图片：{e}", "Could not read image: {e}"),
    "replace_failed":       ("替换失败：{e}", "Replace failed: {e}"),
    "unknown_result":       ("未知结果", "Unknown result"),
}


# ── Helpers ───────────────────────────────────────────────────
def _err(key: str, status: int = 400, **kw):
    """Localized JSON error response: {"error": "..."} with HTTP status."""
    zh, en = _ERRORS[key]
    msg = tr(zh, en)
    if kw:
        msg = msg.format(**kw)
    return jsonify({"error": msg}), status


def _ext_ok(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT


def _session_path(session_id: str) -> Path:
    p = UPLOAD_DIR / session_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _serve_image(path: Path):
    """Return image as a response."""
    return send_file(path, mimetype="image/png")


# ── Routes ────────────────────────────────────────────────────

@app.get("/")
def index():
    return render_template("index.html")


def _local_sd_models():
    """Names of local single-file SD checkpoints scanned by IOPaint."""
    cache = Path(os.getenv("MODELS_FOLDER", Path(__file__).resolve().parent.parent / "models"))
    sd_dir = cache / "iopaint_cache" / "stable_diffusion"
    try:
        return sorted(p.name for p in sd_dir.glob("*.safetensors"))
    except Exception:
        return []


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "iopaint": iopaint.health(),
        "comfyui": comfyui.health(),
        "sd_local": _local_sd_models(),
    })


@app.post("/api/upload")
def upload():
    """Upload source image. Returns session_id + image URL."""
    if "image" not in request.files:
        return _err("no_image_field", 400)

    f = request.files["image"]
    if not f.filename or not _ext_ok(f.filename):
        return _err("unsupported_file", 400)

    session_id = str(uuid.uuid4())
    dest = _session_path(session_id) / "source.png"

    # Save & convert to PNG for uniform handling.
    # Apply EXIF orientation first so canvas coords match the stored pixels
    # (phone photos often carry a rotation tag; browsers auto-rotate <img>).
    from PIL import Image, ImageOps
    img = Image.open(f.stream)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    # Auto-straighten skewed photos/scans before storing the session source:
    # table rules, OCR boxes, font sampling and replacement all assume an
    # upright document.  Failing to deskew must never block the upload.
    deskew_angle = 0.0
    try:
        import numpy as np
        rgb = np.array(img.convert("RGB"))
        rgb, deskew_angle = deskew_image(rgb)
        img = Image.fromarray(rgb)
    except Exception as e:
        log.warning("Deskew skipped: %s", e)
        deskew_angle = 0.0
    img = img.convert("RGBA")
    img.save(dest, "PNG")

    log.info("Uploaded image → session %s (%dx%d, deskew %.2f°)",
             session_id, img.width, img.height, deskew_angle)
    return jsonify({
        "session_id": session_id,
        "width": img.width,
        "height": img.height,
        "deskew_angle": round(float(deskew_angle), 2),
        "image_url": f"/api/session/{session_id}/source.png",
    })


@app.get("/api/session/<session_id>/<filename>")
def serve_session_file(session_id: str, filename: str):
    """Serve any file inside a session directory."""
    safe = secure_filename(filename)
    p = _session_path(session_id) / safe
    if not p.exists():
        return _err("not_found", 404)
    return send_file(p)


@app.post("/api/inpaint")
def inpaint():
    """
    Run IOPaint inpainting.
    Body (JSON):
      session_id   : str
      mask_data_url: str   (data:image/png;base64,…)
      model        : str   (lama | mat | zits | sd-inpainting)
      prompt       : str   (optional, only for SD model)
      step         : str   (optional 'source' → inpaint source, 'current' → inpaint latest)
    """
    data = request.get_json(force=True)
    session_id    = data.get("session_id")
    mask_data_url = data.get("mask_data_url", "")
    model         = data.get("model", "lama")
    prompt        = data.get("prompt", "seamless background, decorative pattern")
    neg_prompt    = data.get("negative_prompt") or "text, watermark, letters, words"
    source_type   = data.get("step", "source")

    if not session_id or not mask_data_url:
        return _err("missing_session_mask", 400)

    sess = _session_path(session_id)

    # Determine which image to inpaint
    if source_type == "current" and (sess / "inpainted.png").exists():
        source_path = sess / "inpainted.png"
    else:
        source_path = sess / "source.png"

    if not source_path.exists():
        return _err("missing_source", 404)

    # Save the mask from data URL
    import base64, re
    from PIL import Image
    import io

    try:
        b64_data = re.sub(r"^data:image/[^;]+;base64,", "", mask_data_url)
        mask_bytes = base64.b64decode(b64_data)
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        mask_path = sess / "mask.png"
        mask_img.save(mask_path)
    except Exception as e:
        return _err("invalid_mask", 400, e=e)

    # ── Sample original text BEFORE inpainting (so it's still visible) ──
    sample_info = None
    try:
        sample_info = sampler.sample(
            source_path=sess / "source.png",
            mask_path=mask_path,
            sample_out=sess / "text_sample.png",
        )
    except Exception as e:
        log.warning("Font sampling failed (continuing): %s", e)

    # Run inpainting
    log.info("Inpainting session %s with model=%s", session_id, model)
    out_path = sess / "inpainted.png"

    try:
        inpaint_kwargs = dict(
            image_path=source_path,
            mask_path=mask_path,
            output_path=out_path,
            model=model,
            prompt=prompt,
            negative_prompt=neg_prompt,
        )
        for key in ("sd_steps", "sd_strength", "sd_guidance"):
            if data.get(key) not in (None, ""):
                inpaint_kwargs[key] = data[key]
        # (None is never forwarded: IOPaintClient falls back to defaults.)
        iopaint.inpaint(**inpaint_kwargs)
    except Exception as e:
        log.error("IOPaint error: %s", e)
        return _err("inpaint_failed", 500, e=e)

    return jsonify({
        "image_url":   f"/api/session/{session_id}/inpainted.png",
        "mask_url":    f"/api/session/{session_id}/mask.png",
        "sample_url":  f"/api/session/{session_id}/text_sample.png" if sample_info else None,
        "sample_info": sample_info,
    })


@app.post("/api/add-text")
def add_text():
    """
    Composite text onto the current image.
    Body (JSON):
      session_id  : str
      source      : 'inpainted' | 'source' | 'with_text'
      text        : str
      x, y        : int   (top-left of text box, 0..width/height)
      font_size   : int
      font_family : str   (font name or path)
      color       : str   (hex #rrggbb or rgba)
      bold        : bool
      italic      : bool
      stroke_width: int   (outline thickness, 0 = none)
      stroke_color: str
      align       : 'left' | 'center' | 'right'
      opacity     : float (0-1)
    """
    data = request.get_json(force=True)
    session_id = data.get("session_id")
    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    source_name = data.get("source", "inpainted")

    if source_name == "inpainted" and (sess / "inpainted.png").exists():
        src = sess / "inpainted.png"
    elif (sess / "with_text.png").exists():
        src = sess / "with_text.png"
    else:
        src = sess / "source.png"

    if not src.exists():
        return _err("missing_source", 404)

    # Optional fit_bbox: [x0, y0, x1, y1] — when given, auto-scale to fill
    fit_bbox = data.get("fit_bbox")
    if fit_bbox and isinstance(fit_bbox, list) and len(fit_bbox) == 4:
        fit_bbox = tuple(int(v) for v in fit_bbox)
    else:
        fit_bbox = None

    # Optional original-ink box: [x0, y0, x1, y1] — the renderer aligns the
    # drawn glyphs' ink to it instead of the padded OCR box corner.
    ink_bbox = data.get("ink_bbox")
    if ink_bbox and isinstance(ink_bbox, list) and len(ink_bbox) == 4:
        try:
            ink_bbox = tuple(int(round(float(v))) for v in ink_bbox)
        except (TypeError, ValueError):
            ink_bbox = None
    else:
        ink_bbox = None

    out_path = sess / "with_text.png"
    rendered = {}
    try:
        rendered = text_tool.add_text(
            source_path=src,
            output_path=out_path,
            text=data.get("text", ""),
            x=int(data.get("x", 50)),
            y=int(data.get("y", 50)),
            font_size=int(data.get("font_size", 48)),
            font_family=data.get("font_family", ""),
            color=data.get("color", "#000000"),
            bold=bool(data.get("bold", False)),
            italic=bool(data.get("italic", False)),
            stroke_width=int(data.get("stroke_width", 0)),
            stroke_color=data.get("stroke_color", "#ffffff"),
            align=data.get("align", "left"),
            opacity=float(data.get("opacity", 1.0)),
            fit_bbox=fit_bbox,
            weight=data.get("weight"),
            underline=bool(data.get("underline", False)),
            strikethrough=bool(data.get("strikethrough", False)),
            letter_spacing=float(data.get("letter_spacing", 0) or 0),
            line_height=float(data.get("line_height", 0) or 0),
            rotation=float(data.get("rotation", 0) or 0),
            shadow=data.get("shadow"),
            box_width=data.get("box_width"),
            box_height=data.get("box_height"),
            target_core_h=data.get("target_core_h"),
            edge_soften=data.get("edge_soften"),
            cell_width=data.get("cell_width"),
            ink_bbox=ink_bbox,
        ) or {}
    except Exception as e:
        log.error("Text overlay error: %s", e)
        return _err("text_overlay_failed", 500, e=e)

    return jsonify({
        "image_url": f"/api/session/{session_id}/with_text.png",
        "rendered": rendered,
    })


@app.post("/api/undo-text")
def undo_text():
    """Revert with_text.png back to the inpainted base (or the source)."""
    data = request.get_json(force=True)
    session_id = data.get("session_id")
    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    # Drop the composed result so /api/save falls back to the stage below.
    wt = sess / "with_text.png"
    if wt.exists():
        try:
            wt.unlink()
        except OSError:
            pass
    if (sess / "inpainted.png").exists():
        return jsonify({"image_url": f"/api/session/{session_id}/inpainted.png"})
    return jsonify({"image_url": f"/api/session/{session_id}/source.png"})


@app.post("/api/save")
def save():
    """
    Copy final image to output/ with a meaningful name.
    Body (JSON):
      session_id: str
      filename  : str  (optional custom name)
    Returns download URL.
    """
    data = request.get_json(force=True)
    session_id = data.get("session_id")
    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)

    # Pick the most-processed version
    for candidate in ("with_text.png", "inpainted.png", "source.png"):
        p = sess / candidate
        if p.exists():
            final = p
            break
    else:
        return _err("no_saveable", 404)

    # Determine output filename
    custom = data.get("filename", "").strip()
    if custom:
        fname = secure_filename(custom)
        if not fname.lower().endswith(".png"):
            fname += ".png"
    else:
        fname = f"edited_{session_id[:8]}.png"

    out_path = OUTPUT_DIR / fname
    import shutil
    shutil.copy2(final, out_path)
    log.info("Saved → %s", out_path)

    return jsonify({
        "saved_path": str(out_path),
        "download_url": f"/api/download/{fname}",
        "filename": fname,
    })


@app.post("/api/compose-text")
def compose_text():
    """
    Composite a browser-rendered text layer onto the inpainted image.

    The browser renders the text using HTML5 Canvas (so the exact font/size
    shown as the ghost preview becomes the final output — no PIL/Canvas
    rendering mismatch).

    Body (JSON):
      session_id:           str
      text_layer_data_url:  data:image/png;base64,... (full-res RGBA text layer)
    """
    data = request.get_json(force=True)
    session_id     = data.get("session_id")
    text_layer_url = data.get("text_layer_data_url", "")

    if not session_id or not text_layer_url:
        return _err("missing_session_layer", 400)

    sess = _session_path(session_id)

    # Pick base: prefer inpainted, fall back to source
    if (sess / "inpainted.png").exists():
        base_path = sess / "inpainted.png"
    else:
        base_path = sess / "source.png"

    if not base_path.exists():
        return _err("no_base_image", 404)

    # Decode the data-URL text layer
    import base64, re, io
    from PIL import Image
    try:
        b64 = re.sub(r"^data:image/[^;]+;base64,", "", text_layer_url)
        layer_bytes = base64.b64decode(b64)
        text_layer = Image.open(io.BytesIO(layer_bytes)).convert("RGBA")
    except Exception as e:
        return _err("invalid_text_layer", 400, e=e)

    # Composite
    base = Image.open(base_path).convert("RGBA")
    if text_layer.size != base.size:
        # Resize to match base if mismatched
        text_layer = text_layer.resize(base.size, Image.LANCZOS)
    out  = Image.alpha_composite(base, text_layer)

    out_path = sess / "with_text.png"
    out.convert("RGBA").save(out_path, "PNG")
    log.info("Composed text layer → %s", out_path)

    return jsonify({"image_url": f"/api/session/{session_id}/with_text.png"})


@app.get("/api/download/<filename>")
def download(filename: str):
    safe = secure_filename(filename)
    p = OUTPUT_DIR / safe
    if not p.exists():
        return _err("not_found", 404)
    return send_file(p, as_attachment=True, download_name=safe)


@app.post("/api/comfyui/inpaint")
def comfyui_inpaint():
    """
    Run the SD-inpainting workflow via ComfyUI API.
    Body: same as /api/inpaint but routed through ComfyUI.
    """
    data = request.get_json(force=True)
    session_id    = data.get("session_id")
    mask_data_url = data.get("mask_data_url", "")
    prompt        = data.get("prompt", "")

    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    source_path = sess / "source.png"
    mask_path   = sess / "mask.png"

    if not source_path.exists():
        return _err("upload_first", 404)

    # Save mask
    import base64, re, io
    from PIL import Image
    try:
        b64_data = re.sub(r"^data:image/[^;]+;base64,", "", mask_data_url)
        mask_bytes = base64.b64decode(b64_data)
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask_img.save(mask_path)
    except Exception as e:
        return _err("invalid_mask_short", 400, e=e)

    # Sample text first
    sample_info = None
    try:
        sample_info = sampler.sample(
            source_path=source_path,
            mask_path=mask_path,
            sample_out=sess / "text_sample.png",
        )
    except Exception as e:
        log.warning("Font sampling failed (continuing): %s", e)

    out_path = sess / "inpainted.png"
    try:
        comfyui.run_inpaint_workflow(
            image_path=source_path,
            mask_path=mask_path,
            output_path=out_path,
            prompt=prompt,
            workflow_path=BASE_DIR / "workflows" / "sd_inpaint.json",
        )
    except Exception as e:
        log.error("ComfyUI error: %s", e)
        return _err("comfyui_failed", 500, e=e)

    return jsonify({
        "image_url":   f"/api/session/{session_id}/inpainted.png",
        "sample_url":  f"/api/session/{session_id}/text_sample.png" if sample_info else None,
        "sample_info": sample_info,
    })


@app.post("/api/sample-text")
def sample_text():
    """
    Standalone text sampling endpoint — analyzes the masked region of
    the source image to detect font properties (color, size, weight,
    skew, best matching font family).

    Body (JSON):
      session_id   : str
      mask_data_url: str   (data:image/png;base64,…)

    Returns the same sample_info dict that /api/inpaint returns,
    plus a sample_url for the cropped preview image.
    """
    data = request.get_json(force=True)
    session_id = data.get("session_id")
    mask_data_url = data.get("mask_data_url", "")

    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    source_path = sess / "source.png"
    if not source_path.exists():
        return _err("missing_source", 404)

    # Save mask
    import base64, re, io
    from PIL import Image
    try:
        b64 = re.sub(r"^data:image/[^;]+;base64,", "", mask_data_url)
        mask_img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
        mask_path = sess / "mask.png"
        mask_img.save(mask_path)
    except Exception as e:
        return _err("invalid_mask_short", 400, e=e)

    try:
        info = sampler.sample(
            source_path=source_path,
            mask_path=mask_path,
            sample_out=sess / "text_sample.png",
        )
    except Exception as e:
        log.error("Sampling failed: %s", e)
        return _err("sampling_failed", 500, e=e)

    return jsonify({
        "sample_url":  f"/api/session/{session_id}/text_sample.png",
        "sample_info": info,
    })


@app.post("/api/analyze-text")
def analyze_text():
    """
    Analyze one or more text regions in the session's source image and
    return the detected typography state for each region.

    This is the "click a text → know its font/color/size/state" endpoint
    used by the new single-click replace workflow. It does NOT inpaint
    anything — it only samples the original pixels.

    Body (JSON):
      session_id : str
      boxes      : [[x0,y0,x1,y1], …]   # optional
      box        : [x0,y0,x1,y1]        # optional single-box form
      ocr        : [str, …]             # optional per-box OCR hints

    Returns:
      results: [{
        box, bbox, mask_bbox, sample_url,
        color, bg_color, font_size, bold, weight, italic,
        underline, strikethrough, is_serif,
        rotation, letter_spacing, line_height,
        stroke_width, stroke_color, shadow,
        best_family, matches, ocr_text
      }, …]
    """
    data       = request.get_json(force=True)
    session_id = data.get("session_id")
    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    src  = sess / "source.png"
    if not src.exists():
        return _err("missing_source", 404)

    boxes = data.get("boxes")
    if data.get("box") and isinstance(data.get("box"), list):
        boxes = [data.get("box")]
    if not boxes or not isinstance(boxes, list):
        return _err("missing_boxes", 400)

    hints = data.get("ocr") or []
    from PIL import Image as _PIL_Image
    import numpy as _np
    from mask_utils import refine_box_to_mask

    img_rgb = _np.array(_PIL_Image.open(src).convert("RGB"))
    H, W = img_rgb.shape[:2]

    results = []
    for idx, b in enumerate(boxes):
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        x0, y0, x1, y1 = [int(v) for v in b]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue

        mask = refine_box_to_mask(img_rgb, [x0, y0, x1, y1], dilate=2)
        if not mask.any():
            mask[y0:y1, x0:x1] = 255
        mask_path = sess / f"an_mask_{idx}.png"
        _PIL_Image.fromarray(mask).save(mask_path)

        hint = ""
        if isinstance(hints, list) and idx < len(hints) and hints[idx]:
            hint = str(hints[idx])
        if not hint:
            # Find the OCR text that overlaps this box the most.
            try:
                best_t, best_cov = "", 0.0
                for ln in sampler.local_ocr.detect_lines(src):
                    bx0, by0, bx1, by1 = ln["bbox"]
                    ix0, iy0 = max(bx0, x0), max(by0, y0)
                    ix1, iy1 = min(bx1, x1), min(by1, y1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    cov = (ix1 - ix0) * (iy1 - iy0) / float(
                        max(1, (bx1 - bx0) * (by1 - by0)))
                    if cov > best_cov:
                        best_cov, best_t = cov, ln["text"]
                if best_cov >= 0.35:
                    hint = best_t
            except Exception as e:
                log.debug("analyze_text OCR overlap failed: %s", e)

        try:
            info = sampler.sample(
                source_path=src,
                mask_path=mask_path,
                sample_out=sess / f"text_sample_{idx}.png",
                n_font_matches=5,
                ocr_hint=hint,
            )
        except Exception as e:
            log.error("Analyze box %d failed: %s", idx, e)
            info = dict(sampler._empty_result())

        results.append({
            "box": [x0, y0, x1, y1],
            "sample_url": f"/api/session/{session_id}/text_sample_{idx}.png",
            **info,
        })

    return jsonify({"results": results, "count": len(results)})


@app.get("/api/fonts")
def list_fonts():
    """Return list of available system fonts."""
    fonts = text_tool.list_fonts()
    return jsonify({"fonts": fonts})


@app.get("/api/fonts/bundled")
def list_bundled_fonts():
    """Fonts shipped inside app/fonts (e.g. Zen Old Mincho).  The browser
    loads them via FontFace so the canvas preview matches the server render."""
    from text_overlay import APP_FONT_DIR, _iter_font_files
    items = []
    if APP_FONT_DIR.exists():
        for p in sorted(_iter_font_files(APP_FONT_DIR)):
            items.append({"name": p.stem, "url": f"/api/fonts/file/{p.name}"})
    return jsonify({"fonts": items})


@app.get("/api/fonts/file/<path:filename>")
def bundled_font_file(filename):
    from text_overlay import APP_FONT_DIR
    return send_from_directory(APP_FONT_DIR, filename)


@app.get("/api/font-preview")
def font_preview():
    """Render a short sample of `text` in `family` as a PNG thumbnail (used
    by the "相似字体" candidate cards in the right panel)."""
    family = request.args.get("family", "")
    text = (request.args.get("text") or "Aa").strip()[:40] or "Aa"
    try:
        size = int(request.args.get("size", 30))
    except (TypeError, ValueError):
        size = 30
    size = max(10, min(80, size))
    color = request.args.get("color", "#222222")
    bg = request.args.get("bg", "#eef1f7")
    from PIL import Image as _Img, ImageDraw as _Draw, ImageColor as _IC
    try:
        rgb = _IC.getrgb(color)
    except Exception:
        rgb = (34, 34, 34)
    try:
        bgr = _IC.getrgb(bg)
    except Exception:
        bgr = (238, 241, 247)
    W, H = 360, 84
    img = _Img.new("RGB", (W, H), bgr)
    draw = _Draw.Draw(img)
    fs = size
    bb = (0, 0, W, H)
    font = None
    for _ in range(14):
        font = text_tool._load_font(family, fs, False, False, text)
        try:
            bb = draw.textbbox((0, 0), text, font=font)
        except Exception:
            bb = (0, 0, fs * max(1, len(text)) * 6 // 10, fs)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= W - 28 and th <= H - 16:
            break
        fs = max(10, int(fs * 0.85))
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x = (W - tw) // 2 - bb[0]
    y = (H - th) // 2 - bb[1]
    try:
        draw.text((x, y), text, font=font, fill=rgb)
    except Exception as e:
        log.warning("font-preview draw failed for %s: %s", family, e)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    resp = send_file(buf, mimetype="image/png")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


# ── Static file shortcut (for output preview) ─────────────────
@app.get("/output/<path:filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


# ═══════════════════════════════════════════════════════════════
# ADVANCED TEXT REPLACEMENT — new endpoints
# ═══════════════════════════════════════════════════════════════

@app.post("/api/auto-detect")
def auto_detect():
    """
    Automatically detect all text regions in the session's source image.

    Body (JSON):
      session_id : str
      use_groq   : bool  (default true — use Groq vision for OCR)

    Returns:
      boxes        : [[x0,y0,x1,y1], …]  pixel-space bounding boxes
      mask_url     : URL to the generated mask PNG
      ocr          : ["text1", …]          per-box OCR strings (may be "")
      total_regions: int
      method       : "mser+groq" | "mser" | "gradient" | "groq" | "none"
    """
    data       = request.get_json(force=True)
    session_id = data.get("session_id")
    use_groq   = bool(data.get("use_groq", True))

    if not session_id:
        return _err("missing_session", 400)

    sess = _session_path(session_id)
    src  = sess / "source.png"
    if not src.exists():
        return _err("upload_first", 404)

    mask_out = sess / "auto_mask.png"
    try:
        result = detector.detect(
            image_path = src,
            mask_out   = mask_out,
            use_groq   = use_groq,
        )
    except Exception as e:
        log.error("Auto-detect error: %s", e)
        return _err("detect_failed", 500, e=e)

    return jsonify({
        "boxes":         result["boxes"],
        "mask_url":      f"/api/session/{session_id}/auto_mask.png" if mask_out.exists() else None,
        "ocr":           result["ocr"],
        "total_regions": result["total_regions"],
        "method":        result["method"],
        "image_size":    result["image_size"],
    })


@app.post("/api/auto-replace")
def auto_replace():
    """
    Full auto-replace pipeline in a single call (single image, session-based):
      1. Use the pre-computed mask from /api/auto-detect (or auto-detect now)
      2. Inpaint background
      3. Sample font for each region
      4. Render + naturally blend replacement text
      5. Save as with_text.png in the session

    Body (JSON):
      session_id       : str
      replacements     : [{"box":[x0,y0,x1,y1],"text":"…","color":"#hex","font_size":int}, …]
                         — one entry per detected region (use /api/auto-detect first)
      model            : str  (lama | mat | zits | sd-inpainting)
      prompt           : str
      font_size_override: int | null
      color_override   : str | null

    Returns:
      image_url: URL to the composited result
    """
    import base64, re, io as _io

    data             = request.get_json(force=True)
    session_id       = data.get("session_id")
    replacements     = data.get("replacements", [])
    model            = data.get("model", "lama")
    prompt           = data.get("prompt", "")
    font_size_ov     = data.get("font_size_override")
    color_ov         = data.get("color_override")

    if not session_id:
        return _err("missing_session", 400)
    if not replacements:
        return _err("missing_replacements", 400)

    sess      = _session_path(session_id)
    src       = sess / "source.png"
    mask_path = sess / "auto_mask.png"

    if not src.exists():
        return _err("missing_source", 404)

    from PIL import Image as _PIL_Image
    import numpy as _np

    src_img = _PIL_Image.open(src).convert("RGBA")
    W, H    = src_img.size

    # Build a combined STROKE-LEVEL mask from the replacement boxes
    from mask_utils import boxes_to_mask
    src_rgb = _np.array(src_img.convert("RGB"))
    box_list = []
    for rep in replacements:
        b = rep.get("box", [])
        if len(b) == 4:
            box_list.append([int(v) for v in b])
    m_arr = boxes_to_mask(src_rgb, box_list, dilate=2)
    _PIL_Image.fromarray(m_arr).save(mask_path)

    # Inpaint
    inpainted = sess / "inpainted.png"
    try:
        iopaint.inpaint(
            image_path = src,
            mask_path  = mask_path,
            output_path= inpainted,
            model      = model,
            prompt     = prompt or "seamless background texture, no text",
            negative_prompt = "text, letters, watermark",
        )
    except Exception as e:
        log.error("Inpaint error in auto-replace: %s", e)
        import shutil as _shutil
        _shutil.copy2(src, inpainted)   # fallback

    # Render + blend each region
    current_base = inpainted
    results      = []

    for idx, rep in enumerate(replacements):
        b    = rep.get("box", [])
        text = str(rep.get("text", "")).strip()
        if len(b) != 4 or not text:
            continue

        x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)

        # Per-region STROKE mask (only the text pixels get restored/blended)
        reg_mask = sess / f"reg_mask_{idx}.png"
        rm = boxes_to_mask(src_rgb, [[x0, y0, x1, y1]], dilate=2)
        if not rm.any():
            rm = _np.zeros((H, W), dtype=_np.uint8)
            rm[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
        _PIL_Image.fromarray(rm).save(reg_mask)

        # Font sample from original source
        sample = None
        try:
            sample = sampler.sample(
                source_path = src,
                mask_path   = reg_mask,
                sample_out  = sess / f"adv_sample_{idx}.png",
                ocr_hint    = rep.get("ocr_text", ""),
            )
        except Exception as e:
            log.warning("Font sample failed region %d: %s", idx, e)

        font_family = rep.get("font_family") or (
            sample.get("best_family", "") if sample else "")
        font_size   = font_size_ov or rep.get("font_size") or (
            sample.get("font_size", max(8, bh)) if sample else max(8, bh)
        )
        color       = color_ov or rep.get("color") or (
            sample.get("color", "#000000") if sample else "#000000"
        )
        bold        = rep.get("bold", sample.get("bold", False) if sample else False)
        italic      = rep.get("italic", sample.get("italic", False) if sample else False)
        weight      = rep.get("weight", sample.get("weight", 400) if sample else 400)
        underline   = rep.get("underline", sample.get("underline", False) if sample else False)
        strike      = rep.get("strikethrough",
                              sample.get("strikethrough", False) if sample else False)
        tracking    = rep.get("letter_spacing",
                              sample.get("letter_spacing", 0) if sample else 0)
        line_h      = rep.get("line_height",
                              sample.get("line_height", 1.2) if sample else 1.2)
        rotation    = rep.get("rotation", sample.get("rotation", 0) if sample else 0)
        shadow      = rep.get("shadow", sample.get("shadow") if sample else None)

        text_layer = sess / f"adv_layer_{idx}.png"
        merged_out = sess / f"adv_merged_{idx}.png"

        try:
            text_tool.add_text(
                source_path = current_base,
                output_path = text_layer,
                text        = text,
                x=x0, y=y0,
                font_size   = int(font_size),
                font_family = font_family,
                color       = color,
                bold        = bold,
                italic      = italic,
                stroke_width= 0,
                stroke_color= "#ffffff",
                align       = "left",
                opacity     = 1.0,
                fit_bbox    = (x0, y0, x1, y1),
                weight      = weight,
                underline   = underline,
                strikethrough = strike,
                letter_spacing = tracking,
                line_height = line_h,
                rotation    = rotation,
                shadow      = shadow,
                box_width   = bw,
                box_height  = bh,
                ink_bbox    = (tuple(int(round(float(v))) for v in sample["bbox"])
                               if sample and sample.get("bbox")
                               and len(sample["bbox"]) == 4 else None),
            )
            blender.blend(
                base_path        = current_base,
                text_layer_path  = text_layer,
                mask_path        = reg_mask,
                output_path      = merged_out,
                feather_radius   = 2,
                noise_match      = True,
                brightness_match = True,
            )
            current_base = merged_out
            results.append({"region": b, "text": text, "status": "ok"})
        except Exception as e:
            log.error("Render/blend error region %d: %s", idx, e)
            results.append({"region": b, "text": text, "status": "error", "error": str(e)})

    # Copy final to with_text.png
    import shutil as _shutil2
    final_out = sess / "with_text.png"
    _shutil2.copy2(current_base, final_out)

    return jsonify({
        "image_url": f"/api/session/{session_id}/with_text.png",
        "results":   results,
    })


@app.post("/api/replace-region")
def replace_region():
    """
    One-click text replacement for a single selected region — the core of
    the click-to-replace workflow.

    Instead of "paint mask → inpaint background → add text", the client
    sends the box of the text the user picked and the replacement text.
    The server:
      1. builds a stroke-level mask inside the box (auto positioned),
      2. inpaints only those strokes (no background smearing),
      3. samples the original typography state (font / color / size /
         weight / italic / decorations / spacing / rotation / shadow),
      4. renders the replacement text with that state (or overrides),
      5. returns the new image + the applied style.

    Body (JSON):
      session_id : str
      box        : [x0,y0,x1,y1]          # original text region
      text       : str                    # replacement text
      ocr_text   : str                     # original text (optional hint)
      source     : "source" | "current"    # which base to work from
                                           # (default "source")
      model      : str                     # inpaint model (default lama)
      prompt     : str                     # optional positive prompt
      style      : { ... }                 # overrides for sampled style
      auto_fit   : bool                    # fit text to the box (default true)
      save_stage : str                     # filename of the working stage
                                           # (default "result.png")

    Returns:
      image_url  : URL of the updated working image
      sample     : the analyzed style dict
      applied    : the style actually used for rendering
      mask_url   : URL of the stroke mask used
    """
    data       = request.get_json(force=True)
    session_id = data.get("session_id")
    box        = data.get("box")
    text       = data.get("text")
    if not session_id:
        return _err("missing_session", 400)
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return _err("missing_boxes", 400)
    if text is None:
        return _err("missing_text", 400)

    sess = _session_path(session_id)
    src  = sess / "source.png"
    if not src.exists():
        return _err("missing_source", 404)

    # Base image: the latest working image by default (so successive single
    # region replacements accumulate), or explicitly the original source.
    base_name = data.get("source", "current")
    if base_name == "source":
        base_path = src
    else:
        cand = sess / "with_text.png"
        if not cand.exists():
            cand = sess / "inpainted.png"
        base_path = cand if cand.exists() else src

    x0, y0, x1, y1 = [int(v) for v in box]
    from PIL import Image as _PIL_Image
    import numpy as _np
    import shutil as _shutil
    from mask_utils import refine_box_to_mask

    src_rgb = _np.array(_PIL_Image.open(src).convert("RGB"))
    H, W = src_rgb.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return _err("missing_boxes", 400)

    # 1) Mask + base for the region.  On a flat paper background (printed
    #    forms / documents photographed or scanned) a smooth polynomial fill
    #    reproduces the paper exactly — no generative model, no ghost glyphs,
    #    table rules stay intact.  Otherwise fall back to IOPaint.
    try:
        base_rgb = _np.array(_PIL_Image.open(base_path).convert("RGB"))
    except Exception:
        base_rgb = src_rgb
    mask = refine_box_to_mask(base_rgb, [x0, y0, x1, y1], dilate=2)
    if not mask.any():
        mask[y0:y1, x0:x1] = 255
    mask_path = sess / "region_mask.png"
    _PIL_Image.fromarray(mask).save(mask_path)

    # 2) Sample original typography state from the SOURCE pixels
    try:
        sample = sampler.sample(
            source_path=src,
            mask_path=mask_path,
            sample_out=sess / "region_sample.png",
            ocr_hint=str(data.get("ocr_text") or ""),
        )
    except Exception as e:
        log.warning("replace-region sample failed: %s", e)
        sample = dict(sampler._empty_result())

    # 3) Erase the original text: flat-paper fast path first, else IOPaint
    inpainted = sess / "inpainted.png"
    model = data.get("model", "lama")
    from mask_utils import paper_fill_for_box
    fill_rgb, fill_mask, fill_stats = paper_fill_for_box(
        base_rgb, [x0, y0, x1, y1], mask=None,
        protect_rules=True)
    if fill_rgb is not None:
        # also save the grown fill mask for inspection / debugging
        _PIL_Image.fromarray(fill_mask).save(mask_path)
        _PIL_Image.fromarray(fill_rgb).save(inpainted)
        log.info("replace-region: flat paper fill used (%s)", fill_stats)
    else:
        log.info("replace-region: paper fill rejected (%s) → IOPaint", fill_stats)
        try:
            inpaint_kw = dict(
                image_path=base_path,
                mask_path=mask_path,
                output_path=inpainted,
                model=model,
                prompt=data.get("prompt") or "seamless background texture, no text",
                negative_prompt=data.get("negative_prompt") or "text, letters, watermark",
            )
            for key in ("sd_steps", "sd_strength", "sd_guidance"):
                if data.get(key) not in (None, ""):
                    inpaint_kw[key] = data[key]
            iopaint.inpaint(**inpaint_kw)
        except Exception as e:
            log.error("replace-region inpaint failed: %s", e)
            _shutil.copy2(base_path, inpainted)

    # 4) Merge sampled style + overrides
    style_in = data.get("style") or {}
    applied = {
        "font_family": style_in.get("font_family") or sample.get("best_family", ""),
        "color": style_in.get("color") or sample.get("color", "#000000"),
        "font_size": int(style_in.get("font_size") or sample.get("font_size", 48)),
        "bold": bool(style_in.get("bold", sample.get("bold", False))),
        "italic": bool(style_in.get("italic", sample.get("italic", False))),
        "weight": int(style_in.get("weight") or sample.get("weight", 400)),
        "underline": bool(style_in.get("underline", sample.get("underline", False))),
        "strikethrough": bool(style_in.get("strikethrough",
                                            sample.get("strikethrough", False))),
        "letter_spacing": float(style_in.get("letter_spacing",
                                             sample.get("letter_spacing", 0) or 0)),
        "line_height": float(style_in.get("line_height",
                                          sample.get("line_height", 1.2) or 1.2)),
        "rotation": float(style_in.get("rotation", sample.get("rotation", 0) or 0)),
        "stroke_width": int(style_in.get("stroke_width",
                                         sample.get("stroke_width", 0) or 0)),
        "stroke_color": style_in.get("stroke_color") or sample.get("stroke_color", "#ffffff"),
        "shadow": style_in.get("shadow", sample.get("shadow")),
        "align": style_in.get("align", "left"),
        "opacity": float(style_in.get("opacity", 1.0)),
    }

    # Original ink box (glyph extent without the OCR box padding).  The
    # renderer aligns the replacement's own ink to it so the new text lands
    # where the old glyphs sat instead of at the padded box corner.
    ink_bbox = None
    try:
        sb = sample.get("bbox")
        if sb and len(sb) == 4:
            ix0, iy0, ix1, iy1 = [int(round(float(v))) for v in sb]
            if (ix1 > ix0 and iy1 > iy0 and ix0 >= 0 and iy0 >= 0
                    and ix1 <= W and iy1 <= H
                    and x0 - 12 <= (ix0 + ix1) / 2 <= x1 + 12
                    and y0 - 12 <= (iy0 + iy1) / 2 <= y1 + 12):
                ink_bbox = (ix0, iy0, ix1, iy1)
    except (TypeError, ValueError):
        ink_bbox = None
    if ink_bbox:
        applied["ink_bbox"] = list(ink_bbox)

    auto_fit = bool(data.get("auto_fit", True))
    out_path = sess / (data.get("save_stage") or "result.png")

    # Manual placement (auto_fit off): the UI's X / Y override the box origin
    # so dragging the position fields on the right actually moves the text.
    draw_x, draw_y = x0, y0
    if not auto_fit:
        try:
            if data.get("x") is not None:
                draw_x = int(round(float(data["x"])))
            if data.get("y") is not None:
                draw_y = int(round(float(data["y"])))
        except (TypeError, ValueError):
            pass
    applied["x"] = draw_x
    applied["y"] = draw_y

    # Echo the sampled core glyph height — the UI preview uses it to mirror
    # height-first auto-fit even before the backend render.
    if sample.get("actual_core_h"):
        applied["actual_core_h"] = sample.get("actual_core_h")
    if sample.get("cell_width"):
        applied["cell_width"] = sample.get("cell_width")
    if sample.get("solid_frac") is not None:
        applied["solid_frac"] = sample.get("solid_frac")

    # Matching edge softening: crisp digital art scores solid_frac ≈ 0.44–0.48
    # (measured on synthetic PNGs), a scanned/photographed form scores
    # 0.11–0.29 because the capture chain blurs every ink edge.  Render the
    # replacement with a matching micro-blur (0..0.75 px) so it blends in
    # instead of looking razor-sharp among soft neighbours.
    edge_soften = 0.0
    try:
        sf = float((sample or {}).get("solid_frac"))
        if sf < 0.42:
            edge_soften = max(0.0, min(0.75, (0.42 - sf) / 0.27 * 0.75))
    except (TypeError, ValueError):
        edge_soften = 0.0
    # Fixed-advance (cell) rendering already resamples condensed glyphs and
    # keeps the ink mass close to the original, so the scan-matching blur
    # must be capped: at solid_frac≈0.14 the raw value 0.75 px brightens the
    # replacement to ~1.5× the original ink coverage (measured: 2041 vs 1438
    # dark px) and looks smeared.  0.35 px matches the neighbour softness
    # without inflating the strokes.
    if sample.get("cell_width") and edge_soften > 0.35:
        edge_soften = 0.35

    # Keep the inpainted base for later undo, then render text on top.
    stage_base = sess / "_stage_base.png"
    _shutil.copy2(inpainted, stage_base)

    rendered = {}
    try:
        rendered = text_tool.add_text(
            source_path=stage_base,
            output_path=out_path,
            text=str(text),
            x=draw_x, y=draw_y,
            font_size=applied["font_size"],
            font_family=applied["font_family"],
            color=applied["color"],
            bold=applied["bold"],
            italic=applied["italic"],
            stroke_width=applied["stroke_width"],
            stroke_color=applied["stroke_color"],
            align=applied["align"],
            opacity=applied["opacity"],
            fit_bbox=(x0, y0, x1, y1) if auto_fit else None,
            weight=applied["weight"],
            underline=applied["underline"],
            strikethrough=applied["strikethrough"],
            letter_spacing=applied["letter_spacing"],
            line_height=applied["line_height"],
            rotation=applied["rotation"],
            shadow=applied["shadow"],
            box_width=(x1 - x0) if auto_fit else None,
            box_height=(y1 - y0) if auto_fit else None,
            target_core_h=(sample.get("actual_core_h")
                           if auto_fit else None),
            edge_soften=edge_soften,
            cell_width=(sample.get("cell_width")
                        if auto_fit else None),
            ink_bbox=(ink_bbox if auto_fit else None),
        ) or {}
    except Exception as e:
        log.error("replace-region render failed: %s", e)
        return _err("text_overlay_failed", 500, e=e)

    # Reflect the real rendered size / condensing in the applied style so the
    # UI preview and subsequent edits stay in sync with the pixels.
    if rendered.get("font_size"):
        applied["font_size"] = int(rendered["font_size"])
    if rendered.get("squeeze") is not None:
        applied["squeeze"] = float(rendered["squeeze"])
    if rendered.get("cell_width"):
        applied["cell_width"] = float(rendered["cell_width"])
    if rendered.get("ink_shift"):
        applied["ink_shift"] = rendered["ink_shift"]
    if sample.get("actual_core_h"):
        applied["actual_core_h"] = sample.get("actual_core_h")
    if edge_soften:
        applied["edge_soften"] = round(float(edge_soften), 2)
    if sample.get("solid_frac") is not None:
        applied["solid_frac"] = sample.get("solid_frac")

    _shutil.copy2(out_path, sess / "with_text.png")

    return jsonify({
        "image_url": f"/api/session/{session_id}/{out_path.name}",
        "mask_url":  f"/api/session/{session_id}/region_mask.png",
        "sample":    sample,
        "applied":   applied,
    })


@app.post("/api/batch/process")
def batch_process():
    """
    Run batch replacement on all images in ~/Desktop (or a specified folder).

    Body (JSON):
      replacement_text    : str   — replacement for ALL detected text ("*" wildcard)
      replacement_map     : dict  — optional fine-grained map {"orig":"new", …}
      folder              : str   — optional folder path (default ~/Desktop)
      model               : str   — iopaint model (default "lama")
      prompt              : str
      font_size_override  : int | null
      color_override      : str | null

    Returns a summary dict with per-file results.
    This call may take several minutes — it runs synchronously (use AJAX + polling
    for the log endpoint to check progress).
    """
    data              = request.get_json(force=True)
    replacement_text  = data.get("replacement_text", "").strip()
    replacement_map   = data.get("replacement_map",  {})
    folder_str        = data.get("folder", str(DESKTOP))
    model             = data.get("model",  "lama")
    prompt            = data.get("prompt", "")
    font_size_ov      = data.get("font_size_override")
    color_ov          = data.get("color_override")

    if not replacement_text and not replacement_map:
        return _err("batch_missing_input", 400)

    folder = Path(folder_str).expanduser()
    if not folder.exists():
        return _err("folder_missing_path", 400, folder=folder)

    # Build replacement map
    if replacement_text and not replacement_map:
        replacement_map = {"*": replacement_text}
    elif replacement_text and "*" not in replacement_map:
        replacement_map["*"] = replacement_text

    log.info("Batch processing %s with map=%s model=%s", folder, replacement_map, model)

    try:
        summary = batch_proc.process_folder(
            folder           = folder,
            replacement_map  = replacement_map,
            model            = model,
            prompt           = prompt,
            font_size_override = int(font_size_ov) if font_size_ov else None,
            color_override   = color_ov or None,
        )
    except Exception as e:
        log.error("Batch process error: %s", e)
        return _err("batch_failed", 500, e=e)

    return jsonify(summary)


@app.get("/api/batch/log")
def batch_log():
    """Return the contents of the JSON batch log file."""
    log_path = DESKTOP / "text_replacement_log.json"
    if not log_path.exists():
        return jsonify({"runs": [], "log_path": str(log_path)})
    try:
        data = json.loads(log_path.read_text("utf-8"))
        if not isinstance(data, list):
            data = [data]
        return jsonify({"runs": data, "log_path": str(log_path)})
    except Exception as e:
        return _err("log_read_failed", 500, e=e)


@app.get("/api/batch/scan")
def batch_scan():
    """
    Scan ~/Desktop (or ?folder=…) for processable images.
    Returns their names and sizes — useful for previewing what will be processed.
    """
    folder_str = request.args.get("folder", str(DESKTOP))
    folder     = Path(folder_str).expanduser()
    if not folder.exists():
        return _err("folder_missing", 400)

    from batch_processor import ALLOWED_EXT
    images = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT and not p.stem.endswith("_edited"):
            stat = p.stat()
            images.append({
                "name": p.name,
                "path": str(p),
                "size_kb": round(stat.st_size / 1024, 1),
            })

    return jsonify({
        "folder": str(folder),
        "images": images,
        "count":  len(images),
    })


# ═══════════════════════════════════════════════════════════════
# FIND & REPLACE WORD — browser-facing endpoint
# ═══════════════════════════════════════════════════════════════

@app.post("/api/replace-word")
def replace_word_endpoint():
    """
    Find a word in an uploaded image and replace it (no manual masking).

    Accepts multipart/form-data:
      image       : image file (PNG / JPG / WEBP / BMP / TIFF)
      pairs       : JSON string  [{"find": "...", "replace": "..."}, …]
      model       : "mat" | "lama" | "zits"  (default "mat")
      font        : optional font family name override
      auto_rotate : "true" | "false"         (default "true")

    Returns JSON:
      status      : "success" | "no_match"
      session_id  : str   (use /api/session/<id>/word_replaced.png to fetch)
      image_url   : str
      replaced    : int
      not_found   : [str, …]
      regions     : [{find, replace, bbox, font, color, bold, ocr}, …]
    """
    from word_replace import WordReplacer

    if "image" not in request.files:
        return _err("no_image_file", 400)

    f = request.files["image"]
    if not f.filename or not _ext_ok(f.filename):
        return _err("unsupported_file", 400)

    pairs_raw     = request.form.get("pairs", "[]")
    model         = request.form.get("model", "mat")
    font_override = request.form.get("font", "")
    auto_rotate   = request.form.get("auto_rotate", "true").lower() != "false"

    try:
        pairs_list   = json.loads(pairs_raw)
        replacements = {p["find"]: p.get("replace", "") for p in pairs_list if p.get("find")}
    except Exception as e:
        return _err("invalid_pairs_json", 400, e=e)

    if not replacements:
        return _err("no_pairs", 400)

    # Save uploaded image to a fresh session
    session_id = str(uuid.uuid4())
    sess       = _session_path(session_id)

    from PIL import Image as _PIL
    try:
        img = _PIL.open(f.stream).convert("RGB")
        src = sess / "source.png"
        img.save(src)
    except Exception as e:
        return _err("image_read_failed", 400, e=e)

    out_path = sess / "word_replaced.png"

    log.info("replace-word  session=%s  pairs=%s  model=%s", session_id, replacements, model)
    try:
        replacer = WordReplacer(IOPAINT_URL)
        result   = replacer.replace(
            image_path    = src,
            replacements  = replacements,
            out_path      = out_path,
            model         = model,
            font_override = font_override,
            auto_rotate   = auto_rotate,
        )
    except Exception as e:
        log.error("replace-word error: %s", e)
        return _err("replace_failed", 500, e=e)

    status = result.get("status")
    if status == "success":
        return jsonify({
            "status":     "success",
            "session_id": session_id,
            "image_url":  f"/api/session/{session_id}/word_replaced.png",
            "replaced":   result["replaced"],
            "not_found":  result.get("not_found", []),
            "regions":    result.get("regions", []),
        })
    elif status == "no_match":
        return jsonify({
            "status":    "no_match",
            "not_found": result.get("not_found", []),
            "detected":  result.get("detected", []),
        }), 422
    else:
        return jsonify({"error": tr("未知结果", "Unknown result"), "detail": result}), 500


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting Image Text Editor on http://localhost:%d", port)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
