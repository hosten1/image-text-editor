"""
IOPaint client — wraps the IOPaint HTTP API.

IOPaint runs as a separate server (port 8080) and accepts:
  POST /api/v1/inpaint
  { "image": "<base64>", "mask": "<base64>", ... }
→ returns the inpainted image as bytes (PNG).
"""

import base64
import io
import logging
import time
from pathlib import Path

import requests
from i18n import tr
from PIL import Image

log = logging.getLogger(__name__)


class IOPaintClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080"):
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers["Accept"] = "image/png"

    # ── Health check ─────────────────────────────────────────
    def health(self) -> str:
        try:
            r = self._session.get(f"{self.base_url}/", timeout=3)
            return "ok" if r.status_code < 400 else f"http {r.status_code}"
        except Exception:
            return "unreachable"

    # ── Model query / switch ─────────────────────────────────
    def current_model(self) -> str:
        """Return the model name the server currently serves ('' on error)."""
        try:
            r = self._session.get(f"{self.base_url}/api/v1/model", timeout=5)
            if r.status_code == 200:
                return r.json().get("name", "") or ""
        except Exception:
            pass
        return ""

    def ensure_model(self, model: str) -> str:
        """
        Best-effort: switch the IOPaint server to `model` if it isn't already
        serving it. Runtime switching only works for models the server can load
        (already cached or downloadable). On failure we keep the current model
        so inpainting still proceeds. Returns the model actually in use.

        NOTE: the authoritative way to choose a model is at server startup
        (run.sh IOPAINT_MODEL); this just honours the per-call `model` argument
        when the server supports switching.
        """
        if not model:
            return self.current_model()
        cur = self.current_model()
        if cur == model:
            return cur
        try:
            r = self._session.post(
                f"{self.base_url}/api/v1/model",
                json={"name": model}, timeout=300,
            )
            if r.status_code == 200:
                log.info("Switched IOPaint model %s → %s", cur or "?", model)
                return model
            log.warning(
                "Could not switch IOPaint to '%s' (HTTP %d) — using '%s'. "
                "Start the server with IOPAINT_MODEL=%s for best results.",
                model, r.status_code, cur, model,
            )
        except Exception as e:
            log.warning("Model switch to '%s' failed (%s) — using '%s'.", model, e, cur)
        return cur

    # ── Main inpaint ─────────────────────────────────────────
    def inpaint(
        self,
        image_path: Path,
        mask_path:  Path,
        output_path: Path,
        model: str   = "lama",
        prompt: str  = "seamless background texture",
        negative_prompt: str = "text, watermark, letters, words",
        sd_steps: int   = 25,
        sd_guidance: float = 7.5,
        sd_seed: int    = 42,
        sd_strength: float = 1.0,
        hd_strategy: str = "Crop",
        timeout: int = 300,
    ):
        """
        Call IOPaint and save the result to output_path.
        Retries once if the server is temporarily busy.
        """
        # None / empty must fall back to the defaults — IOPaint's schema
        # rejects null for sd_steps / sd_strength / sd_guidance_scale (422).
        sd_steps    = 25   if sd_steps    in (None, "") else int(sd_steps)
        sd_guidance = 7.5  if sd_guidance in (None, "") else float(sd_guidance)
        sd_strength = 1.0  if sd_strength in (None, "") else float(sd_strength)
        prompt          = prompt or "seamless background texture"
        negative_prompt = negative_prompt or "text, watermark, letters, words"

        # Honour the requested model (best-effort runtime switch).
        self.ensure_model(model)

        # Load & encode image + mask
        # SD 1.5 base (4-ch) is not a true inpainting UNet; a stroke-tight mask
        # leaves ghost glyphs, so expand the mask a bit more for SD models.
        sd_model = self._is_sd_model(model)
        img_b64  = self._to_b64(image_path)
        mask_b64 = self._mask_to_b64(mask_path, image_path, extra_dilate=6 if sd_model else 0)

        payload = {
            "image": img_b64,
            "mask":  mask_b64,
            # HD strategy (avoid OOM on large images)
            "hd_strategy":                  hd_strategy,
            "hd_strategy_crop_margin":      196,
            "hd_strategy_crop_trigger_size": 1280,
            "hd_strategy_resize_limit":     2048,
            # SD params (ignored for non-SD models)
            "prompt":           prompt,
            "negative_prompt":  negative_prompt,
            "sd_steps":         sd_steps,
            "sd_guidance_scale": sd_guidance,
            "sd_seed":          sd_seed,
            "sd_strength":      sd_strength,
            "sd_sampler":       "DPM++ 2M",
            "sd_mask_blur":     4,
            "sd_match_histograms": False,
        }

        url = f"{self.base_url}/api/v1/inpaint"
        for attempt in range(2):
            try:
                log.info("Calling IOPaint (attempt %d, model=%s)…", attempt + 1, model)
                r = self._session.post(url, json=payload, timeout=timeout)
                if r.status_code == 200:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_bytes(r.content)
                    log.info("Inpainted → %s (%d bytes)", output_path, len(r.content))
                    return
                else:
                    msg = r.text[:300]
                    log.warning("IOPaint returned %d: %s", r.status_code, msg)
                    if attempt == 0:
                        time.sleep(2)
            except requests.exceptions.Timeout:
                log.warning("IOPaint timed out (attempt %d)", attempt + 1)
                if attempt == 0:
                    time.sleep(3)
            except requests.exceptions.ConnectionError:
                raise RuntimeError(tr(
                    "IOPaint 服务未运行。请先执行 ./run.sh 启动，或手动运行："
                    "source venv_iopaint/bin/activate && "
                    f"iopaint start --model={model} --port=8080",
                    "IOPaint server is not running. Start it with ./run.sh or run: "
                    "source venv_iopaint/bin/activate && "
                    f"iopaint start --model={model} --port=8080",
                ))

        raise RuntimeError(tr(
            "IOPaint 背景修复失败（已重试 2 次），请查看 temp/iopaint.log。",
            "IOPaint inpainting failed after 2 attempts. Check temp/iopaint.log.",
        ))

    # ── Helpers ──────────────────────────────────────────────
    @staticmethod
    def _is_sd_model(model: str) -> bool:
        """True for Stable Diffusion style models (need prompt / steps)."""
        m = (model or "").lower()
        return m.startswith("sd") or m.endswith(".safetensors") or "inpainting" in m

    @staticmethod
    def _to_b64(path: Path) -> str:
        """Load image → PNG bytes → base64 string."""
        img = Image.open(path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _mask_to_b64(mask_path: Path, ref_path: Path, extra_dilate: int = 0) -> str:
        """
        Load mask, ensure it matches the source image dimensions,
        convert to grayscale (white = inpaint, black = keep).
        extra_dilate > 0 grows the mask by that many pixels (for SD models).
        """
        ref  = Image.open(ref_path)
        mask = Image.open(mask_path).convert("L")

        if mask.size != ref.size:
            log.warning("Mask size %s != image size %s — resizing mask.", mask.size, ref.size)
            mask = mask.resize(ref.size, Image.NEAREST)

        if extra_dilate > 0:
            import cv2
            import numpy as np
            arr = np.array(mask)
            k = extra_dilate * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            arr = cv2.dilate(arr, kernel, iterations=1)
            mask = Image.fromarray(arr)

        buf = io.BytesIO()
        mask.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()
