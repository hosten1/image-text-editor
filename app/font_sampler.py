"""
Font sampler — analyzes original text BEFORE inpainting to extract:
  • Dominant text color
  • Approximate font size (cap height)
  • Bold / weight estimate (stroke density)
  • Italic-ish skew estimate
  • Best matching system font(s) via OpenCV template matching
  • (Optional) Groq vision-LLM font identification + OCR

Used to pre-fill the text overlay form in Step 4 so the new text
looks like the original.
"""

import base64
import json
import logging
import math
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import cv2

from local_ocr import LocalOCR
from text_overlay import TextOverlay

log = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

# Limit the font candidates we test for speed.
# These are the most common families on Linux + cover serif/sans/mono.
CANDIDATE_FONTS = [
    "DejaVu Sans", "DejaVu Sans Mono", "DejaVu Serif",
    "Liberation Sans", "Liberation Serif", "Liberation Mono",
    "FreeSans", "FreeSerif", "FreeMono",
    "Ubuntu", "Ubuntu Mono", "Ubuntu Condensed",
    "Noto Sans", "Noto Serif", "Noto Mono",
    "Open Sans", "Roboto", "Lato",
    "Times", "Courier", "Helvetica", "Arial",
]


class FontSampler:
    def __init__(self):
        self.text_tool = TextOverlay()
        self.local_ocr = LocalOCR()
        # Per-instance caches for fontTools glyph coverage (cmap) and the
        # preferred face index inside .ttc collections. Scanning every
        # installed font costs ~1 s on macOS, so cache across calls.
        self._cmap_cache: dict = {}
        self._face_index_cache: dict = {}

    # ── Main entry point ─────────────────────────────────────
    def sample(
        self,
        source_path: Path,
        mask_path:   Path,
        sample_out:  Path,
        n_font_matches: int = 5,
        ocr_hint: str = "",
    ) -> dict:
        """
        Analyze the masked region of source_path. Save a cropped
        sample image to sample_out and return detected attributes.
        """
        src  = np.array(Image.open(source_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        if mask.shape[:2] != src.shape[:2]:
            mask = np.array(Image.fromarray(mask).resize(
                (src.shape[1], src.shape[0]), Image.NEAREST))

        # ── Mask bounding box ────────────────────────────────
        ys, xs = np.where(mask > 32)
        if len(xs) == 0:
            log.warning("Mask is empty — cannot sample text.")
            return self._empty_result()

        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        h, w   = y1 - y0 + 1, x1 - x0 + 1

        pad = max(4, min(h, w) // 8)
        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(src.shape[1], x1 + pad + 1)
        cy1 = min(src.shape[0], y1 + pad + 1)

        crop_img  = src [cy0:cy1, cx0:cx1]
        crop_mask = mask[cy0:cy1, cx0:cx1]

        # Save crop preview for the UI
        sample_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop_img).save(sample_out)

        # ── Color analysis ───────────────────────────────────
        # Use only pixels inside the mask
        inside = crop_mask > 32
        if not inside.any():
            return self._empty_result()

        # ── Relative ink coverage (alpha) map ────────────────
        # Real scans / photos blend ink with paper (anti-aliasing, faded
        # print, low-res upsampling).  A binary Otsu split inside the mask
        # throws that coverage information away: it keeps only the darkest
        # core pixels, so the ink bbox shrinks, the density inflates (→ bold)
        # and the sampled colour is too dark.  Project every pixel onto the
        # paper → ink colour axis to get a 0..1 coverage map instead.
        if crop_img.ndim == 2:
            rgb_f = np.repeat(crop_img[:, :, None], 3, axis=2).astype(np.float32)
        else:
            rgb_f = crop_img[:, :, :3].astype(np.float32)
        outside = ~inside
        if outside.any():
            bg_ref = np.median(rgb_f[outside], axis=0).astype(np.float64)
        else:
            bg_ref = np.percentile(
                rgb_f.reshape(-1, 3), 85, axis=0).astype(np.float64)
        in_px = rgb_f[inside]
        d_from_bg = np.linalg.norm(in_px - bg_ref.astype(np.float32), axis=1)
        k_core = max(3, len(d_from_bg) // 20)
        core_idx = np.argsort(-d_from_bg)[:k_core]
        ink_ref = np.median(in_px[core_idx], axis=0).astype(np.float64)
        v_dir = (ink_ref - bg_ref).astype(np.float32)
        denom = float((v_dir ** 2).sum())
        if denom < 64.0:
            alpha = np.zeros(rgb_f.shape[:2], dtype=np.float32)
        else:
            alpha = ((rgb_f - bg_ref.astype(np.float32)) @ v_dir) / denom
            alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
        alpha[~inside] = 0.0

        # Text pixels = meaningful coverage inside the mask.
        text_pixel_mask = (alpha >= 0.30) & inside
        if int(text_pixel_mask.sum()) < 20:
            # Degenerate coverage (nearly flat patch) → Otsu fallback.
            gray = cv2.cvtColor(crop_img, cv2.COLOR_RGB2GRAY) if crop_img.ndim == 3 else crop_img
            inside_vals = gray[inside]
            try:
                otsu_thresh_val, _ = cv2.threshold(
                    inside_vals.reshape(-1, 1).astype(np.uint8),
                    0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                otsu_thresh_val = float(otsu_thresh_val)
            except Exception:
                otsu_thresh_val = 128.0
            dark_in_mask = (gray < otsu_thresh_val) & inside
            light_in_mask = (gray >= otsu_thresh_val) & inside

            def _cls_dist(m):
                if not m.any():
                    return -1.0
                return float(np.linalg.norm(
                    np.median(rgb_f[m], axis=0) - bg_ref.astype(np.float32)))

            if _cls_dist(dark_in_mask) >= _cls_dist(light_in_mask):
                text_pixel_mask = dark_in_mask
            else:
                text_pixel_mask = light_in_mask
            if int(text_pixel_mask.sum()) < 20:
                text_pixel_mask = inside

        # ── Strip table ruling lines from the text mask ──────
        # OCR boxes on real forms regularly include a 1-px table line that
        # touches the box border.  Left in, the line inflates the "text
        # height" (→ giant font size), smears the shear fit and skews the
        # density.  Remove thin, elongated connected components before any
        # geometric estimate.
        text_pixel_mask = self._clean_text_mask(text_pixel_mask)

        # ── Strip box/stamp frames around the text ───────────
        # Read seals (red inspection stamps) and boxed labels have a thin
        # frame around the glyphs.  The frame survives _clean_text_mask
        # (it touches the glyphs), then masquerades as a bottom underline,
        # inflates stroke density (weight 700) and skews colour sampling.
        text_pixel_mask = self._strip_box_frame(text_pixel_mask)

        # Ink colour = median of the most-covered pixels (alpha >= 0.75);
        # falls back to the core colour when the print is very faded.
        # NOTE: on photos/scans the ink core is always darker than the
        # anti-aliased edge band the 0.75 cut-off keeps.  Rendering a glyph
        # with that averaged colour draws ALL of the new ink at an edge
        # shade → the replacement looks washed out / thin compared with a
        # neighbouring untouched field.  Prefer the nearly-solid core
        # (alpha >= 0.92) when enough pixels of it exist.
        strong = text_pixel_mask & (alpha >= 0.75)
        core = text_pixel_mask & (alpha >= 0.92)
        if int(core.sum()) >= 12:
            text_color = tuple(int(c) for c in np.median(crop_img[core], axis=0))
        elif int(strong.sum()) >= 5:
            text_color = tuple(int(c) for c in np.median(crop_img[strong], axis=0))
        elif int(text_pixel_mask.sum()) > 0:
            text_color = tuple(int(c) for c in np.round(ink_ref))
        else:
            text_color = self._dominant_color(crop_img[inside], None)

        if outside.any():
            bg_color = tuple(int(c) for c in np.median(crop_img[outside], axis=0))
        else:
            bg_color = tuple(int(c) for c in np.round(bg_ref))

        # ── ACTUAL text bbox (from text pixels, not mask) ────
        ty, tx = np.where(text_pixel_mask)
        if len(tx) > 5:
            tx0, tx1 = int(tx.min()), int(tx.max())
            ty0, ty1 = int(ty.min()), int(ty.max())
            actual_text_h = ty1 - ty0 + 1
            actual_text_w = tx1 - tx0 + 1
        else:
            actual_text_h = h
            actual_text_w = w
        # Core glyph height = p90 of per-column ink heights inside the tight
        # text bbox.  A line that contains digits / capitals / descenders has
        # a total ink height (actual_text_h) much larger than how tall its
        # main glyphs really are (e.g. "130/90mmHg" ink 29 px but digits are
        # 23-24 px).  The renderer needs the CORE height to pick a font size
        # whose digits match the original, otherwise narrow-high Latin text
        # comes out visibly smaller than the surrounding print.
        actual_core_h = self._core_text_height(text_pixel_mask)

        # ── Edge softness (scan / photo blur) ────────────────
        # Fraction of ink pixels that are nearly solid (alpha >= 0.92).
        # A crisp digital original scores ~0.4–0.6; a scanned / photographed
        # print scores ~0.1–0.2 because every edge is blurred by the capture
        # chain.  Used by the renderer to apply a matching micro-blur so the
        # replacement does not stand out as razor-sharp among soft neighbours.
        ink_sel = (alpha >= 0.30) & inside
        n_ink = int(ink_sel.sum())
        solid_frac = (float(((alpha >= 0.92) & ink_sel).sum()) / n_ink
                      if n_ink >= 20 else 0.5)

        # ── OCR text (local RapidOCR, offline) ───────────────
        # OCR the whole image and pick the line that overlaps the mask best —
        # OCR on the tight crop alone often only reads part of the text.
        # Done BEFORE size / style estimation: character class (CJK vs Latin)
        # tells us how ink height/width map to em size.
        local_text = (ocr_hint or "").strip()
        if not local_text and self.local_ocr.available():
            try:
                best_txt, best_cov, best_w = "", 0.0, 0
                for ln in self.local_ocr.detect_lines(source_path):
                    bx0, by0, bx1, by1 = ln["bbox"]
                    ix0, iy0 = max(bx0, x0), max(by0, y0)
                    ix1, iy1 = min(bx1, x1 + 1), min(by1, y1 + 1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    area = max(1, (bx1 - bx0) * (by1 - by0))
                    cov = inter / float(area)
                    if cov > best_cov:
                        best_cov, best_txt = cov, ln["text"]
                        best_w = bx1 - bx0
                if best_cov >= 0.4 and best_txt and best_w <= max(1, w) * 1.8:
                    local_text = best_txt
                else:
                    # Mask covers only part of the line (e.g. one word): OCR
                    # the tight crop so the text matches the visible glyphs.
                    cl = self.local_ocr.detect_lines(sample_out)
                    if cl:
                        cl.sort(key=lambda d: -d["score"])
                        local_text = cl[0]["text"]
                    elif best_cov >= 0.4 and best_txt:
                        local_text = best_txt
            except Exception as e:
                log.warning("Local OCR (sampler) failed: %s", e)

        # ── Size estimate ────────────────────────────────────
        # font_size ≈ em size implied by the ink bbox of the cleaned text
        # mask + the character classes from OCR. A CJK glyph fills ~0.90 of
        # the em in height and ~1.0 em in advance; Latin caps fill ~0.70 and
        # ~0.56 em advance. Combining height-based and width-based estimates
        # with the median avoids the old "ink height × 1.25" blow-up that a
        # single stray table line caused.
        font_size = self._estimate_font_size(local_text, actual_text_w, actual_text_h)

        # ── Fixed-advance (half-width roman) detection ───────
        # Forms printed with SimSun / FangSong half-width ASCII (or dot
        # matrix) advance every glyph by ONE cell, so H and m are no wider
        # than a digit.  proportional-width rendering (Baskerville / Times)
        # makes H/m ~1.7× too wide and squeezing the whole line squashes
        # the digits too.  Report the measured cell so the renderer can
        # lay characters out on that grid instead.
        cell_width = 0.0
        if local_text and not self._contains_cjk(local_text):
            cell_width = self._is_halfwidth_line(text_pixel_mask, local_text)

        # ── Bold / weight estimate ───────────────────────────
        # Density of text pixels (not mask pixels) within the actual-text bbox
        text_only_area = (actual_text_h * actual_text_w) if actual_text_w > 0 else 1
        density = float(text_pixel_mask.sum()) / text_only_area
        weight = self._estimate_weight(density)
        bold = weight >= 600   # equivalent to density > 0.30

        # ── Italic shear + skew estimate ─────────────────────
        # Projection-variance shear (column profile sharpness) with a
        # confidence ratio; row-centroid slope produced wild values on short
        # clean prints (e.g. -47° on an upright Songti line).  Real italic
        # faces score conf 0.11–0.36, upright prints ≈ 0 (even with a
        # slanted slash in "130/90"); require ≥ 0.08.
        tpm_u8 = text_pixel_mask.astype(np.uint8) * 255
        skew_angle = self._estimate_skew(tpm_u8)
        shear_deg, shear_conf = self._estimate_shear_ex(tpm_u8)
        n_chars = len([c for c in local_text if not c.isspace()])
        min_conf = 0.08 if n_chars >= 2 else 0.20
        italic = bool(shear_deg > 5.0 and shear_conf >= min_conf)
        if not italic:
            shear_deg = 0.0

        # ── Stroke contrast → serif heuristic ────────────────
        is_serif = self._estimate_serif(tpm_u8)

        # ── Extended font state: decoration / rotation / spacing ──
        decorations = self._detect_decorations(tpm_u8)
        rotation = self._estimate_rotation(tpm_u8, local_text)
        letter_spacing = self._estimate_tracking(tpm_u8, font_size)
        line_height = self._estimate_line_height(tpm_u8)
        stroke_info = self._estimate_outline(crop_img, text_pixel_mask, bg_color, text_color)
        shadow_info = self._estimate_shadow(crop_img, text_pixel_mask, bg_color, text_color)
        # If the crop is too small to measure line spacing / outline / shadow
        # reliably, report neutral values.
        if int(crop_img.shape[0]) < 30 or int(crop_img.shape[1]) < 30:
            letter_spacing = 0.0
            line_height = 1.2
            stroke_info = {"width": 0, "color": "#ffffff"}
            shadow_info = {"enabled": False, "offset_x": 0, "offset_y": 0,
                           "blur": 2, "color": "#000000"}

        # ── Font family matching (glyph-shape comparison) ────
        font_matches = self._match_fonts(
            crop_img, crop_mask, font_size, text_color, bg_color,
            top_n=n_font_matches, ocr_text=local_text,
            text_pixel_mask=text_pixel_mask, ink_alpha=alpha,
            cell_width=cell_width,
        )

        # Pick top family from local matching as initial guess
        if font_matches:
            best_family = font_matches[0]["family"]
        else:
            best_family = self._pick_default_family(is_serif, local_text)

        # Serif flag: measured stroke contrast is noisy at small sizes, so
        # once a font family is matched use its classification; otherwise
        # fall back to the heuristic.
        if font_matches:
            is_serif = self._family_is_serif(best_family, is_serif)

        # ── Groq vision LLM (font ID + OCR, optional) ────────
        groq_info = self._groq_identify(sample_out)
        ocr_text = local_text
        if groq_info:
            # Use Groq's font family if it picks one of our installed ones
            groq_family = groq_info.get("family", "").strip()
            mapped = self._map_to_installed_font(groq_family)
            if mapped:
                log.info("Groq → %s (mapped to %s)", groq_family, mapped)
                best_family = mapped
                # Prepend to matches so it's the top suggestion
                font_matches.insert(0, {
                    "family": mapped, "score": 0.99, "source": "groq",
                    "raw_family": groq_family,
                })
            if groq_info.get("ocr_text"):
                ocr_text = groq_info["ocr_text"]
            # Override bold/italic only when Groq is HIGH confidence
            confidence = (groq_info.get("confidence") or "").lower()
            high_conf  = confidence in ("high", "medium")

            weight = (groq_info.get("weight") or "").lower()
            style  = (groq_info.get("style")  or "").lower()

            if high_conf:
                if "black" in weight or "heavy" in weight:
                    weight = 800
                elif "bold" in weight:
                    weight = 700
                elif "medium" in weight or "semibold" in weight:
                    weight = 500
                elif "light" in weight or "thin" in weight:
                    weight = 300
                elif "regular" in weight or "normal" in weight:
                    weight = 400
                bold = weight >= 600
                # Italic is a frequent Groq false positive; require explicit "italic"
                # word AND high confidence
                if ("italic" in style or "oblique" in style) and confidence == "high":
                    italic = True

            # Use Groq's size estimate if it's plausible AND closer to our heuristic
            est_size = groq_info.get("estimated_size_px")
            if isinstance(est_size, (int, float)) and 8 <= est_size <= 500:
                # Sanity check: Groq's estimate shouldn't differ from heuristic by >2×
                heuristic = font_size
                if 0.5 * heuristic <= est_size <= 2.0 * heuristic:
                    font_size = int(est_size)
                else:
                    log.info("Groq size %s rejected (heuristic=%d)", est_size, heuristic)

        # ── Convert ACTUAL text bbox from crop-local → image-global ──
        # cx0, cy0 are the top-left of the crop in image coords
        if len(tx) > 5:
            img_tx0 = cx0 + tx0
            img_ty0 = cy0 + ty0
            img_tx1 = cx0 + tx1
            img_ty1 = cy0 + ty1
            actual_bbox = [img_tx0, img_ty0, img_tx1 + 1, img_ty1 + 1]
        else:
            actual_bbox = [x0, y0, x1 + 1, y1 + 1]

        result = {
            "color":        "#{:02x}{:02x}{:02x}".format(*text_color),
            "bg_color":     "#{:02x}{:02x}{:02x}".format(*bg_color),
            "font_size":    font_size,
            "bold":         bool(bold),
            "weight":       int(weight),                        # CSS-style 100..900
            "italic":       bool(italic),
            "underline":    bool(decorations.get("underline")),
            "strikethrough": bool(decorations.get("strikethrough")),
            "is_serif":     bool(is_serif),
            "density":      round(density, 3),
            "skew_angle":   round(float(skew_angle), 2),
            "shear_angle":  round(float(shear_deg), 2),
            "rotation":     round(float(rotation), 2),
            "letter_spacing": round(float(letter_spacing), 2),
            "line_height":  round(float(line_height), 2),
            "stroke_width": int(stroke_info.get("width", 0)),
            "stroke_color": stroke_info.get("color", "#ffffff"),
            "shadow":       shadow_info,
            "bbox":         actual_bbox,                        # ACTUAL text bbox
            "mask_bbox":    [x0, y0, x1 + 1, y1 + 1],           # original mask bbox
            "actual_text_h": int(actual_text_h),
            "actual_text_w": int(actual_text_w),
            "actual_core_h": round(float(actual_core_h), 1),
            "cell_width":   round(float(cell_width), 2),
            "solid_frac":   round(float(solid_frac), 3),
            "best_family":  best_family,
            "matches":      font_matches,
            "ocr_text":     ocr_text,
            "groq":         groq_info,
        }
        log.info("Sampled text: %s", {
            k: v for k, v in result.items() if k not in ("matches", "groq")
        })
        return result

    # ── Groq vision LLM integration ──────────────────────────
    def _groq_identify(self, image_path: Path) -> Optional[dict]:
        """
        Send the cropped text image to Groq's vision API to identify
        the font family and OCR the text.

        Returns dict with keys: family, weight, style, ocr_text,
        estimated_size_px, confidence. Returns None on failure.
        """
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            return None

        try:
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
        except Exception as e:
            log.warning("Could not read sample for Groq: %s", e)
            return None

        prompt = (
            "You are a typography expert analyzing a cropped image of text. "
            "Identify the font characteristics and read the text.\n\n"
            "Return ONLY a JSON object with these exact keys:\n"
            "{\n"
            '  "family": "<font family name, e.g. \\"Arial\\", \\"Times New Roman\\", '
            '\\"Helvetica\\", \\"Roboto\\", \\"Georgia\\">",\n'
            '  "weight": "<one of: thin, light, regular, medium, bold, black>",\n'
            '  "style":  "<one of: normal, italic, oblique>",\n'
            '  "ocr_text": "<the visible text>",\n'
            '  "estimated_size_px": <pixel height of the capital letters as a number>,\n'
            '  "confidence": "<low | medium | high>"\n'
            "}\n\n"
            "Be specific about the font family — name an actual font, "
            "not a generic description. If unsure, give your best guess."
        )

        payload = {
            "model": GROQ_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                ],
            }],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 300,
        }

        try:
            r = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type":  "application/json",
                },
                json=payload,
                timeout=20,
            )
            if r.status_code != 200:
                log.warning("Groq API HTTP %d: %s", r.status_code, r.text[:200])
                return None
            content = r.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as e:
            log.warning("Groq API call failed: %s", e)
            return None

    def _map_to_installed_font(self, groq_family: str) -> Optional[str]:
        """
        Groq might say "Arial" or "Helvetica" — both unlikely on Linux.
        Map common font names to their installed equivalents.
        """
        if not groq_family:
            return None
        key = groq_family.lower().strip()

        # Aliases: { groq output → equivalent installed fonts, in preference order }
        # First match that is actually installed on this OS wins (Linux fonts
        # first, then common macOS / Windows families).
        aliases = {
            "arial":            ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
            "helvetica":        ["Helvetica", "Helvetica Neue", "Liberation Sans", "Arial", "DejaVu Sans"],
            "helvetica neue":   ["Helvetica Neue", "Helvetica", "Liberation Sans", "Arial", "DejaVu Sans"],
            "sans serif":       ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
            "sans-serif":       ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
            "times":            ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
            "times new roman":  ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
            "serif":            ["DejaVu Serif", "Times New Roman", "Times", "Liberation Serif"],
            "courier":          ["Courier New", "Courier", "Liberation Mono", "DejaVu Sans Mono"],
            "courier new":      ["Courier New", "Courier", "Liberation Mono", "DejaVu Sans Mono"],
            "monospace":        ["DejaVu Sans Mono", "Courier New", "Liberation Mono", "Menlo"],
            "roboto":           ["Roboto"],
            "open sans":        ["Open Sans"],
            "noto sans":        ["Noto Sans"],
            "noto serif":       ["Noto Serif"],
            "georgia":          ["Georgia", "DejaVu Serif", "Times New Roman"],
            "verdana":          ["Verdana", "DejaVu Sans", "Arial"],
            "tahoma":           ["Tahoma", "Verdana", "DejaVu Sans", "Arial"],
            "calibri":          ["Calibri", "Liberation Sans", "Arial", "DejaVu Sans"],
            "cambria":          ["Cambria", "Georgia", "DejaVu Serif"],
            "trebuchet ms":     ["Trebuchet MS", "DejaVu Sans", "Arial"],
            "comic sans":       ["Comic Sans MS", "DejaVu Sans"],
            "comic sans ms":    ["Comic Sans MS", "DejaVu Sans"],
            "impact":           ["Impact", "DejaVu Sans", "Arial"],
            "ubuntu":           ["Ubuntu"],
            "dejavu sans":      ["DejaVu Sans", "Arial", "Helvetica"],
            "dejavu serif":     ["DejaVu Serif", "Times New Roman", "Times"],
            "liberation sans":  ["Liberation Sans", "Arial", "Helvetica"],
            "liberation serif": ["Liberation Serif", "Times New Roman", "Times"],
        }
        if key in aliases:
            for candidate in aliases[key]:
                found = self._verify_font(candidate)
                if found:
                    return found
            return None

        # Try direct fuzzy match against installed fonts
        font_map = self.text_tool._get_font_map()
        for name in font_map:
            if key in name.lower() or name.lower() in key:
                return name
        return None

    def _verify_font(self, family: str) -> Optional[str]:
        """Return the family name if any installed font contains it."""
        font_map = self.text_tool._get_font_map()
        fl = family.lower()
        for name in font_map:
            if fl in name.lower():
                return family   # return the canonical name we passed in
        return None

    @staticmethod
    def _family_is_serif(family: str, default: bool = False) -> bool:
        """Classify a family name as serif/sans (Songti/Times → serif)."""
        nm = (family or "").lower()
        if any(k in nm for k in ("song", "stson", "ming", "mincho", "明朝",
                                 "myungjo", "times", "georgia", "palatino",
                                 "baskerville", "garamond", "cambria",
                                 "constantia", "serif", "roman", "antiqua",
                                 "century", "bodoni")):
            if "sans" in nm or "gothic" in nm or "heiti" in nm:
                return False
            return True
        if any(k in nm for k in ("heiti", "stheiti", "hiragino sans", "pingfang",
                                 "gothic", "sans", "arial", "helvetica",
                                 "verdana", "tahoma", "menlo", "monaco",
                                 "courier", "andale")):
            return False
        return bool(default)

    def _pick_default_family(self, is_serif: bool, text: str = "") -> str:
        """Pick a sensible default family that is actually installed here.

        CJK text must land on a font that actually has Chinese glyphs —
        otherwise Pillow renders tofu boxes.
        """
        font_map = self.text_tool._get_font_map()

        def _find(pref: str):
            pl = pref.lower()
            for name in font_map:
                if pl in name.lower():
                    return name
            return None

        if self._contains_cjk(text or ""):
            cjk_prefs = (
                ["Songti", "STSong", "Hiragino Sans GB", "STHeiti", "PingFang",
                 "Arial Unicode", "Noto Serif CJK", "Noto Sans CJK"]
                if is_serif else
                ["Hiragino Sans GB", "STHeiti", "PingFang", "Songti",
                 "Arial Unicode", "Noto Sans CJK", "Noto Serif CJK"]
            )
            for pref in cjk_prefs:
                hit = _find(pref)
                if hit:
                    return hit
        prefs = (
            ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif", "Georgia"]
            if is_serif else
            ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
        )
        for pref in prefs:
            if _find(pref):
                return pref
        return next(iter(font_map), "DejaVu Sans")

    # ── Helpers ──────────────────────────────────────────────
    @staticmethod
    def _is_cjk_char(ch: str) -> bool:
        o = ord(ch)
        return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or
                0xF900 <= o <= 0xFAFF or 0x3040 <= o <= 0x30FF or
                0xAC00 <= o <= 0xD7AF or 0x20000 <= o <= 0x2FA1F)

    @classmethod
    def _contains_cjk(cls, text: str) -> bool:
        return any(cls._is_cjk_char(c) for c in (text or ""))

    @classmethod
    def _estimate_font_size(cls, text: str, ink_w: int, ink_h: int) -> int:
        """Estimate the em size (px) from the cleaned ink bbox + OCR chars.

        CJK glyphs fill roughly 0.90 em in height and 1.0 em in advance;
        Latin caps fill ~0.70 em height at ~0.56 em average advance.
        For multi-character lines the width-based estimate is far more
        stable than the height (which is inflated by anti-aliasing or any
        leftover line pixels), so use it as the primary signal.
        """
        w = max(1, int(ink_w))
        h = max(1, int(ink_h))
        chars = [c for c in (text or "") if not c.isspace()]
        if not chars:
            vals = [h / 0.88, w / max(1.0, 0.9)]
            vals = [v for v in vals if v > 0]
            est = float(np.median(vals))
        else:
            n = len(chars)
            has_cjk = any(cls._is_cjk_char(c) for c in chars)
            adv = sum(1.0 if cls._is_cjk_char(c) else 0.56 for c in chars)
            adv = max(adv, 1e-6)
            if has_cjk:
                width_est = (w + 0.10 * h) / adv
                height_est = h / 0.90
            else:
                width_est = w / adv
                height_est = h / 0.70
            if n >= 2:
                est = width_est
            else:
                # Single glyph: width and height are both noisy — take the
                # smaller one (a lone character rarely fills its whole cell).
                est = min(width_est / 0.95, height_est)
        return int(max(8, min(400, round(est))))

    @staticmethod
    def _clean_text_mask(mask: np.ndarray) -> np.ndarray:
        """Strip thin table-ruling lines dragged in by OCR boxes.

        Real forms have 1-px ruling lines touching the text box border; left
        in the ink mask they inflate text height (huge font sizes), corrupt
        shear/rotation fits and bias density.  Connected components that are
        thin & elongated AND lie outside the main text band (band from the
        non-line components) are dropped.  Single glyphs / pure-rule masks
        are returned untouched.
        """
        m = (mask > 0).astype(np.uint8)
        if int(m.sum()) < 16:
            return mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return mask
        H, W = m.shape[:2]

        comps = []          # (label, kind, x, y, w, h, area)
        nonline = []        # (label, x, y, w, h, area)
        for i in range(1, n):
            x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
            ww = int(stats[i, cv2.CC_STAT_WIDTH]); hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            fill = area / float(max(1, ww * hh))
            kind = ""
            if ((hh <= 3 and ww >= max(8, 3 * hh)) or
                    (hh <= 5 and ww >= 12 and fill <= 0.80 and ww >= 4 * hh)):
                kind = "h"
            elif ((ww <= 3 and hh >= max(8, 3 * ww)) or
                  (ww <= 5 and hh >= 12 and fill <= 0.80 and hh >= 4 * ww)):
                kind = "v"
            comps.append((i, kind, x, y, ww, hh, area))
            if not kind and area > 2:
                nonline.append((i, x, y, ww, hh, area))

        # Need at least two non-line glyph blobs before trusting the rule
        # heuristic (a lone glyph component that happens to be elongated,
        # like "一", must not be removed).
        if len(nonline) < 2:
            return mask

        mass_r = np.zeros(H, dtype=np.float64)
        mass_c = np.zeros(W, dtype=np.float64)
        for (i, x, y, ww, hh, area) in nonline:
            mass_r[y:y + hh] += area / float(hh)
            mass_c[x:x + ww] += area / float(ww)

        def _main_band(mass, gap=2, frac=0.15):
            peak = float(mass.max())
            if peak <= 0:
                return None
            idx = np.where(mass >= peak * frac)[0]
            if idx.size == 0:
                return None
            bands, s, prev = [], int(idx[0]), int(idx[0])
            for v in idx[1:]:
                v = int(v)
                if v - prev <= gap + 1:
                    prev = v
                else:
                    bands.append((s, prev))
                    s = prev = v
            bands.append((s, prev))
            return max(bands, key=lambda b: mass[b[0]:b[1] + 1].sum())

        rb = _main_band(mass_r)
        cb = _main_band(mass_c)
        if rb is None or cb is None:
            return mask
        ry0, ry1 = rb[0], rb[1] + 1      # [ry0, ry1)
        cx0, cx1 = cb[0], cb[1] + 1

        keep = np.zeros(n, dtype=bool)
        for (i, kind, x, y, ww, hh, area) in comps:
            if area <= 2:
                continue
            if kind == "h":
                # horizontal ruling survives only inside the text band rows
                if y + hh <= ry0 + 1 or y >= ry1 - 1:
                    continue
            elif kind == "v":
                if x + ww <= cx0 + 1 or x >= cx1 - 1:
                    continue
            keep[i] = True
        out_bool = keep[labels]
        orig_ink = int(m.sum())
        if int(out_bool.sum()) < max(12, int(0.35 * orig_ink)):
            return mask
        # Preserve the original dtype/colour convention (bool mask or 0/255).
        if mask.dtype == bool:
            return out_bool
        return out_bool.astype(np.uint8) * 255

    @staticmethod
    def _strip_box_frame(mask: np.ndarray) -> np.ndarray:
        """Drop a thin rectangular frame hugging the glyph band.

        A frame line shows up as rows / columns on the EDGE of the ink
        bbox whose coverage is nearly the full bbox extent (a normal text
        line never has >55% of its column height filled on its outermost
        row / column).  Removed only when plenty of glyph ink remains, so
        a single glyph or a genuinely underlined box is not damaged.
        """
        m = mask.astype(bool)
        if int(m.sum()) < 80:
            return mask
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        hh, ww = y1 - y0 + 1, x1 - x0 + 1
        if hh < 12 or ww < 24:
            return mask
        sub = m[y0:y1 + 1, x0:x1 + 1]
        row_cov = sub.sum(axis=1) / float(ww)
        col_cov = sub.sum(axis=0) / float(hh)
        drop = np.zeros_like(sub)
        # Walk inward from each edge only while the line-like coverage
        # holds: frames are 1–5 px thick.  A fixed band would clip real
        # glyph strokes near the edge (CJK vertical strokes can hit 0.55
        # coverage on their own).
        for seq in (range(0, min(hh, max(6, hh // 4))),
                    range(hh - 1, max(-1, hh - 1 - max(6, hh // 4)), -1)):
            for r in seq:
                if row_cov[r] < 0.55:
                    break
                if not drop[r].all():
                    drop[r, :] = True
        for seq in (range(0, min(ww, max(6, ww // 5))),
                    range(ww - 1, max(-1, ww - 1 - max(6, ww // 5)), -1)):
            for c in seq:
                if col_cov[c] < 0.55:
                    break
                drop[:, c] = True
        if not drop.any():
            return mask
        kept = sub & ~drop
        # Never strip so much that the glyphs disappear.
        if int(kept.sum()) < 60 or int(kept.sum()) < 0.45 * int(sub.sum()):
            return mask
        out = m.copy()
        out[y0:y1 + 1, x0:x1 + 1] = kept
        return out.astype(mask.dtype) if mask.dtype != bool else out

    @staticmethod
    def _empty_result() -> dict:
        return {
            "color": "#000000", "bg_color": "#ffffff",
            "font_size": 48, "bold": False, "weight": 400, "italic": False,
            "underline": False, "strikethrough": False,
            "is_serif": False, "density": 0.0, "skew_angle": 0.0,
            "shear_angle": 0.0, "rotation": 0.0,
            "letter_spacing": 0.0, "line_height": 1.2,
            "stroke_width": 0, "stroke_color": "#ffffff",
            "shadow": {"enabled": False, "offset_x": 0, "offset_y": 0,
                       "blur": 0, "color": "#000000"},
            "bbox": None, "best_family": "DejaVu Sans", "matches": [],
            "ocr_text": "", "groq": None,
            "actual_text_h": 0, "actual_text_w": 0, "actual_core_h": 0.0,
            "cell_width": 0.0,
            "solid_frac": 0.5,
        }

    # ── Extended font-state estimation ───────────────────────
    @staticmethod
    def _core_text_height(mask: np.ndarray) -> float:
        """Robust "body" glyph height of a text-ink mask.

        Measure the ink height of every glyph column (upright, no shear) and
        take the 90th percentile.  Capitals, digits and ascenders span this
        band; descenders (g/y/p), punctuation and slashes fall below it, so
        the value is close to the digit / cap height that dominates how
        "big" the print looks.  Returns 0.0 for empty / tiny masks.
        """
        m = mask > 0
        if int(m.sum()) < 12:
            return 0.0
        ys, xs = np.where(m)
        m = m[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        hs = []
        for c in range(m.shape[1]):
            col = np.where(m[:, c])[0]
            if len(col):
                hs.append(int(col.max() - col.min() + 1))
        if len(hs) < 3:
            return 0.0
        return float(np.percentile(hs, 90))

    @staticmethod
    def _estimate_cell_width(mask: np.ndarray, text: str = "",
                             bg: int = 30) -> float:
        """Detect half-width (fixed-advance) Latin typesetting.

        Chinese-form roman faces (SimSun / FangSong half-width ASCII, dot
        matrix printers) advance EVERY character by the same cell, so `H`,
        `m`, `1` and `0` occupy one cell each — unlike proportional Western
        faces where `H`/`m` are ~1.6–1.8× the digit width.  Detect the
        regular advance spacing of the glyph columns and return the cell
        width in px, or 0.0 when the line is proportional / unclear.

        Method: take the ink-column profile, cut it into runs, and check
        whether the glyph boxes sit on an evenly spaced grid (spacing
        variance small relative to the mean and enough glyphs to judge).
        """
        m = mask > 0
        if int(m.sum()) < 40:
            return 0.0
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = m[y0:y1, x0:x1].astype(np.uint8)

        # Column projection → contiguous ink runs (glyph columns).
        col_has = sub.any(axis=0)
        runs = []
        c0 = None
        for i, v in enumerate(col_has):
            if v and c0 is None:
                c0 = i
            elif not v and c0 is not None:
                runs.append((c0, i))
                c0 = None
        if c0 is not None:
            runs.append((c0, len(col_has)))
        # Drop 1-px slivers (noise / serif tips) and merge runs that are
        # closer than 1px (anti-aliased gaps inside one glyph).
        clean = []
        for a, b in runs:
            if b - a < 2:
                continue
            if clean and a - clean[-1][1] <= 1:
                clean[-1] = (clean[-1][0], b)
            else:
                clean.append((a, b))
        runs = clean
        if len(runs) < 3:
            return 0.0

        # Glyph boxes: use component areas (via cv2) for width/height so
        # merged letter pairs (e.g. "mm" touching) don't pollute spacing.
        try:
            import cv2 as _cv2
            n, lab, stats, _ = _cv2.connectedComponentsWithStats(sub, 8)
            boxes = []
            for i in range(1, n):
                bx, by, bw, bh, area = stats[i]
                if area < 12 or bh < 5:
                    continue
                boxes.append((int(bx), int(by), int(bw), int(bh), int(area)))
            boxes.sort(key=lambda t: t[0])
        except Exception:
            boxes = []
        if len(boxes) < 3:
            return 0.0

        # Body height = p90 of glyph heights (digits / caps).
        heights = sorted(b[3] for b in boxes)
        body_h = float(heights[max(0, int(len(heights) * 0.9) - 1)]) if heights else 0.0
        if body_h < 6:
            return 0.0
        # Full-height glyphs only (skip slash / dots / punctuation).
        tall = [b for b in boxes if b[3] >= 0.72 * body_h]
        if len(tall) < 3:
            return 0.0

        # Left-edge positions of consecutive tall glyphs; the cell is the
        # median left-to-left advance.  A half-width face gives advances
        # tightly clustered around one value; proportional faces vary by
        # 30–80% (i vs H, m vs 0) — cap the spread to detect that.
        lefts = [b[0] for b in tall]
        gaps = [lefts[i + 1] - lefts[i] for i in range(len(lefts) - 1)]
        gaps = [g for g in gaps if g > 0.35 * body_h]
        if len(gaps) < 2:
            return 0.0
        sg = sorted(gaps)
        cell = float(np.median(sg))
        if cell < 0.35 * body_h or cell > 2.4 * body_h:
            return 0.0
        # Consistency: a fixed-advance face has gap spread < ~35%.
        spread = (float(np.percentile(sg, 85)) - float(np.percentile(sg, 15)))
        if cell <= 0 or spread / cell > 0.42:
            return 0.0
        # Width evidence: the tight ink width of the line should be close
        # to (n_chars - 1 + fill) * cell.  Without a text we can only
        # report the measured cell; the caller decides.
        return round(cell, 2)

    @staticmethod
    def _is_halfwidth_line(mask: np.ndarray, text: str = "") -> float:
        """Convenience wrapper: cell width (px) if the line looks like
        half-width roman typesetting, else 0.0."""
        cell = FontSampler._estimate_cell_width(mask, text)
        if cell <= 0:
            return 0.0
        # Cross-check with character count: half-width line width ≈ n*cell
        m = mask > 0
        if int(m.sum()) < 40:
            return 0.0
        _, xs = np.where(m)
        ink_w = float(xs.max() - xs.min() + 1)
        n = len([c for c in (text or "") if not c.isspace()])
        if n >= 3:
            implied = ink_w / max(1, n)
            if abs(implied - cell) / max(1.0, cell) > 0.35:
                return 0.0
        return cell

    @staticmethod
    def _estimate_weight(density: float) -> int:
        """Map ink density inside the text bbox to a CSS-style weight."""
        if density < 0.12: return 300
        if density < 0.22: return 400
        if density < 0.30: return 500
        if density < 0.42: return 700
        return 900

    @staticmethod
    def _estimate_shear_ex(mask: np.ndarray):
        """Italic shear (degrees, positive = right-leaning) with confidence.

        Projection-profile method: a slanted glyph set produces the sharpest
        column profile after an inverse shear warp.  We scan shear factors
        and score the sharpness of the column projection (sum of squares /
        total ink); the best score relative to the unsheared baseline gives
        a confidence ratio.  Upright text scores ≈ baseline (conf ≈ 0), an
        italic face with 0.2–0.35 slant scores 10–20° with conf 0.09–0.36.
        Short / tiny masks return (0.0, 0.0).
        """
        m = mask > 32
        if int(m.sum()) < 40 or m.shape[1] < 12 or m.shape[0] < 6:
            return 0.0, 0.0
        ys, xs = np.where(m)
        h, w = m.shape
        cy = float(ys.mean())
        ink = m.astype(np.uint8)
        best_s, best_sc = 0.0, -1.0
        base_sc = 0.0
        for s in np.arange(-0.45, 0.4501, 0.015):
            # x' = x + s * (y - cy)  (shear about the ink's vertical centre)
            M = np.array([[1.0, float(s), -float(s) * cy],
                          [0.0, 1.0, 0.0]], dtype=np.float64)
            warped = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
            col = warped.sum(axis=0, dtype=np.float64)
            tot = float(col.sum())
            if tot <= 0:
                continue
            sc = float((col * col).sum() / tot)
            if abs(s) <= 0.008:
                base_sc = max(base_sc, sc) if base_sc else sc
            if sc > best_sc:
                best_sc, best_s = sc, float(s)
        if best_sc <= 0 or base_sc <= 0:
            return 0.0, 0.0
        conf = best_sc / base_sc - 1.0
        # If the optimum sits basically at zero shear, it's upright.
        if abs(best_s) < 0.03:
            return 0.0, max(0.0, conf)
        return float(math.degrees(math.atan(best_s))), float(conf)

    @classmethod
    def _estimate_shear(cls, mask: np.ndarray) -> float:
        """Italic shear in degrees (thin wrapper kept for callers/tests)."""
        deg, conf = cls._estimate_shear_ex(mask)
        if conf < 0.05:
            return 0.0
        return deg

    @staticmethod
    def _detect_decorations(mask: np.ndarray) -> dict:
        """Detect underline / strikethrough via full-width horizontal runs."""
        m = mask > 32
        res = {"underline": False, "strikethrough": False}
        if m.sum() < 50 or m.shape[0] < 12:
            return res
        # A rule-like horizontal stroke must sit at the very bottom (or
        # mid) of the ink box and span nearly the whole width.  Normalise
        # the row coverage by the ink WIDTH, not the crop width: the crop
        # carries padding + the mask bbox, so a short glyph line in a wide
        # box never reaches the coverage threshold (a red-stamp frame
        # around text did, and produced a phantom underline).
        ys, xs = np.where(m)
        iw = int(xs.max() - xs.min() + 1)
        if iw < 12:
            return res
        h = m.shape[0]
        row_cov = m.sum(axis=1).astype(np.float64) / float(iw)

        def _has_run(lo: int, hi: int) -> bool:
            lo = max(0, lo); hi = min(h, hi)
            if hi <= lo:
                return False
            rows = row_cov[lo:hi]
            best = 0.0
            run = 0.0
            for v in rows:
                if v >= 0.55:
                    run += v
                    best = max(best, run)
                else:
                    run = 0.0
            return best >= 1.6

        res["underline"] = bool(_has_run(int(h * 0.84), h))
        res["strikethrough"] = bool(_has_run(int(h * 0.38), int(h * 0.66)))
        return res

    @staticmethod
    def _estimate_rotation(mask: np.ndarray, text: str = "") -> float:
        """Text-line rotation angle (degrees, positive = clockwise).

        Convention matches the overlay (`layer.rotate(-rot)`) and the canvas
        preview (`ctx.rotate(+rot)`): positive values tilt the text clockwise.
        Only clear rotations of long lines are reported: the row-projection
        variance gain over the unsheared profile must exceed 0.35, and short
        boxes / short strings stay neutral (0) because the profile is too
        coarse there (the old scan produced ±1…4° noise on straight form
        text).
        """
        m = mask > 32
        if int(m.sum()) < 120:
            return 0.0
        ys, xs = np.where(m)
        if len(xs) == 0:
            return 0.0
        ink_w = int(xs.max() - xs.min() + 1)
        n_chars = len([c for c in (text or "") if not c.isspace()])
        if ink_w < 40 or (text and n_chars < 3):
            return 0.0
        h, w = m.shape
        ink = m.astype(np.uint8)
        angles = np.arange(-8.0, 8.0001, 0.5)
        scores = []
        for a in angles:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(a), 1.0)
            rot = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR)
            proj = rot.sum(axis=1, dtype=np.float64)
            scores.append(float((proj * proj).sum()))
        scores = np.asarray(scores)
        i_best = int(np.argmax(scores))
        base = float(scores[int(np.argmin(np.abs(angles)))])
        gain = float(scores[i_best] / max(base, 1e-6) - 1.0)
        best_a = float(angles[i_best])
        if abs(best_a) < 1.5 or gain < 0.35:
            return 0.0
        # best_a is the cv2 (CCW-positive) rotation that rectifies the text.
        # Convert the tilt to the overlay convention (positive = clockwise):
        # a CCW-tilted line (rectified by a negative cv2 angle) is a negative
        # clockwise tilt → the value is best_a itself.
        return float(best_a)

    @staticmethod
    def _estimate_tracking(mask: np.ndarray, font_size: int) -> float:
        """Extra letter spacing (px) relative to the normal advance."""
        m = mask > 32
        if m.sum() < 50:
            return 0.0
        col = m.sum(axis=0)
        runs = []
        in_run = False
        start = 0
        for x, v in enumerate(col):
            if v > 0 and not in_run:
                start, in_run = x, True
            elif v == 0 and in_run:
                runs.append((start, x))
                in_run = False
        if in_run:
            runs.append((start, m.shape[1]))
        if len(runs) < 3:
            return 0.0
        gaps = sorted(runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1))
        # Drop the largest gaps (word spaces) so they don't inflate tracking.
        keep = gaps[:max(1, int(len(gaps) * 0.8))]
        mean_gap = float(np.mean(keep))
        em = max(1.0, float(font_size))
        normal = 0.06 * em            # typical proportional inter-glyph gap
        extra = mean_gap - normal
        # Conservative: only report extra (positive) tracking, never claim
        # negative tracking from noisy column gaps.
        return float(extra) if extra > 0.12 * em else 0.0

    @staticmethod
    def _estimate_line_height(mask: np.ndarray) -> float:
        """Multi-line line height (em ratio) from horizontal projection."""
        m = mask > 32
        if m.sum() < 100 or m.shape[0] < 12:
            return 1.2
        rows = m.sum(axis=1) > 0
        bands = []
        in_band = False
        start = 0
        for y, v in enumerate(rows):
            if v and not in_band:
                start, in_band = y, True
            elif not v and in_band:
                bands.append((start, y))
                in_band = False
        if in_band:
            bands.append((start, len(rows)))
        bands = [b for b in bands if b[1] - b[0] >= 3]
        if len(bands) < 2:
            return 1.2
        max_h = max(b[1] - b[0] for b in bands)
        # Dots (i, j, colon) form tiny bands; only count real text lines.
        bands = [b for b in bands if (b[1] - b[0]) >= 0.35 * max_h]
        if len(bands) < 2:
            return 1.2
        centers = [(b[0] + b[1]) / 2.0 for b in bands]
        pitch = float(np.mean(np.diff(centers)))
        heights = [b[1] - b[0] for b in bands]
        base_h = float(np.median(heights)) or 1.0
        ratio = pitch / base_h
        return float(min(3.0, max(0.9, ratio)))

    @staticmethod
    def _estimate_outline(crop_img: np.ndarray, text_mask: np.ndarray,
                          bg_color: tuple, text_color: tuple) -> dict:
        """Estimate an outline/stroke around the text (0 = no outline)."""
        m = text_mask.astype(np.uint8)
        if m.sum() < 50:
            return {"width": 0, "color": "#ffffff"}
        dil = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
        ring = (dil > 0) & (m == 0)
        if ring.sum() < 20:
            return {"width": 0, "color": "#ffffff"}
        ring_px = crop_img[ring].astype(np.float64)
        bg = np.array(bg_color, dtype=np.float64)
        tx = np.array(text_color, dtype=np.float64)
        ring_med = np.median(ring_px, axis=0)
        # Outline exists when the ring differs from the background towards a
        # third colour (not just anti-aliasing blending toward bg/text).
        d_bg = float(np.linalg.norm(ring_med - bg))
        if d_bg < 28:
            return {"width": 0, "color": "#ffffff"}
        color = "#{:02x}{:02x}{:02x}".format(
            int(ring_med[0]), int(ring_med[1]), int(ring_med[2]))
        width = int(min(6, max(1, round(d_bg / 40.0))))
        return {"width": width, "color": color}

    @staticmethod
    def _estimate_shadow(crop_img: np.ndarray, text_mask: np.ndarray,
                         bg_color: tuple, text_color: tuple) -> dict:
        """Estimate drop shadow: background darker than bg on the bottom/right."""
        default = {"enabled": False, "offset_x": 0, "offset_y": 0,
                   "blur": 2, "color": "#000000"}
        m = text_mask.astype(np.uint8)
        ys, xs = np.where(m > 0)
        if len(xs) < 60:
            return default
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        H, W = crop_img.shape[:2]
        bg = np.array(bg_color, dtype=np.float64)
        # Look at a patch below/right of the text.
        ry0, ry1 = min(H, y1 + 1), min(H, y1 + 2 + max(3, (y1 - y0) // 8))
        rx0, rx1 = min(W, x0), min(W, x1 + 1)
        if ry1 <= ry0 or rx1 <= rx0:
            return default
        patch = crop_img[ry0:ry1, rx0:rx1].astype(np.float64)
        non_text = patch[m[ry0:ry1, rx0:rx1] == 0]
        if len(non_text) < 10:
            return default
        med = np.median(non_text, axis=0)
        diff = float(np.linalg.norm(med - bg))
        lum_bg = bg.mean()
        if diff < 25 or med.mean() >= lum_bg - 8:
            return default
        return {
            "enabled": True,
            "offset_x": 1,
            "offset_y": 2,
            "blur": 2,
            "color": "#{:02x}{:02x}{:02x}".format(
                int(med[0]), int(med[1]), int(med[2])),
        }

    @staticmethod
    def _dominant_color(text_px: np.ndarray, bg_px: Optional[np.ndarray]) -> tuple:
        """Find dominant text color, excluding background-colored pixels."""
        # If we have background, find the median bg color and reject pixels
        # within euclidean distance < 50 (similar to background).
        if bg_px is not None and len(bg_px) > 10:
            bg_med = np.median(bg_px, axis=0)
            dist = np.linalg.norm(text_px.astype(float) - bg_med, axis=1)
            far  = text_px[dist > 40]
            if len(far) > 10:
                text_px = far

        # Use median for robustness
        med = np.median(text_px, axis=0)
        return tuple(int(c) for c in med)

    @staticmethod
    def _estimate_skew(mask: np.ndarray) -> float:
        """Estimate italic skew angle (degrees) from mask using PCA."""
        ys, xs = np.where(mask > 32)
        if len(xs) < 20:
            return 0.0
        # PCA: principal axis direction
        pts = np.column_stack([xs - xs.mean(), ys - ys.mean()])
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Major axis is the eigvec with largest eigenvalue
        major = eigvecs[:, -1]
        # Angle from vertical (italic = slight CW lean from vertical)
        angle_deg = math.degrees(math.atan2(major[0], -major[1]))
        # Normalize: a perfectly vertical text returns ~0; italic returns ~10-15°
        if angle_deg > 90:  angle_deg -= 180
        if angle_deg < -90: angle_deg += 180
        return angle_deg

    @staticmethod
    def _estimate_serif(mask: np.ndarray) -> bool:
        """Crude serif detection: serif fonts have more pixels near the
        baseline/cap heights (thin horizontal strokes at top/bottom)."""
        m = mask > 32
        if m.sum() < 50: return False
        row_sums = m.sum(axis=1).astype(float)
        if row_sums.max() == 0: return False
        row_sums /= row_sums.max()
        # Look at the top and bottom 15% of the bbox
        h = len(row_sums)
        top    = row_sums[:max(1, h // 7)].mean()
        bottom = row_sums[-max(1, h // 7):].mean()
        middle = row_sums[h // 3 : 2 * h // 3].mean() or 1e-6
        # Serif fonts have higher top/bottom density relative to middle
        ratio = (top + bottom) / (2 * middle)
        return ratio > 0.55

    # ── Font coverage (glyph cmap) helpers ───────────────────
    # Fonts without the text's glyphs render tofu boxes / blanks yet used to
    # score high because the tofu block "resembles" dense CJK ink.  Before
    # shape matching we drop fonts whose cmap lacks any non-space character.
    # cmaps are cached compactly as an 8 KB BMP bitset per font.
    def _font_coverage(self, path):
        """Return (bmp_bits: bytes|None, extra: set|None) or None if unknown.

        None means fontTools is unavailable / file unreadable (caller should
        NOT filter that font).  bmp_bits covers U+0000..U+FFFF (bit per cp).
        """
        key = str(path)
        if key in self._cmap_cache:
            return self._cmap_cache[key]
        try:
            from fontTools.ttLib import TTFont, TTCollection
        except Exception:
            self._cmap_cache[key] = None
            return None
        try:
            cmaps = []
            low = key.lower()
            if low.endswith(".ttc") or low.endswith(".otc"):
                try:
                    coll = TTCollection(key, lazy=True)
                    try:
                        for f in coll.fonts:
                            try:
                                cmaps.append(f.getBestCmap() or {})
                            except Exception:
                                cmaps.append({})
                    finally:
                        coll.close()
                except Exception:
                    cmaps = []
            if not cmaps:
                f = TTFont(key, lazy=True, fontNumber=0)
                try:
                    cmaps.append(f.getBestCmap() or {})
                finally:
                    f.close()
            per_face = []
            for cm in cmaps:
                bits = bytearray(8192)
                extra = set()
                for cp in cm:
                    if cp <= 0xFFFF:
                        bits[cp >> 3] |= 1 << (cp & 7)
                    else:
                        extra.add(cp)
                per_face.append((bytes(bits), extra))
            res = (per_face, None)
        except Exception:
            res = None
        self._cmap_cache[key] = res
        return res

    @staticmethod
    def _covers(bits: bytes, extra: Optional[set], cps) -> bool:
        for cp in cps:
            if cp <= 0xFFFF:
                if not (bits[cp >> 3] & (1 << (cp & 7))):
                    return False
            elif extra is None or cp not in extra:
                return False
        return True

    def _faces_for_text(self, path, text: str):
        """Return [(face_index, coverage_ok, bmp_bits, extra)] for a font file.

        Falls back to [(0, True, None, None)] when coverage is unknown.
        """
        cov = self._font_coverage(path)
        cps = [ord(c) for c in text if not c.isspace()]
        if cov is None:
            return [(0, True, None, None)]
        per_face, _ = cov
        out = []
        for idx, (bits, extra) in enumerate(per_face):
            out.append((idx, self._covers(bits, extra, cps), bits, extra))
        return out

    def _face_index(self, path, text: str, bold: bool = False) -> Optional[int]:
        """Pick the best face inside a .ttc for `text` (SC over TC, regular
        weight over bold/black unless bold requested).  None if no face
        covers the text (caller should skip the font)."""
        key = (str(path), text, bool(bold))
        if key in self._face_index_cache:
            return self._face_index_cache[key]
        faces = self._faces_for_text(path, text)
        if not any(ok for _, ok, _, _ in faces):
            self._face_index_cache[key] = None
            return None
        if len(faces) == 1:
            self._face_index_cache[key] = 0
            return 0
        # Logical face names for preference scoring
        names = []
        try:
            from fontTools.ttLib import TTCollection, TTFont
            low = str(path).lower()
            if low.endswith(".ttc") or low.endswith(".otc"):
                try:
                    coll = TTCollection(str(path), lazy=True)
                    for f in coll.fonts:
                        try:
                            names.append((f["name"].getDebugName(4) or "").lower())
                        except Exception:
                            names.append("")
                    coll.close()
                except Exception:
                    pass
            if not names:
                f = TTFont(str(path), lazy=True, fontNumber=0)
                try:
                    names.append((f["name"].getDebugName(4) or "").lower())
                finally:
                    f.close()
        except Exception:
            pass
        best, best_sc = None, -1e9
        for idx, ok, _, _ in faces:
            if not ok:
                continue
            nm = names[idx] if idx < len(names) else ""
            sc = 0.0
            if "interface" in nm:
                sc -= 10
            if " sc" in nm or nm.endswith("sc") or "sc " in nm or "stson" in nm or "heiti sc" in nm:
                sc += 6
            elif " tc" in nm or "tc " in nm or "heiti tc" in nm:
                sc -= 2
            if " gb" in nm or "gb " in nm:
                sc += 4
            if bold:
                if any(k in nm for k in ("bold", "black", "heavy", "w6", "medium")):
                    sc += 4
                else:
                    sc -= 2
            else:
                if any(k in nm for k in ("bold", "black", "heavy", "w6")):
                    sc -= 4
                if any(k in nm for k in ("regular", "w3", "stson")):
                    sc += 3
                if "light" in nm:
                    sc -= 1
            if sc > best_sc:
                best_sc, best = sc, idx
        self._face_index_cache[key] = best
        return best

    # ── Font matching ────────────────────────────────────────
    # Curated Latin candidates: the macOS font dir has 300+ faces, most of
    # them display / script / non-Latin faces that are never printed form
    # text.  Restricting the Latin search to common document faces keeps the
    # slide template matching fast and avoids absurd winners.
    LATIN_FONT_CANDIDATES = (
        "Times New Roman", "Times", "Georgia", "Palatino", "Baskerville",
        "Garamond", "Book Antiqua", "Cambria", "Constantia", "Iowan Old Style",
        "Arial", "Arial Narrow", "Helvetica", "Helvetica Neue", "Verdana",
        "Tahoma", "Trebuchet MS", "Calibri", "Avenir", "Avenir Next",
        "Courier New", "Menlo", "Monaco", "Andale Mono", "Courier",
    )

    def _match_fonts(
        self,
        crop_img:  np.ndarray,
        crop_mask: np.ndarray,
        font_size: int,
        text_color: tuple,
        bg_color:   tuple,
        top_n: int = 5,
        ocr_text: str = "",
        text_pixel_mask: Optional[np.ndarray] = None,
        ink_alpha: Optional[np.ndarray] = None,
        cell_width: float = 0.0,
    ) -> list:
        """
        Identify the font by rendering the OCR'd text in candidate fonts and
        sliding each rendered glyph over the original ink-coverage map with
        normalised cross-correlation (NCC, `cv2.matchTemplate`).

        Why sliding NCC rather than per-cell IoU:
          * Cell splitting (equal-width columns) is off by 1–2 px on scanned
            prints and the glyph cells clip neighbour ink → IoU collapses
            for every font and the ranking becomes noise (Heiti often beat
            Songti on printed serif text).
          * Sliding a tight rendered glyph over the coverage map does not
            depend on cell alignment at all; the best position is found per
            glyph.  A true face reaches 0.75–0.88 on real form photos while
            other faces stay ≈0.55–0.70, and fake fonts (thin sans for a
            serif print) drop clearly.
        """
        lines = (ocr_text or "").strip().splitlines()
        text = lines[0].strip() if lines else ""
        if not text:
            return []

        # Ink coverage map (crop-local, 0..1) — matches what the sampler
        # measured and keeps anti-aliased / faded strokes weighted properly.
        if ink_alpha is None:
            if text_pixel_mask is not None:
                ink_alpha = text_pixel_mask.astype(np.float32)
            else:
                ink_alpha = (crop_mask > 32).astype(np.float32)
        a = np.asarray(ink_alpha, dtype=np.float32)
        ys, xs = np.where(a > 0.25)
        if len(xs) < 20:
            return []
        a = a[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        H, W = a.shape
        if H < 6 or W < 6:
            return []

        chars = [c for c in text if not c.isspace()]
        if not chars:
            return []
        if len(chars) > 8:
            chars = chars[:8]
        has_cjk = self._contains_cjk(text)

        font_map = self.text_tool._get_font_map()
        skip = ("symbol", "emoji", "webding", "wingding", "dingbat",
                "zapf", "stix", "math", "ornaments", "noto music",
                "lastresort", "last resort")
        # Halfwidth fixed-advance lines (SimSun / FangSong / Songti ASCII,
        # Mincho / Myungjo) are printed with a CJK face's ASCII glyphs, not a
        # Western face.  Restrict such lines to CJK-capable fonts so the
        # candidate list contains Song / Mincho faces (like the "similar
        # fonts" of a cloud matcher) instead of Western serifs that merely
        # correlate on stroke shape (Baskerville / Georgia).
        halfwidth_cjk = (not has_cjk) and bool(cell_width and cell_width > 4)

        def _collect(halfwidth: bool):
            out = []
            for name, path in font_map.items():
                if any(k in name.lower() for k in skip):
                    continue
                if has_cjk:
                    # CJK text: only fonts that cover the characters can be
                    # the original face (usually 5–10 of 370 installed).
                    idx = self._face_index(path, text, bold=False)
                elif halfwidth:
                    # Must cover a Han char (CJK face) AND the Latin text.
                    if self._face_index(path, "中" + text, bold=False) is None:
                        continue
                    idx = self._face_index(path, text, bold=False)
                else:
                    exact = name.strip().lower()
                    if exact not in self._latin_candidates_lower():
                        continue
                    idx = self._face_index(path, text, bold=False)
                if idx is None:
                    continue
                out.append((name, str(path), idx))
            return out

        cands = _collect(halfwidth_cjk)
        if not cands and halfwidth_cjk:
            # Host without CJK fonts: fall back to the Western pool.
            halfwidth_cjk = False
            cands = _collect(False)

        if not cands:
            return []

        sizes = sorted(set(max(8, int(round(font_size * f)))
                           for f in (0.72, 0.80, 0.88, 0.95, 1.0, 1.05, 1.10)))
        scores = []
        for name, path, idx in cands:
            sc = self._slide_glyph_score(a, chars, path, idx, sizes)
            scores.append({"family": name, "score": round(float(sc), 3),
                           "iou": round(float(sc), 3)})

        # CJK preference: real Chinese faces get a small boost over pure
        # Unicode fallbacks (Arial Unicode / NISC18030), which can match
        # shape-wise but are not document faces.
        if has_cjk and scores:
            for item in scores:
                nm = item["family"].lower()
                if any(k in nm for k in ("song", "heiti", "hiragino", "pingfang",
                                         "kaiti", "fangsong", "noto sans cjk",
                                         "noto serif cjk", "stheiti", "stson")):
                    item["score"] = round(item["score"] + 0.04, 3)
                elif any(k in nm for k in ("arial unicode", "nisc18030", "lastresort")):
                    item["score"] = round(item["score"] - 0.06, 3)

        # Halfwidth CJK-ASCII lines: prefer Song / Fangsong (the Chinese
        # form-print look) slightly over Mincho / Myungjo, which stay ahead
        # of sans / Hei faces.
        if halfwidth_cjk and scores:
            for item in scores:
                nm = item["family"].lower()
                if any(k in nm for k in ("song", "stson", "simsun", "fangsong",
                                         "宋")):
                    item["score"] = round(item["score"] + 0.025, 3)
                elif any(k in nm for k in ("mincho", "明朝", "myungjo",
                                           "serif")):
                    item["score"] = round(item["score"] + 0.015, 3)
                elif any(k in nm for k in ("arial unicode", "nisc18030",
                                           "lastresort")):
                    item["score"] = round(item["score"] - 0.06, 3)

        scores.sort(key=lambda d: -d["score"])
        return scores[:top_n]

    @classmethod
    def _latin_candidates_lower(cls) -> set:
        cache = getattr(cls, "_latin_cands_cache", None)
        if cache is None:
            cache = {s.lower() for s in cls.LATIN_FONT_CANDIDATES}
            cls._latin_cands_cache = cache
        return cache

    @staticmethod
    def _glyph_alpha(path, idx: int, ch: str, size: int, blur: float = 0.8):
        """Tight float ink-alpha map of one rendered glyph, softly blurred to
        match scan/photo anti-aliasing.  Returns None for a missing glyph."""
        try:
            f = ImageFont.truetype(str(path), int(size), index=int(idx))
            im = Image.new("L", (int(size) * 2 + 8, int(size) * 2 + 8), 0)
            ImageDraw.Draw(im).text((int(size) // 2, int(size) // 2), ch,
                                    font=f, fill=255)
            ra = np.array(im).astype(np.float32) / 255.0
        except Exception:
            return None
        ry, rx = np.where(ra > 0.12)
        if len(rx) < 3:
            return None
        ra = ra[int(ry.min()):int(ry.max()) + 1, int(rx.min()):int(rx.max()) + 1]
        if blur > 0:
            ra = cv2.GaussianBlur(ra, (0, 0), blur)
        return ra

    def _slide_glyph_score(self, a: np.ndarray, chars: List[str],
                           path: str, idx: int, sizes) -> float:
        """Mean over characters of the best NCC position of the rendered
        glyph in the ink-coverage map (max over the size ladder)."""
        A = np.ascontiguousarray(a, dtype=np.float32)
        vals = []
        for ch in chars:
            best = 0.0
            for sz in sizes:
                g = self._glyph_alpha(path, idx, ch, sz)
                if g is None or g.shape[0] > A.shape[0] or g.shape[1] > A.shape[1]:
                    continue
                try:
                    r = cv2.matchTemplate(A, g, cv2.TM_CCOEFF_NORMED)
                except cv2.error:
                    continue
                v = float(r.max())
                if v > best:
                    best = v
            vals.append(best)
        return float(np.mean(vals)) if vals else 0.0
