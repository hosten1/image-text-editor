"""
Text Overlay — renders styled text onto images using Pillow.

Supports:
  • Any system font (auto-discovered)
  • Bold / italic (via fonttools or synthetic slant)
  • Stroke / outline
  • Opacity
  • Multi-line text with configurable alignment
"""

import logging
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

log = logging.getLogger(__name__)


def _nfc(text: str) -> str:
    """Normalise a font family name to Unicode NFC.

    macOS fontconfig/file names often come back in NFD (e.g. the Japanese
    dakuten in 'ヒラギノ明朝 ProN' is a combining U+3099), while browsers,
    JSON clients and logs use NFC.  Without normalisation a family that was
    listed by /api/fonts and echoed back by the frontend no longer matches
    the internal map key and silently falls back to a random Latin face
    (Arial Narrow Italic for Mincho names).  All lookups therefore compare
    NFC strings and the font map exposes NFC keys.
    """
    return unicodedata.normalize("NFC", text or "")

# ── Default font search paths ─────────────────────────────────
# Fonts shipped inside the app (open-source faces such as Zen Old Mincho)
# plus system/user font dirs (Linux fontconfig + macOS).
APP_FONT_DIR = Path(__file__).resolve().parent / "fonts"

FONT_DIRS = [
    APP_FONT_DIR,
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/Library/Fonts"),
    Path(os.path.expanduser("~/Library/Fonts")),
    Path(os.path.expanduser("~/.fonts")),
    Path(os.path.expanduser("~/.local/share/fonts")),
]

# Font file extensions Pillow's FreeType loader understands.
FONT_PATTERNS = ("*.ttf", "*.otf", "*.ttc")


def _iter_font_files(directory: Path):
    """Yield font files under *directory* (ttf / otf / ttc)."""
    for pattern in FONT_PATTERNS:
        yield from directory.rglob(pattern)


class TextOverlay:
    def __init__(self):
        self._font_cache: dict = {}
        self._font_map: Optional[dict] = None    # lazy-loaded (one per family)
        self._font_faces: Optional[list] = None  # lazy-loaded (all weights/styles)
        self._face_cache: dict = {}              # path -> [{index, family, style, bits, extra}]
        self._pick_cache: dict = {}              # (family, bold, italic, chars) -> (path, index)

    # Fonts that can render CJK text, in fallback preference order.
    CJK_FALLBACK_FAMILIES = [
        "Songti", "STSong", "Hiragino Sans GB", "STHeiti Medium",
        "STHeiti Light", "PingFang SC", "PingFang", "Heiti SC",
        "Arial Unicode", "Noto Sans CJK", "Noto Serif CJK",
        "Microsoft YaHei", "SimSun", "SimHei", "WenQuanYi",
    ]
    LATIN_FALLBACK_FAMILIES = [
        "Arial", "Helvetica", "Helvetica Neue", "HelveticaNeue",
        "Liberation Sans", "DejaVu Sans",
    ]

    # ── Public API ────────────────────────────────────────────
    def add_text(
        self,
        source_path: Path,
        output_path: Path,
        text: str,
        x: int = 50,
        y: int = 50,
        font_size: int = 48,
        font_family: str = "",
        color: str = "#000000",
        bold: bool = False,
        italic: bool = False,
        stroke_width: int = 0,
        stroke_color: str = "#ffffff",
        align: str = "left",
        opacity: float = 1.0,
        fit_bbox: Optional[Tuple[int, int, int, int]] = None,
        weight: Optional[int] = None,
        underline: bool = False,
        strikethrough: bool = False,
        letter_spacing: float = 0.0,
        line_height: float = 0.0,
        rotation: float = 0.0,
        shadow: Optional[dict] = None,
        box_width: Optional[int] = None,
        box_height: Optional[int] = None,
        target_core_h: Optional[float] = None,
        edge_soften: Optional[float] = None,
        cell_width: Optional[float] = None,
        ink_bbox: Optional[Tuple[int, int, int, int]] = None,
    ):
        """
        Render text onto the source image and save to output_path.

        If `fit_bbox` (x0, y0, x1, y1) is provided, the font size is
        automatically scaled so the rendered text fills that area
        (and `x`, `y` are overridden to the bbox top-left). This is
        the "adapt to masked area" mode.

        `ink_bbox` (x0, y0, x1, y1) is the ORIGINAL text's ink bounding box
        (from the sampler, image coordinates).  OCR boxes carry padding
        around the glyphs — often 10–17 px on the left — so drawing at the
        box origin pushes every replacement up-left of where the original
        sat.  When `ink_bbox` is given the rendered layer is translated so
        its own ink box lines up with the original ink: left edge for
        `align="left"`, centre for "center", right edge for "right", and
        vertical centre always.  Applied only in fit mode (auto-fit).

        Extended typography options mirror the browser preview:
        `weight` (CSS 100..900), `underline`, `strikethrough`,
        `letter_spacing` (px), `line_height` (em; 0 = 1.2),
        `rotation` (degrees), `shadow` ({enabled, offset_x, offset_y,
        blur, color}), and `box_width` / `box_height` for alignment.
        """
        base = Image.open(source_path).convert("RGBA")

        # `weight` supersedes the boolean `bold` flag when provided.
        if weight is not None:
            try:
                bold = int(weight) >= 600
            except (TypeError, ValueError):
                pass

        lh = float(line_height) if line_height and line_height > 0 else 1.2
        spacing = float(letter_spacing or 0.0)
        rot = float(rotation or 0.0)
        squeeze = 1.0
        cell_use = 0.0

        # ── Auto-fit text to bbox if requested ────────────────
        if fit_bbox and text:
            bx, by, bx2, by2 = fit_bbox
            target_w = max(1, bx2 - bx)
            target_h = max(1, by2 - by)
            fitted = self._fit_size(
                text, font_family, target_w, target_h, bold, italic,
                letter_spacing=spacing, line_height=lh, weight=weight,
            )
            # Auto-fit may always SHRINK text (long replacement text), but
            # must not GROW it much beyond the requested / sampled size: OCR
            # boxes carry padding around the original ink, so filling the
            # whole box renders ~15-20% larger than the neighbouring text and
            # the glyphs crowd the table rules.  The sampler's font_size is
            # metric-calibrated against the original ink, so allow only 2 %.
            if font_size:
                cap = max(8, int(round(float(font_size) * 1.02)))
                fitted = min(fitted, cap)

            # ── Height-first matching (narrow-high / condensed originals) ──
            # A box-only fit picks the font size by WIDTH: text that was
            # printed narrow & tall (e.g. condensed serif "130/90mmHg",
            # digits 24px high but only 170px wide) then comes out visibly
            # smaller than the original.  When the sampler reports the
            # original's core glyph height, allow the size to grow until the
            # rendered digits reach that height, and recover the box width by
            # a horizontal squeeze on the rendered text layer instead.
            # Only for non-CJK (Latin / digits) text: CJK glyphs are already
            # ~0.9 em tall, so their column-height metric is dominated by
            # multi-stroke characters and would trigger bogus squeezes
            # (e.g. "体检专用章" → 0.45×).
            if (target_core_h and target_core_h > 4
                    and not self._is_cjk_text(text)):
                hs = self._fit_core_size(
                    text, font_family, float(target_core_h), bold, italic,
                    letter_spacing=spacing, line_height=lh, weight=weight,
                )
                # never let the (taller) size overflow the box height
                mx = self._max_size_in_height(
                    text, font_family, target_h, bold, italic,
                    letter_spacing=spacing, line_height=lh, weight=weight,
                )
                hs = min(hs, mx)
                if hs > fitted:
                    w_at, _, _ = self._measure_ink(
                        text, font_family, hs, bold, italic, spacing, lh,
                        weight=weight,
                    )
                    sq = (target_w * 0.98) / max(1.0, w_at)
                    # A fixed-advance original (half-width roman face) is
                    # reproduced with per-glyph cells instead of squeezing
                    # the whole line: digits stay un-squashed, only the
                    # over-wide H / m get condensed inside their cell.
                    if cell_width and cell_width > 4 and len(text) >= 2:
                        cell_use = float(cell_width)
                        fitted = hs
                    # Reject grotesque distortion — fall back to width fit.
                    elif sq >= 0.74:
                        fitted = hs
                        squeeze = min(1.0, sq)
                    else:
                        # Too wide even after squeeze: keep the biggest size
                        # whose squeezed width stays acceptable, i.e. shrink
                        # gently from hs towards fitted.
                        candidate = fitted
                        for sz in range(hs, fitted, -1):
                            w_s, _, _ = self._measure_ink(
                                text, font_family, sz, bold, italic,
                                spacing, lh, weight=weight,
                            )
                            if (target_w * 0.98) / max(1.0, w_s) >= 0.78:
                                candidate = sz
                                break
                        if candidate > fitted:
                            w_c, _, _ = self._measure_ink(
                                text, font_family, candidate, bold, italic,
                                spacing, lh, weight=weight,
                            )
                            fitted = candidate
                            squeeze = min(1.0, (target_w * 0.98) / max(1.0, w_c))

            font_size = fitted
            x, y = bx, by
            log.info("Auto-fit text → size=%dpx squeeze=%.2f cell=%.1f for bbox %dx%d",
                     font_size, squeeze, cell_use, target_w, target_h)

        font = self._load_font(font_family, font_size, bold, italic, text,
                               weight=weight)
        rgba_color = self._parse_color(color, opacity)
        rgba_stroke = self._parse_color(stroke_color, 1.0) if stroke_width > 0 else None

        # Render the text onto a padded offscreen layer so rotation, shadow
        # and decorations don't get clipped at the canvas edges.
        pad = int(max(font_size, 12) * 1.2)
        layer = Image.new("RGBA", (base.size[0] + pad * 2, base.size[1] + pad * 2),
                          (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        lines = text.split("\n")
        # Fixed-advance grid width override (half-width roman originals):
        # the supplied cell_width is in IMAGE pixels, matching what the
        # sampler measured; keep it as a property of the render.
        if cell_width and cell_width > 4 and len(lines) == 1:
            cell_use = float(cell_width)
        # Measure line widths for alignment inside an optional box.
        line_w = []
        for ln in lines:
            try:
                bbox = draw.textbbox((0, 0), ln or "M", font=font,
                                     stroke_width=stroke_width)
                w0 = bbox[2] - bbox[0] if not spacing else \
                    bbox[2] - bbox[0] + spacing * max(0, len(ln) - 1)
            except Exception:
                w0 = len(ln) * font_size * 0.6
            if cell_use > 0:
                w0 = max(w0, cell_use * len(ln))
            line_w.append(max(1.0, w0))

        if box_width and align in ("center", "right", "justify"):
            bxw = float(box_width)
        elif fit_bbox:
            bxw = float(max(1, fit_bbox[2] - fit_bbox[0]))
        else:
            bxw = max(line_w) if line_w else float(font_size)

        # Baseline origin in padded coordinates. PIL's "la" anchor = left-ascender.
        px, py = x + pad, y + pad
        line_h_px = font_size * lh

        # In auto-fit mode centre the rendered ink block vertically inside the
        # target box so the text sits where the original text sat instead of
        # hugging the box top (font ascent padding differs per face).
        if fit_bbox and text:
            try:
                tmp = Image.new("L", (1, 1))
                td = ImageDraw.Draw(tmp)
                ink = td.multiline_textbbox((0, 0), text, font=font,
                                            spacing=line_h_px - font_size)
                ink_top, ink_bot = ink[1], ink[3]
                ink_h = max(1, ink_bot - ink_top)
                box_h = max(1, fit_bbox[3] - fit_bbox[1])
                py = fit_bbox[1] + pad + (box_h - ink_h) / 2.0 - ink_top
            except Exception:
                pass

        # Build per-line x offset according to alignment.
        def _line_x(i: int) -> float:
            lw = line_w[i]
            if align == "center":
                return px + (bxw - lw) / 2.0
            if align == "right":
                return px + bxw - lw
            return px

        def _draw_line(offset_x: float, offset_y: float, fill_color, is_shadow=False):
            for i, ln in enumerate(lines):
                if not ln:
                    continue
                lx = _line_x(i) + offset_x
                ly = py + i * line_h_px + offset_y
                if (cell_use > 0
                        and len(lines) == 1 and not is_shadow):
                    # Fixed-advance grid (half-width roman faces): each
                    # glyph keeps its natural height and is compressed only
                    # if wider than the cell.  Shadow pass stays on the
                    # normal path (a soft shadow does not need cell layout).
                    self._draw_cell_line(
                        draw, ln, font, lx, ly, float(cell_use),
                        fill_color, stroke_width, rgba_stroke, rgba_color)
                    continue
                if abs(spacing) < 0.01:
                    kw = {"font": font, "fill": fill_color, "anchor": "la"}
                    if stroke_width > 0 and rgba_stroke and not is_shadow:
                        kw["stroke_width"] = stroke_width
                        kw["stroke_fill"] = rgba_stroke
                    try:
                        draw.text((lx, ly), ln, **kw)
                    except Exception:
                        draw.text((lx, ly), ln, font=font, fill=fill_color)
                else:
                    self._draw_spaced(draw, ln, lx, ly, font, fill_color, spacing,
                                      stroke_width if not is_shadow else 0,
                                      rgba_stroke, rgba_color)

        # ── 1) Shadow pass (drawn first, underneath) ─────────
        sh = shadow or {}
        if isinstance(sh, dict) and sh.get("enabled"):
            sx = float(sh.get("offset_x", 2) or 0)
            sy = float(sh.get("offset_y", 2) or 0)
            blur = int(sh.get("blur", 0) or 0)
            try:
                sc = self._parse_color(sh.get("color", "#000000"), 1.0)
            except Exception:
                sc = (0, 0, 0, 255)
            sh_layer = Image.new("RGBA", layer.size, (0, 0, 0, 0))
            sh_draw = ImageDraw.Draw(sh_layer)
            for i, ln in enumerate(lines):
                if not ln:
                    continue
                lx = _line_x(i) + sx
                ly = py + i * line_h_px + sy
                if abs(spacing) < 0.01:
                    try:
                        sh_draw.text((lx, ly), ln, font=font, fill=sc, anchor="la")
                    except Exception:
                        sh_draw.text((lx, ly), ln, font=font, fill=sc)
                else:
                    self._draw_spaced(sh_draw, ln, lx, ly, font, sc, spacing, 0, None, sc)
            if blur > 0:
                sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=blur))
            layer.alpha_composite(sh_layer)

        # ── 2) Main text pass ────────────────────────────────
        _draw_line(0.0, 0.0, rgba_color)

        # ── 3) Underline / strikethrough decorations ──────────
        if underline or strikethrough:
            decow = max(1, int(round(max(1.0, font_size / 16.0))))
            for i, ln in enumerate(lines):
                if not ln:
                    continue
                lw = line_w[i]
                lx = _line_x(i)
                ty = py + i * line_h_px
                # textbox vertical metrics: top ascender + descent
                try:
                    bb = draw.textbbox((lx, ty), ln, font=font, anchor="la")
                    top, bot = bb[1], bb[3]
                except Exception:
                    top, bot = ty, ty + font_size
                if underline:
                    uy = bot + max(1, int(font_size * 0.06))
                    draw.line([(lx, uy), (lx + lw, uy)], fill=rgba_color, width=decow)
                if strikethrough:
                    sy2 = top + (bot - top) * 0.56
                    draw.line([(lx, sy2), (lx + lw, sy2)], fill=rgba_color, width=decow)

        # ── 3b) Horizontal squeeze for condensed originals ────
        # When height-first matching had to grow the font beyond the box
        # width, compress the rendered text horizontally (mimicking a
        # condensed cut) instead of shrinking the glyphs back down.
        if squeeze < 0.999:
            try:
                bb = layer.getbbox()
                if bb:
                    x0b, y0b, x1b, y1b = bb
                    region = layer.crop(bb)
                    new_w = max(1, int(round(region.size[0] * squeeze)))
                    region = region.resize((new_w, region.size[1]),
                                           Image.LANCZOS)
                    new_layer = Image.new("RGBA", layer.size, (0, 0, 0, 0))
                    if align == "center":
                        anchor = px + bxw / 2.0
                    elif align == "right":
                        anchor = px + bxw
                    else:
                        anchor = float(x0b)
                    new_left = int(round(anchor - (anchor - x0b) * squeeze))
                    new_layer.paste(region, (new_left, y0b))
                    layer = new_layer
            except Exception as e:
                log.debug("squeeze failed: %s", e)

        # ── 3c) Optional edge softening (scan / photo match) ──
        # A photographed or scanned form blurs every ink edge by ~0.5–1 px.
        # Rendering replacement text with razor-sharp glyphs makes it pop out
        # against the softer neighbours.  `edge_soften` (px, from the sampler's
        # solid-pixel ratio) applies a matching micro-blur to the text layer
        # ONLY — the background stays untouched.
        if edge_soften and edge_soften > 0.05:
            try:
                layer = layer.filter(ImageFilter.GaussianBlur(radius=edge_soften))
            except Exception as e:
                log.debug("edge softening failed: %s", e)

        # ── 4) Optional rotation about the layer centre ───────
        if abs(rot) >= 0.05:
            layer = layer.rotate(-rot, resample=Image.BICUBIC, expand=False,
                                 center=(layer.size[0] / 2.0, layer.size[1] / 2.0))

        # ── 4b) Align rendered ink to the original ink box ────
        # OCR boxes are padded (typically 8–17 px on the left, a few px on
        # top), and the sampled font is rarely metric-identical, so drawing
        # at the box origin leaves the replacement visibly up-left of the
        # original glyphs.  Translate the whole layer so the rendered ink
        # box lands on the original ink box measured by the sampler.
        ink_shift = [0, 0]
        if fit_bbox and text and ink_bbox and len(ink_bbox) == 4:
            try:
                bb = layer.getbbox()
                if bb:
                    rx0, ry0 = bb[0] - pad, bb[1] - pad
                    rx1, ry1 = bb[2] - pad, bb[3] - pad
                    ix0, iy0, ix1, iy1 = [float(v) for v in ink_bbox]
                    if ix1 > ix0 and iy1 > iy0:
                        if align == "center":
                            dx = (ix0 + ix1) / 2.0 - (rx0 + rx1) / 2.0
                        elif align == "right":
                            dx = ix1 - rx1
                        else:
                            dx = ix0 - rx0
                        dy = (iy0 + iy1) / 2.0 - (ry0 + ry1) / 2.0
                        # Sanity clamp: a bogus ink box must not fling the
                        # text across the image.  Real corrections are the
                        # box padding (≤ ~25 px); allow up to 35 % of the box.
                        bw_f = float(max(1, fit_bbox[2] - fit_bbox[0]))
                        bh_f = float(max(1, fit_bbox[3] - fit_bbox[1]))
                        mx = max(8.0, 0.35 * bw_f)
                        my = max(6.0, 0.35 * bh_f)
                        dx = max(-mx, min(mx, dx))
                        dy = max(-my, min(my, dy))
                        idx, idy = int(round(dx)), int(round(dy))
                        if idx or idy:
                            shifted = Image.new("RGBA", layer.size, (0, 0, 0, 0))
                            shifted.paste(layer, (idx, idy))
                            layer = shifted
                            ink_shift = [idx, idy]
                            log.info("Ink align shift → (%+d,%+d) "
                                     "(orig ink x=%d y=%d..%d)", idx, idy,
                                     int(ix0), int(iy0), int(iy1))
            except Exception as e:
                log.debug("ink alignment failed: %s", e)

        # ── 5) Composite (crop back the padding) ──────────────
        canvas_layer = layer.crop((pad, pad, pad + base.size[0], pad + base.size[1]))
        out = Image.alpha_composite(base, canvas_layer)
        out.convert("RGBA").save(output_path, "PNG")
        log.info("Text overlay saved → %s (size=%dpx at %d,%d)", output_path, font_size, x, y)
        # Report what was actually rendered so callers (preview / UI state)
        # stay in sync with the pixels, e.g. height-first matching may have
        # grown the size and squeezed the layer horizontally.
        try:
            return {
                "font_size": int(font_size),
                "squeeze": round(float(squeeze), 3),
                "cell_width": round(float(cell_use), 2),
                "position": [int(round(x)), int(round(y))],
                "ink_shift": ink_shift,
            }
        except Exception:
            return {}

    def _draw_spaced(self, draw, text: str, x: float, y: float, font,
                     fill, spacing: float, stroke_width: int,
                     stroke_color, base_color):
        """Draw a single line with explicit per-character advance (tracking)."""
        cur = x
        for ch in text:
            kw = {"font": font, "fill": fill, "anchor": "la"}
            if stroke_width and stroke_color:
                kw["stroke_width"] = stroke_width
                kw["stroke_fill"] = stroke_color
            try:
                draw.text((cur, y), ch, **kw)
            except Exception:
                draw.text((cur, y), ch, font=font, fill=fill)
            try:
                adv = draw.textlength(ch, font=font)
            except Exception:
                adv = font.getlength(ch) if hasattr(font, "getlength") else font.size * 0.6
            cur += adv + spacing

    def _draw_cell_line(self, draw, text: str, font, x: float, y: float,
                        cell: float, fill, stroke_width: int,
                        stroke_color, base_color):
        """Render one line into a FIXED-ADVANCE grid of *cell* px per char.

        Original prints with half-width ("半角") Latin glyphs — e.g. the
        SimSun / FangSong roman faces on Chinese forms — advance every
        character by the same amount.  Proportional faces (Baskerville,
        Times) give H/m ~1.6–1.7× the digit width and cannot be made to
        look right by squeezing the whole line (that also squashes the
        digits, which were already correct).

        Here each glyph is drawn at natural height, horizontally compressed
        ONLY when its own ink is wider than the cell, and centred in its
        cell.  Digits short of the cell are never distorted; H and m are
        condensed individually, exactly like a half-width roman face.
        """
        if not text:
            return
        # Shared baseline for every glyph in the line: PIL's "ls" anchor
        # puts the baseline at y+ascent, so digits/caps/H/m all sit on the
        # same baseline regardless of their own heights.
        try:
            asc, _desc = font.getmetrics()
        except Exception:
            asc = int(font.size * 0.8)
        base_y = y + asc
        for i, ch in enumerate(text):
            cw = draw.textlength(ch, font=font)
            k = min(1.0, (cell * 0.96) / max(1.0, cw))
            cx = x + (i + 0.5) * cell
            # No compression: draw straight to the layer (keeps kerning and
            # stroke rendering identical to the non-cell path).
            if k >= 0.999:
                lx = cx - cw / 2.0
                kw = {"font": font, "fill": fill, "anchor": "ls"}
                if stroke_width > 0 and stroke_color:
                    kw["stroke_width"] = stroke_width
                    kw["stroke_fill"] = stroke_color
                try:
                    draw.text((lx, base_y), ch, **kw)
                except Exception:
                    draw.text((lx, base_y), ch, font=font, fill=fill, anchor="ls")
                continue
            # Compress this glyph only: render to a scratch mask, resize its
            # width, and blit tinted.  Use AA-preserving LANCZOS.
            try:
                pad = max(6, int(font.size * 0.5))
                w0 = max(int(cw), int(font.size)) + pad * 2
                h0 = int(font.size * 1.8) + pad * 2
                tmp = Image.new("L", (w0, h0), 0)
                td = ImageDraw.Draw(tmp)
                # "ls" anchor at (pad, pad + asc): same baseline as above,
                # shifted into the scratch bitmap by (pad, pad).
                td.text((pad, pad + asc), ch, font=font, fill=255, anchor="ls")
                bb = tmp.getbbox()
                if bb is None:
                    continue
                crop = tmp.crop(bb)
                nw = max(1, int(round(crop.size[0] * k)))
                crop = crop.resize((nw, crop.size[1]), Image.LANCZOS)
                px = int(round(cx - nw / 2.0))
                # Keep the same baseline: the scratch bitmap's baseline is
                # at pad+asc, the layer's baseline at base_y = y+asc.
                py = int(round(base_y - (pad + asc) + bb[1]))
                self._blit_mask(draw._image, crop, px, py, fill, stroke_width,
                                stroke_color, base_color)
            except Exception as e:
                log.debug("cell glyph failed (%r): %s", ch, e)
                draw.text((cx - cw / 2.0, base_y), ch, font=font, fill=fill, anchor="ls")

    @staticmethod
    def _blit_mask(dest: Image.Image, mask: Image.Image, x: int, y: int,
                   fill, stroke_width: int, stroke_color, base_color):
        """Alpha-blend an 'L' glyph mask onto RGBA *dest* with *fill* colour.

        If a stroke is requested the mask is dilated by stroke_width px and
        painted in stroke_color underneath the fill mask.
        """
        try:
            fr, fg, fb, fa = fill
        except Exception:
            return
        ox, oy = max(0, -x), max(0, -y)
        w = min(mask.size[0] - ox, dest.size[0] - max(0, x))
        h = min(mask.size[1] - oy, dest.size[1] - max(0, y))
        if w <= 0 or h <= 0:
            return
        sub = mask.crop((ox, oy, ox + w, oy + h))
        if stroke_width > 0 and stroke_color:
            try:
                from PIL import ImageFilter as _IF
                big = sub.filter(_IF.MaxFilter(stroke_width * 2 + 1))
                try:
                    sr, sg, sb, sa = stroke_color
                except Exception:
                    sr, sg, sb, sa = 255, 255, 255, 255
                col_s = Image.new("RGBA", sub.size, (sr, sg, sb, sa))
                a_s = big.point(lambda v, aa=sa: int(v * aa / 255))
                dest.paste(col_s, (max(0, x), max(0, y)), a_s)
            except Exception:
                pass
        col = Image.new("RGBA", sub.size, (fr, fg, fb, fa))
        a = sub.point(lambda v, aa=fa: int(v * aa / 255))
        dest.paste(col, (max(0, x), max(0, y)), a)

    def _render_ink_mask(self, text: str, font, size: int,
                         letter_spacing: float = 0.0,
                         line_height: float = 1.2) -> np.ndarray:
        """Render *text* to a scratch bitmap and return the tight boolean
        ink mask (or None when nothing was drawn).

        Rendering per character with explicit advance mirrors `_draw_spaced`
        exactly, so widths/heights measured here match what is finally drawn.
        """
        lines = (text or "").strip("\n").split("\n")
        if not lines:
            return None
        spacing = float(letter_spacing or 0.0)
        lh_f = float(line_height or 1.2)
        max_chars = max(len(l) for l in lines) or 1
        sw = max(32, int(size * max_chars * 1.5 + abs(spacing) * max_chars + 24))
        sh = max(32, int(size * lh_f * len(lines) + 24))
        tmp = Image.new("L", (sw, sh), 0)
        d = ImageDraw.Draw(tmp)
        cur_y = float(size * 0.3)
        for ln in lines:
            cur_x = float(size * 0.3)
            for ch in ln:
                d.text((cur_x, cur_y), ch, font=font, fill=255)
                try:
                    adv = d.textlength(ch, font=font)
                except Exception:
                    adv = getattr(font, "getlength", lambda c: size * 0.6)(ch)
                cur_x += adv + spacing
            cur_y += size * lh_f
        arr = np.asarray(tmp) > 0
        ys, xs = np.where(arr)
        if len(xs) == 0:
            return None
        return arr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]

    @staticmethod
    def _core_height_of(mask: np.ndarray) -> float:
        """p90 of per-column ink heights in a tight boolean mask.

        This approximates the digit / capital height that dominates the
        visual "size" of a line (ignoring descenders and slashes).
        """
        if mask is None or mask.size == 0:
            return 0.0
        hs = []
        for c in range(mask.shape[1]):
            col = np.where(mask[:, c])[0]
            if len(col):
                hs.append(int(col.max() - col.min() + 1))
        if len(hs) < 3:
            return 0.0
        return float(np.percentile(hs, 90))

    def _measure_ink(self, text: str, font_family: str, size: int,
                     bold: bool, italic: bool,
                     letter_spacing: float = 0.0,
                     line_height: float = 1.2,
                     weight: Optional[int] = None):
        """Return (ink_w, ink_h, core_h) for rendering *text* at *size*."""
        key = (text, font_family, int(size), bool(bold), bool(italic),
               round(float(letter_spacing or 0), 3),
               round(float(line_height or 1.2), 3),
               int(weight) if weight is not None else None)
        cache = getattr(self, "_ink_measure_cache", None)
        if cache is None:
            cache = {}
            self._ink_measure_cache = cache
        hit = cache.get(key)
        if hit is not None:
            return hit
        try:
            font = self._load_font(font_family, int(size), bold, italic, text,
                                   weight=weight)
            m = self._render_ink_mask(text, font, int(size),
                                      letter_spacing, line_height)
        except Exception:
            m = None
        if m is None:
            res = (0.0, 0.0, 0.0)
        else:
            res = (float(m.shape[1]), float(m.shape[0]),
                   self._core_height_of(m))
        cache[key] = res
        return res

    def _fit_core_size(self, text: str, font_family: str,
                       target_core: float, bold: bool, italic: bool,
                       letter_spacing: float = 0.0,
                       line_height: float = 1.2,
                       weight: Optional[int] = None) -> int:
        """Largest font size whose rendered CORE glyph height (digits /
        capitals) does not exceed *target_core*."""
        low, high = 6, 400
        best = 6
        for _ in range(40):
            if low > high:
                break
            mid = (low + high) // 2
            try:
                _, _, ch = self._measure_ink(text, font_family, mid, bold,
                                             italic, letter_spacing,
                                             line_height, weight=weight)
            except Exception:
                ch = 0.0
            if ch <= target_core + 0.01:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _max_size_in_height(self, text: str, font_family: str,
                            target_h: int, bold: bool, italic: bool,
                            letter_spacing: float = 0.0,
                            line_height: float = 1.2,
                            margin: float = 0.95,
                            weight: Optional[int] = None) -> int:
        """Largest font size whose total rendered ink height fits *target_h*."""
        budget = target_h * margin
        low, high = 6, 400
        best = 6
        for _ in range(40):
            if low > high:
                break
            mid = (low + high) // 2
            try:
                _, h, _ = self._measure_ink(text, font_family, mid, bold,
                                            italic, letter_spacing,
                                            line_height, weight=weight)
            except Exception:
                h = 0.0
            if h <= budget:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _fit_size(
        self, text: str, font_family: str,
        target_w: int, target_h: int,
        bold: bool, italic: bool,
        margin: float = 0.95,
        letter_spacing: float = 0.0,
        line_height: float = 1.2,
        weight: Optional[int] = None,
    ) -> int:
        """
        Binary-search the largest font_size where the ACTUAL rendered ink
        fits within (target_w, target_h).  Uses rendered ink bbox metrics
        (not nominal em-size / font.getbbox height, which includes
        ascender+descender padding and caused 33 px text in a 25 px box).
        Tracking is applied exactly like _draw_spaced (fixed px per gap).
        """
        if not text:
            return max(12, target_h)

        text = text.strip("\n")
        # Search space: 6px → 4× target_h (or wider if text is short)
        low, high = 6, max(target_h * 4, 400)
        best = max(8, min(target_h, 48))

        budget_w = target_w * margin
        budget_h = target_h * margin

        for _ in range(40):  # cap iterations
            if low > high:
                break
            mid = (low + high) // 2
            try:
                w, h, _ = self._measure_ink(text, font_family, mid, bold,
                                            italic, letter_spacing,
                                            line_height, weight=weight)
                if w <= 0 and h <= 0:
                    w, h = float(target_w), float(target_h)
            except Exception:
                w, h = float(target_w), float(target_h)

            if w <= budget_w and h <= budget_h:
                best = mid
                low = mid + 1
            else:
                high = mid - 1

        return best

    def list_fonts(self) -> list:
        """Return sorted list of available font names."""
        return sorted(self._get_font_map().keys())

    # ── Font loading ─────────────────────────────────────────
    def _load_font(
        self, family: str, size: int, bold: bool, italic: bool,
        text: str = "", weight: Optional[int] = None,
    ) -> ImageFont.FreeTypeFont:
        key = (family, size, bool(bold), bool(italic), text,
               int(weight) if weight is not None else None)
        if key in self._font_cache:
            return self._font_cache[key]

        font = self._find_font(family, bold, italic, size, text=text,
                               weight=weight)
        self._font_cache[key] = font
        return font

    # ── Face metadata / glyph coverage ───────────────────────
    @staticmethod
    def _is_cjk_char(ch: str) -> bool:
        o = ord(ch)
        return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or
                0xF900 <= o <= 0xFAFF or 0x3040 <= o <= 0x30FF or
                0xAC00 <= o <= 0xD7AF or 0x20000 <= o <= 0x2FA1F)

    @classmethod
    def _is_cjk_text(cls, text: str) -> bool:
        return any(cls._is_cjk_char(c) for c in (text or ""))

    @staticmethod
    def _required_cps(text: str):
        """Code points the font must cover: every non-space char in `text`."""
        cps = set()
        for c in (text or ""):
            if c.isspace():
                continue
            cp = ord(c)
            if cp in (0xFE0F, 0x200D):
                continue
            if 0x20 <= cp <= 0x7E:
                # Fast path: assume ASCII is covered (all usable fonts have it)
                continue
            cps.add(cp)
        return cps

    def _face_info(self, path: Path) -> list:
        """Return [{index, family, style, weight, italic, bits, extra}] per
        face inside a font file (1 entry for .ttf/.otf, N for .ttc).
        Cached per path.  `bits` is a 8192-byte BMP coverage bitset or None
        when fontTools is unavailable.
        """
        key = str(path)
        if key in self._face_cache:
            return self._face_cache[key]

        faces = []
        info_names = []
        bits_list = None
        try:
            from fontTools.ttLib import TTFont, TTCollection
            low = key.lower()
            if low.endswith(".ttc") or low.endswith(".otc"):
                try:
                    coll = TTCollection(key, lazy=True)
                    for f in coll.fonts:
                        try:
                            nm = f["name"]
                            fam = (nm.getDebugName(1) or "").strip()
                            sty = (nm.getDebugName(2) or "").strip()
                            info_names.append((fam, sty))
                        except Exception:
                            info_names.append(("", ""))
                        try:
                            cmap = f.getBestCmap() or {}
                        except Exception:
                            cmap = {}
                        bits = bytearray(8192)
                        extra = set()
                        for cp in cmap:
                            if cp <= 0xFFFF:
                                bits[cp >> 3] |= 1 << (cp & 7)
                            else:
                                extra.add(cp)
                        bits_list = bits_list or []
                        bits_list.append((bytes(bits), extra))
                    coll.close()
                except Exception:
                    pass
            if not bits_list:
                f = TTFont(key, lazy=True, fontNumber=0)
                try:
                    try:
                        nm = f["name"]
                        fam = (nm.getDebugName(1) or "").strip()
                        sty = (nm.getDebugName(2) or "").strip()
                        info_names.append((fam, sty))
                    except Exception:
                        info_names.append(("", ""))
                    try:
                        cmap = f.getBestCmap() or {}
                    except Exception:
                        cmap = {}
                    bits = bytearray(8192)
                    extra = set()
                    for cp in cmap:
                        if cp <= 0xFFFF:
                            bits[cp >> 3] |= 1 << (cp & 7)
                        else:
                            extra.add(cp)
                    bits_list = [(bytes(bits), extra)]
                finally:
                    f.close()
        except Exception:
            # fontTools missing / unreadable: one nominal face, coverage unknown
            faces.append({"index": 0, "family": "", "style": "",
                          "weight": 80, "italic": False,
                          "bits": None, "extra": None})
            self._face_cache[key] = faces
            return faces

        for i, (bits, extra) in enumerate(bits_list or []):
            fam, sty = info_names[i] if i < len(info_names) else ("", "")
            sl = (fam + " " + sty).lower()
            weight = 80
            if any(k in sl for k in ("black", "heavy")):
                weight = 220
            elif "bold" in sl or " w6" in sl or " w7" in sl or " w8" in sl or " w9" in sl:
                weight = 200
            elif "medium" in sl or " w5" in sl:
                weight = 120
            elif "light" in sl or " w3" in sl or " thin" in sl:
                weight = 50
            faces.append({
                "index": i, "family": fam, "style": sty,
                "weight": weight,
                "italic": ("italic" in sl or "oblique" in sl),
                "bits": bits, "extra": extra,
            })
        self._face_cache[key] = faces
        return faces

    @staticmethod
    def _face_covers(face: dict, cps) -> bool:
        bits = face.get("bits")
        if bits is None or not cps:
            return True
        extra = face.get("extra") or ()
        for cp in cps:
            if cp <= 0xFFFF:
                if not (bits[cp >> 3] & (1 << (cp & 7))):
                    return False
            elif cp not in extra:
                return False
        return True

    def _find_font(
        self, family: str, bold: bool, italic: bool, size: int,
        text: str = "", weight: Optional[int] = None,
    ) -> ImageFont.FreeTypeFont:
        """Load the best face for `family` + weight/slant + glyph coverage.

        If the requested family lacks glyphs needed by `text` (the sampler
        used to pick e.g. a Gujarati face for Chinese text), fall back to a
        CJK-capable family so the render never produces tofu boxes.

        `weight` (CSS 100..900, optional) selects the face inside a family:
        <=350 prefers a Light cut (thin scanned prints), >=600 the Bold cut,
        otherwise Regular.  Family names are compared in NFC so names
        round-tripped through the browser / JSON (NFC) still match the map
        keys that macOS fontconfig reports in NFD.
        """
        cps = self._required_cps(text)
        want_cjk = self._is_cjk_text(text)

        family_lower = _nfc(family or "").strip().lower()
        font_map = self._get_font_map()

        try:
            w_req = int(weight) if weight is not None else (700 if bold else 400)
        except (TypeError, ValueError):
            w_req = 700 if bold else 400
        bold_req = bool(bold) or w_req >= 600
        light_req = (not bold_req) and w_req <= 350

        # Candidate families: requested one first (fuzzy), then script fallbacks.
        cand_families = []
        if family_lower:
            # exact names that match the requested family
            for name in font_map:
                if _nfc(name).lower() == family_lower:
                    cand_families.append(name)
            for name in font_map:
                if family_lower in _nfc(name).lower() and name not in cand_families:
                    cand_families.append(name)
        if want_cjk:
            fb = self.CJK_FALLBACK_FAMILIES
        else:
            fb = self.LATIN_FALLBACK_FAMILIES
        for pref in fb:
            pl = pref.lower()
            for name in font_map:
                if pl in _nfc(name).lower() and name not in cand_families:
                    cand_families.append(name)

        # Pick best face among candidate files.
        best = None  # (score, path, index)
        for name in cand_families:
            path = font_map[name]
            faces = self._face_info(path)
            covered_faces = [f for f in faces if self._face_covers(f, cps)]
            if not covered_faces:
                continue
            for f in covered_faces:
                sc = 0.0
                nl = _nfc(name).lower()
                if nl == family_lower:
                    sc += 10
                elif family_lower and family_lower in nl:
                    sc += 5
                # weight/slant preference
                fw = int(f.get("weight", 80))
                if bold_req:
                    if fw >= 180:
                        sc += 4
                    elif fw >= 100:
                        sc += 0
                    else:
                        sc -= 3
                elif light_req:
                    if fw <= 60:
                        sc += 4
                    elif fw < 150:
                        sc += 0
                    else:
                        sc -= 4
                else:
                    if 60 < fw < 180:
                        sc += 3
                    elif fw <= 60:
                        sc -= 2
                    else:
                        sc -= 3
                if italic:
                    sc += 3 if f["italic"] else -2
                else:
                    sc += -4 if f["italic"] else 1
                # CJK script preference: Chinese faces beat TC/JP/KR on
                # equal footing; interface/UI dupes are penalised.
                sl = (f["family"] + " " + f["style"]).lower()
                if want_cjk:
                    if (" sc" in sl or sl.endswith("sc") or " heiti sc" in sl
                            or "stson" in sl or "gb" in sl):
                        sc += 3
                    elif (" tc" in sl or "tc " in sl or " heiti tc" in sl):
                        sc -= 2
                    if "interface" in sl:
                        sc -= 6
                if sc > (best[0] if best else -1e9):
                    best = (sc, path, f["index"])
            # First family in preference order with a usable face wins
            # (unless the requested family itself matched).
            if best is not None and _nfc(name).lower() != family_lower:
                break

        if best is not None:
            try:
                return ImageFont.truetype(str(best[1]), size, index=best[2])
            except Exception:
                try:
                    return ImageFont.truetype(str(best[1]), size)
                except Exception:
                    pass

        # Absolute fallback to common font files (Linux + macOS)
        fallbacks = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
        for fb in fallbacks:
            if Path(fb).exists():
                try:
                    return ImageFont.truetype(fb, size)
                except Exception:
                    continue

        log.warning("No suitable font found — using Pillow default.")
        return ImageFont.load_default(size=max(size, 10))

    def _get_font_map(self) -> dict:
        """Return {name: path} for all .ttf/.otf/.ttc on the system."""
        if self._font_map is not None:
            return self._font_map

        font_map = {}

        # Use fc-list if available (fast)
        try:
            out = subprocess.check_output(
                ["fc-list", "--format=%{family[0]}:%{file}\n"],
                stderr=subprocess.DEVNULL, timeout=5
            ).decode(errors="ignore")
            for line in out.strip().splitlines():
                if ":" in line:
                    name, path = line.split(":", 1)
                    # NFC keys: macOS reports Japanese/CJK family names in
                    # NFD; browsers and JSON clients send them back in NFC.
                    font_map.setdefault(_nfc(name.strip()), Path(path.strip()))
        except Exception:
            # Manual scan fallback
            for d in FONT_DIRS:
                if d.exists():
                    for p in _iter_font_files(d):
                        font_map.setdefault(_nfc(p.stem), p)

        # Always include the app's bundled fonts: fc-list on some systems
        # (or fontconfig dirs) does not index app/fonts.
        if APP_FONT_DIR.exists():
            for p in _iter_font_files(APP_FONT_DIR):
                font_map.setdefault(_nfc(p.stem), p)

        self._font_map = font_map
        return font_map

    def _get_font_faces(self) -> list:
        """
        Return [(family_lower, weight, slant, Path), …] for every installed
        face (kept for backwards compatibility; _find_font uses _face_info).
        """
        if getattr(self, "_font_faces", None) is not None:
            return self._font_faces

        faces = []
        try:
            out = subprocess.check_output(
                ["fc-list", "--format=%{family[0]}\t%{weight}\t%{slant}\t%{file}\n"],
                stderr=subprocess.DEVNULL, timeout=5
            ).decode(errors="ignore")
            for line in out.strip().splitlines():
                parts = line.split("\t")
                if len(parts) != 4:
                    continue
                fam, weight, slant, path = parts
                try:
                    w = int(weight) if weight.strip() else 80
                except ValueError:
                    w = 80
                try:
                    s = int(slant) if slant.strip() else 0
                except ValueError:
                    s = 0
                faces.append((fam.strip().lower(), w, s, Path(path.strip())))
        except Exception:
            for d in FONT_DIRS:
                if not d.exists():
                    continue
                for p in _iter_font_files(d):
                    nl = p.stem.lower()
                    w = 200 if any(x in nl for x in ("bold", "black", "heavy")) else 80
                    s = 100 if ("italic" in nl or "oblique" in nl) else 0
                    faces.append((nl, w, s, p))

        self._font_faces = faces
        return faces

    # ── Color parsing ─────────────────────────────────────────
    @staticmethod
    def _parse_color(color: str, opacity: float) -> Tuple[int, int, int, int]:
        """Parse #rrggbb / #rrggbbaa / rgb(…) / rgba(…) → (r,g,b,a)."""
        color = color.strip()
        alpha = int(opacity * 255)

        # Hex
        m = re.match(r"^#([0-9a-fA-F]{6})([0-9a-fA-F]{2})?$", color)
        if m:
            r = int(m.group(1)[0:2], 16)
            g = int(m.group(1)[2:4], 16)
            b = int(m.group(1)[4:6], 16)
            if m.group(2):
                alpha = int(m.group(2), 16)
            return (r, g, b, alpha)

        # rgb(r,g,b) / rgba(r,g,b,a)
        m = re.match(r"rgba?\(\s*(\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\s*\)", color)
        if m:
            r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if m.group(4):
                alpha = int(float(m.group(4)) * 255)
            return (r, g, b, alpha)

        # Named fallback
        try:
            from PIL import ImageColor
            r, g, b = ImageColor.getrgb(color)
            return (r, g, b, alpha)
        except Exception:
            return (0, 0, 0, alpha)
