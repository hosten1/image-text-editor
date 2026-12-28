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
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

log = logging.getLogger(__name__)

# ── Default font search paths ─────────────────────────────────
# Linux (fontconfig dirs) + macOS system/user font dirs.
FONT_DIRS = [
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
    ):
        """
        Render text onto the source image and save to output_path.

        If `fit_bbox` (x0, y0, x1, y1) is provided, the font size is
        automatically scaled so the rendered text fills that area
        (and `x`, `y` are overridden to the bbox top-left). This is
        the "adapt to masked area" mode.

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

        # ── Auto-fit text to bbox if requested ────────────────
        if fit_bbox and text:
            bx, by, bx2, by2 = fit_bbox
            target_w = max(1, bx2 - bx)
            target_h = max(1, by2 - by)
            fitted = self._fit_size(
                text, font_family, target_w, target_h, bold, italic,
                letter_spacing=spacing, line_height=lh,
            )
            # Auto-fit may always SHRINK text (long replacement text), but
            # must not GROW it much beyond the requested / sampled size: OCR
            # boxes carry padding around the original ink, so filling the
            # whole box renders ~15-20% larger than the neighbouring text and
            # the glyphs crowd the table rules.  Cap growth at 5%.
            if font_size:
                cap = max(8, int(round(float(font_size) * 1.05)))
                fitted = min(fitted, cap)
            font_size = fitted
            x, y = bx, by
            log.info("Auto-fit text → size=%dpx for bbox %dx%d",
                     font_size, target_w, target_h)

        font = self._load_font(font_family, font_size, bold, italic, text)
        rgba_color = self._parse_color(color, opacity)
        rgba_stroke = self._parse_color(stroke_color, 1.0) if stroke_width > 0 else None

        # Render the text onto a padded offscreen layer so rotation, shadow
        # and decorations don't get clipped at the canvas edges.
        pad = int(max(font_size, 12) * 1.2)
        layer = Image.new("RGBA", (base.size[0] + pad * 2, base.size[1] + pad * 2),
                          (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        lines = text.split("\n")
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

        # ── 4) Optional rotation about the layer centre ───────
        if abs(rot) >= 0.05:
            layer = layer.rotate(-rot, resample=Image.BICUBIC, expand=False,
                                 center=(layer.size[0] / 2.0, layer.size[1] / 2.0))

        # ── 5) Composite (crop back the padding) ──────────────
        canvas_layer = layer.crop((pad, pad, pad + base.size[0], pad + base.size[1]))
        out = Image.alpha_composite(base, canvas_layer)
        out.convert("RGBA").save(output_path, "PNG")
        log.info("Text overlay saved → %s (size=%dpx at %d,%d)", output_path, font_size, x, y)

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

    def _fit_size(
        self, text: str, font_family: str,
        target_w: int, target_h: int,
        bold: bool, italic: bool,
        margin: float = 0.95,
        letter_spacing: float = 0.0,
        line_height: float = 1.2,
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
        lines = text.split("\n")
        # Search space: 6px → 4× target_h (or wider if text is short)
        low, high = 6, max(target_h * 4, 400)
        best = max(8, min(target_h, 48))

        budget_w = target_w * margin
        budget_h = target_h * margin
        spacing = float(letter_spacing or 0.0)

        max_chars = max(len(l) for l in lines) or 1
        lh_f = float(line_height or 1.2)

        def _measure(font, size: int):
            # Render onto a scratch bitmap and take the real ink bbox.
            # This is exact for any script (CJK / Latin / digits) and
            # handles tracking consistently with the drawing pass.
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
            arr = np.asarray(tmp)
            ys, xs = arr.nonzero()
            if len(xs) == 0:
                return 0.0, 0.0
            return float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)

        for _ in range(40):  # cap iterations
            if low > high:
                break
            mid = (low + high) // 2
            try:
                font = self._load_font(font_family, mid, bold, italic, text)
                w, h = _measure(font, mid)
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
        text: str = "",
    ) -> ImageFont.FreeTypeFont:
        key = (family, size, bool(bold), bool(italic), text)
        if key in self._font_cache:
            return self._font_cache[key]

        font = self._find_font(family, bold, italic, size, text=text)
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
        text: str = "",
    ) -> ImageFont.FreeTypeFont:
        """Load the best face for `family` + weight/slant + glyph coverage.

        If the requested family lacks glyphs needed by `text` (the sampler
        used to pick e.g. a Gujarati face for Chinese text), fall back to a
        CJK-capable family so the render never produces tofu boxes.
        """
        cps = self._required_cps(text)
        want_cjk = self._is_cjk_text(text)

        family_lower = (family or "").strip().lower()
        font_map = self._get_font_map()

        # Candidate families: requested one first (fuzzy), then script fallbacks.
        cand_families = []
        if family_lower:
            # exact names that match the requested family
            for name in font_map:
                if name.lower() == family_lower:
                    cand_families.append(name)
            for name in font_map:
                if family_lower in name.lower() and name not in cand_families:
                    cand_families.append(name)
        if want_cjk:
            fb = self.CJK_FALLBACK_FAMILIES
        else:
            fb = self.LATIN_FALLBACK_FAMILIES
        for pref in fb:
            pl = pref.lower()
            for name in font_map:
                if pl in name.lower() and name not in cand_families:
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
                nl = name.lower()
                if nl == family_lower:
                    sc += 10
                elif family_lower and family_lower in nl:
                    sc += 5
                # weight/slant preference
                if bold:
                    sc += 3 if f["weight"] >= 180 else -2
                else:
                    sc += -3 if f["weight"] >= 180 else 1
                    if f["weight"] <= 50:
                        sc -= 1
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
            if best is not None and name.lower() != family_lower:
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
                    font_map[name.strip()] = Path(path.strip())
        except Exception:
            # Manual scan fallback
            for d in FONT_DIRS:
                if d.exists():
                    for p in _iter_font_files(d):
                        font_map[p.stem] = p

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
