"""
Mask helpers — turn text bounding boxes into glyph/stroke-level masks.

A filled rectangle mask forces the inpainting model to re-synthesize the whole
box (including clean background around the letters), which smears textures.
Masking only the text strokes keeps the surrounding background untouched.

For clean screenshots a plain Otsu split on the window is enough, but real
photos of printed paper (shadows, colour cast, low contrast, thin 10px
strokes) break it: the threshold lands in the background noise and the 2×2
opening erases the strokes, so the mask degenerates to the full rectangle.

Strategy used here:
  1. Estimate the local paper/background with morphological closing (removes
     dark strokes) and opening (removes bright strokes), both smoothed.
  2. Divide the gray image by each estimate to get a flat, illumination
     normalised map for dark-on-light and light-on-dark text respectively.
  3. Otsu-threshold each normalised map, restrict to the box, and score the
     candidate on the ORIGINAL gray levels (median ink vs. median background,
     plus cluster spread). The polarity whose ink is a crisp separate cluster
     wins.
  4. Fall back to the filled rectangle only when no candidate is reliable
     (e.g. a nearly uniform patch with no text at all).
"""

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np


# ── tuning knobs ─────────────────────────────────────────────
# Minimum median gray-level gap between ink pixels and the box background.
MIN_INK_SEPARATION = 22.0
# Ink cluster must not be smear across this many gray levels (p85 - p15).
MAX_INK_SPREAD = 95.0
# Sane ink coverage (fraction of the box covered by strokes + dilation headroom).
MIN_INK_FRAC = 0.015
MAX_INK_FRAC = 0.88
# Dilation at which the stroke mask starts to "close up" the box: when the
# dilated mask covers more than this fraction of the box, the inpaint would
# synthesize nearly the whole rectangle anyway (and LaMa produces ghost
# glyph patterns at that borderline coverage) → use the clean rectangle
# instead, minus protected table rules.
RECT_FALLBACK_FRAC = 0.60


def _local_backgrounds(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return (bright_bg, dark_bg, kernel_size) for a gray window.

    bright_bg is the paper estimate for dark text (morphological closing
    removes dark thin strokes); dark_bg is the backdrop for light text
    (opening removes bright thin strokes).
    """
    h, w = gray.shape[:2]
    k = int(round(min(h, w) * 0.4))
    k = max(5, min(31, k | 1))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sig = max(1.0, k / 6.0)
    bright = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, ker).astype(np.float32),
        (0, 0), sigmaX=sig)
    dark = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_OPEN, ker).astype(np.float32),
        (0, 0), sigmaX=sig)
    return bright, dark, k


def _polarity_masks(gray: np.ndarray) -> dict:
    """Return {'dark': ink_mask, 'light': ink_mask} in window coordinates."""
    g = gray.astype(np.float32)
    bright, dark, _ = _local_backgrounds(gray)

    # Dark-on-light: ratio < 255 where pixel is darker than its paper.
    nd = np.clip(g / np.maximum(bright, 1.0) * 255.0, 0, 255).astype(np.uint8)
    t_dark, _ = cv2.threshold(nd, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_dark = nd <= t_dark

    # Light-on-dark: ratio > 1 where pixel is brighter than its backdrop.
    nl = np.clip((g / np.maximum(dark, 1.0) - 1.0) * 255.0,
                 0, 255).astype(np.uint8)
    t_light, _ = cv2.threshold(nl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_light = nl > t_light

    return {"dark": ink_dark, "light": ink_light}


def _candidate_score(gray: np.ndarray, ink: np.ndarray,
                     inside: np.ndarray) -> Tuple[bool, float]:
    """Judge one polarity mask on ORIGINAL gray levels inside the box.

    Returns (accepted, separation). A candidate is accepted when the ink
    cluster is clearly separated from the background and not overly smeared.
    """
    ink_in = ink & inside
    bg_in = inside & ~ink
    n_ink, n_bg = int(ink_in.sum()), int(bg_in.sum())
    if n_ink < 15 or n_bg < 15:
        return False, 0.0
    p15, p50, p85 = np.percentile(gray[ink_in], [15, 50, 85])
    med_bg = float(np.median(gray[bg_in]))
    sep = abs(med_bg - float(p50))
    spread = float(p85 - p15)
    if sep < MIN_INK_SEPARATION or spread > MAX_INK_SPREAD:
        return False, sep
    return True, sep


def _colored_ink(img_rgb: np.ndarray) -> np.ndarray:
    """True where the pixel is clearly coloured (red stamp / coloured ink).

    Illumination colour cast (the paper is bluish on the form) is removed by
    subtracting a wide Gaussian blur of each channel; only pixels whose
    chroma deviates from the local paper cast are flagged.  Used to keep
    red stamp strokes out of the *rule protection* map (a red stamp border
    is long and thin, just like a table rule, but it is text/ink to erase).
    """
    rgb = img_rgb.astype(np.float32)
    cast = cv2.GaussianBlur(rgb, (0, 0), 25)
    dev = rgb - cast
    chroma_dev = dev - dev.mean(axis=2, keepdims=True)
    return np.linalg.norm(chroma_dev, axis=2) > 7.0


def detect_form_rules(
    img_rgb: np.ndarray,
    min_len: int = 21,
    box: Optional[Sequence[int]] = None,
    margin: int = 40,
) -> np.ndarray:
    """Return a bool map (full image size) of long thin straight rules.

    Only the neighbourhood of `box` (expanded by `margin`) is analysed when
    `box` is given, so per-box calls on a 3000-px photo stay a few ms.

    Used to *protect* table rules from being erased when a replaced text box
    touches or overlaps a rule: OCR boxes regularly include the adjacent rule
    (e.g. the vertical cell divider left of a single glyph), and inpainting
    that 1-px line leaves a visible break / dent in the table.

    Detection: dark thin structures (median-filter background subtraction)
    that survive a long morphological opening along one axis and vanish under
    a small opening across the other axis (thin-ness), excluding coloured
    strokes (red stamp borders are thin & long too, but they are ink to erase).
    """
    H, W = img_rgb.shape[:2]
    out = np.zeros((H, W), dtype=bool)
    if img_rgb is None or getattr(img_rgb, "size", 0) == 0:
        return out
    if box is not None and len(box) == 4:
        bx0, by0, bx1, by1 = [int(v) for v in box]
        rx0, ry0 = max(0, bx0 - margin), max(0, by0 - margin)
        rx1, ry1 = min(W, bx1 + margin), min(H, by1 + margin)
    else:
        rx0, ry0, rx1, ry1 = 0, 0, W, H
    if rx1 <= rx0 or ry1 <= ry0:
        return out
    region = img_rgb[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = max(3, min(15, (min(gray.shape) // 2) | 1))
    med = cv2.medianBlur(gray.astype(np.uint8), k).astype(np.float32)
    dark = (med - gray) > 10.0
    dark = dark & ~_colored_ink(region)
    L = max(9, int(min_len) | 1)
    v = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (1, L))) > 0
    h = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))) > 0
    # thin-ness: a vertical rule must be <=3 px wide (nothing left after a
    # horizontal erosion by 4), a horizontal rule <=3 px tall.
    v_thin = cv2.erode(v.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_RECT, (4, 1))) == 0
    h_thin = cv2.erode(h.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_RECT, (1, 4))) == 0
    out[ry0:ry1, rx0:rx1] = (v & v_thin) | (h & h_thin)
    return out


def keep_rules_crossing_box(
    protect: np.ndarray,
    box: Sequence[int],
    min_out: int = 3,
) -> np.ndarray:
    """Keep only rules that extend beyond `box` (i.e. really cross the box).

    A glyph can contain strokes that look like short rules (a wide top bar
    joining several stems, e.g. a synthetic text patch or a dense printed
    character).  Such strokes live entirely inside the OCR box, while a
    table rule touched by the box continues beyond it on at least one side.
    Filtering by that property keeps glyph strokes intact and protects only
    genuine table/grid rules.
    """
    out = np.zeros_like(protect, dtype=bool)
    if not protect.any():
        return out
    bx0, by0, bx1, by1 = [int(v) for v in box]
    p8 = protect.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(p8, connectivity=8)
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        extends = (x < bx0 - min_out or x + w > bx1 + min_out or
                   y < by0 - min_out or y + h > by1 + min_out)
        if extends:
            out[labels == i] = True
    return out


def refine_box_to_mask(
    img_rgb: np.ndarray,
    box: Sequence[int],
    dilate: int = 2,
    pad: int = 2,
    protect_rules: bool = True,
) -> np.ndarray:
    """Return a full-size uint8 mask (0/255) covering only the ink in `box`.

    Falls back to the filled rectangle when no reliable ink is found.

    Safeguards for real form photos:
      * Table rules that cross the box (thin neutral straight lines) are
        kept OUT of the mask (`protect_rules=True`) so inpainting doesn't
        cut a gap into the table grid.
      * When the stroke mask is so dense that even at `dilate` it covers
        > RECT_FALLBACK_FRAC of the box (tiny boxes, heavy stamps, dense
        small print), the mask is promoted to the clean rectangle (minus
        protected rules): a borderline stroke mask makes LaMa hallucinate
        ghost glyphs, while a rectangle gives a smooth paper patch.
    """
    H, W = img_rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    mask = np.zeros((H, W), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return mask

    bw, bh = x1 - x0, y1 - y0
    px = max(pad, int(bw * 0.03))
    py = max(pad, int(bh * 0.06))
    wx0, wy0 = max(0, x0 - px), max(0, y0 - py)
    wx1, wy1 = min(W, x1 + px), min(H, y1 + py)

    protect = np.zeros((H, W), dtype=bool)
    if protect_rules:
        protect = keep_rules_crossing_box(
            detect_form_rules(img_rgb, box=box, margin=max(48, int(max(bw, bh)))),
            box,
        )

    win = img_rgb[wy0:wy1, wx0:wx1]
    if win.size == 0:
        mask[y0:y1, x0:x1] = 255
        if protect.any():
            mask[protect] = 0
        return mask

    gray = cv2.cvtColor(win, cv2.COLOR_RGB2GRAY)
    cands = _polarity_masks(gray)

    # Box mask in window coordinates (allow 1px spill for anti-aliasing).
    bx0, by0 = x0 - wx0, y0 - wy0
    bx1, by1 = x1 - wx0, y1 - wy0
    inside = np.zeros(gray.shape, dtype=bool)
    inside[max(0, by0 - 1):by1 + 1, max(0, bx0 - 1):bx1 + 1] = True

    # Pick among accepted polarities: ink strokes are the MINORITY class of a
    # text box (the paper around them is the majority), so prefer the
    # candidate covering less of the box; break ties on separation. This also
    # keeps light text on dark backgrounds from being "detected" as the dark
    # backdrop.
    accepted = []
    for name in ("dark", "light"):
        ok, sep = _candidate_score(gray, cands[name], inside)
        if ok:
            frac = float((cands[name] & inside).sum()) / max(1, bw * bh)
            accepted.append((frac, -sep, name))
    accepted.sort()

    if not accepted:
        # No reliable strokes (flat patch / solid block) → rectangle.
        mask[y0:y1, x0:x1] = 255
        if protect.any():
            mask[protect] = 0
        return mask

    best_name = accepted[0][2]

    ink8 = cands[best_name].astype(np.uint8) * 255
    ink8[~inside] = 0
    if protect.any():
        ink8[protect[wy0:wy1, wx0:wx1]] = 0

    # Drop isolated 1–2 px specks (paper grain / JPEG noise) but keep thin
    # strokes: connected-component area filter, NOT a morphological opening
    # (a 2×2 open erases the 1-px strokes of small printed text).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink8, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros(n, dtype=bool)
        keep[1:] = areas >= 3
        ink8 = np.where(keep[labels], ink8, 0).astype(np.uint8)

    frac = float((ink8 > 0).sum()) / max(1, bw * bh)
    if frac < MIN_INK_FRAC or frac > MAX_INK_FRAC:
        mask[y0:y1, x0:x1] = 255
        if protect.any():
            mask[protect] = 0
        return mask

    if dilate > 0:
        ink8 = cv2.dilate(ink8, np.ones((3, 3), np.uint8), iterations=dilate)

    # Promote a borderline stroke mask (covers most of the box already) to a
    # clean rectangle minus protected rules — better than ghosting.
    cov = float((ink8[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] > 0).mean())
    if cov > RECT_FALLBACK_FRAC:
        rect = np.zeros((H, W), dtype=np.uint8)
        rect[y0:y1, x0:x1] = 255
        if protect.any():
            rect[protect] = 0
        return rect

    # Restrict the dilated strokes to the padded window, then write back.
    mask[wy0:wy1, wx0:wx1] = np.maximum(mask[wy0:wy1, wx0:wx1], ink8)
    if protect.any():
        mask[protect] = 0
    return mask


def boxes_to_mask(
    img_rgb: np.ndarray,
    boxes: Iterable[Sequence[int]],
    dilate: int = 2,
) -> np.ndarray:
    """Combine stroke-level masks for several boxes into one full-size mask."""
    H, W = img_rgb.shape[:2]
    out = np.zeros((H, W), dtype=np.uint8)
    for b in boxes:
        out = np.maximum(out, refine_box_to_mask(img_rgb, b, dilate=dilate))
    return out


# ── Flat paper fill (documents / forms) ──────────────────────
# LaMa is a generative model: on a flat paper background with lots of text
# pixels masked it tends to hallucinate *ghost glyphs* — faint remnants that
# look like erased characters (worse the larger the masked area).  A printed
# form's background, however, is smooth: a low-order polynomial surface
# fitted to the un-masked paper around the box reproduces it almost exactly
# (rms < 3 grey levels on a scanned form), in milliseconds, with zero
# ghosting and without touching table rules (they stay unmasked).
# We only take this fast path when the surroundings really ARE flat: if the
# fit residual is large (photo texture, illustration, gradient too strong for
# a quadratic) we return None and let the inpainting model handle it.
PAPER_FILL_MARGIN = 40
PAPER_FILL_MAX_RMS = 4.0
PAPER_FILL_MAX_P95 = 9.0


def _fill_mask_from_box(img_rgb: np.ndarray, box: Sequence[int],
                        grow: int, protect_rules: bool = True) -> np.ndarray:
    """Rectangle mask around `box` grown by `grow` px, minus crossing rules.

    Printed glyphs regularly poke 2–6 px outside the tight OCR box (ascenders,
    descenders, antialiasing halo).  Masking exactly the OCR box leaves those
    rims behind — with LaMa they turn into ghost outlines, with paper fill
    they stay as visible ink.  Grow the rectangle a little; the rules filter
    keeps table lines intact.
    """
    H, W = img_rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    m = np.zeros((H, W), dtype=np.uint8)
    m[max(0, y0 - grow):min(H, y1 + grow),
      max(0, x0 - grow):min(W, x1 + grow)] = 255
    if protect_rules:
        pr = keep_rules_crossing_box(
            detect_form_rules(img_rgb, box=box,
                              margin=max(48, int(max(x1 - x0, y1 - y0)))),
            box)
        m[pr] = 0
    return m


def paper_surface_fill(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    margin: int = PAPER_FILL_MARGIN,
    deg: int = 2,
):
    """Fill `mask` pixels with a smooth polynomial fit of the surrounding
    paper.  Returns (filled_rgb, stats) — or (None, stats) when the
    surroundings are not flat enough to trust the fit."""
    H, W = img_rgb.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, {"reason": "empty"}
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    wx0, wy0 = max(0, x0 - margin), max(0, y0 - margin)
    wx1, wy1 = min(W, x1 + margin), min(H, y1 + margin)
    win = img_rgb[wy0:wy1, wx0:wx1].astype(np.float64)
    wmask = mask[wy0:wy1, wx0:wx1] > 0
    hh, ww = win.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float64)
    u = (xx - ww / 2.0) / max(1.0, ww / 2.0)
    v = (yy - hh / 2.0) / max(1.0, hh / 2.0)
    terms = [np.ones_like(u), u, v]
    if deg >= 2:
        terms += [u * u, u * v, v * v]
    A = np.stack([t.ravel() for t in terms], axis=1)
    # coloured strokes (red stamp, coloured ink) are ink, not paper — keep
    # them out of the fit so the surface is not tinted.
    col = _colored_ink(win.astype(np.uint8))
    samp = (~wmask).ravel() & (~col.ravel())
    n_out = int((~wmask).sum())
    if int(samp.sum()) < 80:
        return None, {"reason": "few_paper_pixels", "n_out": n_out}
    Av, Yv = A[samp], win.reshape(-1, 3)[samp]
    keep = np.ones(len(Av), dtype=bool)
    coef = None
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(Av[keep], Yv[keep], rcond=None)
        res = Yv - Av @ coef
        mad = np.median(np.abs(res - np.median(res, axis=0)), axis=0) + 1e-3
        keep = (np.abs(res) < 2.5 * 1.4826 * mad).all(axis=1)
        if int(keep.sum()) < 80:
            keep = np.ones(len(Av), dtype=bool)
            break
    res_k = Yv[keep] - Av[keep] @ coef
    rms = float(np.sqrt((res_k ** 2).mean()))
    p95 = float(np.percentile(np.abs(res_k), 95))
    stats = {"rms": round(rms, 2), "p95": round(p95, 2),
             "n_out": n_out, "n_samp": int(keep.sum())}
    if rms > PAPER_FILL_MAX_RMS or p95 > PAPER_FILL_MAX_P95:
        stats["reason"] = "not_flat"
        return None, stats
    surf = (A @ coef).reshape(hh, ww, 3)
    fill = np.clip(np.rint(surf), 0, 255).astype(np.uint8)
    out = img_rgb.copy()
    sub = out[wy0:wy1, wx0:wx1]
    sub[wmask] = fill[wmask]
    out[wy0:wy1, wx0:wx1] = sub
    stats["filled_px"] = int(wmask.sum())
    return out, stats


def paper_fill_for_box(
    img_rgb: np.ndarray,
    box: Sequence[int],
    mask: Optional[np.ndarray] = None,
    grow: Optional[int] = None,
    protect_rules: bool = True,
):
    """Try the flat-paper fast path for `box`.

    Returns (filled_rgb, used_mask, stats); (None, used_mask, stats) when the
    background is not flat (caller should inpaint).  `used_mask` is the mask
    the fill applied (grown rectangle minus crossing rules), also useful as
    the inpaint mask when the caller falls back.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    bh = max(1, y1 - y0)
    if grow is None:
        grow = int(max(2, min(8, round(bh * 0.16))))
    m = _fill_mask_from_box(img_rgb, box, grow, protect_rules=protect_rules)
    if mask is not None:
        # merge explicit extra mask (e.g. hand-painted) if provided
        m = np.maximum(m, mask)
    out, stats = paper_surface_fill(img_rgb, m)
    if out is None:
        return None, m, stats
    return out, m, stats
