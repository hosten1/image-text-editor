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

from typing import Iterable, Sequence, Tuple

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


def refine_box_to_mask(
    img_rgb: np.ndarray,
    box: Sequence[int],
    dilate: int = 2,
    pad: int = 2,
) -> np.ndarray:
    """Return a full-size uint8 mask (0/255) covering only the ink in `box`.

    Falls back to the filled rectangle when no reliable ink is found.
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

    win = img_rgb[wy0:wy1, wx0:wx1]
    if win.size == 0:
        mask[y0:y1, x0:x1] = 255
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
        return mask

    best_name = accepted[0][2]

    ink8 = cands[best_name].astype(np.uint8) * 255
    ink8[~inside] = 0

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
        return mask

    if dilate > 0:
        ink8 = cv2.dilate(ink8, np.ones((3, 3), np.uint8), iterations=dilate)

    # Restrict the dilated strokes to the padded window, then write back.
    mask[wy0:wy1, wx0:wx1] = np.maximum(mask[wy0:wy1, wx0:wx1], ink8)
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
