"""
Mask helpers — turn text bounding boxes into glyph/stroke-level masks.

A filled rectangle mask forces the inpainting model to re-synthesize the whole
box (including clean background around the letters), which smears textures.
Masking only the text strokes keeps the surrounding background untouched.
"""

from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np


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

    # 1) Otsu: works whenever text and background form two brightness classes
    #    (the usual case: dark text on lighter bg, or light text on dark bg).
    ink = None
    try:
        t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = gray <= t
        light = ~dark
        nd, nl = int(dark.sum()), int(light.sum())
        if nd and nl:
            md = float(gray[dark].mean())
            ml = float(gray[light].mean())
            frac_minor = min(nd, nl) / float(nd + nl)
            if abs(ml - md) >= 35 and 0.003 <= frac_minor <= 0.45:
                ink = dark if nd <= nl else light
    except Exception:
        ink = None

    # 2) Fallback: local-contrast (handles low-contrast / gradient backgrounds).
    if ink is None:
        gf = gray.astype(np.float32)
        sigma = max(3.0, (wx1 - wx0) / 8.0)
        bg = cv2.GaussianBlur(gf, (0, 0), sigmaX=sigma)
        contrast = gf - bg
        dark = contrast < -35
        light = contrast > 35
        nd, nl = int(dark.sum()), int(light.sum())
        if nd == 0 and nl == 0:
            mask[y0:y1, x0:x1] = 255
            return mask
        ink = dark if (0 < nd <= nl) else light

    ink8 = (ink.astype(np.uint8)) * 255
    ink8 = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Keep only ink inside the box (allow 1px spill for anti-aliasing).
    bx0, by0 = x0 - wx0, y0 - wy0
    bx1, by1 = x1 - wx0, y1 - wy0
    inside = np.zeros_like(ink8)
    inside[max(0, by0 - 1):by1 + 1, max(0, bx0 - 1):bx1 + 1] = 255
    ink8 = cv2.bitwise_and(ink8, inside)

    frac = float((ink8 > 0).sum()) / max(1, bw * bh)
    if frac < 0.004 or frac > 0.80:
        # No clear strokes (or the box is already a solid block) → rectangle.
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
