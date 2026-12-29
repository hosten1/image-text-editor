"""Automatic deskew for photographed / scanned documents.

Phone photos of paper forms are almost never perfectly square to the
camera: table rules and text baselines slope by 1–4°, so OCR boxes, text
sampling and in-place replacement all sit at an angle.  `deskew_image`
estimates the dominant skew from the long straight rules / page edges and
rotates the image upright *before* it is stored as the session source, so
every downstream step (auto-detect, font sampling, replacement) works on a
straightened document.

Angle convention follows OpenCV: positive = counter-clockwise.  The value
returned by `estimate_skew_angle` is the rotation that straightens the
image (a page tilted counter-clockwise yields a negative value).
"""
from __future__ import annotations

import logging
import math
from typing import Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Below this residual tilt the image is treated as upright (no resampling).
MIN_DESKEW_ANGLE = 0.35
# Never rotate by more than this: a bigger "skew" means the detector latched
# onto some diagonal object, not a document baseline.
MAX_DESKEW_ANGLE = 10.0


def _weighted_median(pairs) -> float:
    """Median of (angle, weight) pairs; weight = line length."""
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    w = np.array([p[1] for p in pairs], dtype=np.float64)
    order = np.argsort(a)
    a, w = a[order], w[order]
    cum = np.cumsum(w) / max(1e-9, float(w.sum()))
    return float(a[int(np.searchsorted(cum, 0.5))])


def _line_angles(img_bgr: np.ndarray, max_angle: float = 12.0):
    """Return (horizontal_pairs, vertical_pairs) of (angle, length) for long
    straight lines found by probabilistic Hough transform on a downscaled
    adaptive-threshold edge map.  Both angles use the same sign convention
    as the correction rotation (OpenCV, CCW positive)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    H, W = gray.shape[:2]
    if H < 60 or W < 60:
        return [], []
    scale = min(1.0, 1000.0 / float(max(H, W)))
    small = cv2.resize(gray, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    edges = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        31, 8)
    min_len = max(30, int(round(min(sh, sw) * 0.22)))
    try:
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 720.0, threshold=55,
            minLineLength=min_len, maxLineGap=8)
    except cv2.error:
        lines = None
    hor, ver = [], []
    if lines is None:
        return hor, ver
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        L = math.hypot(dx, dy)
        if L < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if ang > 90:
            ang -= 180
        if ang <= -90:
            ang += 180
        if abs(ang) <= max_angle:
            hor.append((ang, L))
        elif abs(abs(ang) - 90.0) <= max_angle:
            # Map a near-vertical line onto the same "content tilt" sign:
            # for a pure rotation both families yield the same angle.
            ver.append((ang - 90.0 if ang > 0 else ang + 90.0, L))
    return hor, ver


def estimate_skew_angle(img: np.ndarray, max_angle: float = 12.0) -> float:
    """Estimate the rotation (degrees, OpenCV CCW positive) that would
    straighten *img* (RGB or gray numpy array).

    Table rules / text baselines are horizontal, so the horizontal line
    family is preferred (it follows the reading direction); vertical rules
    are only used when no reliable horizontal family exists.  Returns 0.0
    when the evidence is weak (fewer than 3 long lines / too little total
    length) or the implied rotation is implausibly large.
    """
    if img is None or getattr(img, "size", 0) == 0:
        return 0.0
    if img.ndim == 3 and img.shape[2] >= 3:
        # RGB → BGR so cv2's channel handling stays conventional
        bgr = img[:, :, :3][:, :, ::-1]
    else:
        bgr = img
    hor, ver = _line_angles(bgr, max_angle=max_angle)
    H, W = img.shape[:2]
    ref = float(max(H, W))

    def _usable(pairs):
        if len(pairs) < 3:
            return False
        return sum(p[1] for p in pairs) >= 1.2 * ref

    if _usable(hor):
        ang = _weighted_median(hor)
        # If both families are strong and agree, average them to reduce the
        # quantisation noise of the 0.25° Hough step.
        if _usable(ver):
            va = _weighted_median(ver)
            if abs(va - ang) <= 1.0:
                ang = 0.5 * (ang + va)
        return float(ang)
    if _usable(ver):
        return float(_weighted_median(ver))
    return 0.0


def _rotate_expand(img: np.ndarray, angle_ccw: float) -> np.ndarray:
    """Rotate *img* by *angle_ccw* degrees (OpenCV CCW positive), expanding
    the canvas so no content is lost; corners are filled by replicating the
    nearest border pixels (keeps photo backgrounds natural)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_ccw), 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(round(h * sin + w * cos))
    nh = int(round(h * cos + w * sin))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(
        img, M, (nw, nh), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE)


def deskew_image(
    img: np.ndarray,
    min_angle: float = MIN_DESKEW_ANGLE,
    max_angle: float = MAX_DESKEW_ANGLE,
    max_passes: int = 2,
) -> Tuple[np.ndarray, float]:
    """Straighten *img* (RGB uint8 array) and return (image, applied_angle).

    The estimate is refined up to `max_passes` times (a residual check after
    the first rotation removes the Hough quantisation error).  Images that
    are already upright, or whose skew cannot be estimated reliably, are
    returned unchanged with angle 0.0.
    """
    out = img
    total = 0.0
    for _ in range(max(1, int(max_passes))):
        ang = estimate_skew_angle(out)
        if not math.isfinite(ang) or abs(ang) < min_angle:
            break
        if abs(total + ang) > max_angle:
            break
        out = _rotate_expand(out, ang)
        total += ang
    if abs(total) < min_angle:
        return img, 0.0
    return out, float(total)
