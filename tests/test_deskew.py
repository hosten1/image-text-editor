"""Tests for automatic deskew on upload (`app/deskew.py` + `/api/upload`).

All tests are offline and use synthetic table-rule grids rendered with
OpenCV, so the expected rotation is known exactly.
"""
import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from deskew import (
    MIN_DESKEW_ANGLE,
    deskew_image,
    estimate_skew_angle,
)


# ── helpers ──────────────────────────────────────────────────
def _grid(w=900, h=700, step=70, thick=3):
    """White page with dark table rules (RGB uint8)."""
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    for y in range(step, h - step // 2, step):
        cv2.line(img, (40, y), (w - 40, y), (30, 30, 30), thick)
    for x in range(step, w - step // 2, step):
        cv2.line(img, (x, 40), (x, h - 40), (30, 30, 30), thick)
    return img


def _rotate_expand(img, angle_ccw):
    """Rotate with an expanded canvas (same convention as deskew.py)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_ccw), 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(round(h * sin + w * cos))
    nh = int(round(h * cos + w * sin))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _png_bytes(img_rgb):
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, "PNG")
    return buf.getvalue()


# ── angle estimation ─────────────────────────────────────────
@pytest.mark.parametrize("tilt", [-3.0, -1.2, 1.5, 4.0])
def test_estimate_recovers_known_tilt(tilt):
    img = _rotate_expand(_grid(), tilt)
    est = estimate_skew_angle(img)
    # Estimate is the correction rotation: opposite sign, within 0.35°.
    assert est == pytest.approx(-tilt, abs=0.35), (tilt, est)


def test_upright_grid_has_no_skew():
    img = _grid()
    assert abs(estimate_skew_angle(img)) < MIN_DESKEW_ANGLE


def test_blank_or_tiny_image_returns_zero():
    blank = np.full((400, 500, 3), 255, dtype=np.uint8)
    assert estimate_skew_angle(blank) == 0.0
    tiny = np.full((20, 20, 3), 255, dtype=np.uint8)
    assert estimate_skew_angle(tiny) == 0.0
    assert estimate_skew_angle(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


def test_gray_input_supported():
    gray = cv2.cvtColor(_rotate_expand(_grid(), 2.0), cv2.COLOR_RGB2GRAY)
    assert estimate_skew_angle(gray) == pytest.approx(-2.0, abs=0.35)


# ── deskew_image ─────────────────────────────────────────────
def test_deskew_straightens_and_reports_angle():
    img = _rotate_expand(_grid(), 3.0)
    out, ang = deskew_image(img)
    assert ang == pytest.approx(-3.0, abs=0.35)
    # Residual skew after straightening is negligible.
    assert abs(estimate_skew_angle(out)) < MIN_DESKEW_ANGLE
    # Expanded canvas: no corner content lost, both dimensions grow.
    assert out.shape[0] >= img.shape[0] and out.shape[1] >= img.shape[1]
    assert out.dtype == img.dtype and out.ndim == 3


def test_deskew_keeps_content_pixels():
    base = _grid()
    img = _rotate_expand(base, -2.0)
    out, ang = deskew_image(img)
    assert abs(ang) > MIN_DESKEW_ANGLE
    dark_in = int((cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) < 128).sum())
    dark_out = int((cv2.cvtColor(out, cv2.COLOR_RGB2GRAY) < 128).sum())
    # Cubic resampling blurs rule edges a little, but nothing is cropped.
    assert 0.75 * dark_in <= dark_out <= 1.3 * dark_in


def test_deskew_upright_image_is_noop():
    img = _grid()
    out, ang = deskew_image(img)
    assert ang == 0.0
    assert out is img


def test_deskew_rejects_implausible_angle():
    # A 25° "skew" is beyond MAX_DESKEW_ANGLE → treat as unreliable, keep as is.
    img = _rotate_expand(_grid(), 25.0)
    out, ang = deskew_image(img)
    assert ang == 0.0
    assert out is img


def test_deskew_blank_image_is_noop():
    blank = np.full((400, 500, 3), 255, dtype=np.uint8)
    out, ang = deskew_image(blank)
    assert ang == 0.0
    assert out is blank


# ── upload endpoint ──────────────────────────────────────────
def test_upload_deskews_source_and_reports_angle():
    import app as appmod

    tilted = _rotate_expand(_grid(), 2.5)
    client = appmod.app.test_client()
    r = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(_png_bytes(tilted)), "tilted.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    assert d["deskew_angle"] == pytest.approx(-2.5, abs=0.4)
    # Returned size is the straightened (expanded) canvas, not the raw upload.
    assert d["width"] > tilted.shape[1]
    assert d["height"] > tilted.shape[0]

    img_r = client.get(d["image_url"])
    assert img_r.status_code == 200
    stored = np.array(Image.open(io.BytesIO(img_r.data)).convert("RGB"))
    assert stored.shape[1] == d["width"] and stored.shape[0] == d["height"]
    assert abs(estimate_skew_angle(stored)) < MIN_DESKEW_ANGLE


def test_upload_upright_image_reports_zero_angle():
    import app as appmod

    client = appmod.app.test_client()
    r = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(_png_bytes(_grid())), "flat.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    d = r.get_json()
    assert d["deskew_angle"] == 0.0
    assert d["width"] == 900 and d["height"] == 700
