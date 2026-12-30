"""Ink-box alignment for auto-fit rendering (text_overlay `ink_bbox`).

OCR boxes are padded around the glyphs (often 10–17 px on the left), so
drawing at the box origin puts every replacement visibly up-left of the
original text.  When the sampler's ink bbox is passed as `ink_bbox`, the
rendered layer is translated so its own ink box lands on the original one.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from text_overlay import TextOverlay

BG = (235, 235, 235)


def _ink_bbox(path: Path):
    a = np.array(Image.open(path).convert("RGB")).astype(int)
    diff = np.abs(a - np.array(BG)).sum(axis=2) > 30
    ys, xs = np.where(diff)
    assert len(xs) > 10, "no ink rendered"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _blank(tmp: Path) -> Path:
    src = tmp / "src.png"
    Image.new("RGB", (260, 130), BG).save(src)
    return src


def test_ink_bbox_aligns_rendered_ink_to_original_ink(tmp_path):
    src = _blank(tmp_path)
    out = tmp_path / "aligned.png"
    # Box starts at x=40 but the original ink only starts at x=64.
    ink_bbox = (64, 38, 150, 74)
    TextOverlay().add_text(
        src, out, "性别", font_size=30, font_family="Songti",
        color="#222222", weight=400,
        fit_bbox=(40, 32, 170, 82), ink_bbox=ink_bbox,
    )
    x0, y0, x1, y1 = _ink_bbox(out)
    assert abs(x0 - ink_bbox[0]) <= 3, (x0, ink_bbox)
    # vertical centre matches the original ink centre
    assert abs((y0 + y1) / 2 - (ink_bbox[1] + ink_bbox[3]) / 2) <= 2.5


def test_without_ink_bbox_renders_at_box_origin(tmp_path):
    src = _blank(tmp_path)
    out = tmp_path / "box_origin.png"
    TextOverlay().add_text(
        src, out, "性别", font_size=30, font_family="Songti",
        color="#222222", weight=400, fit_bbox=(40, 32, 170, 82),
    )
    x0, y0, _, _ = _ink_bbox(out)
    # No original ink box → old behaviour: starts at the box left edge
    assert x0 <= 46, x0


def test_ink_bbox_shift_is_clamped(tmp_path):
    src = _blank(tmp_path)
    out = tmp_path / "clamped.png"
    # Bogus ink box far outside the image must not fling the text away
    TextOverlay().add_text(
        src, out, "性别", font_size=30, font_family="Songti",
        color="#222222", weight=400,
        fit_bbox=(40, 32, 170, 82), ink_bbox=(900, 500, 980, 540),
    )
    x0, _, _, _ = _ink_bbox(out)
    assert 40 <= x0 <= 40 + 0.35 * 130 + 6, x0


def test_ink_bbox_ignored_without_fit_bbox(tmp_path):
    src = _blank(tmp_path)
    out = tmp_path / "manual.png"
    TextOverlay().add_text(
        src, out, "性别", x=20, y=20, font_size=28, font_family="Songti",
        color="#222222", weight=400, ink_bbox=(120, 60, 200, 100),
    )
    x0, y0, _, _ = _ink_bbox(out)
    assert x0 < 40 and y0 < 40, (x0, y0)


def _fake_sample(bbox):
    return {
        "bbox": list(bbox), "mask_bbox": list(bbox),
        "color": "#222222", "bg_color": "#ebebeb",
        "font_size": 28, "bold": False, "weight": 400, "italic": False,
        "underline": False, "strikethrough": False,
        "letter_spacing": 0.0, "line_height": 1.2, "rotation": 0.0,
        "stroke_width": 0, "stroke_color": "#ffffff",
        "shadow": {"enabled": False, "offset_x": 0, "offset_y": 0,
                   "blur": 0, "color": "#000000"},
        "best_family": "Songti", "matches": [],
        "actual_core_h": 22.0, "cell_width": 0.0, "solid_frac": 0.45,
    }


def test_replace_region_passes_sampler_ink_bbox(tmp_path, monkeypatch):
    """The endpoint must hand the sampler's ink bbox to the renderer."""
    import cv2
    import app as appmod

    monkeypatch.setattr(appmod, "UPLOAD_DIR", tmp_path)
    sess = tmp_path / "sessink"
    sess.mkdir()
    img = np.full((200, 360, 3), 235, dtype=np.uint8)
    cv2.putText(img, "OLD", (72, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (30, 30, 30), 3, cv2.LINE_AA)
    Image.fromarray(img).save(sess / "source.png")

    # Ink really starts ~72 px; the OCR box is padded to x=50.
    ink = [72, 78, 150, 112]
    monkeypatch.setattr(appmod.sampler, "sample",
                        lambda **kw: _fake_sample(ink))

    client = appmod.app.test_client()
    r = client.post("/api/replace-region", json={
        "session_id": "sessink",
        "box": [50, 70, 165, 120],
        "text": "NEW",
        "ocr_text": "OLD",
        "source": "source",
    })
    assert r.status_code == 200, r.get_json()
    d = r.get_json()
    assert d["applied"].get("ink_bbox") == ink
    assert d["applied"].get("ink_shift", [0, 0])[0] > 10

    out = np.array(Image.open(sess / "result.png").convert("RGB")).astype(int)
    dark = out.sum(axis=2) < 3 * 150
    ys, xs = np.where(dark)
    assert len(xs) > 20, "replacement ink missing"
    assert abs(int(xs.min()) - ink[0]) <= 4, (int(xs.min()), ink)
    assert abs((int(ys.min()) + int(ys.max())) / 2
               - (ink[1] + ink[3]) / 2) <= 3
