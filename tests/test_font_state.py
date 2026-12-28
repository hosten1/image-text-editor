"""Tests for the text-state estimation work (mask refinement, table-line
cleaning, size / italic / rotation estimates, glyph-coverage font matching)
plus the TextOverlay auto-fit / glyph fallback fixes.

All tests are offline: no network, no IOPaint, no Groq.  They use small
synthetic glyph masks rendered with Pillow from whatever CJK-capable font the
host has, falling back to the bundled test asset when available.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import cv2
from PIL import Image, ImageDraw, ImageFont

from font_sampler import FontSampler
from mask_utils import refine_box_to_mask
from text_overlay import TextOverlay

ASSET = Path(__file__).resolve().parent / "assets" / "form_health_check.png"


# ── helpers ──────────────────────────────────────────────────
@pytest.fixture(scope="module")
def cjk_font():
    t = TextOverlay()
    return t._load_font("Songti", 20, False, False, "陕西安康西安市")


def _render_text(text, font, size=20, shear=0.0, rotate=0.0, pad=12):
    """Render *text* to a binary ink mask (uint8 0/255), tight-cropped."""
    w = int(size * (len(text) + 2) * 1.4 + pad * 2)
    h = int(size * 3 + pad * 2)
    im = Image.new("L", (max(32, w), max(32, h)), 0)
    ImageDraw.Draw(im).text((pad, pad), text, font=font, fill=255)
    if shear:
        arr = np.array(im)
        hh, ww = arr.shape
        M = np.array([[1.0, float(shear), -float(shear) * hh * 0.55],
                      [0.0, 1.0, 0.0]], dtype=np.float64)
        arr = cv2.warpAffine(arr, M, (ww, hh), flags=cv2.INTER_LINEAR)
        im = Image.fromarray(arr)
    if rotate:
        im = im.rotate(rotate, resample=Image.BICUBIC,
                       center=(im.size[0] / 2, im.size[1] / 2))
    arr = np.array(im) > 90
    ys, xs = np.where(arr)
    if len(xs) == 0:
        return np.zeros((4, 4), dtype=np.uint8)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return (arr.astype(np.uint8) * 255)


# ── mask_utils.refine_box_to_mask ────────────────────────────
def _stroke_img(ink_val, bg_val, H=60, W=160):
    """Dark/light thin strokes (like printed glyph stems) inside a light/dark
    page so the mask refinement has realistic glyph-like ink to find."""
    img = np.full((H, W, 3), bg_val, dtype=np.uint8)
    for x in range(18, 142, 5):
        img[18:42, x:x + 2] = ink_val       # 2-px vertical stems
    img[18:20, 18:142] = ink_val            # top bar
    return img


def test_refine_mask_dark_text_on_light():
    img = _stroke_img(40, 235)
    m = refine_box_to_mask(img, [12, 12, 148, 48], dilate=0)
    assert 0.05 < (m > 0).sum() / (136 * 36) < 0.85
    assert m[5, 5] == 0         # outside the box stays untouched
    assert m[30, 18] == 255     # on a stem
    assert m[30, 20] == 0       # gap between stems stays clean (stroke-level)
    assert m[28, 80] == 0


def test_refine_mask_light_text_on_dark():
    img = _stroke_img(225, 25)
    m = refine_box_to_mask(img, [12, 12, 148, 48], dilate=0)
    assert 0.05 < (m > 0).sum() / (136 * 36) < 0.85
    assert m[30, 18] == 255
    assert m[30, 20] == 0


def test_refine_mask_uniform_patch_falls_back_to_rectangle():
    img = np.full((60, 120, 3), 210, dtype=np.uint8)
    m = refine_box_to_mask(img, [20, 20, 80, 45], dilate=0)
    assert (m[20:45, 20:80] == 255).all()
    assert (m[20:45, 20:80] > 0).sum() == 25 * 60
    assert m[5, 5] == 0


def test_refine_mask_keeps_thin_strokes():
    # Thin 1-px vertical strokes like 10px printed CJK: the old 2x2 opening
    # erased these and the mask collapsed to a filled rectangle.
    img = np.full((40, 100, 3), 215, dtype=np.uint8)
    for x in range(20, 80, 6):
        img[12:28, x] = 120
    m = refine_box_to_mask(img, [15, 10, 85, 30], dilate=0)
    frac = (m > 0).sum() / (70 * 20)
    assert frac < 0.4, "mask must stay stroke-level, not a filled rectangle"
    assert frac > 0.02


# ── FontSampler._clean_text_mask ─────────────────────────────
def test_clean_text_mask_keeps_single_glyph_untouched():
    # A lone horizontal bar ("一") must not be mistaken for a ruling line.
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[14:17, 5:25] = 255
    out = FontSampler._clean_text_mask(mask)
    assert int((out > 0).sum()) == int((mask > 0).sum())


def test_clean_text_mask_strips_top_ruling_line():
    # Two glyph blobs + a thin line above them (the form-line case).
    mask = np.zeros((40, 120), dtype=np.uint8)
    mask[2, 4:116] = 255            # 1-px horizontal ruling line
    mask[12:30, 10:24] = 255        # glyph 1
    mask[12:30, 30:44] = 255        # glyph 2
    out = FontSampler._clean_text_mask(mask)
    ys, xs = np.where(out > 0)
    assert len(xs) > 0
    assert ys.min() >= 10            # the rule at y=2 is gone
    assert int((out > 0).sum()) == 2 * 18 * 14


def test_clean_text_mask_handles_vertical_rule():
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[4:56, 2] = 255              # vertical ruling line at left edge
    mask[12:48, 20:32] = 255
    mask[12:48, 38:50] = 255
    out = FontSampler._clean_text_mask(mask)
    assert not (out[:, 2] > 0).any()  # vertical line removed
    assert (out[20:40, 22:30] > 0).all()


def test_clean_text_mask_bool_mask_returns_bool():
    mask = np.zeros((40, 80), dtype=bool)
    mask[2, 4:76] = True
    mask[10:30, 10:24] = True
    mask[10:30, 30:44] = True
    out = FontSampler._clean_text_mask(mask)
    assert out.dtype == bool
    assert not out[2].any()


def test_clean_text_mask_tiny_mask_is_noop():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:8, 5:8] = 255
    out = FontSampler._clean_text_mask(mask)
    assert np.array_equal(out, mask)


# ── FontSampler._estimate_font_size ──────────────────────────
def test_estimate_font_size_cjk_by_width():
    # 4 CJK chars, 60x18 ink → em ≈ 15–16
    s = FontSampler._estimate_font_size("陕西安康", 60, 18)
    assert 13 <= s <= 18


def test_estimate_font_size_latin_by_width():
    # 12 Latin chars ("130/90mmHg") ~ 59x10 ink
    s = FontSampler._estimate_font_size("130/90mmHg", 59, 10)
    assert 8 <= s <= 16


def test_estimate_font_size_falls_back_without_text():
    s = FontSampler._estimate_font_size("", 40, 16)
    assert 8 <= s <= 60


# ── FontSampler._estimate_shear_ex / _estimate_shear ─────────
def test_estimate_shear_upright_has_low_confidence(cjk_font):
    m = _render_text("陕西安康", cjk_font)
    deg, conf = FontSampler._estimate_shear_ex(m)
    assert conf < 0.08
    assert FontSampler._estimate_shear(m) == 0.0


def test_estimate_shear_slanted_has_high_confidence(cjk_font):
    m = _render_text("西安市", cjk_font, shear=-0.22)
    deg, conf = FontSampler._estimate_shear_ex(m)
    assert conf >= 0.08
    assert FontSampler._estimate_shear(m) > 5.0


def test_estimate_shear_tiny_mask_returns_zero():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    assert FontSampler._estimate_shear_ex(mask) == (0.0, 0.0)
    assert FontSampler._estimate_shear(mask) == 0.0


# ── FontSampler._estimate_rotation ───────────────────────────
def test_estimate_rotation_short_mask_returns_zero():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    assert FontSampler._estimate_rotation(mask, "姓名") == 0.0


def test_estimate_rotation_long_line_straight_is_zero(cjk_font):
    m = _render_text("汉滨区第三人民医院", cjk_font)
    assert FontSampler._estimate_rotation(m, "汉滨区第三人民医院") == 0.0


def test_estimate_rotation_detects_clear_tilt(cjk_font):
    # PIL rotate positive = counter-clockwise on screen; the overlay rotation
    # convention is positive = clockwise, so a CCW-tilted line reports a
    # negative angle of the same magnitude.
    m = _render_text("汉滨区第三人民医院", cjk_font, rotate=6.0)
    rot = FontSampler._estimate_rotation(m, "汉滨区第三人民医院")
    assert rot < -3.0   # magnitude and sign


# ── FontSampler._estimate_weight / decorations ───────────────
def test_estimate_weight_thresholds():
    assert FontSampler._estimate_weight(0.05) == 300
    assert FontSampler._estimate_weight(0.15) == 400
    assert FontSampler._estimate_weight(0.25) == 500
    assert FontSampler._estimate_weight(0.35) == 700


def test_detect_decorations_underline():
    mask = np.zeros((40, 100), dtype=np.uint8)
    mask[8:24, 10:90] = 255        # text block
    mask[34:36, 8:92] = 255        # underline
    res = FontSampler._detect_decorations(mask)
    assert res["underline"] is True


# ── FontSampler coverage filtering ───────────────────────────
def test_fonts_without_glyphs_are_filtered():
    t = TextOverlay()
    fm = t._get_font_map()
    # pick a Latin-only face that is guaranteed not to cover CJK
    latin_path = None
    for name, path in fm.items():
        if "arial" in name.lower() and "unicode" not in name.lower():
            latin_path = path
            break
    if latin_path is None:
        pytest.skip("no Arial-like font on host")
    s = FontSampler()
    assert s._face_index(latin_path, "陕西安康") is None


def test_cjk_font_is_covered_and_face_index_valid():
    t = TextOverlay()
    fm = t._get_font_map()
    path = None
    for name, p in fm.items():
        if "songti" in name.lower():
            path = p
            break
    if path is None:
        pytest.skip("no Songti on host")
    s = FontSampler()
    idx = s._face_index(path, "陕西安康")
    assert idx is not None and idx >= 0
    f = ImageFont.truetype(str(path), 20, index=idx)
    assert f.getmask("陕").getbbox() is not None


# ── TextOverlay auto-fit + glyph fallback ────────────────────
def test_fit_size_stays_inside_box_for_short_cjk():
    t = TextOverlay()
    size = t._fit_size("西安市", "Songti", 63, 25, False, False)
    # 63 px wide / 3 CJK glyphs → em ≈ 20 max; must not blow up to 33
    assert 8 <= size <= 22
    # the rendered ink must fit both budgets
    font = t._load_font("Songti", size, False, False, "西安市")
    im = Image.new("L", (200, 80), 0)
    ImageDraw.Draw(im).text((20, 20), "西安市", font=font, fill=255)
    arr = np.array(im)
    ys, xs = np.where(arr > 60)
    assert (xs.max() - xs.min() + 1) <= 63
    assert (ys.max() - ys.min() + 1) <= 25


def test_fit_size_accounts_for_letter_spacing():
    t = TextOverlay()
    size_none = t._fit_size("西安市", "Songti", 63, 25, False, False,
                            letter_spacing=0)
    size_spaced = t._fit_size("西安市", "Songti", 63, 25, False, False,
                              letter_spacing=4)
    assert size_spaced <= size_none


def test_load_font_falls_back_cjk_when_family_lacks_glyphs():
    t = TextOverlay()
    f = t._load_font("KohinoorGujarati", 18, False, False, "西安市")
    # whatever face gets picked must actually render glyphs (non-empty ink)
    im = Image.new("L", (80, 50), 0)
    ImageDraw.Draw(im).text((5, 5), "西安市", font=f, fill=255)
    arr = np.array(im)
    assert int((arr > 60).sum()) > 40


def test_load_font_keeps_explicit_family_for_latin():
    t = TextOverlay()
    f = t._load_font("Times New Roman", 20, False, False, "Hello world")
    assert "times" in (getattr(f, "path", "") or "").lower() or \
        "times" in " ".join(f.getname()).lower()


def test_add_text_auto_fit_renders_within_box():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_ov_"))
    src = tmp / "src.png"
    Image.new("RGB", (160, 100), (235, 235, 235)).save(src)
    out = tmp / "out.png"
    t = TextOverlay()
    t.add_text(src, out, "西安市", x=40, y=30, font_size=48,
               font_family="Songti", color="#222222",
               fit_bbox=(40, 30, 103, 55), weight=400)
    a = np.array(Image.open(out).convert("RGB")).astype(int)
    diff = np.abs(a - 235).sum(axis=2) > 30
    ys, xs = np.where(diff)
    assert len(xs) > 20
    # ink must stay inside the target box (allow 2 px anti-alias spill)
    assert xs.min() >= 38 and xs.max() <= 105
    assert ys.min() >= 28 and ys.max() <= 57


# ── Forms asset regression (when available) ──────────────────
@pytest.mark.skipif(not ASSET.exists(), reason="form test asset missing")
def test_form_asset_analyze_fields():
    if not ASSET.exists():
        pytest.skip("asset missing")
    from PIL import Image as PILImage
    img = np.array(PILImage.open(ASSET).convert("RGB"))
    s = FontSampler()
    # 陕西安康 box from the form
    box = [137, 152, 200, 177]
    m = refine_box_to_mask(img, box, dilate=2)
    assert m.any()
    frac = (m > 0).sum() / float((box[2] - box[0]) * (box[3] - box[1]))
    assert frac < 0.85, "form box mask must be stroke-level, not a rectangle"
    out_mask = Path("/tmp/_pytest_form_mask.png")
    out_img = Path("/tmp/_pytest_form_sample.png")
    Image.fromarray(m).save(out_mask)
    res = s.sample(ASSET, out_mask, out_img, n_font_matches=3,
                   ocr_hint="陕西安康")
    assert 10 <= res["font_size"] <= 22
    assert res["italic"] is False
    assert abs(res["rotation"]) < 1.0
    fams = [x["family"].lower() for x in res["matches"]]
    assert any(k in " ".join(fams) for k in ("song", "heiti", "hiragino")), fams


# ── Flat-paper fill (fast, ghost-free erase) ─────────────────
def test_paper_fill_removes_ink_on_flat_paper():
    from mask_utils import paper_fill_for_box
    rng = np.random.default_rng(7)
    img = np.full((160, 240, 3), 205, dtype=np.uint8)
    img[:, :, 2] = 228                      # bluish paper cast
    img = np.clip(img.astype(np.int16) +
                  rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
    # draw dark text strokes
    cv2.putText(img, "TEST", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (60, 60, 70), 3, cv2.LINE_AA)
    box = [30, 55, 200, 110]
    out, m, stats = paper_fill_for_box(img, box)
    assert out is not None, stats
    assert stats.get("filled_px", 0) > 200
    # no dark stroke pixels remain inside the filled mask
    filled = (m > 0)
    assert out[filled].min() > 150
    # far-away paper untouched
    assert np.array_equal(out[:40], img[:40])


def test_paper_fill_rejects_textured_photo():
    from mask_utils import paper_fill_for_box
    yy, xx = np.mgrid[0:180, 0:260]
    tex = (np.sin(xx * 0.35) * 40 + np.sin(yy * 0.27) * 35).astype(np.float32)
    img = np.clip(128 + tex, 0, 255).astype(np.uint8)
    img = np.stack([img, img, img], axis=2)
    out, _, stats = paper_fill_for_box(img, [60, 60, 200, 120])
    assert out is None, stats
    assert stats.get("reason") == "not_flat"


# ── Stamp / box frame stripping ──────────────────────────────
def test_strip_box_frame_removes_frame_keeps_glyphs():
    # 4 glyph blocks inside a 1-px frame
    mask = np.zeros((40, 120), dtype=np.uint8)
    for gx in range(12, 100, 22):
        mask[12:28, gx:gx + 14] = 255
    mask[8, 8:112] = 255          # top frame
    mask[31, 8:112] = 255         # bottom frame (looks like underline)
    mask[8:32, 8] = 255           # left frame
    mask[8:32, 111] = 255         # right frame
    out = FontSampler._strip_box_frame(mask)
    kept = (out > 0).sum()
    glyphs = 4 * 16 * 14
    assert kept >= glyphs * 0.95, kept
    # frame rows / columns must be gone
    assert out[8, :].sum() == 0 and out[31, :].sum() == 0
    assert out[:, 8].sum() == 0 and out[:, 111].sum() == 0


def test_strip_box_frame_keeps_plain_text_untouched():
    mask = np.zeros((40, 120), dtype=np.uint8)
    for gx in range(10, 100, 22):
        mask[10:26, gx:gx + 14] = 255
    out = FontSampler._strip_box_frame(mask)
    assert int((out > 0).sum()) == int((mask > 0).sum())


def test_add_text_auto_fit_does_not_grow_beyond_requested_size():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_ov2_"))
    src = tmp / "src.png"
    Image.new("RGB", (220, 120), (235, 235, 235)).save(src)
    out = tmp / "out.png"
    t = TextOverlay()
    # a padded OCR box around short text: auto-fit must not blow the size up
    t.add_text(src, out, "西安市", x=40, y=30, font_size=20,
               font_family="Songti", color="#222222", weight=400,
               fit_bbox=(40, 30, 160, 80))
    a = np.array(Image.open(out).convert("RGB")).astype(int)
    diff = np.abs(a - 235).sum(axis=2) > 30
    ys, xs = np.where(diff)
    ink_h = ys.max() - ys.min() + 1
    # 20px Songti CJK ink height ≈ 18-19px; a 20% growth would be >22px
    assert 12 <= ink_h <= 21, ink_h
