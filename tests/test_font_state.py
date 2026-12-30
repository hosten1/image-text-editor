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
    return t._load_font("Songti", 20, False, False, "陕西西安西安市")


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
    s = FontSampler._estimate_font_size("陕西西安", 60, 18)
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
    m = _render_text("陕西西安", cjk_font)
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
    m = _render_text("某某市人民医院体检表", cjk_font)
    assert FontSampler._estimate_rotation(m, "某某市人民医院体检表") == 0.0


def test_estimate_rotation_detects_clear_tilt(cjk_font):
    # PIL rotate positive = counter-clockwise on screen; the overlay rotation
    # convention is positive = clockwise, so a CCW-tilted line reports a
    # negative angle of the same magnitude.
    m = _render_text("某某市人民医院体检表", cjk_font, rotate=6.0)
    rot = FontSampler._estimate_rotation(m, "某某市人民医院体检表")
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
    assert s._face_index(latin_path, "陕西西安") is None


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
    idx = s._face_index(path, "陕西西安")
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
    # 既往病史 box from the form (hometown/name cells are mosaicked)
    box = [95, 235, 190, 260]
    m = refine_box_to_mask(img, box, dilate=2)
    assert m.any()
    frac = (m > 0).sum() / float((box[2] - box[0]) * (box[3] - box[1]))
    assert frac < 0.85, "form box mask must be stroke-level, not a rectangle"
    out_mask = Path("/tmp/_pytest_form_mask.png")
    out_img = Path("/tmp/_pytest_form_sample.png")
    Image.fromarray(m).save(out_mask)
    res = s.sample(ASSET, out_mask, out_img, n_font_matches=3,
                   ocr_hint="既往病史")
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


# ── Height-first auto-fit for narrow-high (condensed) text ───
# "130/90mmHg" on the 1280px health-check form is condensed: ink 170x29 but
# its digits are 24px high.  A width-only fit picks a size whose digits are
# only 19px → visibly smaller than the original.  These tests cover the
# core-height metric + height-first fitting + horizontal squeeze.

def test_core_text_height_measures_digit_height_not_ink_height():
    # A digits-only mask: 22px tall columns → core height 22, not 28.
    mask = np.zeros((30, 60), dtype=np.uint8)
    mask[6:28, 4:12] = 255
    mask[6:28, 18:26] = 255
    mask[6:28, 32:40] = 255
    # a descender-like stray blob reaching lower rows
    mask[24:30, 46:52] = 255
    h = FontSampler._core_text_height(mask)
    assert 20 <= h <= 24, h


def test_core_text_height_zero_for_tiny_mask():
    assert FontSampler._core_text_height(np.zeros((10, 10), np.uint8)) == 0.0


def test_measure_ink_reports_core_height_for_digits():
    t = TextOverlay()
    w, h, core = t._measure_ink("130/90mmHg", "Baskerville", 30,
                                False, False)
    assert w > 50 and h > 10
    # digits dominate the core height: it must be meaningfully smaller than
    # the full ink height (which includes the 'g' descender) and close to
    # 0.62-0.72 em for serif digits at 30px
    assert 16 <= core <= h, (h, core)


def _ink_metrics(img_path, bg=235):
    a = np.array(Image.open(img_path).convert("RGB")).astype(float)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    ink = lum < bg - 20
    ys, xs = np.where(ink)
    if not len(xs):
        return 0, 0, 0
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    m = ink[y0:y1 + 1, x0:x1 + 1]
    hs = []
    for c in range(m.shape[1]):
        col = np.where(m[:, c])[0]
        if len(col):
            hs.append(int(col.max() - col.min() + 1))
    core = float(np.percentile(hs, 90)) if len(hs) >= 3 else 0.0
    return x1 - x0 + 1, y1 - y0 + 1, core


def test_height_first_fit_matches_original_digit_height_and_stays_in_box():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_hfit_"))
    src = tmp / "src.png"
    out = tmp / "out.png"
    Image.new("RGB", (320, 100), (235, 235, 235)).save(src)
    t = TextOverlay()
    # narrow-high box like the condensed "130/90mmHg" cell: 182x40 with a
    # target digit height of 24px.  Width-only fit at Baskerville gives a
    # 28-30px font whose digits are ~19-20px — the reported bug.
    rendered = t.add_text(
        src, out, "110/50mmHg", x=20, y=20, font_size=30,
        font_family="Baskerville", color="#333333", weight=400,
        fit_bbox=(20, 20, 202, 60), box_width=182, box_height=40,
        target_core_h=24.0,
    )
    w, h, core = _ink_metrics(out)
    assert rendered["squeeze"] < 1.0 or rendered["font_size"] >= 34, rendered
    # digits must reach the requested height (within 2px)
    assert core >= 22.0, core
    # and the squeezed text must stay inside the 182px box
    assert w <= 182, w
    # height stays inside the 40px box
    assert h <= 40, h


def test_height_first_fit_skips_cjk_text():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_hfitcjk_"))
    src = tmp / "src.png"
    out = tmp / "out.png"
    Image.new("RGB", (320, 120), (235, 235, 235)).save(src)
    t = TextOverlay()
    # A CJK field with an inflated "text height" (stamp frame / long line)
    # must NOT be grown+squeezed: width fit governs CJK.
    rendered = t.add_text(
        src, out, "体检专用章", x=20, y=30, font_size=29,
        font_family="Songti", color="#333333", weight=400,
        fit_bbox=(20, 30, 132, 90), box_width=112, box_height=60,
        target_core_h=61.0,
    )
    assert rendered["squeeze"] == 1.0, rendered
    assert rendered["font_size"] <= 31, rendered


def test_edge_soften_blurs_text_layer_not_background():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_soft_"))
    src = tmp / "src.png"
    Image.new("RGB", (240, 90), (235, 235, 235)).save(src)
    crisp = tmp / "crisp.png"
    soft = tmp / "soft.png"
    t = TextOverlay()
    kw = dict(x=30, y=25, font_size=34, font_family="Baskerville",
              color="#444444", weight=400)
    t.add_text(src, crisp, "110/50", **kw)
    t.add_text(src, soft, "110/50", edge_soften=0.7, **kw)
    a = np.array(Image.open(crisp).convert("L")).astype(float)
    b = np.array(Image.open(soft).convert("L")).astype(float)
    # background corners untouched
    assert abs(a[2, 2] - b[2, 2]) < 0.01 and abs(a[-3, -3] - b[-3, -3]) < 0.01
    # the soft version has more mid-gray (blurred edge) pixels than crisp
    mid_a = int(((a > 120) & (a < 220)).sum())
    mid_b = int(((b > 120) & (b < 220)).sum())
    assert mid_b > mid_a, (mid_a, mid_b)


# ── Fixed-advance (half-width roman) grid: detection + cell-fit render ──
# Originals like "130/90mmHg" on the Chinese health form are typeset in a
# half-width roman face (SimSun / FangSong ASCII): every glyph advances by
# ONE cell, so H and m are no wider than a digit.  A proportional face is
# wrong there: H/m come out ~1.7× too wide and a whole-line squeeze squashes
# the digits too.  These tests cover the cell detector and the cell renderer.

def _fresh_line_mask(text, family, size=30):
    t = TextOverlay()
    f = t._load_font(family, size, False, False, text)
    im = Image.new("L", (len(text) * size * 2, size * 3), 0)
    ImageDraw.Draw(im).text((10, 10), text, font=f, fill=255)
    a = np.array(im)
    ys, xs = np.where(a > 60)
    return (a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 60).astype(np.uint8)


def test_cell_width_detects_monospace_halfwidth_line():
    mask = _fresh_line_mask("130/90mmHg", "Courier New", 30)
    cell = FontSampler._estimate_cell_width(mask, "130/90mmHg")
    assert 12 <= cell <= 25, cell
    # fixed-advance faces also pass the char-count cross-check
    assert FontSampler._is_halfwidth_line(mask, "130/90mmHg") > 0


def test_cell_width_rejects_proportional_fonts():
    for fam in ("Times New Roman", "Baskerville", "Arial", "Georgia"):
        mask = _fresh_line_mask("130/90mmHg", fam, 30)
        assert FontSampler._estimate_cell_width(mask, "130/90mmHg") == 0.0, fam
        assert FontSampler._is_halfwidth_line(mask, "130/90mmHg") == 0.0, fam


def _blurred_line_mask(text, family, size=26, blur=0.6, dilate=3):
    """Scan-like line: blurred + dilated, so touching glyphs (m/H or mm)
    merge into single blobs and the advance sequence has 2-cell gaps."""
    t = TextOverlay()
    f = t._load_font(family, size, False, False, text)
    im = Image.new("L", (len(text) * size * 2, size * 3), 0)
    ImageDraw.Draw(im).text((10, 10), text, font=f, fill=255)
    a = cv2.GaussianBlur(np.array(im), (0, 0), blur)
    ys, xs = np.where(a > 60)
    mask = (a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 60).astype(np.uint8)
    return cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))


def test_cell_width_detects_merged_blurred_monospace_line():
    """Regression: '130/90mmHg' on the photographed health form has its
    'mH'/'mm' merged by scan blur, giving gap multiples [.., 17, 35, 35].
    The old median+spread test rejected it as proportional; integer-multiple
    grid fitting must recover the cell."""
    mask = _blurred_line_mask("130/90mmHg", "Menlo")
    cell = FontSampler._estimate_cell_width(mask, "130/90mmHg")
    assert 12 <= cell <= 22, cell
    assert FontSampler._is_halfwidth_line(mask, "130/90mmHg") > 0


def test_cell_width_blurred_proportional_stays_rejected():
    for fam in ("Times New Roman", "Baskerville", "Arial"):
        mask = _blurred_line_mask("130/90mmHg", fam)
        assert FontSampler._is_halfwidth_line(mask, "130/90mmHg") == 0.0, fam


def test_halfwidth_line_matches_cjk_serif_faces():
    """Fixed-advance ASCII lines on Chinese forms come from a CJK face's
    half-width glyphs (Songti / SimSun / Mincho), so the candidate pool must
    be CJK-capable faces, not Western serifs like Baskerville."""
    t = TextOverlay()
    f = t._load_font("Songti", 30, False, False, "130/90mmHg")
    im = Image.new("RGB", (320, 110), (236, 236, 236))
    ImageDraw.Draw(im).text((10, 10), "130/90mmHg", font=f, fill=(35, 35, 35))
    arr = np.array(im)
    lum = arr.mean(axis=2)
    ink = np.clip((236.0 - lum) / 200.0, 0.0, 1.0).astype(np.float32)
    mask = ((ink > 0.25) * 255).astype(np.uint8)
    s = FontSampler()
    res = s._match_fonts(
        arr, mask, 30, (35, 35, 35), (236, 236, 236), top_n=8,
        ocr_text="130/90mmHg", ink_alpha=ink, cell_width=18.0,
    )
    assert res, "no candidates matched"
    fams = [r["family"].lower() for r in res]
    for west in ("baskerville", "times new roman", "georgia", "arial"):
        assert west not in fams, fams
    serif_cjk = ("song", "mincho", "myungjo", "明朝", "宋")
    assert any(k in fams[0] for k in serif_cjk), fams
    # every returned candidate must be a CJK-capable face (covers 中)
    fm = {k.lower(): v for k, v in t._get_font_map().items()}
    for fam in fams:
        assert s._face_index(fm[fam], "中", bold=False) is not None, fam


def test_bundled_zen_old_mincho_is_registered():
    from text_overlay import APP_FONT_DIR
    assert (APP_FONT_DIR / "ZenOldMincho-Regular.ttf").exists()
    fm = TextOverlay()._get_font_map()
    assert any(k.lower() == "zenoldmincho-regular" for k in fm), list(fm)[:5]
    f = TextOverlay()._load_font("ZenOldMincho-Regular", 30, False, False,
                                 "130/90mmHg")
    assert f is not None


def _glyph_components(img_path, bg=235):
    """Tight ink components of a rendered line: [(w, h, area)], sorted by x."""
    a = np.array(Image.open(img_path).convert("RGB")).astype(float)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    ink = (lum < bg - 25).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in st[i]]
        if area < 25 or h < 8 or w > 80:
            continue
        out.append((x, w, h, area))
    out.sort()
    return out


def test_cell_fit_keeps_digits_uncompressed_and_caps_letters():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_cell_"))
    src = tmp / "src.png"
    plain = tmp / "plain.png"
    celled = tmp / "celled.png"
    Image.new("RGB", (420, 100), (235, 235, 235)).save(src)
    t = TextOverlay()
    kw = dict(x=20, y=20, font_size=30, font_family="Times New Roman",
              color="#333333", weight=400)
    # height-first fit at 30px with no cell grid: proportional H/m + squeeze
    t.add_text(src, plain, "110/50mmHg", fit_bbox=(20, 20, 200, 60),
               box_width=180, box_height=40, target_core_h=24.0, **kw)
    r = t.add_text(src, celled, "110/50mmHg", fit_bbox=(20, 20, 200, 60),
                   box_width=180, box_height=40, target_core_h=24.0,
                   cell_width=18.0, **kw)
    assert r["cell_width"] == 18.0, r
    assert r["squeeze"] == 1.0, r
    comps = _glyph_components(celled)
    # digits: six glyphs (1,1,0,5,0) → widths ≥ 9, none squashed to hairline;
    # H is capped to its cell (≤ 17px wide) although TNR H is ~1.45× a digit.
    digit_w = [w for x, w, h, a in comps if h >= 20 and w <= 17]
    assert len(digit_w) >= 4, comps
    # no single glyph wider than the cell + 1 (H/m got condensed in-cell)
    assert max(w for x, w, h, a in comps) <= 18, comps
    # the full line fits the 180px box
    a = np.array(Image.open(celled).convert("L"))
    ys, xs = np.where(a < 235 - 25)
    assert xs.max() - xs.min() + 1 <= 182, (xs.min(), xs.max())


def test_edge_soften_capped_for_cell_render():
    """Cell renders must not receive the heavy scan blur (would 1.5× ink)."""
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ite_cellsoft_"))
    src = tmp / "src.png"
    out = tmp / "out.png"
    Image.new("RGB", (420, 100), (235, 235, 235)).save(src)
    t = TextOverlay()
    r = t.add_text(src, out, "110/50mmHg", x=20, y=20, font_size=30,
                   font_family="Times New Roman", color="#333333", weight=400,
                   fit_bbox=(20, 20, 200, 60), box_width=180, box_height=40,
                   target_core_h=24.0, edge_soften=0.35, cell_width=18.0)
    assert r["cell_width"] == 18.0
    # soft px 0.35 keeps edges reasonably crisp: solid ink still dominates
    a = np.array(Image.open(out).convert("L")).astype(float)
    ink = a < 235 - 25
    assert ink.sum() > 300


# ── Font-name NFC normalisation, face weight, calibrated matching ────
def test_font_map_keys_are_nfc():
    import unicodedata
    fm = TextOverlay()._get_font_map()
    assert fm
    assert all(k == unicodedata.normalize("NFC", k) for k in fm)


def test_nfc_font_name_resolves_to_real_face():
    """Names round-tripped through JSON/browser arrive in NFC while macOS
    reports some CJK families in NFD; lookup must not fall back to a random
    Latin face (used to return Arial Narrow Italic for Mincho names)."""
    import unicodedata
    t = TextOverlay()
    fm = t._get_font_map()
    mincho = next((k for k in fm
                   if "明朝" in unicodedata.normalize("NFC", k)), None)
    if mincho is None:
        pytest.skip("no Hiragino Mincho installed")
    nfc_name = unicodedata.normalize("NFC", mincho)
    f = t._find_font(nfc_name, False, False, 30, text="58kg")
    fam, sty = f.getname()
    assert "Mincho" in (fam or "") or "明朝" in (fam or ""), (fam, sty)
    assert "Arial" not in (fam or ""), (fam, sty)


def test_face_weight_selects_light_regular_and_bold_cuts():
    t = TextOverlay()
    if "Songti" not in t._get_font_map():
        pytest.skip("Songti not installed")
    light = t._load_font("Songti", 30, False, False, "血压", weight=300)
    reg = t._load_font("Songti", 30, False, False, "血压", weight=400)
    bold = t._load_font("Songti", 30, False, False, "血压", weight=700)
    assert "light" in (light.getname()[1] or "").lower(), light.getname()
    assert "bold" not in (reg.getname()[1] or "").lower(), reg.getname()
    assert any(k in (bold.getname()[1] or "").lower()
               for k in ("bold", "black")), bold.getname()


def test_dense_cjk_line_is_not_strikethrough():
    """Rows covered across many characters with inter-character gaps are
    glyph strokes, not a continuous rule (a bold Heiti title was flagged)."""
    mask = np.zeros((70, 650), dtype=np.uint8)
    for i in range(13):
        x = 4 + i * 49
        mask[10:62, x:x + 4] = 255
        mask[10:62, x + 38:x + 42] = 255
        mask[24:29, x:x + 42] = 255      # aligned horizontal strokes
    res = FontSampler._detect_decorations(mask, n_chars=13)
    assert res["strikethrough"] is False
    assert res["underline"] is False


def test_single_glyph_horizontal_stroke_is_not_strikethrough():
    mask = np.zeros((36, 40), dtype=np.uint8)
    mask[8:28, 6:10] = 255
    mask[16:19, 4:36] = 255
    mask[8:28, 32:36] = 255
    res = FontSampler._detect_decorations(mask, n_chars=1)
    assert res["strikethrough"] is False


def test_detect_decorations_strikethrough_rule():
    mask = np.zeros((40, 120), dtype=np.uint8)
    for i in range(3):
        x = 8 + i * 36
        mask[8:30, x:x + 4] = 255
        mask[8:30, x + 20:x + 24] = 255
    mask[18:20, 6:114] = 255
    res = FontSampler._detect_decorations(mask, n_chars=3)
    assert res["strikethrough"] is True


def _soft_line_alpha(text, fs, weight=300, cell=0.0):
    """Render `text` in Songti Light on a paper-like background and return
    (rgb_uint8, blurred_alpha, mask) roughly like a scanned form."""
    t = TextOverlay()
    f = t._load_font("Songti", fs, False, False, text, weight=weight)
    im = Image.new("RGB", (460, 120), (205, 210, 232))
    ImageDraw.Draw(im).text((16, 24), text, font=f, fill=(52, 58, 84))
    arr = np.array(im)
    lum = arr.astype(np.float32).mean(axis=2)
    alpha = np.clip((215.0 - lum) / (215.0 - 55.0), 0.0, 1.0).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.9)
    mask = ((alpha > 0.3) * 255).astype(np.uint8)
    return arr, alpha, mask


def test_matching_prefers_songti_for_songti_cjk_and_halfwidth_digits():
    s = FontSampler()
    for text, fs, cell in (("身高", 34, 0.0), ("130/90mmHg", 35, 18.0),
                           ("58kg", 35, 17.0)):
        arr, alpha, mask = _soft_line_alpha(text, fs)
        res = s._match_fonts(
            arr, mask, fs, (52, 58, 84), (205, 210, 232), top_n=5,
            ocr_text=text, ink_alpha=alpha, cell_width=cell, weight=300)
        assert res, text
        assert "songti" in res[0]["family"].lower(), (text, res[:3])


def test_calibrate_font_size_recovers_rendered_em_size():
    t = TextOverlay()
    s = FontSampler()
    for text, fs, cell in (("血压", 34, 0.0), ("130/90mmHg", 35, 18.0),
                           ("58kg", 35, 17.0)):
        w, h, core = t._measure_ink(text, "Songti", fs, False, False,
                                    weight=300)
        cal = s._calibrate_font_size(
            text, "Songti", False, False, int(round(w)), int(round(h)),
            core, cell, int(round(fs * 1.3)), weight=300)
        assert abs(cal - fs) <= 2, (text, cal, fs)


def test_match_face_weight_prefers_light_for_thin_print():
    s = FontSampler()
    _, alpha, _ = _soft_line_alpha("血压", 34, weight=300)
    face = s._match_face_weight("血压", "Songti", 34, False, alpha)
    assert face is not None
    hint, err, bold_err = face
    assert hint in (300, 400), face
    assert bold_err >= err - 1e-6, face


def test_refine_letter_spacing_detects_tracked_label():
    s = FontSampler()
    # Songti Light 34px "血压" renders ~66 px wide; the form label is 82 px
    ls = s._refine_letter_spacing("血压", "Songti", 34, False, False,
                                  300, 82.0, 0.0)
    assert ls is not None and 10.0 <= ls <= 20.0, ls
    # untracked 3-char name: no extra spacing
    ls2 = s._refine_letter_spacing("张三丰", "Songti", 32, False, False,
                                   300, 88.0, 0.0)
    assert ls2 == 0.0 or ls2 is None, ls2
