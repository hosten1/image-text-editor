"""replace-region: manual placement (auto_fit off) honours the edited X / Y.

When the user drags the X / Y fields (which also switches auto-fit off), the
preview draws the text at props.x / props.y — the backend must render at the
same spot, otherwise Apply would jump back to the box origin.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def test_replace_region_manual_xy_when_auto_fit_off(tmp_path, monkeypatch):
    import cv2
    import app as appmod

    monkeypatch.setattr(appmod, "UPLOAD_DIR", tmp_path)
    sess = tmp_path / "sessxy"
    sess.mkdir()
    img = np.full((220, 360, 3), 236, dtype=np.uint8)
    cv2.putText(img, "OLD", (48, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (40, 40, 40), 3, cv2.LINE_AA)
    Image.fromarray(img).save(sess / "source.png")

    client = appmod.app.test_client()
    r = client.post("/api/replace-region", json={
        "session_id": "sessxy",
        "box": [40, 40, 180, 90],
        "text": "NEW",
        "ocr_text": "OLD",
        "source": "source",
        "model": "lama",
        "auto_fit": False,
        "x": 210,
        "y": 140,
        "style": {"font_size": 28, "font_family": "Arial", "color": "#101010"},
    })
    assert r.status_code == 200, r.get_json()
    d = r.get_json()
    assert d["applied"]["x"] == 210 and d["applied"]["y"] == 140

    out = np.array(Image.open(sess / "result.png").convert("RGB")).astype(int)
    ys, xs = np.where(out.sum(axis=2) < 300)
    assert len(xs) > 30, "replacement ink missing"
    # ink sits at the manual position, not at the original box origin
    assert xs.min() >= 200 and ys.min() >= 130, (xs.min(), ys.min())
    assert xs.max() > 180 and ys.max() > 90, (xs.max(), ys.max())


def test_replace_region_auto_fit_ignores_manual_xy(tmp_path, monkeypatch):
    import cv2
    import app as appmod

    monkeypatch.setattr(appmod, "UPLOAD_DIR", tmp_path)
    sess = tmp_path / "sessaf"
    sess.mkdir()
    img = np.full((220, 360, 3), 236, dtype=np.uint8)
    cv2.putText(img, "OLD", (48, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (40, 40, 40), 3, cv2.LINE_AA)
    Image.fromarray(img).save(sess / "source.png")

    client = appmod.app.test_client()
    r = client.post("/api/replace-region", json={
        "session_id": "sessaf",
        "box": [40, 40, 180, 90],
        "text": "NEW",
        "ocr_text": "OLD",
        "source": "source",
        "model": "lama",
        "auto_fit": True,
        "x": 210,
        "y": 140,
        "style": {"font_size": 28, "font_family": "Arial", "color": "#101010"},
    })
    assert r.status_code == 200, r.get_json()
    d = r.get_json()
    assert d["applied"]["x"] == 40 and d["applied"]["y"] == 40

    out = np.array(Image.open(sess / "result.png").convert("RGB")).astype(int)
    ys, xs = np.where(out.sum(axis=2) < 300)
    assert len(xs) > 30
    assert xs.min() < 180 and ys.min() < 100, (xs.min(), ys.min())
