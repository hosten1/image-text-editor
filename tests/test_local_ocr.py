"""Tests for the LocalOCR wrapper around rapidocr 3.x (PP-OCRv6 medium).

No model inference here (models are ~140 MB and covered by the e2e run):
these check output normalisation, env-driven model selection and the
legacy-fallback guard.
"""
import sys
from pathlib import Path

import numpy as np

from local_ocr import LocalOCR, _DEFAULT_MODEL_DIR


class _FakeOut:
    def __init__(self, boxes, txts, scores):
        self.boxes = boxes
        self.txts = txts
        self.scores = scores


def test_defaults_point_to_project_models():
    ocr = LocalOCR()
    assert ocr.model_dir == _DEFAULT_MODEL_DIR
    assert ocr.model_dir.parts[-2:] == ("models", "rapidocr")
    assert ocr.version == "PP-OCRv6"
    assert ocr.model_type == "medium"
    assert ocr.det_model_type == "medium"
    assert ocr.rec_model_type == "medium"
    assert ocr.use_cls is True


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("OCR_MODEL_TYPE", "small")
    monkeypatch.setenv("OCR_REC_MODEL_TYPE", "medium")
    monkeypatch.setenv("OCR_VERSION", "PP-OCRv5")
    monkeypatch.setenv("OCR_USE_CLS", "false")
    monkeypatch.setenv("OCR_MODEL_DIR", "/tmp/some-models")
    ocr = LocalOCR()
    assert ocr.model_type == "small"
    assert ocr.det_model_type == "small"      # follows OCR_MODEL_TYPE
    assert ocr.rec_model_type == "medium"     # explicit override wins
    assert ocr.version == "PP-OCRv5"
    assert ocr.use_cls is False
    assert ocr.model_dir == Path("/tmp/some-models")


def test_new_engine_available_and_legacy_uninstalled():
    ocr = LocalOCR()
    assert ocr._can_new() is True
    assert ocr.available() is True
    # The legacy rapidocr_onnxruntime package is no longer installed.
    assert ocr._can_legacy() is False


def test_from_new_output_normalises_to_legacy_shape():
    boxes = np.array([[[10, 20], [110, 20], [110, 50], [10, 50]],
                      [[5, 60], [95, 60], [95, 90], [5, 90]]], dtype=np.float32)
    out = _FakeOut(boxes, ("姓名", "罗永艳"), (0.99, 0.98))
    res = LocalOCR._from_new_output(out)
    assert len(res) == 2
    poly, text, score = res[0]
    assert text == "姓名"
    assert score == 0.99
    assert poly[0] == [10.0, 20.0] and poly[2] == [110.0, 50.0]
    assert res[1][1] == "罗永艳"


def test_from_new_output_handles_empty_and_none():
    assert LocalOCR._from_new_output(None) == []
    assert LocalOCR._from_new_output(_FakeOut(None, None, None)) == []
    assert LocalOCR._from_new_output(_FakeOut(None, (), ())) == []


def test_detect_lines_empty_when_no_engine(monkeypatch):
    ocr = LocalOCR()
    ocr._failed = True
    assert ocr.available() is False
    assert ocr.detect_lines("whatever.png") == []
    assert ocr.detect_words("whatever.png") == []
