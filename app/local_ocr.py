"""
Local OCR — offline text detection + recognition via RapidOCR (PaddleOCR ONNX).

No API key, no network. Works for Chinese + English, printed and stylised text.

Engine: `rapidocr` 3.x (default) running PP-OCRv6 ONNX models (medium by
default) from `<project>/models/rapidocr/`.  The legacy
`rapidocr_onnxruntime` package (PP-OCRv4) is only used as a fallback when the
new engine or its models are unavailable.

Tunable via env vars:
  OCR_MODEL_DIR        model folder (default: <project>/models/rapidocr)
  OCR_VERSION          PP-OCRv4 | PP-OCRv5 | PP-OCRv6   (default PP-OCRv6)
  OCR_MODEL_TYPE       tiny | small | medium | server | mobile (default medium)
  OCR_DET_MODEL_TYPE   optional override for the detection model tier
  OCR_REC_MODEL_TYPE   optional override for the recognition model tier
  OCR_USE_CLS          "false" disables the direction classifier (default on)
  OCR_ENGINE           "legacy" forces rapidocr_onnxruntime (PP-OCRv4)

Returns:
  detect_lines(image) → [{"text", "bbox": [x0,y0,x1,y1], "score", "poly"}]
  detect_words(image) → same, but each line is split into word-level tokens
                        (CJK text is split per character) with proportional
                        bounding boxes so "replace word X" only touches X.
"""

import logging
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# Project root = parent of app/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL_DIR = _PROJECT_ROOT / "models" / "rapidocr"

# Approximate relative advance widths used to split a line box into tokens.
_NARROW = set("iljtfr1I.,:;'|!()[]{}")
_WIDE   = set("mwMW@%&")


def _char_width(ch: str) -> float:
    o = ord(ch)
    if ch.isspace():
        return 0.32
    if o > 0x2E80:                       # CJK / full-width
        return 1.0
    if ch in _NARROW:
        return 0.32
    if ch in _WIDE:
        return 0.86
    if ch.isupper():
        return 0.66
    if ch in ":-/":
        return 0.36
    return 0.54


_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:['\u2019\-][A-Za-z0-9]+)*"   # latin words / numbers
    r"|[\u2e80-\u9fff\uf900-\ufaff]"              # CJK single char
    r"|\S"                                        # punctuation / symbols
)


class LocalOCR:
    """Thin lazy wrapper around RapidOCR (new `rapidocr` 3.x, legacy fallback)."""

    def __init__(self):
        self._engine = None
        self._engine_kind = ""          # "rapidocr" | "legacy"
        self._lock = threading.Lock()
        self._failed = False
        self.model_dir = Path(
            os.environ.get("OCR_MODEL_DIR", str(_DEFAULT_MODEL_DIR))
        ).expanduser()
        self.version = os.environ.get("OCR_VERSION", "PP-OCRv6").strip() or "PP-OCRv6"
        self.model_type = os.environ.get("OCR_MODEL_TYPE", "medium").strip() or "medium"
        self.det_model_type = (
            os.environ.get("OCR_DET_MODEL_TYPE", "").strip() or self.model_type
        )
        self.rec_model_type = (
            os.environ.get("OCR_REC_MODEL_TYPE", "").strip() or self.model_type
        )
        self.use_cls = (
            os.environ.get("OCR_USE_CLS", "true").strip().lower() != "false"
        )
        self._force_legacy = (
            os.environ.get("OCR_ENGINE", "").strip().lower() == "legacy"
        )

    # ── availability ─────────────────────────────────────────
    def _can_new(self) -> bool:
        if self._force_legacy:
            return False
        try:
            import rapidocr  # noqa: F401
            from rapidocr.utils.typings import ModelType, OCRVersion  # noqa: F401
            return True
        except Exception:
            return False

    def _can_legacy(self) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    def available(self) -> bool:
        if self._engine is not None:
            return True
        if self._failed:
            return False
        return self._can_new() or self._can_legacy()

    def _build_new_engine(self):
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import ModelType, OCRVersion

        try:
            version = OCRVersion(self.version)
        except ValueError:
            log.warning("Unknown OCR_VERSION %r, falling back to PP-OCRv6", self.version)
            version = OCRVersion.PPOCRV6
        try:
            det_type = ModelType(self.det_model_type)
        except ValueError:
            log.warning("Unknown det model type %r, using 'medium'", self.det_model_type)
            det_type = ModelType.MEDIUM
        try:
            rec_type = ModelType(self.rec_model_type)
        except ValueError:
            log.warning("Unknown rec model type %r, using 'medium'", self.rec_model_type)
            rec_type = ModelType.MEDIUM

        self.model_dir.mkdir(parents=True, exist_ok=True)
        params = {
            "Global.model_root_dir": str(self.model_dir),
            "Global.log_level": "warning",
            "Global.use_cls": bool(self.use_cls),
            "Det.ocr_version": version,
            "Det.model_type": det_type,
            "Rec.ocr_version": version,
            "Rec.model_type": rec_type,
        }
        engine = RapidOCR(params=params)
        try:
            from importlib.metadata import version as _pkg_version
            pkg_ver = _pkg_version("rapidocr")
        except Exception:
            pkg_ver = "?"
        log.info(
            "LocalOCR engine: rapidocr %s (det=%s/%s, rec=%s/%s, cls=%s, dir=%s)",
            pkg_ver,
            version.value, det_type.value, version.value, rec_type.value,
            self.use_cls, self.model_dir,
        )
        return engine

    def _get_engine(self) -> Tuple[object, str]:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    if self._can_new():
                        try:
                            self._engine = self._build_new_engine()
                            self._engine_kind = "rapidocr"
                            return self._engine, self._engine_kind
                        except Exception as e:
                            log.warning(
                                "rapidocr 3.x init failed (%s); trying legacy engine", e
                            )
                    if self._can_legacy():
                        from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR
                        self._engine = LegacyRapidOCR()
                        self._engine_kind = "legacy"
                        log.info("LocalOCR engine: rapidocr_onnxruntime (PP-OCRv4)")
                    else:
                        raise RuntimeError("no OCR engine available")
        return self._engine, self._engine_kind

    # ── helpers ──────────────────────────────────────────────
    @staticmethod
    def _load(image: Union[str, Path, np.ndarray, Image.Image]):
        if isinstance(image, (str, Path)):
            return str(image)
        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))[:, :, ::-1]   # RGB→BGR for cv2
        if isinstance(image, np.ndarray):
            return image
        return str(image)

    @staticmethod
    def _from_new_output(out) -> list:
        """Normalise a rapidocr 3.x RapidOCROutput into [[poly, text, score], …]."""
        if out is None:
            return []
        txts = getattr(out, "txts", None)
        boxes = getattr(out, "boxes", None)
        scores = getattr(out, "scores", None)
        if not txts or boxes is None:
            return []
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4, 2)
        scores = list(scores) if scores is not None else [1.0] * len(txts)
        res = []
        for i, txt in enumerate(txts):
            if i >= len(boxes):
                break
            poly = [[float(p[0]), float(p[1])] for p in boxes[i]]
            score = float(scores[i]) if i < len(scores) else 1.0
            res.append([poly, str(txt), score])
        return res

    def _run(self, image) -> list:
        if not self.available():
            return []
        try:
            engine, kind = self._get_engine()
            if kind == "rapidocr":
                return self._from_new_output(engine(self._load(image)))
            res, _ = engine(self._load(image))
            return res or []
        except Exception as e:
            log.warning("LocalOCR failed: %s", e)
            self._failed = True
            return []

    # ── public API ───────────────────────────────────────────
    def detect_lines(self, image) -> List[Dict]:
        """Line-level OCR: text + axis-aligned bbox."""
        out: List[Dict] = []
        for item in self._run(image):
            try:
                poly, text, score = item[0], str(item[1]), float(item[2])
            except Exception:
                continue
            if not text.strip():
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            out.append({
                "text":  text.strip(),
                "bbox":  [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                "score": round(score, 3),
                "poly":  [[float(p[0]), float(p[1])] for p in poly],
            })
        out.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
        return out

    def detect_words(self, image) -> List[Dict]:
        """Word-level OCR: split each line into tokens with accurate boxes.

        Splits a line at its actual whitespace gaps (ink column projection)
        so each word gets its real horizontal extent; falls back to
        proportional character-width estimates when the image is unavailable.
        CJK text (no spaces) is split per character.
        """
        lines = self.detect_lines(image)
        if not lines:
            return []

        rgb = None
        try:
            if isinstance(image, (str, Path)):
                rgb = np.array(Image.open(image).convert("RGB"))
            elif isinstance(image, Image.Image):
                rgb = np.array(image.convert("RGB"))
            elif isinstance(image, np.ndarray):
                rgb = image[:, :, ::-1].copy() if (image.ndim == 3 and image.shape[2] == 3) else image
        except Exception:
            rgb = None

        words: List[Dict] = []
        for line in lines:
            text = line["text"]
            x0, y0, x1, y1 = line["bbox"]
            lw = max(1, x1 - x0)
            toks = [(m.group(0), m.start(), m.end())
                    for m in _TOKEN_RE.finditer(text)]
            if not toks:
                continue

            # Group tokens that are not separated by whitespace
            groups: List[List[int]] = []
            cur: List[int] = [0]
            for i in range(1, len(toks)):
                gap = text[toks[i - 1][2]:toks[i][1]]
                if any(ch.isspace() for ch in gap):
                    groups.append(cur)
                    cur = [i]
                else:
                    cur.append(i)
            groups.append(cur)

            # Actual ink runs (column projection) inside the line box
            runs: List[tuple] = []
            if rgb is not None:
                try:
                    from mask_utils import refine_box_to_mask
                    m = refine_box_to_mask(rgb, [x0, y0, x1, y1], dilate=0)
                    sub = m[y0:y1, x0:x1]
                    col = (sub > 0).sum(axis=0)
                    in_run = False
                    rs = 0
                    gap = 0
                    for cx, v in enumerate(col):
                        if v > 0:
                            if not in_run:
                                rs = cx
                                in_run = True
                            gap = 0
                        elif in_run:
                            gap += 1
                            if gap > 1:          # allow 1px gaps inside glyphs
                                runs.append((rs, cx - gap + 1))
                                in_run = False
                    if in_run:
                        runs.append((rs, len(col)))
                except Exception:
                    runs = []

            def _prop(tok_idx: int, gx0: int, gx1: int, idxs: List[int]):
                """Proportional split of a group's box among its tokens."""
                seg = text[toks[idxs[0]][1]:toks[idxs[-1]][2]]
                ws = [_char_width(ch) for ch in seg]
                total = sum(ws) or 1.0
                pos = 0.0
                for k, ti in enumerate(idxs):
                    tok, s_i, e_i = toks[ti]
                    if k == len(idxs) - 1:
                        tx1 = gx1
                    else:
                        # width of this token inside seg
                        sub_w = sum(_char_width(ch) for ch in text[s_i:e_i])
                        pos += sub_w
                        tx1 = gx0 + int(round((gx1 - gx0) * pos / total))
                    tx0 = gx0 if k == 0 else prev_end
                    tx1 = max(tx0 + 1, tx1)
                    words.append({"text": tok, "bbox": [tx0, y0, tx1, y1],
                                  "score": line["score"], "line": text})
                    prev_end = tx1

            def _emit_group(idxs: List[int], run_list: List[tuple]):
                gx0, gx1 = run_list[0][0], run_list[-1][1]
                gx0 += x0
                gx1 += x0
                if len(idxs) == 1:
                    words.append({"text": toks[idxs[0]][0],
                                  "bbox": [gx0, y0, gx1, y1],
                                  "score": line["score"], "line": text})
                elif len(run_list) == len(idxs):
                    for ti, (rx0, rx1) in zip(idxs, run_list):
                        words.append({"text": toks[ti][0],
                                      "bbox": [x0 + rx0, y0, x0 + rx1, y1],
                                      "score": line["score"], "line": text})
                else:
                    _prop(0, gx0, gx1, idxs)

            used_ink = False
            if runs and len(runs) >= len(groups):
                # Merge adjacent runs with the smallest gaps until one run
                # per whitespace-separated group remains.
                merged = [[r] for r in runs]
                while len(merged) > len(groups):
                    best_i, best_gap = 0, None
                    for i in range(len(merged) - 1):
                        gap = merged[i + 1][0][0] - merged[i][-1][1]
                        if best_gap is None or gap < best_gap:
                            best_gap, best_i = gap, i
                    merged[best_i] = merged[best_i] + merged.pop(best_i + 1)
                if len(merged) == len(groups):
                    for idxs, run_list in zip(groups, merged):
                        _emit_group(idxs, run_list)
                    used_ink = True

            if used_ink:
                continue

            # Fallback: proportional split over the whole line
            if len(toks) == 1:
                words.append({
                    "text": text.strip(), "bbox": [x0, y0, x1, y1],
                    "score": line["score"], "line": text,
                })
                continue
            weights = [_char_width(ch) for ch in text]
            total = sum(weights) or 1.0
            prefix = [0.0]
            for w in weights:
                prefix.append(prefix[-1] + w)
            for tok, s, e in toks:
                tx0 = x0 + int(round(lw * prefix[s] / total))
                tx1 = x0 + int(round(lw * prefix[e] / total))
                if tx1 <= tx0:
                    tx1 = tx0 + 1
                words.append({
                    "text": tok,
                    "bbox": [tx0, y0, tx1, y1],
                    "score": line["score"],
                    "line": text,
                })
        return words
