/* ============================================================
   Image Text Editor — Workspace Controller (new 3-pane UI)
   Flow: open image → auto-detect text → click a text box on the
   canvas / in the list → property panel auto-fills the detected
   typography state (font, color, size, weight, italic,
   decorations, spacing, line-height, rotation, stroke, shadow)
   → type replacement text → live preview → Apply
   (POST /api/replace-region: auto positions + inpaints only the
   strokes + re-types with the detected/edited style).
   ============================================================ */

'use strict';

/* global S, AD, t, getLang, onLangChange, toast, showLoading, hideLoading,
          loadImageToCanvas, resizeCanvases, applyZoom, reloadBase, cvBase,
          ctxBase, cvMask, ctxMask, cvText, ctxText, handleFileSelect,
          clearMask, setTool, undoMask, getCanvasPos, _esc */

(function (global) {
  const WS = {
    mode:         'replace',   // replace | mask | findreplace | batch
    regions:      [],          // [{ id, box, ocr, sample, hasSample, status, applied, sampleUrl }]
    selectedId:   null,
    overlayEls:   new Map(),   // region id → DOM .bbox-overlay
    dragEl:       null,        // overlay for the box being drawn (new text box)
    props:        null,        // current edited style (mirrors prop panel)
    fonts:        null,        // cached font list
    pendingBox:   null,        // box waiting for a mask (manual mask mode)
    undoStack:    [],          // [{ url, regions }]
    compare:      false,       // legacy flag (kept for compatibility; use viewMode)
    viewMode:     'result',    // 'result' (replaced image) | 'original' (source image)
    previewDirty: false,       // true after the user edits style/text since the last apply
    busy:         false,
    addMode:      false,       // waiting for the user to drag a new text box
    _inited:      false,
    _analyzing:   new Set(),   // region ids currently being analyzed
  };

  const DEFAULT_STYLE = {
    font_family:    '',
    color:          '#000000',
    font_size:      48,
    weight:         400,
    italic:         false,
    underline:      false,
    strikethrough:  false,
    letter_spacing: 0,
    line_height:    1.2,
    rotation:       0,
    stroke_width:   0,
    stroke_color:   '#ffffff',
    shadow_enabled: false,
    shadow_x:       2,
    shadow_y:       2,
    shadow_blur:    2,
    shadow_color:   '#000000',
    align:          'left',
    opacity:        1.0,
    x:              0,
    y:              0,
    actual_core_h:  0,     // original ink core height (px), 0 = unknown
    orig_solid_frac: 0,    // original ink solid-pixel ratio (softness)
    squeeze:        1,     // horizontal condensing factor used for preview
    cell_width:     0,     // fixed per-char advance (px), 0 = proportional
  };

  // CJK detection (mirrors TextOverlay._is_cjk_char) — height-first fitting is
  // only applied to non-CJK text, since CJK glyphs are ~0.9em tall and their
  // column-height metric is dominated by multi-stroke characters.
  function _hasCjk(s) {
    return /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]/.test(String(s || ''));
  }

  // ── Small helpers ────────────────────────────────────────
  function $(id) { return document.getElementById(id); }

  function _clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function _clampBox(b) {
    const x0 = _clamp(Math.round(Math.min(b[0], b[2])), 0, S.imageW - 1);
    const y0 = _clamp(Math.round(Math.min(b[1], b[3])), 0, S.imageH - 1);
    const x1 = _clamp(Math.round(Math.max(b[0], b[2])), x0 + 2, S.imageW);
    const y1 = _clamp(Math.round(Math.max(b[1], b[3])), y0 + 2, S.imageH);
    return [x0, y0, x1, y1];
  }

  function _evId() {
    return 'reg_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  }

  function _normColor(c, fallback) {
    if (!c) return fallback || '#000000';
    let s = String(c).trim().toLowerCase();
    if (/^#[0-9a-f]{6}$/.test(s)) return s;
    if (/^#[0-9a-f]{3}$/.test(s)) {
      return '#' + s[1] + s[1] + s[2] + s[2] + s[3] + s[3];
    }
    const m = s.match(/^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
    if (m) {
      const toHex = n => _clamp(+n, 0, 255).toString(16).padStart(2, '0');
      return '#' + toHex(m[1]) + toHex(m[2]) + toHex(m[3]);
    }
    return fallback || '#000000';
  }

  // Sample dict (from backend font_sampler.sample) → flat UI style
  function styleFromSample(s) {
    const st = Object.assign({}, DEFAULT_STYLE);
    if (!s) return st;
    st.font_family    = s.best_family || '';
    st.color          = _normColor(s.color, '#000000');
    st.font_size      = _clamp(parseInt(s.font_size, 10) || 48, 6, 400);
    // Original ink's core glyph height (p90 column height, in image px).
    // Used by the auto-fit preview to mirror the backend's height-first
    // matching for narrow/high (condensed) Latin & digit text.
    st.actual_core_h  = +s.actual_core_h > 0 ? +s.actual_core_h : 0;
    // Edge softness of the original (scan/photo blur): solid-pixel ratio
    // in the ink mask, crisp digital art ≈ 0.45, scans ≈ 0.1–0.3.
    st.orig_solid_frac = +s.solid_frac > 0 ? +s.solid_frac : 0;
    // Half-width roman detection: original advances every glyph by ONE
    // fixed cell (SimSun / FangSong ASCII), so H/m must be condensed inside
    // the cell instead of squeezing the whole line.
    st.cell_width     = +s.cell_width > 0 ? +s.cell_width : 0;
    st.weight         = parseInt(s.weight, 10) || (s.bold ? 700 : 400);
    st.italic         = !!s.italic;
    st.underline      = !!s.underline;
    st.strikethrough  = !!s.strikethrough;
    st.letter_spacing = Number.isFinite(+s.letter_spacing) ? +s.letter_spacing : 0;
    st.line_height    = +s.line_height > 0 ? +s.line_height : 1.2;
    st.rotation       = Number.isFinite(+s.rotation) ? +s.rotation : 0;
    st.stroke_width   = _clamp(parseInt(s.stroke_width, 10) || 0, 0, 20);
    st.stroke_color   = _normColor(s.stroke_color, '#ffffff');
    const sh = s.shadow || {};
    st.shadow_enabled = !!sh.enabled;
    st.shadow_x       = Number.isFinite(+sh.offset_x) ? +sh.offset_x : 2;
    st.shadow_y       = Number.isFinite(+sh.offset_y) ? +sh.offset_y : 2;
    st.shadow_blur    = Number.isFinite(+sh.blur) ? +sh.blur : 2;
    st.shadow_color   = _normColor(sh.color, '#000000');
    return st;
  }

  // Flat UI style → payload for /api/replace-region (style overrides)
  function stylePayload(p) {
    const out = {
      font_family:    p.font_family || '',
      color:          p.color,
      font_size:      Math.round(p.font_size),
      weight:         parseInt(p.weight, 10) || 400,
      bold:           (parseInt(p.weight, 10) || 400) >= 600,
      italic:         !!p.italic,
      underline:      !!p.underline,
      strikethrough:  !!p.strikethrough,
      letter_spacing: +p.letter_spacing || 0,
      line_height:    +p.line_height || 1.2,
      rotation:       +p.rotation || 0,
      stroke_width:   Math.round(+p.stroke_width || 0),
      stroke_color:   p.stroke_color || '#ffffff',
      align:          p.align || 'left',
      opacity:        +p.opacity || 1.0,
      actual_core_h:  +p.actual_core_h > 0 ? +p.actual_core_h : undefined,
      squeeze:        +p.squeeze > 0 ? +p.squeeze : undefined,
      cell_width:     +p.cell_width > 0 ? +p.cell_width : undefined,
      orig_solid_frac: +p.orig_solid_frac > 0 ? +p.orig_solid_frac : undefined,
      shadow: {
        enabled:  !!p.shadow_enabled,
        offset_x: +p.shadow_x || 0,
        offset_y: +p.shadow_y || 0,
        blur:     +p.shadow_blur || 0,
        color:    p.shadow_color || '#000000',
      },
    };
    return out;
  }

  // ── HTML escaping (for any user / OCR text injected) ─────
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  // ═════════════════════════════════════════════════════════
  //  Mode switching (left rail)
  // ═════════════════════════════════════════════════════════
  function setMode(mode) {
    WS.mode = mode;
    document.querySelectorAll('.rail-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.tool === mode);
    });

    const replacePane = $('wsReplacePane');
    const maskPane    = $('panelMask');
    const batchPane   = $('panelBatch');
    const frPane      = $('panelFindReplace');

    [replacePane, maskPane, batchPane, frPane].forEach(el => el && el.classList.add('hidden'));

    const show = (el) => { if (el) el.classList.remove('hidden'); };

    if (mode === 'replace') {
      show(replacePane);
      if (cvMask) cvMask.style.pointerEvents = 'none';
      if (cvText) cvText.style.pointerEvents = 'none';
      _hideOverlays(false);
      _syncOverlayTags();
      S.currentStep = 1;
      _refreshList();
    } else if (mode === 'mask') {
      show(maskPane);
      if (S.sessionId) {
        S.currentStep = 2;
        clearMask();
        cvMask.style.pointerEvents = 'auto';
        cvMask.style.cursor = 'crosshair';
        if (cvText) cvText.style.pointerEvents = 'none';
        _hideOverlays(true);
      }
    } else if (mode === 'batch') {
      show(batchPane);
      if (cvMask) cvMask.style.pointerEvents = 'none';
      if (typeof initBatchPanel === 'function') initBatchPanel();
    } else if (mode === 'findreplace') {
      show(frPane);
      if (cvMask) cvMask.style.pointerEvents = 'none';
      if (typeof _initFindReplacePanel === 'function') _initFindReplacePanel();
    }
  }

  function _hideOverlays(hide) {
    WS.overlayEls.forEach(el => { el.style.display = hide ? 'none' : ''; });
  }

  // ═════════════════════════════════════════════════════════
  //  Auto-detect → left list + clickable boxes
  // ═════════════════════════════════════════════════════════
  async function detectText() {
    if (!S.sessionId) { toast(t('msg.upload_first'), 'error'); return; }
    const btn = $('btnDetect');
    const lbl = $('detectBtnLabel');
    if (btn) {
      btn.disabled = true;
      if (lbl) lbl.textContent = t('ws.detecting');
    }
    // Spinner + "正在识别中…" while OCR runs: opening an image kicks off
    // detection automatically and OCR takes several seconds, so without a
    // busy indicator the canvas just sits there looking frozen.
    showLoading(t('ws.recognizing'));
    try {
      const r = await fetch('/api/auto-detect', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify({ session_id: S.sessionId, use_groq: false }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || t('msg.detect_failed'));

      AD.boxes = d.boxes || [];
      AD.ocr   = d.ocr   || [];
      AD.maskUrl = d.mask_url;
      AD.lastDetect = { total: AD.boxes.length, method: d.method };

      WS.regions = AD.boxes.map((b, i) => ({
        id:        _evId(),
        box:       b.slice(),
        ocr:       AD.ocr[i] || '',
        sample:    null,
        sampleUrl: null,
        hasSample: false,
        status:    'idle',
        applied:   null,
      }));
      WS.selectedId = null;
      // Hide before selecting the first region: analyzeRegion shows its own
      // "正在分析字体样式…" overlay and must not be cancelled by ours.
      hideLoading();

      if (!WS.regions.length) {
        toast(t('msg.no_text_detected'), 'warn');
        _refreshList();
        _clearOverlays();
        return;
      }
      _drawOverlays();
      _refreshList();

      // Analyze the first region so the property panel is useful at once.
      selectRegion(WS.regions[0].id);
      toast(t('msg.detect_ok', { n: WS.regions.length }), 'success');
    } catch (err) {
      hideLoading();
      toast(err.message, 'error');
    } finally {
      if (btn) {
        btn.disabled = false;
        if (lbl) lbl.textContent = t('ws.detect');
      }
    }
  }

  function _listMeta(rg) {
    if (rg && rg.sample) {
      const fam = String(rg.sample.best_family || '').trim();
      const fs = Math.round(+rg.sample.font_size || 0);
      if (fam && fs) return fam + ' · ' + fs + 'px';
      if (fam) return fam;
      if (fs) return fs + 'px';
    }
    if (rg && rg.isNew) return t('ws.new_text_box');
    if (rg && WS._analyzing && WS._analyzing.has(rg.id)) return t('ws.analyzing');
    return '';
  }

  function _refreshList() {
    const el = $('wsTextList');
    if (!el) return;
    const cnt = $('wsTextCount');
    if (cnt) cnt.textContent = String(S.sessionId ? WS.regions.length : 0);
    const addBtn = $('btnAddTextBox2');
    if (addBtn) addBtn.disabled = !S.sessionId;

    if (!S.sessionId) {
      el.innerHTML = `<div class="ws-text-empty">
          <div class="empty-ill"><svg class="ic"><use href="#i-image"/></svg></div>
          <h4>${esc(t('ws.empty_title'))}</h4>
          <p>${esc(t('ws.empty_desc'))}</p>
        </div>`;
      return;
    }
    if (!WS.regions.length) {
      el.innerHTML = `<div class="ws-text-empty"><p>${esc(t('ws.no_texts'))}</p></div>`;
      return;
    }
    el.innerHTML = WS.regions.map((rg, i) => {
      const label = (rg.ocr || '').trim() ||
        (rg.isNew ? t('ws.new_text_box') : t('ws.region_n', { n: i + 1 }));
      const done = rg.status === 'applied';
      const meta = _listMeta(rg);
      const state = done
        ? `<span class="txt-state"><svg class="ic"><use href="#i-check"/></svg>${esc(t('ws.applied'))}</span>`
        : '';
      return `<div class="txt-item${rg.id === WS.selectedId ? ' active' : ''}${done ? ' done' : ''}"
                   data-id="${rg.id}" onclick="selectRegion('${rg.id}')"
                   title="${esc(label)}">
                <span class="txt-item-text">${esc(label)}</span>
                <span class="txt-item-meta"><span class="txt-meta-left">${esc(meta)}</span>${state}</span>
              </div>`;
    }).join('');

    // Keep the selected row visible; don't jump if it is already on screen.
    const scroller = $('wsListScroll');
    const active = el.querySelector ? el.querySelector('.txt-item.active') : null;
    if (scroller && active && typeof active.offsetTop === 'number') {
      const rowH = active.offsetHeight || 58;
      const viewH = scroller.clientHeight || 0;
      const top = active.offsetTop;
      const visible = viewH && top >= scroller.scrollTop + 12 &&
        (top + rowH) <= scroller.scrollTop + viewH - 12;
      if (!visible) scroller.scrollTop = Math.max(0, top - 4 * rowH);
    }
  }

  function _clearOverlays() {
    WS.overlayEls.forEach(el => el.remove());
    WS.overlayEls.clear();
  }

  function _tagHtml(rg) {
    const orig = WS.viewMode === 'original';
    const applied = !!(rg && rg.status === 'applied' && !orig);
    const label = orig ? t('ws.tag_original')
      : applied ? t('ws.tag_replaced')
      : (rg && rg.pending) ? t('ws.tag_pending')
      : (rg && rg.isNew) ? t('ws.tag_new')
      : t('ws.tag_preview');
    const check = applied ? '<svg class="ic"><use href="#i-check"/></svg>' : '';
    return check + esc(label);
  }

  function _syncOverlayTags() {
    WS.overlayEls.forEach((el, id) => {
      const rg = WS.regions.find(r => r.id === id);
      const tag = el.querySelector ? el.querySelector('.bbox-tag') : null;
      if (tag && rg) tag.innerHTML = _tagHtml(rg);
    });
  }

  function _drawOverlays() {
    _clearOverlays();
    const stack = $('canvasStack');
    if (!stack) return;

    WS.regions.forEach((rg, i) => {
      const [x0, y0, x1, y1] = rg.box;
      const el = document.createElement('div');
      el.className = 'bbox-overlay' + (rg.id === WS.selectedId ? ' selected' : '');
      el.dataset.id = rg.id;
      el.style.left   = (x0 * S.scale) + 'px';
      el.style.top    = (y0 * S.scale) + 'px';
      el.style.width  = Math.max(4, (x1 - x0) * S.scale) + 'px';
      el.style.height = Math.max(4, (y1 - y0) * S.scale) + 'px';

      const ocr = (rg.ocr || '').trim();
      const lbl = document.createElement('div');
      lbl.className = 'bbox-label';
      lbl.textContent = ocr
        ? (ocr.length > 26 ? ocr.slice(0, 26) + '…' : ocr)
        : t('ws.region_n', { n: i + 1 });
      el.appendChild(lbl);

      // Status tag + corner handles are only visible for the selected box
      // (see style.css); other boxes stay transparent until hovered.
      const tag = document.createElement('div');
      tag.className = 'bbox-tag';
      tag.innerHTML = _tagHtml(rg);
      el.appendChild(tag);
      ['tl', 'tr', 'bl', 'br'].forEach(pos => {
        const h = document.createElement('span');
        h.className = 'bbox-handle ' + pos;
        el.appendChild(h);
      });

      el.addEventListener('click', ev => {
        ev.stopPropagation();
        selectRegion(rg.id);
      });
      stack.appendChild(el);
      WS.overlayEls.set(rg.id, el);
    });
    _hideOverlays(WS.mode !== 'replace');
  }

  // Keep boxes aligned when zooming
  function syncOverlayPositions() {
    WS.overlayEls.forEach((el, id) => {
      const rg = WS.regions.find(r => r.id === id);
      if (!rg) return;
      const [x0, y0, x1, y1] = rg.box;
      el.style.left   = (x0 * S.scale) + 'px';
      el.style.top    = (y0 * S.scale) + 'px';
      el.style.width  = Math.max(4, (x1 - x0) * S.scale) + 'px';
      el.style.height = Math.max(4, (y1 - y0) * S.scale) + 'px';
    });
  }

  // The replacement text shown for a region is always that region's own text:
  // the confirmed replacement if it was already applied, otherwise its OCR
  // text.  Switching selection must never carry the previous region's
  // replacement over to the newly selected region.
  function _regionReplaceText(rg) {
    if (!rg) return '';
    if (rg.status === 'applied' && typeof rg.replacedText === 'string' && rg.replacedText !== '') {
      return rg.replacedText;
    }
    return (rg.ocr || '').trim();
  }

  // ── Selection + analysis ─────────────────────────────────
  async function selectRegion(id) {
    const rg = WS.regions.find(r => r.id === id);
    if (!rg) return;
    const prevId = WS.selectedId;
    // Keep whichever view the user is in: in the "original" view the live
    // preview is overlaid on the original text so the replacement can be
    // aligned against it; in the "result" view it sits over the result.
    WS.previewDirty = false;
    WS.selectedId = id;

    WS.overlayEls.forEach((el, k) => el.classList.toggle('selected', k === id));
    _refreshList();

    // Reset per-region editing state: keep the applied style if any.
    WS.props = rg.hasSample
      ? Object.assign({}, styleFromSample(rg.sample || {}),
                      rg.applied ? _styleFromApplied(rg.applied) : {})
      : styleFromSample(rg.sample);
    // Restore the manual position actually used by the last Apply, else the
    // box origin (auto-fit positions inside the box anyway).
    WS.props.x = (rg.applied && rg.applied.x !== undefined) ? +rg.applied.x : rg.box[0];
    WS.props.y = (rg.applied && rg.applied.y !== undefined) ? +rg.applied.y : rg.box[1];

    // Each region owns its replacement text and its auto-fit switch: switching
    // to another region starts from that region's own values, never from the
    // region that was just replaced.
    if (prevId !== id) {
      const txt = $('propText');
      if (txt) {
        delete txt.dataset.touched;
        txt.value = _regionReplaceText(rg);
      }
      const chkFit = $('chkAutoFit');
      if (chkFit) chkFit.checked = !(rg.status === 'applied' && rg.appliedAutoFit === false);
    }

    showPropEditor(rg);
    renderPreview();

    if (!rg.hasSample && !WS._analyzing.has(id)) {
      await analyzeRegion(rg);
    }
  }

  function _styleFromApplied(a) {
    const st = {};
    if (!a) return st;
    if (a.font_family) st.font_family = a.font_family;
    if (a.color) st.color = _normColor(a.color, '#000000');
    if (a.font_size) st.font_size = a.font_size;
    if (a.weight) st.weight = a.weight;
    if (a.actual_core_h) st.actual_core_h = +a.actual_core_h;
    if (a.solid_frac) st.orig_solid_frac = +a.solid_frac;
    if (a.cell_width) st.cell_width = +a.cell_width;
    if (a.italic !== undefined) st.italic = !!a.italic;
    if (a.underline !== undefined) st.underline = !!a.underline;
    if (a.strikethrough !== undefined) st.strikethrough = !!a.strikethrough;
    if (a.letter_spacing !== undefined) st.letter_spacing = a.letter_spacing;
    if (a.line_height !== undefined) st.line_height = a.line_height;
    if (a.rotation !== undefined) st.rotation = a.rotation;
    if (a.stroke_width !== undefined) st.stroke_width = a.stroke_width;
    if (a.stroke_color) st.stroke_color = _normColor(a.stroke_color, '#ffffff');
    if (a.shadow) {
      st.shadow_enabled = !!a.shadow.enabled;
      st.shadow_x = a.shadow.offset_x;
      st.shadow_y = a.shadow.offset_y;
      st.shadow_blur = a.shadow.blur;
      st.shadow_color = a.shadow.color;
    }
    if (a.x !== undefined && a.x !== null) st.x = +a.x;
    if (a.y !== undefined && a.y !== null) st.y = +a.y;
    return st;
  }

  async function analyzeRegion(rg) {
    if (!rg || !S.sessionId) return;
    WS._analyzing.add(rg.id);
    try {
      const r = await fetch('/api/analyze-text', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify({
          session_id: S.sessionId,
          box:        rg.box,
          ocr:        [rg.ocr || ''],
        }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || t('msg.detect_failed'));
      const info = (d.results && d.results[0]) || null;
      if (info) {
        rg.sample    = info;
        rg.sampleUrl = info.sample_url || null;
        rg.hasSample = true;
        _refreshList();   // show the detected font · size under the row
        if (!rg.ocr && info.ocr_text) {
          rg.ocr = info.ocr_text;
          _refreshList();
          const ov = WS.overlayEls.get(rg.id);
          const lbl = ov && ov.querySelector ? ov.querySelector('.bbox-label') : null;
          if (lbl) lbl.textContent = rg.ocr.slice(0, 26);
        }
      }
      if (WS.selectedId === rg.id) {
        WS.props = Object.assign({}, styleFromSample(rg.sample));
        WS.props.x = rg.box[0];
        WS.props.y = rg.box[1];
        showPropEditor(rg);
        renderPreview();
      } else {
        renderPreview();
      }
    } catch (err) {
      console.warn('analyzeRegion failed', err);
      if (WS.selectedId === rg.id) {
        WS.props = Object.assign({}, DEFAULT_STYLE);
        WS.props.x = rg.box[0];
        WS.props.y = rg.box[1];
        showPropEditor(rg);
        renderPreview();
      }
    } finally {
      WS._analyzing.delete(rg.id);
    }
  }

  async function redetectSelected() {
    const rg = WS.regions.find(r => r.id === WS.selectedId);
    if (!rg) { toast(t('ws.select_first'), 'error'); return; }
    // Force re-analysis with the current box and OCR hint.
    rg.hasSample = false;
    rg.sample = null;
    showLoading(t('ws.analyzing'));
    try {
      await analyzeRegion(rg);
      toast(t('ws.analyzed'), 'success');
    } finally {
      hideLoading();
    }
  }

  // ═════════════════════════════════════════════════════════
  //  Property panel
  // ═════════════════════════════════════════════════════════
  function showPropEditor(rg) {
    const empty = $('propEmpty');
    const ed    = $('propEditor');
    const mode  = $('propMode');
    if (!ed) return;
    if (empty) empty.classList.add('hidden');
    ed.classList.remove('hidden');
    if (mode) {
      mode.textContent = rg && rg.isNew ? t('ws.mode.add') : t('ws.mode.replace');
    }

    if (rg) {
      const orig = $('propOriginal');
      if (orig) orig.textContent = (rg.ocr || '').trim() || '—';
      const txt = $('propText');
      if (txt && !txt.dataset.touched) {
        // Default to this region's own replacement text (confirmed text when
        // already applied, otherwise its OCR text) so the user can edit it.
        txt.value = _regionReplaceText(rg);
      }
    }
    syncPropsToUI();
  }

  function showPropEmpty() {
    const empty = $('propEmpty');
    const ed    = $('propEditor');
    if (empty) empty.classList.remove('hidden');
    if (ed) ed.classList.add('hidden');
    const cur = $('textCursor');
    if (cur) cur.classList.add('hidden');
    WS.previewDirty = false;
    if (ctxText && cvText) ctxText.clearRect(0, 0, cvText.width, cvText.height);
    if (cvText && !WS.addMode) cvText.classList.add('hidden');
  }

  function syncPropsToUI() {
    const p = WS.props || DEFAULT_STYLE;
    const setVal = (id, v) => { const e = $(id); if (e) e.value = v; };
    const setTxt = (id, v) => { const e = $(id); if (e) e.textContent = v; };

    setVal('propColor',      p.color);
    setTxt('propColorHex',   p.color);
    setVal('propFontSize',   Math.round(p.font_size));
    setTxt('propFontSizeVal', Math.round(p.font_size) + 'px');
    setVal('propSpacing',    Math.round(p.letter_spacing));
    setTxt('propSpacingVal', Math.round(p.letter_spacing) + 'px');
    setVal('propLineHeight', (+p.line_height).toFixed(2));
    setTxt('propLineHeightVal', (+p.line_height).toFixed(2));
    setVal('propOpacity',    Math.round((+p.opacity || 1) * 100));
    setTxt('propOpacityVal', Math.round((+p.opacity || 1) * 100) + '%');
    setVal('propRotation',   Math.round(p.rotation || 0));
    setTxt('propRotationVal', Math.round(p.rotation || 0) + '°');
    setVal('propStrokeWidth', Math.round(p.stroke_width || 0));
    setTxt('propStrokeVal', Math.round(p.stroke_width || 0) + 'px');
    setVal('propStrokeColor', p.stroke_color || '#ffffff');
    setVal('propShadowX', p.shadow_x);
    setVal('propShadowY', p.shadow_y);
    setVal('propShadowBlur', p.shadow_blur);
    setVal('propShadowColor', p.shadow_color || '#000000');
    setVal('propX', Math.round(p.x));
    setVal('propY', Math.round(p.y));

    const chk = $('propShadowEnabled');
    if (chk) chk.checked = !!p.shadow_enabled;
    const sopts = $('propShadowOpts');
    if (sopts) sopts.classList.toggle('hidden', !p.shadow_enabled);

    // weight (range slider + legacy segmented buttons if present)
    const w = parseInt(p.weight, 10) || 400;
    setTxt('propWeightVal', String(w));
    setVal('propWeight', w);
    document.querySelectorAll('#weightRow .seg-mini').forEach(b => {
      b.classList.toggle('active', Math.abs((+b.dataset.w) - w) <= 50);
    });

    // colour swatches + slider fills (mockup: pink filled track)
    const sw = $('propColorSwatch');   if (sw) sw.style.background = p.color || '#000000';
    const sw2 = $('propStrokeSwatch'); if (sw2) sw2.style.background = p.stroke_color || '#ffffff';
    const sw3 = $('propShadowSwatch'); if (sw3) sw3.style.background = p.shadow_color || '#000000';
    ['propFontSize', 'propWeight', 'propSpacing', 'propLineHeight', 'propOpacity', 'propStrokeWidth']
      .forEach(id => _setRangeFill($(id)));

    // format buttons
    _toggleCls('fmtBold', w >= 600);
    _toggleCls('fmtItalic', !!p.italic);
    _toggleCls('fmtUnderline', !!p.underline);
    _toggleCls('fmtStrike', !!p.strikethrough);
    _toggleCls('fmtAlignL', p.align === 'left' || !p.align);
    _toggleCls('fmtAlignC', p.align === 'center');
    _toggleCls('fmtAlignR', p.align === 'right');

    // font select
    const sel = $('fontFamily');
    if (sel) {
      if (!WS.fonts) {
        sel.innerHTML = '<option value="">' + esc(t('font.default')) + '</option>';
      }
      let found = false;
      for (const opt of sel.options) {
        if (opt.value === p.font_family) { found = true; break; }
      }
      if (!found && p.font_family) {
        const o = document.createElement('option');
        o.value = o.textContent = p.font_family;
        sel.appendChild(o);
      }
      sel.value = p.font_family || '';
    }

    // detected font matches — "相似字体" candidate cards with a rendered
    // preview of the replacement text (click to apply that family)
    const matchesEl = $('propMatches');
    const rg = WS.regions.find(r => r.id === WS.selectedId);
    if (matchesEl) {
      const ms = (rg && rg.sample && rg.sample.matches) || [];
      if (!ms.length) {
        matchesEl.innerHTML = `<span class="prop-mono">${esc(t('prop.no_matches'))}</span>`;
      } else {
        const txtEl = $('propText');
        const prevTxt = ((txtEl && txtEl.value) || (rg && rg.ocr) || 'Aa')
          .trim().slice(0, 24) || 'Aa';
        matchesEl.innerHTML = ms.map((m) => {
          const url = '/api/font-preview?family=' + encodeURIComponent(m.family) +
            '&text=' + encodeURIComponent(prevTxt) +
            '&size=48&color=' + encodeURIComponent('#1f2330');
          return `<button class="match-card${p.font_family === m.family ? ' active' : ''}"
                   onclick="chooseMatchFont('${esc(m.family).replace(/'/g, "\\'")}')"
                   title="${esc(m.family)} ${Math.round((m.score || 0) * 100)}%">
             <img class="match-preview" src="${url}" alt="" loading="lazy">
             <span class="match-meta">
               <span class="match-name">${esc(m.family)}</span>
               <span class="match-score">${Math.round((m.score || 0) * 100)}%</span>
             </span>
           </button>`;
        }).join('');
      }
    }

    // state chips
    const chips = $('propStateChips');
    if (chips) chips.innerHTML = _renderStateChips(rg && rg.sample);
  }

  function _toggleCls(id, on) {
    const e = $(id);
    if (e) e.classList.toggle('active', !!on);
  }

  function _setRangeFill(el) {
    if (!el) return;
    const min = +el.min, max = +el.max, v = +el.value;
    if (!(max > min) || !Number.isFinite(v)) return;
    const pct = Math.max(0, Math.min(100, (v - min) / (max - min) * 100));
    el.style.setProperty('--p', pct.toFixed(1) + '%');
  }

  function _renderStateChips(s) {
    if (!s) {
      return `<span class="state-chip">${esc(t('prop.no_matches'))}</span>`;
    }
    const chips = [];
    const add = (label, on) => chips.push(
      `<span class="state-chip${on ? ' on' : ''}">${esc(label)}</span>`);
    if (s.best_family) add(s.best_family, true);
    if (s.font_size) add(Math.round(s.font_size) + 'px', true);
    if (s.weight) add(t('state.weight', { v: s.weight }), (s.weight || 400) >= 600);
    if (s.italic) add(t('state.italic'), true);
    if (s.underline) add(t('state.underline'), true);
    if (s.strikethrough) add(t('state.strike'), true);
    if (Math.abs(s.rotation || 0) >= 0.5) add(t('state.rotation', { v: s.rotation }), true);
    if (Math.abs(s.letter_spacing || 0) >= 0.5) add(t('state.tracking', { v: s.letter_spacing }), true);
    if (s.line_height && Math.abs((s.line_height || 1.2) - 1.2) >= 0.08)
      add(t('state.line_height', { v: (+s.line_height).toFixed(2) }), true);
    if ((s.stroke_width || 0) > 0) add(t('state.stroke', { v: s.stroke_width }), true);
    if (s.shadow && s.shadow.enabled) add(t('state.shadow'), true);
    add(s.is_serif ? t('state.serif') : t('state.sans'), true);
    if (s.color) add(s.color, true);
    return chips.join('');
  }

  // ── Property mutation ────────────────────────────────────
  // Manual size / position edits must visibly win over auto-fit: turn the
  // "自动适配位置与字号" switch off so the live preview (and the next Apply)
  // uses the values the user just picked instead of the fitted ones.
  function _manualOverrideAutoFit() {
    const chk = $('chkAutoFit');
    if (!chk || !chk.checked) return;
    chk.checked = false;
    toast(t('ws.autofit_off'), '');
  }

  function onAutoFitChange() {
    WS.previewDirty = true;
    renderPreview();
  }

  function onPropInput(field, value) {
    if (!WS.props) WS.props = Object.assign({}, DEFAULT_STYLE);
    // Edits stay in the current view and refresh the live preview at once.
    WS.previewDirty = true;
    const p = WS.props;
    switch (field) {
      case 'text': {
        const txt = $('propText');
        if (txt) txt.dataset.touched = '1';
        break;
      }
      case 'font_family':    p.font_family = value || ''; break;
      case 'color':          p.color = _normColor(value, '#000000'); break;
      case 'font_size':      p.font_size = _clamp(+value || 48, 6, 400);
                             _manualOverrideAutoFit(); break;
      case 'weight':         p.weight = +value || 400; break;
      case 'letter_spacing': p.letter_spacing = +value || 0; break;
      case 'line_height':    p.line_height = _clamp(+value || 1.2, 0.5, 3.5); break;
      case 'opacity':        p.opacity = _clamp(+value || 1, 0.05, 1); break;
      case 'rotation':       p.rotation = +value || 0; break;
      case 'stroke_width':   p.stroke_width = _clamp(+value || 0, 0, 20); break;
      case 'stroke_color':   p.stroke_color = _normColor(value, '#ffffff'); break;
      case 'shadow_enabled': p.shadow_enabled = !!value; break;
      case 'shadow_x':       p.shadow_x = +value || 0; break;
      case 'shadow_y':       p.shadow_y = +value || 0; break;
      case 'shadow_blur':    p.shadow_blur = _clamp(+value || 0, 0, 30); break;
      case 'shadow_color':   p.shadow_color = _normColor(value, '#000000'); break;
      case 'x':              p.x = +value || 0; _manualOverrideAutoFit(); break;
      case 'y':              p.y = +value || 0; _manualOverrideAutoFit(); break;
      case 'align':          p.align = value || 'left'; break;
      default: break;
    }
    syncPropsToUI();
    renderPreview();
    void field;
  }

  function setWeight(w) {
    if (!WS.props) return;
    WS.previewDirty = true;
    WS.props.weight = +w;
    // keep italic etc. untouched
    syncPropsToUI();
    renderPreview();
  }

  function toggleFmt(which) {
    if (!WS.props) return;
    WS.previewDirty = true;
    if (which === 'bold') {
      WS.props.weight = (parseInt(WS.props.weight, 10) || 400) >= 600 ? 400 : 700;
    } else {
      WS.props[which] = !WS.props[which];
    }
    syncPropsToUI();
    renderPreview();
  }

  function setAlign(a) {
    if (!WS.props) return;
    WS.previewDirty = true;
    WS.props.align = a;
    syncPropsToUI();
    renderPreview();
  }

  function chooseMatchFont(family) {
    if (!WS.props) return;
    WS.previewDirty = true;
    WS.props.font_family = family;
    syncPropsToUI();
    renderPreview();
  }

  function saveModelPref() {
    const sel = $('propModel');
    if (!sel) return;
    try { localStorage.setItem('ite_model', sel.value); } catch (_) { /* ignore */ }
  }

  // ── Font list + search ───────────────────────────────────
  async function loadFontOptions() {
    if (WS.fonts) return;
    try {
      const r = await fetch('/api/fonts');
      const d = await r.json();
      WS.fonts = (d.fonts || []).map(f => String(f));
    } catch (_) {
      WS.fonts = [];
    }
    _renderFontOptions('');
    _loadBundledFonts();
  }

  // Register fonts bundled with the backend (app/fonts, e.g. Zen Old Mincho)
  // in the browser so the canvas preview matches the server render.
  async function _loadBundledFonts() {
    if (typeof FontFace === 'undefined' || !document.fonts ||
        typeof document.fonts.add !== 'function') return;
    try {
      const r = await fetch('/api/fonts/bundled');
      const d = await r.json();
      let added = 0;
      for (const f of (d.fonts || [])) {
        try {
          const ff = new FontFace(f.name, `url("${f.url}")`);
          await ff.load();
          document.fonts.add(ff);
          added++;
        } catch (_) { /* browser cannot decode this face: preview falls back */ }
      }
      if (added) renderPreview();
    } catch (_) { /* older backend / offline: preview falls back to system faces */ }
  }

  function _renderFontOptions(filter) {
    const sel = $('fontFamily');
    if (!sel) return;
    const q = (filter || '').trim().toLowerCase();
    const fonts = (WS.fonts || []).filter(f => !q || f.toLowerCase().includes(q));
    const cur = WS.props ? WS.props.font_family : '';
    sel.innerHTML = `<option value="">${esc(t('font.default'))}</option>` +
      fonts.map(f => `<option value="${esc(f)}"${f === cur ? ' selected' : ''}>${esc(f)}</option>`).join('');
    if (cur && !fonts.includes(cur)) {
      const o = document.createElement('option');
      o.value = o.textContent = cur;
      o.selected = true;
      sel.appendChild(o);
    }
  }

  function filterFontOptions() {
    const inp = $('fontSearch');
    _renderFontOptions(inp ? inp.value : '');
  }

  // ═════════════════════════════════════════════════════════
  //  Live preview on cvText (scaled to display)
  // ═════════════════════════════════════════════════════════
  function renderPreview() {
    if (!cvText || !ctxText || !S.sessionId) return;
    const p = WS.props;
    const txtEl = $('propText');
    const text = txtEl ? txtEl.value : '';
    const rg = WS.regions.find(r => r.id === WS.selectedId);
    ctxText.clearRect(0, 0, cvText.width, cvText.height);

    // The live preview is drawn on top of whatever cvBase shows:
    //   · "result" view   → the replaced / current stage image
    //   · "original" view → the original image, so the replacement text is
    //     overlaid on the original text for comparison and alignment
    // In the result view an already-applied region is baked into the base
    // bitmap; drawing an identical preview over it would double the glyph
    // edges, so there we only draw once the user edits something.
    const baked = !!(rg && rg.status === 'applied' && rg.applied);
    const editable = !!p && !!text && (!!rg || WS.addMode);
    const wantPreview = editable && (
      WS.viewMode === 'original' || WS.addMode || !baked || WS.previewDirty
    );
    if (!wantPreview) {
      const cur0 = $('textCursor');
      if (cur0) cur0.classList.add('hidden');
      // Keep the layer around while the user drags a new text box.
      if (!WS.addMode) cvText.classList.add('hidden');
      return;
    }
    // Make the preview layer visible (the template ships it hidden and it
    // used to be un-hidden only when adding a new text box).
    cvText.classList.remove('hidden');

    const sc = S.scale;
    const fs = Math.max(4, p.font_size * sc);
    const chk = $('chkAutoFit');
    const autoFit = chk ? chk.checked : true;

    // Determine draw origin.  The box is only used in auto-fit mode: with
    // auto-fit off the backend has no box_width either, so alignment is
    // relative to the widest line instead (see alignW below).
    let boxW = null, boxH = null;
    if (rg && rg.box && autoFit) {
      boxW = (rg.box[2] - rg.box[0]) * sc;
      boxH = (rg.box[3] - rg.box[1]) * sc;
    }

    ctxText.save();
    ctxText.globalAlpha = _clamp(p.opacity || 1, 0, 1);
    const weight = parseInt(p.weight, 10) || 400;
    const style  = p.italic ? 'italic ' : '';
    const weightCss = weight >= 600 ? '700' : (weight <= 300 ? '300' : '400');
    // Font stack: requested family first, then CJK-capable faces (mostly
    // HarmonyOS sans / PingFang / Songti / STHeiti) so Chinese never falls
    // back to a tofu box when the chosen family lacks CJK glyphs.
    const CJK_STACK = '"Songti SC", "Songti", "STSong", "Hiragino Sans GB", "PingFang SC", "Heiti SC", "STHeiti", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif';
    const fontStack = (fam) => (fam
      ? `"${fam}", ${CJK_STACK}`
      : CJK_STACK);
    ctxText.font = `${style}${weightCss} ${fs}px ${fontStack(p.font_family)}`;
    // Draw on the alphabetic baseline: the ink metrics returned by
    // measureText (actualBoundingBox*) are defined against this baseline, so
    // the preview can be placed by its INK box exactly like the backend
    // renderer (text_overlay ink_bbox) instead of guessing from em boxes.
    ctxText.textBaseline = 'alphabetic';
    ctxText.textAlign = 'left';
    ctxText.lineJoin = 'round';

    const lines = String(text).split('\n');
    const lineH = fs * (+p.line_height || 1.2);
    const spacing = (+p.letter_spacing || 0) * sc;

    // measure helper (tracking aware)
    const measure = (ln) => {
      if (!spacing) return ctxText.measureText(ln).width;
      let w = 0;
      for (const ch of ln) w += ctxText.measureText(ch).width + spacing;
      return Math.max(0, w - spacing);
    };
    let maxW = 0;
    for (const ln of lines) maxW = Math.max(maxW, measure(ln));
    let blockH = lineH * lines.length;

    // Auto-fit adjustment (mirrors _fit_size + height-first matching in
    // text_overlay.py)
    let effFs = fs;
    let squeeze = 1;
    if (autoFit && boxW && boxH && boxW > 4 && boxH > 4) {
      const scaleW = boxW * 0.95 / Math.max(1, maxW || 1);
      const scaleH = boxH * 0.95 / Math.max(1, blockH || 1);
      // Cap growth at 2% (mirrors add_text cap): OCR boxes carry padding, so
      // filling the whole box would render larger than the original text.
      const k = Math.min(scaleW, scaleH, 1.02);
      if (k < 0.995 || k > 1.005) {
        effFs = Math.max(4, fs * k);
        ctxText.font = `${style}${weightCss} ${effFs}px ${fontStack(p.font_family)}`;
        const fsRatio = effFs / fs;
        maxW *= fsRatio;
        blockH *= fsRatio;
      }

      // Height-first matching for narrow-high (condensed) Latin/digit text:
      // when the sampler reported the original core glyph height (px, image
      // space), grow the size until the rendered core height matches, then
      // recover the box width with a horizontal squeeze.  CJK is excluded.
      const coreH = +p.actual_core_h || 0;
      if (coreH > 4 && !_hasCjk(text) && scaleW < scaleH) {
        // width-fit ratio relative to the requested size
        const fitRatio = k < 0.995 ? Math.max(0.05, k) : 1;
        // rendered core height at the requested size, measured from the
        // actual font (cap/digit height ≈ ascent of "H0")
        ctxText.font = `${style}${weightCss} ${fs}px ${fontStack(p.font_family)}`;
        let baseCore = 0;
        try {
          const mt = ctxText.measureText('H0');
          baseCore = (mt.actualBoundingBoxAscent || 0) +
                     (mt.actualBoundingBoxDescent || 0);
        } catch (_) { baseCore = 0; }
        if (!(baseCore > 1)) baseCore = fs * 0.72;
        const wantCore = coreH * sc;
        let candFs = fs * (wantCore / baseCore);
        // never exceed the box height (0.95 margin) nor 3.5× the base size
        const maxByH = fs * (boxH * 0.95 /
          Math.max(1, fs * (+p.line_height || 1.2) * lines.length));
        candFs = Math.min(candFs, maxByH, fs * 3.5);
        const widthFitFs = fs * fitRatio;
        if (candFs > widthFitFs + 0.5) {
          const ratio = candFs / fs;
          const wAt = maxW * ratio;      // width at the candidate size
          const sq = (boxW * 0.98) / Math.max(1, wAt);
          if (sq >= 0.74) {
            effFs = Math.max(4, candFs);
            ctxText.font = `${style}${weightCss} ${effFs}px ${fontStack(p.font_family)}`;
            maxW = wAt;
            blockH = blockH * (effFs / Math.max(1, fs * fitRatio));
            squeeze = Math.min(1, sq);
          }
        }
      }
    }
    const lineHfinal = effFs * (+p.line_height || 1.2);
    const spacingFinal = spacing * (effFs / Math.max(1, fs));

    // Fixed-advance grid mirror (text_overlay._draw_cell_line): when the
    // original line used half-width roman glyphs, lay characters out on a
    // fixed cell grid (px, scaled to canvas) and condense ONLY over-wide
    // glyphs inside their cell — digits stay un-squeezed.
    let cellPx = 0;
    if (autoFit && !_hasCjk(text) && lines.length === 1 && (+p.cell_width > 4)) {
      cellPx = (+p.cell_width) * sc;
    }
    if (cellPx > 0) squeeze = 1;

    // Width measured at the effective font size (and squeezed width).
    const measureFinal = (ln) => {
      if (!spacingFinal) return ctxText.measureText(ln).width;
      let w = 0;
      for (const ch of ln) w += ctxText.measureText(ch).width + spacingFinal;
      return Math.max(0, w - spacingFinal);
    };
    const lineW = (ln) => measureFinal(ln);   // un-squeezed canvas width

    // Ink metrics of the whole block at the final font size, relative to the
    // draw origin on the alphabetic baseline (top/bottom are negative/positive
    // offsets from the baseline).  Mirrors the backend's layer.getbbox() used
    // for ink alignment — the old code centred the 1.2em em-block in the box,
    // which left the preview a few px up-left of the original glyphs.
    const inkMetrics = () => {
      let left = 0, right = 0, top = 0, bottom = 0;
      lines.forEach((ln, i) => {
        if (!ln) return;
        const yoff = i * lineHfinal;
        if (cellPx > 0) {
          let asc = 0, desc = 0;
          for (const ch of ln) {
            const cm = ctxText.measureText(ch);
            asc = Math.max(asc, cm.actualBoundingBoxAscent || 0);
            desc = Math.max(desc, cm.actualBoundingBoxDescent || 0);
          }
          right = Math.max(right, ln.length * cellPx);
          top = Math.min(top, -asc + yoff);
          bottom = Math.max(bottom, desc + yoff);
          return;
        }
        if (spacingFinal) {
          let cx = 0, asc = 0, desc = 0, firstLeft = 0, first = true;
          for (const ch of ln) {
            const cm = ctxText.measureText(ch);
            const l = -(cm.actualBoundingBoxLeft || 0);
            const r = (cm.actualBoundingBoxRight || cm.width || 0);
            if (first) { firstLeft = l; first = false; }
            asc = Math.max(asc, cm.actualBoundingBoxAscent || 0);
            desc = Math.max(desc, cm.actualBoundingBoxDescent || 0);
            right = Math.max(right, cx + r);
            cx += cm.width + spacingFinal;
          }
          left = Math.min(left, firstLeft);
          top = Math.min(top, -asc + yoff);
          bottom = Math.max(bottom, desc + yoff);
          return;
        }
        const m = ctxText.measureText(ln);
        left = Math.min(left, -(m.actualBoundingBoxLeft || 0));
        right = Math.max(right, (m.actualBoundingBoxRight || m.width || 0));
        top = Math.min(top, -(m.actualBoundingBoxAscent || 0) + yoff);
        bottom = Math.max(bottom, (m.actualBoundingBoxDescent || 0) + yoff);
      });
      return { left, right, top, bottom, w: Math.max(1, right - left) };
    };
    const ink = inkMetrics();

    // Origin placement.  baseX = x of the text origin (left edge of the
    // glyph run), baseY = alphabetic baseline, both in canvas pixels.
    let baseX = (p.x || 0) * sc - ink.left;
    let baseY = (p.y || 0) * sc - ink.top;
    let inkAnchorX = baseX + ink.left;   // ink left edge, for squeezing
    if (rg && rg.box && autoFit) {
      // Mirror the backend's ink alignment (text_overlay ink_bbox): the
      // sampler's bbox is the original glyph extent; OCR boxes carry padding
      // (often 10–17 px on the left), so aligning the rendered INK box to it
      // puts the preview exactly on top of the original text.  Vertical is
      // always centred on the original ink centre.
      let ib = null;
      const sb = rg.sample && rg.sample.bbox;
      if (sb && sb.length === 4) {
        const bx0 = rg.box[0], by0 = rg.box[1], bx1 = rg.box[2], by1 = rg.box[3];
        const ix0 = +sb[0], iy0 = +sb[1], ix1 = +sb[2], iy1 = +sb[3];
        const bwBox = bx1 - bx0, bhBox = by1 - by0;
        if (ix1 > ix0 && iy1 > iy0
            && ix0 >= bx0 - 8 && ix0 <= bx0 + Math.max(4, 0.35 * bwBox)
            && iy0 >= by0 - 8 && iy0 <= by0 + Math.max(4, 0.35 * bhBox)
            && ix1 <= bx1 + 8 && iy1 <= by1 + 8) {
          ib = [ix0, iy0, ix1, iy1];
        }
      }
      if (ib) {
        if (p.align === 'center') {
          baseX = (ib[0] + ib[2]) / 2 * sc - (ink.left + ink.right) / 2;
        } else if (p.align === 'right') {
          baseX = ib[2] * sc - ink.right;
        } else {
          baseX = ib[0] * sc - ink.left;
        }
        baseY = (ib[1] + ib[3]) / 2 * sc - (ink.top + ink.bottom) / 2;
      } else {
        // No ink box: ink starts at the box left, centred vertically in box.
        baseX = rg.box[0] * sc - ink.left;
        baseY = (rg.box[1] + rg.box[3]) / 2 * sc - (ink.top + ink.bottom) / 2;
      }
      inkAnchorX = baseX + ink.left;
    } else if (rg && rg.box && !autoFit) {
      const px = Number.isFinite(+p.x) ? +p.x : rg.box[0];
      const py = Number.isFinite(+p.y) ? +p.y : rg.box[1];
      baseX = px * sc - ink.left;
      baseY = py * sc - ink.top;
      inkAnchorX = px * sc;
    }

    // Edge softening mirror (text_overlay.py edge_soften): scans have soft
    // ink edges (solid_frac 0.1–0.3), crisp digital art ≈ 0.45+.
    let softenPx = 0;
    {
      let softPx = 0;
      const sf = +p.orig_solid_frac || 0;
      if (sf > 0 && sf < 0.42) {
        softPx = Math.min(0.75, (0.42 - sf) / 0.27 * 0.75);
      }
      // Mirror app.py: fixed-advance (cell) rendering caps edge softening at
      // 0.35 px so condensed glyphs don't get smeared / over-inked.
      if (cellPx > 0) softPx = Math.min(softPx, 0.35);
      softenPx = softPx * Math.max(0.5, sc);
    }

    const drawTextPass = (color, sx, sy, isShadow) => {
      ctxText.fillStyle = color;
      const strokeW = (!isShadow && (p.stroke_width || 0) > 0) ? (p.stroke_width * sc * 2) : 0;
      if (strokeW > 0) {
        ctxText.strokeStyle = p.stroke_color || '#ffffff';
        ctxText.lineWidth = strokeW;
      }
      ctxText.save();
      if (softenPx > 0.05) ctxText.filter = `blur(${softenPx.toFixed(2)}px)`;
      if (squeeze < 0.999) {
        // Horizontal condensing around the ink's left edge — mirrors the
        // LANCZOS squeeze applied to the rendered text layer in text_overlay.
        ctxText.translate(inkAnchorX, 0);
        ctxText.scale(squeeze, 1);
        ctxText.translate(-inkAnchorX, 0);
      }
      if (Math.abs(p.rotation || 0) >= 0.05) {
        const cx = inkAnchorX + Math.max(ink.w / 2, 4);
        const cy = baseY + (ink.top + ink.bottom) / 2;
        ctxText.translate(cx, cy);
        ctxText.rotate((p.rotation || 0) * Math.PI / 180);
        ctxText.translate(-cx, -cy);
      }
      const sqInv = squeeze < 0.999 ? squeeze : 1;
      const alignW = ink.w;
      lines.forEach((ln, i) => {
        let x = baseX + sx;
        // Alignment offsets are computed in the pre-squeeze space (the
        // ctx.scale above maps them into squeezed canvas coordinates).
        if (p.align === 'center' && alignW) x += (alignW / sqInv - lineW(ln)) / 2;
        if (p.align === 'right' && alignW) x += alignW / sqInv - lineW(ln);
        const y = baseY + i * lineHfinal + sy;
        // Fixed-advance grid: centre each glyph in its cell and condense
        // only glyphs wider than the cell (mirrors _draw_cell_line).  Runs
        // under the same blur/stroke/rotation transforms as normal text.
        if (cellPx > 0) {
          for (let ci = 0; ci < ln.length; ci++) {
            const ch = ln[ci];
            const cw = ctxText.measureText(ch).width;
            const k = Math.min(1, (cellPx * 0.96) / Math.max(1, cw));
            const cx = x + (ci + 0.5) * cellPx;
            ctxText.save();
            if (k < 0.999) {
              ctxText.translate(cx, 0);
              ctxText.scale(k, 1);
              ctxText.translate(-cx, 0);
            }
            const gx = cx - cw / 2;
            if (strokeW > 0) ctxText.strokeText(ch, gx, y);
            ctxText.fillText(ch, gx, y);
            ctxText.restore();
          }
          return;
        }
        if (spacingFinal) {
          let cx = x;
          for (const ch of ln) {
            if (strokeW > 0) ctxText.strokeText(ch, cx, y);
            ctxText.fillText(ch, cx, y);
            cx += ctxText.measureText(ch).width + spacingFinal;
          }
        } else {
          if (strokeW > 0) ctxText.strokeText(ln, x, y);
          ctxText.fillText(ln, x, y);
        }
      });
      ctxText.restore();
    };

    // Shadow first
    if (p.shadow_enabled) {
      ctxText.save();
      if ((p.shadow_blur || 0) > 0) {
        ctxText.shadowColor = p.shadow_color || '#000000';
        ctxText.shadowBlur = p.shadow_blur * sc;
      }
      drawTextPass(p.shadow_color || '#000000', (p.shadow_x || 0) * sc, (p.shadow_y || 0) * sc, true);
      ctxText.restore();
    }
    // Main pass
    drawTextPass(p.color || '#000000', 0, 0, false);

    // Decorations (underline / strikethrough)
    if (p.underline || p.strikethrough) {
      ctxText.save();
      ctxText.strokeStyle = p.color || '#000000';
      ctxText.lineWidth = Math.max(1, effFs / 16);
      const scaleBack = Math.max(1, fs) / Math.max(1, effFs);
      const sqInvD = squeeze < 0.999 ? squeeze : 1;
      if (sqInvD < 1) {
        ctxText.translate(inkAnchorX, 0);
        ctxText.scale(sqInvD, 1);
        ctxText.translate(-inkAnchorX, 0);
      }
      const alignW = ink.w;
      lines.forEach((ln, i) => {
        const lw = lineW(ln);
        let x = baseX;
        if (p.align === 'center' && alignW) x += (alignW / sqInvD - lw) / 2;
        if (p.align === 'right' && alignW) x += alignW / sqInvD - lw;
        const y = baseY + i * lineHfinal;
        if (p.underline) {
          const uy = y + effFs * 0.12;
          ctxText.beginPath(); ctxText.moveTo(x, uy); ctxText.lineTo(x + lw, uy); ctxText.stroke();
        }
        if (p.strikethrough) {
          const sy2 = y - effFs * 0.30;
          ctxText.beginPath(); ctxText.moveTo(x, sy2); ctxText.lineTo(x + lw, sy2); ctxText.stroke();
        }
      });
      ctxText.restore();
      void scaleBack;
    }
    ctxText.restore();

    // crosshair hint
    const cur = $('textCursor');
    if (cur) {
      cur.classList.add('hidden');
    }
  }

  // ═════════════════════════════════════════════════════════
  //  Apply replacement (single selected region)
  // ═════════════════════════════════════════════════════════
  async   function applyReplace() {
    if (!S.sessionId) { toast(t('msg.upload_first'), 'error'); return; }
    if (WS.busy) return;

    const rg = WS.regions.find(r => r.id === WS.selectedId);
    const txtEl = $('propText');
    const text = txtEl ? txtEl.value : '';
    if (!text.trim()) { toast(t('ws.enter_text'), 'error'); return; }

    const modelSel = $('propModel');
    const model = modelSel ? modelSel.value : 'lama';
    const chk = $('chkAutoFit');
    const autoFit = chk ? chk.checked : true;
    const p = WS.props || Object.assign({}, DEFAULT_STYLE);

    WS.busy = true;
    const btn = $('btnApplyReplace');
    const btnLbl = $('btnApplyLabel');
    const setApplyLabel = (txt) => {
      if (!btn) return;
      if (btnLbl) btnLbl.textContent = txt; else btn.textContent = txt;
    };
    if (btn) { btn.disabled = true; setApplyLabel(t('ws.applying')); }
    showLoading(t('ws.applying'));

    try {
      if (!rg) {
        // New text box: no region / no inpainting — just composite onto current.
        await _applyNewTextBox(text, p, autoFit);
        return;
      }

      const body = {
        session_id: S.sessionId,
        box:        rg.box,
        text:       text,
        ocr_text:   rg.ocr || '',
        // Manual placement (auto_fit off) uses the edited X / Y.
        x:          Math.round(p.x || rg.box[0]),
        y:          Math.round(p.y || rg.box[1]),
        // 'current' = latest stage (with_text → inpainted → source) so
        // consecutive replacements stack instead of resetting to source.
        source:     'current',
        model:      model,
        prompt:     'seamless background texture, no text',
        negative_prompt: 'text, letters, watermark',
        style:      stylePayload(p),
        auto_fit:   autoFit,
        save_stage: 'result.png',
      };
      const r = await fetch('/api/replace-region', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify(body),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || t('msg.inpaint_failed'));

      // Push undo snapshot (previous image + region states)
      WS.undoStack.push({
        url: S.urls.current,
        regions: WS.regions.map(x => Object.assign({}, x, { sample: x.sample })),
      });
      if (WS.undoStack.length > 20) WS.undoStack.shift();

      S.urls.withText = d.image_url;
      S.urls.inpainted = '/api/session/' + S.sessionId + '/inpainted.png';
      S.urls.current  = d.image_url;
      S.inpaintDone   = true;

      rg.status  = 'applied';
      rg.applied = d.applied || null;
      rg.replacedText = text;       // remember what was confirmed for this region
      rg.appliedAutoFit = autoFit;
      rg.box     = rg.box.slice();

      WS.viewMode = 'result';
      WS.compare = false;
      WS.previewDirty = false;   // the new result already has the text baked in
      await loadImageToCanvas(d.image_url);
      showCanvasStack();
      _drawOverlays();
      _refreshList();
      _applyViewMode();
      toast(t('ws.replaced_ok'), 'success');
    } catch (err) {
      toast(err.message, 'error');
    } finally {
      WS.busy = false;
      if (btn) { btn.disabled = false; setApplyLabel(t('ws.apply')); }
      hideLoading();
    }
  }

  async function _applyNewTextBox(text, p, autoFit) {
    if (!WS.pendingBox) { toast(t('ws.select_first'), 'error'); return; }
    const [x0, y0, x1, y1] = WS.pendingBox;
    const body = {
      session_id:  S.sessionId,
      // Prefer compositing onto the latest image so earlier replacements stay.
      source:      'with_text',
      text:        text,
      x:           Math.round(p.x || x0),
      y:           Math.round(p.y || y0),
      font_size:   Math.round(p.font_size || 48),
      font_family: p.font_family || '',
      color:       p.color || '#000000',
      bold:        (parseInt(p.weight, 10) || 400) >= 600,
      italic:      !!p.italic,
      weight:      parseInt(p.weight, 10) || 400,
      underline:   !!p.underline,
      strikethrough: !!p.strikethrough,
      letter_spacing: +p.letter_spacing || 0,
      line_height: +p.line_height || 1.2,
      rotation:    +p.rotation || 0,
      stroke_width: Math.round(p.stroke_width || 0),
      stroke_color: p.stroke_color || '#ffffff',
      align:       p.align || 'left',
      opacity:     __import_opacity(p),
      shadow:      stylePayload(p).shadow,
      fit_bbox:    autoFit ? [x0, y0, x1, y1] : null,
      box_width:   autoFit ? (x1 - x0) : null,
      box_height:  autoFit ? (y1 - y0) : null,
      target_core_h: (autoFit && +p.actual_core_h > 0) ? +p.actual_core_h : null,
      cell_width:    (autoFit && +p.cell_width > 0) ? +p.cell_width : null,
    };
    try {
      const r = await fetch('/api/add-text', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify(body),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || t('msg.text_overlay_failed'));

      WS.undoStack.push({
        url: S.urls.current,
        regions: WS.regions.map(x => Object.assign({}, x)),
      });
      S.urls.withText = d.image_url;
      S.urls.current  = d.image_url;
      S.inpaintDone   = true;

      // Append as an applied new region so it stays visible/selectable
      const region = {
        id: _evId(),
        box: WS.pendingBox.slice(),
        ocr: '',
        sample: null,
        sampleUrl: null,
        hasSample: true,
        status: 'applied',
        applied: Object.assign(stylePayload(p), d.rendered || {},
                               { x: Math.round(p.x || WS.pendingBox[0]),
                                 y: Math.round(p.y || WS.pendingBox[1]) }),
        replacedText: text,
        appliedAutoFit: autoFit,
        isNew: true,
      };
      WS.regions.push(region);
      WS.selectedId = region.id;
      WS.pendingBox = null;

      WS.viewMode = 'result';
      WS.compare = false;
      WS.previewDirty = false;   // the new result already has the text baked in
      await loadImageToCanvas(d.image_url);
      showCanvasStack();
      _drawOverlays();
      _refreshList();
      _applyViewMode();
      toast(t('ws.replaced_ok'), 'success');
    } catch (err) {
      toast(err.message, 'error');
    }
  }

  // small helper to keep the payload builder happy (opacity already 0..1)
  function __import_opacity(p) {
    const v = +p.opacity;
    return Number.isFinite(v) ? _clamp(v, 0.05, 1) : 1.0;
  }

  // ═════════════════════════════════════════════════════════
  //  Add a new text box (drag on canvas)
  // ═════════════════════════════════════════════════════════
  function startAddTextBox() {
    if (!S.sessionId) { toast(t('msg.upload_first'), 'error'); return; }
    _ensureResultView();
    WS.previewDirty = true;
    // Deselect current region; the user drags a fresh box on the canvas.
    WS.selectedId = null;
    WS.addMode = true;
    WS.overlayEls.forEach(el => el.classList.remove('selected'));
    _refreshList();

    // Empty props for the new text box
    WS.props = Object.assign({}, DEFAULT_STYLE);
    WS.props.color = '#181818';
    WS.props.font_size = 48;
    WS.props.x = Math.round(S.imageW / 2);
    WS.props.y = Math.round(S.imageH / 2);
    WS.pendingBox = null;

    const txt = $('propText');
    if (txt) { txt.value = ''; delete txt.dataset.touched; }
    showPropEditor({ isNew: true, ocr: '' });

    // Switch to a transparent drag layer: cvText receives pointer events
    cvText.classList.remove('hidden');
    cvText.style.pointerEvents = 'auto';
    cvText.style.cursor = 'crosshair';
    toast(t('ws.add_drag_hint'), '');
    _bindAddDrag();
  }

  let _addDragBound = false;
  function _bindAddDrag() {
    if (_addDragBound) return;
    _addDragBound = true;
    const toImg = (e) => {
      const rect = cvText.getBoundingClientRect();
      const cx = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
      const cy = (e.touches ? e.touches[0].clientY : e.clientY) - rect.top;
      return { x: _clamp(Math.round(cx / S.scale), 0, S.imageW), y: _clamp(Math.round(cy / S.scale), 0, S.imageH) };
    };
    let start = null;

    const onDown = (e) => {
      if (!WS.addMode) return;
      e.preventDefault();
      start = toImg(e);
      if (!WS.dragEl) {
        WS.dragEl = document.createElement('div');
        WS.dragEl.className = 'bbox-overlay selected';
        WS.dragEl.style.pointerEvents = 'none';
        $('canvasStack').appendChild(WS.dragEl);
      }
      WS.dragEl.style.display = '';
      WS.dragEl.style.left = (start.x * S.scale) + 'px';
      WS.dragEl.style.top  = (start.y * S.scale) + 'px';
      WS.dragEl.style.width = '2px';
      WS.dragEl.style.height = '2px';
    };
    const onMove = (e) => {
      if (!WS.addMode || !start) return;
      const cur = toImg(e);
      const x0 = Math.min(start.x, cur.x), y0 = Math.min(start.y, cur.y);
      const x1 = Math.max(start.x, cur.x), y1 = Math.max(start.y, cur.y);
      WS.dragEl.style.left   = (x0 * S.scale) + 'px';
      WS.dragEl.style.top    = (y0 * S.scale) + 'px';
      WS.dragEl.style.width  = ((x1 - x0) * S.scale) + 'px';
      WS.dragEl.style.height = ((y1 - y0) * S.scale) + 'px';
    };
    const onUp = (e) => {
      if (!WS.addMode || !start) return;
      const cur = toImg(e);
      const x0 = Math.min(start.x, cur.x), y0 = Math.min(start.y, cur.y);
      const x1 = Math.max(start.x, cur.x), y1 = Math.max(start.y, cur.y);
      start = null;
      if (x1 - x0 < 8 || y1 - y0 < 8) {
        // Treat as a click: default box ~ 240×60 at the click point
        const bw = Math.round(Math.min(260, S.imageW * 0.35));
        const bh = Math.round(Math.min(70, S.imageH * 0.12));
        WS.pendingBox = _clampBox([x0, y0, Math.min(S.imageW, x0 + bw), Math.min(S.imageH, y0 + bh)]);
      } else {
        WS.pendingBox = _clampBox([x0, y0, x1, y1]);
      }
      _finishAddDrag();
    };

    cvText.addEventListener('mousedown', onDown);
    cvText.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    cvText.addEventListener('touchstart', onDown, { passive: false });
    cvText.addEventListener('touchmove', onMove, { passive: false });
    cvText.addEventListener('touchend', onUp);
  }

  function _finishAddDrag() {
    WS.addMode = false;
    if (WS.dragEl) { WS.dragEl.remove(); WS.dragEl = null; }
    cvText.style.pointerEvents = 'none';
    cvText.style.cursor = '';
    if (!WS.pendingBox) return;

    WS.props.x = WS.pendingBox[0];
    WS.props.y = WS.pendingBox[1];
    // Create a preview "region" for auto-fit measurement but leave it un-applied.
    const region = {
      id: _evId(),
      box: WS.pendingBox.slice(),
      ocr: '',
      sample: null,
      sampleUrl: null,
      hasSample: true,
      status: 'idle',
      applied: null,
      isNew: true,
      pending: true,
    };
    // Replace any previous pending new region
    WS.regions = WS.regions.filter(r => !r.pending);
    WS.regions.push(region);
    WS.selectedId = region.id;
    _drawOverlays();
    _refreshList();
    showPropEditor(region);
    const txt = $('propText');
    if (txt) txt.focus();
    renderPreview();
  }

  // ═════════════════════════════════════════════════════════
  //  Manual mask mode → use painted area as a region box
  // ═════════════════════════════════════════════════════════
  async function applyMaskRegion() {
    if (!S.sessionId) { toast(t('msg.upload_first'), 'error'); return; }
    if (typeof isMaskEmpty === 'function' && isMaskEmpty()) {
      toast(t('mask.empty'), 'error');
      return;
    }
    // Compute bounding box of painted pixels in image coordinates
    const w = cvMask.width, h = cvMask.height;
    let data;
    try {
      data = ctxMask.getImageData(0, 0, w, h).data;
    } catch (_) {
      toast(t('mask.empty'), 'error');
      return;
    }
    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (data[(y * w + x) * 4 + 3] > 10) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < 0) { toast(t('mask.empty'), 'error'); return; }

    // Pad the painted box slightly and map back to original image coords.
    const pad = 4;
    const box = _clampBox([
      (minX - pad) / S.scale, (minY - pad) / S.scale,
      (maxX + 1 + pad) / S.scale, (maxY + 1 + pad) / S.scale,
    ]);

    // OCR hint: analyze will auto-find overlapping text if we leave it blank.
    const region = {
      id: _evId(),
      box,
      ocr: '',
      sample: null,
      sampleUrl: null,
      hasSample: false,
      status: 'idle',
      applied: null,
    };
    WS.regions.push(region);
    setMode('replace');
    _drawOverlays();
    _refreshList();
    await selectRegion(region.id);
    await analyzeRegion(region);
  }

  // ═════════════════════════════════════════════════════════
  //  Undo / compare / save / download / file open
  // ═════════════════════════════════════════════════════════
  async function undoStep() {
    if (!S.sessionId) return;
    if (!WS.undoStack.length) {
      // Nothing replaced yet: revert with_text to inpainted / source.
      if (!S.urls.inpainted && !S.urls.withText) { toast(t('ws.undo_empty'), 'warn'); return; }
      try {
        showLoading(t('ws.reverting'));
        const r = await fetch('/api/undo-text', {
          method:  'POST',
          headers: {'Content-Type': 'application/json'},
          body:    JSON.stringify({ session_id: S.sessionId }),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || t('ws.undo_empty'));
        S.urls.current = d.image_url + '?t=' + Date.now();
        S.urls.withText = null;
        S.urls.inpainted = null;
        S.inpaintDone = false;
        WS.regions.forEach(rg => { rg.status = 'idle'; rg.applied = null; delete rg.replacedText; delete rg.appliedAutoFit; });
        WS.viewMode = 'result';
        WS.compare = false;
        WS.previewDirty = false;
        await loadImageToCanvas(d.image_url);
        showCanvasStack();
        _drawOverlays();
        _refreshList();
        _applyViewMode();
        toast(t('ws.undo_done'), 'success');
      } catch (err) {
        toast(err.message, 'error');
      } finally {
        hideLoading();
      }
      return;
    }

    const snap = WS.undoStack.pop();
    if (snap && snap.url) {
      S.urls.current = snap.url;
      S.urls.withText = snap.url;
      if (Array.isArray(snap.regions)) WS.regions = snap.regions;
      WS.selectedId = null;
      WS.viewMode = 'result';
      WS.compare = false;
      WS.previewDirty = false;
      await loadImageToCanvas(snap.url);
      showCanvasStack();
      _drawOverlays();
      _refreshList();
      syncPropsToUI();
      _applyViewMode();
      toast(t('ws.undo_done'), 'success');
    }
  }

  // ═════════════════════════════════════════════════════════
  //  Result / original view toggle
  //  (view-only: never mutates S.urls.current so undo snapshots and
  //   consecutive replacements stay intact)
  // ═════════════════════════════════════════════════════════
  function _hasReplacement() {
    return !!(S.urls.withText) || WS.regions.some(r => r.status === 'applied');
  }

  // Image that should be visible on cvBase for the current view mode.
  function _viewUrl() {
    if (WS.viewMode === 'original') return S.urls.source || S.urls.current || null;
    return S.urls.withText || S.urls.current || S.urls.source || null;
  }

  function _syncViewButtons() {
    const res = $('btnViewResult');
    const org = $('btnViewOriginal');
    const hasSession = !!S.sessionId;
    const replaced = _hasReplacement();
    if (WS.viewMode === 'original' && (!hasSession || !S.urls.source || !replaced)) {
      WS.viewMode = 'result';
    }
    if (res) {
      const on = WS.viewMode !== 'original';
      res.classList.toggle('active', on);
      res.setAttribute('aria-pressed', on ? 'true' : 'false');
      res.disabled = !hasSession;
    }
    if (org) {
      const on = WS.viewMode === 'original';
      org.classList.toggle('active', on);
      org.setAttribute('aria-pressed', on ? 'true' : 'false');
      org.disabled = !hasSession || !S.urls.source || !replaced;
    }
  }

  // Redraw cvBase for the current view mode + update preview/overlays.
  // editor.js reloadBase()/applyZoom()/zoomFit() read S.viewUrl so the
  // chosen view survives zooming and window resizes.
  function _applyViewMode() {
    WS.compare = WS.viewMode === 'original';
    _syncViewButtons();
    const prev = S.viewUrl;
    const url = _viewUrl();
    S.viewUrl = url;
    // Only reload the bitmap when the displayed image actually changes.
    if (url && url !== prev && typeof reloadBase === 'function') {
      reloadBase();
    }
    _hideOverlays(WS.mode !== 'replace');
    _syncOverlayTags();
    renderPreview();
  }

  // Style edits no longer force the result view: they stay in whatever view
  // the user is in and redraw the live preview (see renderPreview). Only
  // starting a brand-new text box needs the result image on cvBase.
  function _ensureResultView() {
    if (WS.viewMode !== 'original') return;
    WS.viewMode = 'result';
    _applyViewMode();
  }

  function setViewMode(mode) {
    if (!S.sessionId || !S.urls.source) return;
    const next = mode === 'original' ? 'original' : 'result';
    if (next === 'original' && !_hasReplacement()) {
      // Nothing replaced yet: the original is all there is to show.
      toast(t('ws.no_replacement'), '');
      return;
    }
    if (WS.viewMode === next) return;
    WS.viewMode = next;
    _applyViewMode();
  }

  // Legacy name kept for compatibility: toggles result <-> original.
  function toggleCompare() {
    setViewMode(WS.viewMode === 'original' ? 'result' : 'original');
  }

  async function saveImage() {
    if (!S.sessionId) return;
    showLoading(t('msg.saving'));
    try {
      const fname = 'edited_' + String(S.sessionId).slice(0, 8) + '.png';
      const r = await fetch('/api/save', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify({ session_id: S.sessionId, filename: fname }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || t('msg.save_failed'));
      S.downloadUrl = d.download_url;
      S.downloadName = d.filename;
      const dl = $('btnDownload');
      if (dl) dl.style.display = 'inline-flex';
      toast(t('msg.saved_to', { name: d.filename }), 'success');
    } catch (err) {
      toast(err.message, 'error');
    } finally {
      hideLoading();
    }
  }

  function downloadImage() {
    if (!S.downloadUrl) return;
    const a = document.createElement('a');
    a.href = S.downloadUrl;
    a.download = S.downloadName || 'edited.png';
    a.click();
  }

  // Top-bar "下载": save to the output folder first when needed, then download.
  async function saveAndDownload() {
    if (!S.sessionId) return;
    if (!S.downloadUrl) await saveImage();
    if (S.downloadUrl) downloadImage();
  }

  // Called by the patched handleFileSelect in editor.js after an upload.
  function onSessionReady(file, d) {
    WS.regions = [];
    WS.selectedId = null;
    WS.undoStack = [];
    WS.pendingBox = null;
    WS.props = null;
    WS.compare = false;
    WS.viewMode = 'result';
    WS.addMode = false;
    S.viewUrl = d && d.image_url ? d.image_url : null;
    _clearOverlays();
    const fn = $('topFilename');
    if (fn) {
      fn.textContent = (file && file.name ? file.name + ' · ' : '') +
        `${d.width} × ${d.height}px`;
    }
    const info = $('imageInfo');
    if (info) {
      info.textContent = `${d.width} × ${d.height}px` +
        (file ? ` · ${(file.size / 1024).toFixed(0)} KB` : '');
      info.classList.remove('hidden');
    }
    const zc = $('zoomControls');
    if (zc) zc.classList.remove('hidden');
    if (document.body) document.body.classList.add('has-session');
    S.downloadUrl = null;
    S.downloadName = null;
    showPropEmpty();

    // Fresh document: analyse right away so the user can click any text.
    WS.regions = [];
    _refreshList();
    _syncViewButtons();
    detectText();
  }

  function onSessionReset() {
    WS.regions = [];
    WS.selectedId = null;
    WS.undoStack = [];
    WS.pendingBox = null;
    WS.props = null;
    WS.compare = false;
    WS.viewMode = 'result';
    WS.addMode = false;
    S.viewUrl = null;
    _clearOverlays();
    const fn = $('topFilename');
    if (fn) fn.textContent = t('ws.empty_list');
    if (document.body) document.body.classList.remove('has-session');
    S.downloadUrl = null;
    S.downloadName = null;
    showPropEmpty();
    _refreshList();
    _syncViewButtons();
  }

  // Called on language switch to re-render dynamic texts
  function refreshI18n() {
    _refreshList();
    syncPropsToUI();
    _syncOverlayTags();
    const lbl = $('detectBtnLabel');
    if (lbl) lbl.textContent = t('ws.detect');
    if (!S.sessionId) {
      const fn = $('topFilename');
      if (fn) fn.textContent = t('ws.empty_list');
    }
    _syncViewButtons();
  }

  // ═════════════════════════════════════════════════════════
  //  Boot
  // ═════════════════════════════════════════════════════════
  function init() {
    if (WS._inited) return;
    WS._inited = true;

    // Restore model preference
    try {
      const saved = localStorage.getItem('ite_model');
      const sel = $('propModel');
      if (saved && sel) {
        for (const opt of sel.options) if (opt.value === saved) { sel.value = saved; break; }
      }
    } catch (_) { /* ignore */ }

    // Preload font list for the font picker
    loadFontOptions();

    // Original file input is shared by top bar + drop zone; editor.js handles it.
    // Make the prompt textarea start empty unless the user types.
    const txt = $('propText');
    if (txt) {
      txt.addEventListener('input', () => { txt.dataset.touched = '1'; });
    }

    // Esc cancels add-text-box dragging
    window.addEventListener('keydown', e => {
      if (e.key === 'Escape' && WS.addMode) {
        WS.addMode = false;
        if (WS.dragEl) { WS.dragEl.remove(); WS.dragEl = null; }
        cvText.style.pointerEvents = 'none';
        cvText.style.cursor = '';
        toast(t('ws.click_canvas'), '');
      }
    });

    // Clear selection when clicking empty canvas in replace mode
    const stack = $('canvasStack');
    if (stack) {
      stack.addEventListener('click', e => {
        if (WS.mode !== 'replace') return;
        if (e.target === stack || e.target.id === 'cvBase' || e.target.id === 'cvMask') {
          if (WS.addMode) return;
        }
      });
    }

    // Keep overlays + preview aligned on zoom / fit
    const _origApplyZoom = global.applyZoom;
    if (typeof _origApplyZoom === 'function' && !_origApplyZoom._wsPatched) {
      global.applyZoom = function () {
        _origApplyZoom.apply(this, arguments);
        syncOverlayPositions();
        renderPreview();
      };
      global.applyZoom._wsPatched = true;
    }
    const _origResize = global.resizeCanvases;
    if (typeof _origResize === 'function' && !_origResize._wsPatched) {
      global.resizeCanvases = function () {
        _origResize.apply(this, arguments);
        syncOverlayPositions();
        renderPreview();
      };
      global.resizeCanvases._wsPatched = true;
    }

    _refreshList();
    _syncViewButtons();
    if (onLangChange) onLangChange(refreshI18n);
  }

  // The template's detect button calls runAutoDetect() (legacy name).
  function runAutoDetect() { return detectText(); }

  // Export to global scope (inline onclick handlers + editor.js patches)
  Object.assign(global, {
    setMode,
    detectText,
    runAutoDetect,
    selectRegion,
    analyzeRegion,
    redetectSelected,
    showPropEditor,
    showPropEmpty,
    syncPropsToUI,
    onPropInput,
    onAutoFitChange,
    setWeight,
    toggleFmt,
    setAlign,
    chooseMatchFont,
    saveModelPref,
    filterFontOptions,
    loadFontOptions,
    renderPreview,
    applyReplace,
    startAddTextBox,
    applyMaskRegion,
    undoStep,
    toggleCompare,
    setViewMode,
    saveImage,
    downloadImage,
    saveAndDownload,
    onSessionReady,
    onSessionReset,
    refreshWorkspaceI18n: refreshI18n,
    WS,
    styleFromSample,
    stylePayload,
    _wsEsc: esc,
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})(window);
