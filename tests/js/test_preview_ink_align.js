// Headless check that the live preview places text by its INK box, matching
// the backend renderer (text_overlay ink_bbox): the preview must land on the
// original glyph extent (sampler bbox), not the padded OCR box corner.
// Run: node tests/js/test_preview_ink_align.js
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const els = {};
function mkEl(id) {
  const classes = new Set();
  return {
    id,
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      toggle: (c, on) => (on === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (on ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    setAttribute() {}, getAttribute() { return ''; },
    addEventListener() {}, appendChild() {}, querySelector() { return null; },
    textContent: '', style: {}, dataset: {}, disabled: false, value: '',
    checked: true, width: 0, height: 0,
  };
}
['btnViewResult', 'btnViewOriginal', 'detectBtnLabel', 'propText', 'canvasStack', 'canvasWrapper',
 'zoomControls', 'topFilename', 'imageInfo', 'btnDownload', 'propEmpty', 'propEditor', 'textCursor',
 'propModel', 'zoomLabel', 'fontFamily', 'dropZone', 'chkAutoFit'].forEach(id => { els[id] = mkEl(id); });
['propModel', 'fontFamily'].forEach(id => { els[id].options = []; els[id].innerHTML = ''; });

const draws = [];
const loading = { calls: [], visible: false };
// Realistic Songti-ish metrics: origin (baseline) at (0,0); ink 1 px inside
// the advance on the left, ascent 8, descent 2, width 10 per glyph.
const METRICS = { width: 10, actualBoundingBoxLeft: 1, actualBoundingBoxRight: 9,
                  actualBoundingBoxAscent: 8, actualBoundingBoxDescent: 2 };

const sandbox = {
  console, setTimeout, clearTimeout,
  document: {
    readyState: 'loading', addEventListener() {},
    getElementById: id => els[id] || null,
    querySelectorAll: () => [], createElement: () => mkEl(''), cookie: '',
  },
  S: {
    sessionId: null, imageW: 1322, imageH: 1737, scale: 0.5,
    urls: { source: null, inpainted: null, withText: null, current: null },
    viewUrl: null, mode: 'replace',
  },
  AD: { boxes: [], ocr: [], boxOverlays: [] },
  t: (k, vars) => k + (vars ? JSON.stringify(vars) : ''),
  getLang: () => 'zh', onLangChange: () => {},
  toast: () => {},
  showLoading: (m) => { loading.calls.push(m); loading.visible = true; },
  hideLoading: () => { loading.visible = false; },
  loadImageToCanvas: async () => {}, resizeCanvases: () => {}, applyZoom: () => {}, reloadBase: () => {},
  cvBase: mkEl('cvBase'), ctxBase: { drawImage() {}, clearRect() {} },
  cvMask: mkEl('cvMask'), ctxMask: { clearRect() {}, getImageData: () => ({ data: [] }) },
  cvText: mkEl('cvText'),
  ctxText: {
    clearRect() {}, save() {}, restore() {}, translate() {}, rotate() {}, scale() {},
    measureText: () => Object.assign({}, METRICS),
    fillText(t, x, y) { draws.push({ t, x, y, font: this.font, align: this.textAlign, base: this.textBaseline }); },
    strokeText() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
    fillStyle: '', font: '', textAlign: '', textBaseline: '', filter: '', lineWidth: 1,
  },
  handleFileSelect: () => {}, clearMask: () => {}, setTool: () => {},
  getCanvasPos: () => [0, 0], _esc: s => s,
  fetch: async (url) => {
    if (String(url).includes('/api/auto-detect')) {
      return { ok: true, json: async () => ({ boxes: [[10, 10, 100, 40]], ocr: ['旧字'], mask_url: '/m.png', method: 'localocr' }) };
    }
    if (String(url).includes('/api/analyze-text')) {
      return { ok: true, json: async () => ({ results: [{ best_family: 'Songti', font_size: 24, bbox: [12, 12, 90, 36], color: '#222222', weight: 400 }] }) };
    }
    throw new Error('no fetch: ' + url);
  },
  console, Math, Date, JSON, Object, Array, Set, Map, String, Number, Boolean, Error, Promise,
  parseInt, parseFloat, isNaN,
};
sandbox.window = sandbox;
sandbox.global = sandbox;
vm.createContext(sandbox);
const code = fs.readFileSync(path.join(__dirname, '..', '..', 'app', 'static', 'js', 'workspace.js'), 'utf8');
vm.runInContext(code, sandbox, { filename: 'workspace.js' });
const W = sandbox;

function assert(cond, msg) {
  console.log((cond ? 'ok   ' : 'FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}
const near = (a, b, tol) => Math.abs(a - b) <= (tol || 0.51);

(async () => {
  W.S.sessionId = 'sess1';
  W.S.scale = 0.5;
  W.S.viewMode = 'result';
  W.WS.regions = [{
    id: 'r1', box: [336, 369, 489, 419], ocr: '陕西安康', status: 'idle',
    hasSample: true,
    sample: {
      best_family: 'Songti', font_size: 32, weight: 300, color: '#7a809a',
      bbox: [346, 378, 479, 409],
    },
  }];
  els.propText.value = '陕西安康';
  W.WS.selectedId = 'r1';
  W.WS.props = {
    font_family: 'Songti', font_size: 32, weight: 300, color: '#7a809a',
    align: 'left', line_height: 1.2, letter_spacing: 0, rotation: 0,
    opacity: 1, italic: false, underline: false, strikethrough: false,
    stroke_width: 0, stroke_color: '#ffffff', shadow_enabled: false,
    cell_width: 0, actual_core_h: 0, orig_solid_frac: 0.45,
  };
  draws.length = 0;
  W.renderPreview();
  assert(draws.length === 1, 'preview draws one line');
  const d = draws[0];
  assert(d.base === 'alphabetic', 'preview draws on alphabetic baseline (ink metrics usable)');
  // 4 CJK glyphs at effFs = 32 * 0.5 = 16 px; ink left = x + (-left)= x - 1
  // Wait: actualBoundingBoxLeft = 1 means ink extends 1px LEFT of origin,
  // so ink.left = -1 and ink.left-edge = x - 1.
  const sc = 0.5;
  const inkLeft = d.x - 1;
  const inkTop = d.y - 8;
  const inkBot = d.y + 2;
  const inkRight = d.x + METRICS.actualBoundingBoxRight;
  // Horizontal: ink left edge == original ink left (bbox[0])
  assert(near(inkLeft, 346 * sc, 0.6), `ink left ${inkLeft} ≈ original ${346 * sc}`);
  // Vertical: ink centre == original ink centre ((378+409)/2)
  assert(near((inkTop + inkBot) / 2, (378 + 409) / 2 * sc, 0.6),
    `ink centre ${(inkTop + inkBot) / 2} ≈ original ${(378 + 409) / 2 * sc}`);
  assert(inkRight > inkLeft, 'ink box sane');

  // Without a sampler bbox the preview falls back to the OCR box: ink starts
  // at the box left, vertically centred in the box.
  W.WS.regions[0].sample = { best_family: 'Songti', font_size: 32, weight: 300 };
  draws.length = 0;
  W.renderPreview();
  const d2 = draws[0];
  assert(near(d2.x - 1, 336 * sc, 0.6), `fallback ink left ${d2.x - 1} ≈ box left ${336 * sc}`);
  assert(near((d2.y - 8 + d2.y + 2) / 2, (369 + 419) / 2 * sc, 0.6),
    'fallback ink vertically centred in box');

  // Centre alignment centres the ink block on the original ink centre.
  W.WS.regions[0].sample = { best_family: 'Songti', font_size: 32, weight: 300,
                             bbox: [346, 378, 479, 409] };
  W.WS.props.align = 'center';
  draws.length = 0;
  W.renderPreview();
  const d3 = draws[0];
  const c3 = ((d3.x - METRICS.actualBoundingBoxLeft)
            + (d3.x + METRICS.actualBoundingBoxRight)) / 2;
  assert(near(c3, (346 + 479) / 2 * sc, 0.6), `centre ink ${c3} ≈ original centre ${(346 + 479) / 2 * sc}`);

  // Rotation / decoration / shadow paths must not throw with the new origin.
  W.WS.props.align = 'left';
  W.WS.props.rotation = 5;
  W.WS.props.underline = true;
  W.WS.props.strikethrough = true;
  W.WS.props.shadow_enabled = true;
  W.WS.props.shadow_x = 2; W.WS.props.shadow_y = 2; W.WS.props.shadow_blur = 1;
  W.WS.props.shadow_color = '#000000';
  draws.length = 0;
  let threw = null;
  try { W.renderPreview(); } catch (e) { threw = e; }
  assert(!threw, 'rotation + decorations + shadow render without error');
  assert(draws.length === 2, 'shadow + main pass drawn');

  // Auto-detect shows the spinner overlay with the "正在识别中…" message and
  // hides it again once the regions are back (before the first region's
  // analysis overlay takes over).
  loading.calls.length = 0;
  loading.visible = false;
  W.WS.regions = [];
  W.WS.selectedId = null;
  els.propText.value = '';
  await W.detectText();
  assert(loading.calls.includes('ws.recognizing'),
    'detectText shows spinner with recognizing message');
  assert(loading.visible === false, 'loading overlay hidden after detection');
  assert(W.WS.regions.length === 1, 'detectText populates regions');
})();
