// Lightweight headless check of the result/original view toggle + live preview
// in workspace.js (run: node tests/js/test_workspace_view_preview.js)
const fs = require('fs');
const vm = require('vm');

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
    setAttribute() {},
    getAttribute() { return ''; },
    addEventListener() {},
    appendChild() {},
    querySelector() { return null; },
    textContent: '',
    style: {},
    dataset: {},
    disabled: false,
    value: '',
    checked: false,
    width: 0,
    height: 0,
  };
}
['btnViewResult', 'btnViewOriginal', 'detectBtnLabel', 'propText', 'canvasStack', 'canvasWrapper', 'zoomControls', 'topFilename', 'imageInfo', 'btnDownload', 'propEmpty', 'propEditor', 'textCursor', 'propModel', 'zoomLabel', 'fontFamily', 'dropZone', 'chkAutoFit'].forEach(id => { els[id] = mkEl(id); });
['propModel', 'fontFamily'].forEach(id => { els[id].options = []; els[id].innerHTML = ''; });
els.chkAutoFit.checked = true;

let reloadCount = 0;
let lastReloadUrl = null;
let previewClears = 0;
let previewGlyphs = 0;

const sandbox = {
  console,
  setTimeout, clearTimeout,
  document: {
    readyState: 'loading',
    addEventListener() {},
    getElementById: id => els[id] || null,
    querySelectorAll: () => [],
    createElement: () => mkEl(''),
    cookie: '',
  },
  S: {
    sessionId: null, imageW: 518, imageH: 680, scale: 1,
    urls: { source: null, inpainted: null, withText: null, current: null },
    viewUrl: null,
    mode: 'replace',
  },
  AD: { boxes: [], ocr: [], boxOverlays: [] },
  t: (k, vars) => k + (vars ? JSON.stringify(vars) : ''),
  getLang: () => 'zh',
  onLangChange: () => {},
  toast: (m, ty) => {},
  showLoading: () => {}, hideLoading: () => {},
  loadImageToCanvas: async () => {}, resizeCanvases: () => {},
  applyZoom: () => {}, reloadBase: () => { reloadCount++; },
  cvBase: mkEl('cvBase'), ctxBase: { drawImage() {}, clearRect() {} },
  cvMask: mkEl('cvMask'), ctxMask: { clearRect() {}, getImageData: () => ({ data: [] }) },
  cvText: mkEl('cvText'),
  ctxText: {
    clearRect() { previewClears++; },
    save() {}, restore() {}, translate() {}, rotate() {}, scale() {},
    measureText: () => ({ width: 10, actualBoundingBoxAscent: 7, actualBoundingBoxDescent: 2 }),
    fillText() { previewGlyphs++; },
    strokeText() {},
    beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
  },
  handleFileSelect: () => {}, clearMask: () => {}, setTool: () => {},
  getCanvasPos: () => [0, 0], _esc: s => s,
  fetch: async (url) => {
    if (String(url).includes('/api/replace-region')) {
      return {
        ok: true,
        json: async () => ({
          image_url: '/api/session/x/result.png',
          applied: { font_size: 12, color: '#000000', x: 10, y: 10 },
        }),
      };
    }
    throw new Error('no fetch in test: ' + url);
  },
  console,
  Math, Date, JSON, Object, Array, Set, Map, String, Number, Boolean, Error, Promise, parseInt, parseFloat, isNaN,
};
sandbox.window = sandbox;
sandbox.global = sandbox;
vm.createContext(sandbox);

const path = require('path');
const code = fs.readFileSync(
  path.join(__dirname, '..', '..', 'app', 'static', 'js', 'workspace.js'), 'utf8');
vm.runInContext(code, sandbox, { filename: 'workspace.js' });

const W = sandbox;
if (typeof W.setViewMode !== 'function') {
  console.log('FAIL: setViewMode not exported');
  process.exit(1);
}

function assert(cond, msg) {
  console.log((cond ? 'ok   ' : 'FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}

(async () => {
  // 1) Before any session: buttons disabled, original cannot be shown
  W.onSessionReady({ name: 'a.png', size: 1000 }, { width: 518, height: 680, image_url: '/api/session/x/source.png' });
  W.S.sessionId = 'sess1';
  // detectText() inside onSessionReady is async fetch -> stub fetch to reject quickly
  await new Promise(r => setTimeout(r, 30));

  const resBtn = els.btnViewResult, orgBtn = els.btnViewOriginal;
  assert(W.WS.viewMode === 'result', 'initial viewMode is result');
  assert(resBtn.classList.contains('active') && !orgBtn.classList.contains('active'), 'result button active initially');

  // 2) Simulate a successful replacement: urls + an applied region
  W.S.urls.source = '/api/session/x/source.png';
  W.S.urls.withText = '/api/session/x/result.png';
  W.S.urls.current = '/api/session/x/result.png';
  W.S.viewUrl = '/api/session/x/result.png';
  W.WS.regions = [{
    id: 'r1', box: [10, 10, 100, 40], ocr: 'old', status: 'applied',
    sample: { best_family: 'Songti', font_size: 24 },
    hasSample: true,
    applied: { font_size: 24, color: '#000000', x: 10, y: 10 },
  }];

  // Select the applied region in the result view: text is already baked into
  // the base image, so the preview layer must stay hidden (no double glyphs).
  W.selectRegion('r1');
  assert(W.WS.viewMode === 'result', 'selectRegion keeps result view');
  assert(W.cvText.classList.contains('hidden'), 'preview hidden for baked region in result view');
  assert(previewGlyphs === 0, 'no preview glyphs drawn over baked result');

  // Editing a parameter in the result view stays in result and draws live
  const g0 = previewGlyphs;
  W.onPropInput('color', '#ff0000');
  assert(W.WS.viewMode === 'result', 'editing colour keeps result view');
  assert(!W.cvText.classList.contains('hidden'), 'preview visible after edit in result view');
  assert(previewGlyphs > g0, 'preview redrawn live after colour edit');
  assert(W.WS.previewDirty === true, 'previewDirty set by edit');

  // Re-applying bakes the edit: preview hides again (clean result)
  W.WS.previewDirty = false;
  W.renderPreview();
  assert(W.cvText.classList.contains('hidden'), 'preview hidden again after apply');

  // Switch to original view
  const reloadsBefore = reloadCount;
  W.setViewMode('original');
  assert(W.WS.viewMode === 'original', 'setViewMode(original) switches');
  assert(orgBtn.classList.contains('active') && !resBtn.classList.contains('active'), 'original button active');
  assert(W.S.urls.current === '/api/session/x/result.png', 'S.urls.current NOT mutated by view switch');
  assert(W.S.viewUrl === '/api/session/x/source.png', 'S.viewUrl points at source in original view');
  assert(reloadCount === reloadsBefore + 1, 'reloadBase called once on toggle');
  assert(W.WS.compare === true, 'legacy WS.compare mirrors viewMode');

  // In the original view the replacement text is overlaid on the original text
  const g1 = previewGlyphs;
  W.renderPreview();
  assert(!W.cvText.classList.contains('hidden'), 'preview visible over original text');
  assert(previewGlyphs > g1, 'replacement text drawn on top of original view');

  // Editing a parameter in the original view stays in the original view and
  // refreshes the overlay live (no jump back to the result image)
  const g2 = previewGlyphs;
  W.onPropInput('color', '#00aa00');
  assert(W.WS.viewMode === 'original', 'editing style stays in original view');
  assert(!resBtn.classList.contains('active') && orgBtn.classList.contains('active'), 'original button still active after edit');
  assert(previewGlyphs > g2, 'preview redrawn live in original view');

  // Manual font size edit turns auto-fit off so the size actually applies
  assert(els.chkAutoFit.checked === true, 'auto-fit on before manual size edit');
  W.onPropInput('font_size', 30);
  assert(W.WS.props.font_size === 30, 'font_size applied to props');
  assert(els.chkAutoFit.checked === false, 'manual font size turns auto-fit off');
  assert(W.WS.viewMode === 'original', 'font size edit stays in original view');

  // Re-enabling auto-fit refreshes the preview
  els.chkAutoFit.checked = true;
  const g3 = previewGlyphs;
  W.onAutoFitChange();
  assert(previewGlyphs > g3, 'auto-fit toggle redraws preview');

  // Format / weight / align / match-font edits all stay in the current view
  W.setWeight(700);
  assert(W.WS.viewMode === 'original' && W.WS.props.weight === 700, 'setWeight stays in original view');
  W.toggleFmt('italic');
  assert(W.WS.viewMode === 'original' && W.WS.props.italic === true, 'toggleFmt stays in original view');
  W.setAlign('center');
  assert(W.WS.viewMode === 'original' && W.WS.props.align === 'center', 'setAlign stays in original view');
  W.chooseMatchFont('Heiti');
  assert(W.WS.viewMode === 'original' && W.WS.props.font_family === 'Heiti', 'chooseMatchFont stays in original view');

  // Switch back to result
  W.setViewMode('result');
  assert(W.WS.viewMode === 'result', 'setViewMode(result) switches back');
  assert(W.S.viewUrl === '/api/session/x/result.png', 'viewUrl back to result');
  assert(W.S.urls.current === '/api/session/x/result.png', 'urls.current still result');
  assert(resBtn.classList.contains('active'), 'result button active again');

  // toggleCompare legacy toggles original/result
  W.toggleCompare();
  assert(W.WS.viewMode === 'original', 'legacy toggleCompare -> original');
  W.toggleCompare();
  assert(W.WS.viewMode === 'result', 'legacy toggleCompare -> result');

  // 3) Selecting an un-applied region in the result view shows the preview
  //    over the current base (it has no baked text for this region yet)
  W.WS.regions.push({ id: 'r2', box: [200, 200, 300, 240], ocr: 'abc', status: 'idle', sample: {}, hasSample: true });
  els.propText.dataset.touched = '';
  W.selectRegion('r2');
  assert(!W.cvText.classList.contains('hidden'), 'preview visible for un-applied region in result view');
  assert(W.WS.previewDirty === false, 'selecting resets previewDirty');

  // No selection -> preview cleared/hidden
  W.WS.selectedId = null;
  W.renderPreview();
  assert(W.cvText.classList.contains('hidden'), 'preview hidden when nothing selected');

  // 3b) Per-region replacement text: after applying one region, selecting
  //     another must use that other region's own text (never the previous
  //     region's replacement).
  W.WS.regions = [
    { id: 'a', box: [10, 10, 100, 40], ocr: 'alpha', status: 'idle', sample: { best_family: 'Songti', font_size: 24 }, hasSample: true },
    { id: 'b', box: [120, 10, 220, 40], ocr: 'beta', status: 'idle', sample: { best_family: 'Songti', font_size: 24 }, hasSample: true },
  ];
  W.WS.selectedId = null;
  W.WS.viewMode = 'result';
  W.S.urls.current = '/api/session/x/result.png';
  W.selectRegion('a');
  assert(els.propText.value === 'alpha', 'selecting region shows its OCR text');
  els.propText.value = 'ALPHA-NEW';
  W.onPropInput('text', 'ALPHA-NEW');
  assert(els.propText.dataset.touched === '1', 'typing marks the field as touched');
  // Manual size edit turns auto-fit off for region a
  W.onPropInput('font_size', 30);
  assert(els.chkAutoFit.checked === false, 'region a auto-fit off after manual size');
  await W.applyReplace();
  assert(W.WS.regions[0].status === 'applied', 'applyReplace marks region a applied');
  assert(W.WS.regions[0].replacedText === 'ALPHA-NEW', 'applied text stored on region a');

  // Select region b: must show b's OCR text, not a's replacement, and reset
  // the per-region auto-fit switch.
  W.selectRegion('b');
  assert(els.propText.value === 'beta', 'selecting other region does not reuse previous replacement text');
  assert(!els.propText.dataset.touched, 'touched flag cleared when selection changes');
  assert(els.chkAutoFit.checked === true, 'auto-fit reset to on for another region');

  // Going back to the applied region restores its confirmed replacement text
  W.selectRegion('a');
  assert(els.propText.value === 'ALPHA-NEW', 're-selecting applied region shows its confirmed text');
  assert(els.chkAutoFit.checked === false, 'applied region restores its own auto-fit state');

  // Re-selecting the same region keeps un-applied edits in the field
  els.propText.value = 'ALPHA-EDIT';
  W.onPropInput('text', 'ALPHA-EDIT');
  W.selectRegion('a');
  assert(els.propText.value === 'ALPHA-EDIT', 're-selecting same region keeps in-progress edit');

  // Restore clean state for the remaining checks
  W.WS.regions = [];
  W.WS.selectedId = null;
  els.chkAutoFit.checked = true;

  // 4) No replacement yet: original should refuse
  W.WS.regions = [];
  W.S.urls.withText = null;
  W.S.urls.current = W.S.urls.source;
  W.S.viewUrl = W.S.urls.source;
  W.WS.viewMode = 'result';
  W.setViewMode('original');
  assert(W.WS.viewMode === 'result', 'original refused when nothing replaced');

  // 5) Session reset clears viewUrl and disables original button
  W.onSessionReset();
  assert(W.WS.viewMode === 'result', 'reset -> result');
  assert(W.S.viewUrl === null, 'reset clears viewUrl');
  assert(orgBtn.disabled === true, 'original button disabled after reset');

  console.log(process.exitCode ? '\nSOME CHECKS FAILED' : '\nALL VIEW-TOGGLE CHECKS PASSED');
})();
