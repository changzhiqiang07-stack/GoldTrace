// Edits stay in the upright, full-board coordinate system used by /render.
// Keep the transparent margins, even for cutouts and asymmetric back faces.
const $ = id => document.getElementById(id);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const addColor = '#00d8b5';
const eraseColor = '#ff5775';

function makeLayer(width, height) {
  const layer = document.createElement('canvas');
  layer.width = width;
  layer.height = height;
  return layer.getContext('2d', {willReadFrequently:true});
}

function loadChanges(layer, mask) {
  const {width, height} = layer.canvas;
  layer.imageSmoothingEnabled = false;
  layer.drawImage(mask, 0, 0, width, height);
  const pixels = layer.getImageData(0, 0, width, height);
  let hasMarks = false;
  for (let i = 0; i < pixels.data.length; i += 4) {
    const level = pixels.data[i];
    if (level >= 64 && level < 192) {
      pixels.data[i + 3] = 0;
    } else {
      hasMarks = true;
      const erase = level >= 192;
      pixels.data[i] = erase ? 255 : 0;
      pixels.data[i + 1] = erase ? 87 : 216;
      pixels.data[i + 2] = erase ? 117 : 181;
      pixels.data[i + 3] = 255;
    }
  }
  layer.putImageData(pixels, 0, 0);
  return hasMarks;
}

// Canvas.toBlob encodes RGB(A). The board editor exchanges single-channel
// grayscale PNGs, so write just the three standard chunks with 8-bit samples.
const _CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let bit = 0; bit < 8; bit++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  _CRC32_TABLE[i] = c >>> 0;
}

function pngChunk(type, payload) {
  const bytes = new Uint8Array(payload.length + 12);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, payload.length);
  bytes.set(new TextEncoder().encode(type), 4);
  bytes.set(payload, 8);
  let crc = 0xffffffff;
  for (const byte of bytes.subarray(4, bytes.length - 4)) {
    crc = _CRC32_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  view.setUint32(bytes.length - 4, (~crc) >>> 0);
  return bytes;
}

async function exportChanges(layer, boardPixels, previous) {
  const {width, height} = layer.canvas;
  const pixels = layer.getImageData(0, 0, width, height).data;
  const rows = new Uint8Array((width + 1) * height);
  let hasMarks = false;
  for (let y = 0; y < height; y++) {
    // The first byte of each scanline is filter type 0 (no prediction).
    const row = y * (width + 1) + 1;
    for (let x = 0; x < width; x++) {
      const i = 4 * (y * width + x);
      // Never introduce hidden marks in a drill, cutout, or outside the current board.
      // Retain older hidden marks if the user temporarily changed the board outline.
      const source = boardPixels && boardPixels[i + 3] < 128 ? previous : pixels;
      const level = !source || source[i + 3] < 128 ? 128 : source[i] < 128 ? 0 : 255;
      if (level !== 128) hasMarks = true;
      rows[row + x] = level;
    }
  }
  if (!hasMarks) return null;
  const header = new Uint8Array(13);
  const fields = new DataView(header.buffer);
  fields.setUint32(0, width);
  fields.setUint32(4, height);
  header[8] = 8;
  const stream = new Blob([rows]).stream().pipeThrough(new CompressionStream('deflate'));
  const compressed = new Uint8Array(await new Response(stream).arrayBuffer());
  const png = [
    new Uint8Array([137,80,78,71,13,10,26,10]),
    pngChunk('IHDR', header),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', new Uint8Array()),
  ];
  return new File(png, 'edits.png', {type:'image/png'});
}

function paint(layer, op) {
  if (op.tool === 'clear') {
    layer.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
    return;
  }
  const first = op.points[0];
  const last = op.points.at(-1);
  layer.fillStyle = layer.strokeStyle = op.tool === 'draw' ? addColor : eraseColor;
  if (op.tool === 'rect') {
    layer.fillRect(first.x, first.y, last.x - first.x, last.y - first.y);
    return;
  }
  layer.beginPath();
  if (op.points.length === 1) {
    layer.arc(first.x, first.y, op.width / 2, 0, Math.PI * 2);
    layer.fill();
  } else {
    layer.lineCap = layer.lineJoin = 'round';
    layer.lineWidth = op.width;
    layer.moveTo(first.x, first.y);
    for (let i = 1; i < op.points.length; ++i) layer.lineTo(op.points[i].x, op.points[i].y);
    layer.stroke();
  }
}

export async function openEditor({url, side, revision, board, angle, request, save, hasOriginal=true}) {
  const dialog = $('lineEditor');
  const canvas = $('editCanvas');
  const ctx = canvas.getContext('2d');
  const controller = new AbortController();
  const {signal} = controller;
  const images = {};
  const history = [];
  const redo = [];
  let initial, layer, boardPixels, hasInitial = false, saving = false;
  let tool = 'draw', view = 'composite', moving = false, drag = null, hover = null;
  let zoom = 1, panX = 0, panY = 0, pendingFrame = 0;
  let width, height;
  const brushWidth = () => Math.max(1, $('editWidth').valueAsNumber * width / board.width_mm);
  const enabled = () => Boolean(layer) && !saving;

  function hasEffectiveHistory() {
    if (!history.length) return false;
    if (!hasInitial && history.at(-1)?.tool === 'clear') return false;
    return true;
  }
  function syncTools() {
    $('editorTools').disabled = !enabled();
    $('editorSave').disabled = !enabled() || !hasEffectiveHistory() || Boolean(drag);
    $('editorCancel').disabled = saving;
    $('undoEdit').disabled = !history.length || Boolean(drag);
    $('redoEdit').disabled = !redo.length || Boolean(drag);
    $('resetEdits').disabled = Boolean(drag) || (!hasInitial && !history.length) || history.at(-1)?.tool === 'clear';
    $('editWidth').disabled = tool === 'rect' || tool === 'pan';
    $('editWidthValue').textContent = $('editWidth').valueAsNumber.toFixed(2) + ' mm';
    $('editWidth').style.setProperty('--fill', (100 * ($('editWidth').valueAsNumber - .1) / 3.9) + '%');
    for (const button of dialog.querySelectorAll('[data-edit-tool],[data-edit-view]')) {
      const pressed = button.dataset.editTool === tool || button.dataset.editView === view;
      button.classList.toggle('active', pressed);
      button.setAttribute('aria-pressed', String(pressed));
    }
    canvas.style.cursor = drag?.tool === 'pan' ? 'grabbing' : moving || tool === 'pan' ? 'grab' : 'crosshair';
    schedule();
  }
  function transform() {
    const scale = zoom * Math.max(.001, Math.min((canvas.clientWidth - 24) / width, (canvas.clientHeight - 24) / height));
    const x = (canvas.clientWidth - width * scale) / 2 + panX;
    const y = (canvas.clientHeight - height * scale) / 2 + panY;
    return {scale, x, y};
  }
  function draw() {
    pendingFrame = 0;
    if (!layer || signal.aborted) return;
    const pixelRatio = window.devicePixelRatio || 1;
    const w = Math.round(canvas.clientWidth * pixelRatio);
    const h = Math.round(canvas.clientHeight * pixelRatio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const {scale, x, y} = transform();
    ctx.setTransform(w / canvas.clientWidth, 0, 0, h / canvas.clientHeight, 0, 0);
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(scale, scale);
    ctx.drawImage(images[view], 0, 0, width, height);
    if ($('showChanges').checked) {
      ctx.globalCompositeOperation = 'source-atop';
      ctx.globalAlpha = .82;
      ctx.drawImage(layer.canvas, 0, 0);
      if (drag && drag.tool !== 'pan') paint(ctx, drag);
    }
    ctx.restore();
    if (hover && !moving && ['draw','erase'].includes(tool)) {
      ctx.beginPath();
      ctx.arc(hover.x, hover.y, brushWidth() * scale / 2, 0, 2 * Math.PI);
      ctx.strokeStyle = '#151822';
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.strokeStyle = tool === 'draw' ? addColor : eraseColor;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    $('editZoom').textContent = Math.round(zoom * 100) + '%';
  }
  function schedule() {
    if (!pendingFrame && !signal.aborted) pendingFrame = requestAnimationFrame(draw);
  }
  function changeZoom(factor, anchor) {
    if (drag || !enabled()) return;
    const next = clamp(zoom * factor, 1, 24);
    const ratio = next / zoom;
    const dx = anchor ? anchor.x - canvas.clientWidth / 2 : 0;
    const dy = anchor ? anchor.y - canvas.clientHeight / 2 : 0;
    panX = next === 1 ? 0 : dx + (panX - dx) * ratio;
    panY = next === 1 ? 0 : dy + (panY - dy) * ratio;
    zoom = next;
    schedule();
  }
  function remember(operation) {
    history.push(operation);
    redo.length = 0;
    paint(layer, operation);
    $('showChanges').checked = true;
    $('editorError').textContent = '';
    syncTools();
  }
  function stepHistory(goBack) {
    if (!enabled() || drag) return;
    const from = goBack ? history : redo;
    if (!from.length) return;
    const to = goBack ? redo : history;
    to.push(from.pop());
    // Replay stroke data starting after the last clear op instead of replaying obsolete strokes.
    layer.clearRect(0, 0, width, height);
    let startIdx = 0;
    for (let i = history.length - 1; i >= 0; i--) {
      if (history[i].tool === 'clear') { startIdx = i + 1; break; }
    }
    if (startIdx === 0) layer.drawImage(initial.canvas, 0, 0);
    for (let i = startIdx; i < history.length; i++) paint(layer, history[i]);
    $('showChanges').checked = true;
    syncTools();
  }
  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x:(event.clientX - rect.left) * canvas.clientWidth / rect.width,
      y:(event.clientY - rect.top) * canvas.clientHeight / rect.height,
    };
  }
  function toBoard(p) {
    const t = transform();
    return {x:(p.x - t.x) / t.scale, y:(p.y - t.y) / t.scale};
  }
  function pointerMove(event) {
    if (!enabled() || (drag && drag.id !== event.pointerId)) return;
    hover = point(event);
    if (drag?.tool === 'pan') {
      const {scale} = transform();
      const limitX = Math.max(0, (width * scale + canvas.clientWidth) / 2 - 32);
      const limitY = Math.max(0, (height * scale + canvas.clientHeight) / 2 - 32);
      panX = clamp(drag.panX + hover.x - drag.start.x, -limitX, limitX);
      panY = clamp(drag.panY + hover.y - drag.start.y, -limitY, limitY);
    } else if (drag) {
      const p = toBoard(hover);
      const last = drag.points.at(-1);
      if (drag.tool === 'rect') drag.points[1] = p;
      else if (p.x !== last.x || p.y !== last.y) drag.points.push(p);
    }
    schedule();
  }
  canvas.addEventListener('pointerdown', event => {
    if (!enabled() || drag || event.button > 1) return;
    event.preventDefault();
    const start = point(event);
    const op = moving || event.button === 1 ? 'pan' : tool;
    const p = toBoard(start);
    if (op !== 'pan' && (p.x < 0 || p.y < 0 || p.x >= width || p.y >= height)) return;
    const index = Math.floor(p.y) * width + Math.floor(p.x);
    if (['draw','erase'].includes(op) && boardPixels[index * 4 + 3] < 128) return;
    if (op !== 'pan') $('showChanges').checked = true;
    drag = {tool:op, id:event.pointerId, width:brushWidth(), points:[p], start, panX, panY};
    canvas.setPointerCapture(event.pointerId);
    canvas.focus({preventScroll:true});
    syncTools();
  }, {signal});
  canvas.addEventListener('pointermove', pointerMove, {signal});
  canvas.addEventListener('pointerup', event => {
    if (drag?.id !== event.pointerId) return;
    pointerMove(event);
    const op = drag;
    drag = null;
    const first = op.points[0], last = op.points.at(-1);
    const emptyBox = op.tool === 'rect' && (Math.abs(last.x-first.x) < 1 || Math.abs(last.y-first.y) < 1);
    if (op.tool !== 'pan' && !emptyBox) remember(op);
    else syncTools();
  }, {signal});
  canvas.addEventListener('lostpointercapture', event => {
    if (drag?.id === event.pointerId) { drag = null; syncTools(); }
  }, {signal});
  canvas.addEventListener('pointerleave', () => { hover = null; schedule(); }, {signal});
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    changeZoom(Math.exp(-event.deltaY * .002), point(event));
  }, {passive:false, signal});
  function chooseTool(name) {
    if (drag) return;
    tool = name;
    syncTools();
  }
  dialog.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's' && !event.altKey) {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat && !$('editorSave').disabled) $('editorSave').click();
      return;
    }
    if (!enabled()) return;
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && (key === 'z' || key === 'y')) {
      event.preventDefault();
      stepHistory(key === 'z' && !event.shiftKey);
    } else if (!event.ctrlKey && !event.metaKey && !event.altKey) {
      const shortcut = {b:'draw', e:'erase', r:'rect', h:'pan'}[key];
      if (shortcut) chooseTool(shortcut);
      if (event.code === 'Space' && !event.target.closest?.('input,textarea,select')) {
        event.preventDefault();
        if (!event.repeat && !moving) { moving = true; syncTools(); }
      }
    }
  }, {signal});
  function stopMoving() { moving = false; syncTools(); }
  dialog.addEventListener('keyup', event => { if (event.code === 'Space') stopMoving(); }, {signal});
  window.addEventListener('blur', stopMoving, {signal});
  for (const button of dialog.querySelectorAll('[data-edit-tool]')) {
    button.addEventListener('click', () => chooseTool(button.dataset.editTool), {signal});
  }
  for (const button of dialog.querySelectorAll('[data-edit-view]')) {
    button.hidden = !hasOriginal && button.dataset.editView === 'original';
    button.addEventListener('click', () => { view = button.dataset.editView; syncTools(); }, {signal});
  }
  $('editZoomIn').addEventListener('click', () => changeZoom(1.35), {signal});
  $('editZoomOut').addEventListener('click', () => changeZoom(1 / 1.35), {signal});
  $('editFit').addEventListener('click', () => changeZoom(0), {signal});
  $('editWidth').addEventListener('input', syncTools, {signal});
  $('showChanges').addEventListener('change', schedule, {signal});
  $('undoEdit').addEventListener('click', () => stepHistory(true), {signal});
  $('redoEdit').addEventListener('click', () => stepHistory(false), {signal});
  $('resetEdits').addEventListener('click', () => remember({tool:'clear'}), {signal});

  const observer = new ResizeObserver(schedule);
  function close() {
    controller.abort();
    observer.disconnect();
    cancelAnimationFrame(pendingFrame);
    for (const image of Object.values(images)) image.close();
    dialog.close();
  }
  function cancel() {
    if (saving) return;
    if (!hasEffectiveHistory() || window.confirm('放弃本次未提交的修改？')) close();
  }
  $('editorCancel').addEventListener('click', cancel, {signal});
  dialog.addEventListener('cancel', event => { event.preventDefault(); cancel(); }, {signal});
  window.addEventListener('beforeunload', event => {
    if (hasEffectiveHistory()) { event.preventDefault(); event.returnValue = true; }
  }, {signal});
  $('editorSave').addEventListener('click', async () => {
    if (!enabled() || !history.length || drag) return;
    saving = true;
    $('editorError').textContent = '';
    $('editorBusy').textContent = '正在应用修改…';
    $('editorBusy').hidden = false;
    syncTools();
    try {
      const preserve = hasInitial && !history.some(op => op.tool === 'clear');
      const previous = preserve ? initial.getImageData(0, 0, width, height).data : null;
      await save(await exportChanges(layer, boardPixels, previous));
      close();
    } catch (err) {
      $('editorError').textContent = err.message || '提交失败，请重试。';
      $('editorBusy').hidden = true;
      saving = false;
      syncTools();
    }
  }, {signal});

  $('editorTitle').textContent = (side === 'bottom' ? '背面' : '正面') + ' · 局部编辑线稿';
  $('editorError').textContent = '';
  $('editorBusy').textContent = '正在加载图层…';
  $('editorBusy').hidden = false;
  $('showChanges').checked = true;
  dialog.showModal();
  canvas.width = 1;
  canvas.focus({preventScroll:true});
  observer.observe(canvas);
  syncTools();
  try {
    const layers = hasOriginal ? ['composite','original','edits'] : ['composite','edits'];
    await Promise.all(layers.map(async name => {
      const query = new URLSearchParams({side, rev:revision});
      if (name !== 'edits') { query.set('view', name); query.set('light_angle', angle); }
      const path = name === 'edits' ? '/edits.png?' : '/render?';
      const response = await request(url + path + query, {cache:'no-store', signal});
      const image = await createImageBitmap(await response.blob());
      if (signal.aborted) image.close();
      else images[name] = image;
    }));
    if (signal.aborted) return;
    const scale = 2048 / Math.max(board.width_mm, board.height_mm);
    width = Math.max(1, Math.round(board.width_mm * scale));
    height = Math.max(1, Math.round(board.height_mm * scale));
    initial = makeLayer(width, height);
    hasInitial = loadChanges(initial, images.edits);
    layer = makeLayer(width, height);
    layer.drawImage(images.original || images.composite, 0, 0, width, height);
    boardPixels = layer.getImageData(0, 0, width, height).data;
    layer.clearRect(0, 0, width, height);
    layer.drawImage(initial.canvas, 0, 0);
    $('editorBusy').hidden = true;
    syncTools();
  } catch (err) {
    if (signal.aborted) return;
    close();
    throw err;
  }
}
