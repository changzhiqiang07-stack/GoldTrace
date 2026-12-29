// The reference image is a guide only. Export a separate white-on-black PNG.
export function drawShape({session, request, url, onSave}) {
  if (document.querySelector('#shapeEditor[open]')) return;
  const dialog = document.createElement('dialog');
  dialog.id = 'shapeEditor';
  dialog.setAttribute('aria-labelledby', 'shapeEditorTitle');
  dialog.innerHTML = `
    <style>
      #shapeEditor {
        width:min(1120px,96vw); height:min(910px,94dvh); margin:auto; padding:0;
        color:var(--text); background:#171c25; border:1px solid #414955; border-radius:10px;
        box-shadow:0 18px 85px #000a; overflow:auto;
      }
      #shapeEditor[open] { display:grid; grid-template-rows:auto auto minmax(160px,1fr) auto }
      #shapeEditor::backdrop { background:#05070bd9 }
      #shapeEditor .editor-stage { display:grid; place-items:center; min-width:0 }
      #shapeEditor canvas { display:block; cursor:crosshair; touch-action:none; outline:1px solid #78828d }
      #shapeEditor button:disabled { opacity:.46 }
      #shapeEditor .editor-guide { flex:1 1 270px }
      #shapeEditor .warning { color:#ffb196 }
    </style>
    <header class="editor-head">
      <h2 id="shapeEditorTitle">手绘板型</h2>
      <span class="editor-guide" id="shapeDimensions"></span>
      <label class="editor-toggle"><input type="checkbox" id="shapeRef" checked> 显示原图参考</label>
    </header>
    <div class="editor-tools">
      <div class="segments">
        <button id="shapeAdd" aria-pressed="true" class="active">添加板材</button>
        <button id="shapeCut" aria-pressed="false">挖空</button>
      </div>
      <button class="btn secondary" id="shapeStart">沿用当前板框</button>
      <div class="editor-history">
        <button id="shapeUndo" class="tool" title="Ctrl + Z">撤销</button>
        <button id="shapeRedo" class="tool" title="Ctrl + Shift + Z">重做</button>
        <button id="shapeClear" class="tool">清空</button>
      </div>
    </div>
    <div class="editor-stage">
      <canvas id="shapeCanvas" aria-label="按住拖动绘制板型，松手自动闭合"></canvas>
    </div>
    <footer class="editor-footer">
      <p class="editor-guide" id="shapeStatus" role="status"></p>
      <div class="editor-actions">
        <button class="btn secondary" id="shapeCancel">取消</button>
        <button class="btn gold" id="shapeSave" disabled>应用板型</button>
      </div>
    </footer>`;
  document.body.append(dialog);
  const get = id => dialog.querySelector('#shape' + id);
  const board = session.board;
  const ratio = board.width_mm / board.height_mm;
  const width = Math.max(1, Math.round(1600 * Math.min(1, ratio)));
  const height = Math.max(1, Math.round(1600 / Math.max(1, ratio)));
  const canvas = get('Canvas');
  const mask = document.createElement('canvas');
  mask.width = canvas.width = width;
  mask.height = canvas.height = height;
  const ctx = canvas.getContext('2d');
  const ink = mask.getContext('2d');
  const stage = canvas.parentElement;
  const controller = new AbortController();
  const history = [];
  let position = 0;
  let reference = null;
  let stroke = null;
  let renderRaf = 0;
  let saving = false;
  let cutting = false;
  let hasMaterial = false;
  canvas.tabIndex = 0;
  get('Dimensions').textContent = board.width_mm + ' × ' + board.height_mm + ' mm 画布';

  function hint(message = '', warning = false) {
    if (cutting && !message && !session.config.shape_allow_cutouts) {
      message = '当前仅能修剪外边缘。要挖内孔，请先在板型设置中打开「允许内部镂空」。';
      warning = true;
    }
    get('Status').textContent = message || (cutting
      ? '在板内画出挖空区。面积不足 20 mm² 或太靠近边缘的内孔会被自动过滤。'
      : '按住拖动画轮廓，松手自动闭合。多笔可叠加，请保持板材连通。原图将按适配选项重新取景。');
    get('Status').classList.toggle('warning', warning);
  }

  function updateControls() {
    for (const button of dialog.querySelectorAll('button')) button.disabled = saving;
    get('Undo').disabled = saving || !position;
    get('Redo').disabled = saving || position === history.length;
    get('Clear').disabled = get('Save').disabled = get('Cut').disabled = saving || !hasMaterial;
    if (!hasMaterial) cutting = false;
    for (const [id, active] of [['Add', !cutting], ['Cut', cutting]]) {
      get(id).classList.toggle('active', active);
      get(id).setAttribute('aria-pressed', String(active));
    }
  }

  function render() {
    ctx.fillStyle = '#111823';
    ctx.fillRect(0, 0, width, height);
    if (reference && get('Ref').checked) {
      const scale = Math.min(width / reference.width, height / reference.height);
      const w = reference.width * scale, h = reference.height * scale;
      ctx.globalAlpha = .62;
      ctx.drawImage(reference, (width - w) / 2, (height - h) / 2, w, h);
      ctx.globalAlpha = 1;
    }
    if (hasMaterial) {
      ctx.globalAlpha = get('Ref').checked ? .48 : .93;
      ctx.drawImage(mask, 0, 0);
      ctx.globalAlpha = 1;
    }
    if (!stroke) return;
    ctx.strokeStyle = cutting ? '#ff5775' : '#f6ca5d';
    ctx.lineWidth = 2.5 * width / Math.max(1, canvas.clientWidth);
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.stroke(stroke.path);
    ctx.beginPath();
    ctx.moveTo(...stroke.last);
    ctx.lineTo(...stroke.first);
    ctx.setLineDash([ctx.lineWidth * 2, ctx.lineWidth * 2]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function scheduleRender() {
    if (!renderRaf) renderRaf = requestAnimationFrame(() => { renderRaf = 0; render(); });
  }

  function detectHasMaterial() {
    const sample = document.createElement('canvas');
    const sw = Math.max(1, Math.min(200, width));
    const sh = Math.max(1, Math.min(200, height));
    sample.width = sw;
    sample.height = sh;
    const sc = sample.getContext('2d', {willReadFrequently:true});
    sc.drawImage(mask, 0, 0, sw, sh);
    const data = sc.getImageData(0, 0, sw, sh).data;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 16) return true;
    }
    return false;
  }

  function rebuild() {
    ink.fillStyle = '#fff';
    ink.clearRect(0, 0, width, height);
    let anyAdd = false;
    let anyCut = false;
    for (const step of history.slice(0, position)) {
      if (step.reset) {
        ink.clearRect(0, 0, width, height);
        anyAdd = false;
        anyCut = false;
      }
      if (!step.path) continue;
      ink.globalCompositeOperation = step.cut ? 'destination-out' : 'source-over';
      ink.fill(step.path, 'evenodd');
      if (step.cut) anyCut = true;
      else anyAdd = true;
    }
    ink.globalCompositeOperation = 'source-over';
    hasMaterial = anyAdd ? (anyCut ? detectHasMaterial() : true) : false;
    updateControls();
    hint();
    render();
  }

  function push(step) {
    history.splice(position);
    history.push(step);
    position++;
    rebuild();
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [Math.min(width, Math.max(0, (event.clientX - rect.left) * width / rect.width)),
            Math.min(height, Math.max(0, (event.clientY - rect.top) * height / rect.height))];
  }

  canvas.onpointerdown = event => {
    if (stroke || saving || event.button !== 0) return;
    event.preventDefault();
    canvas.focus({preventScroll:true});
    const first = point(event);
    stroke = {id:event.pointerId, path:new Path2D(), first, last:first, count:1};
    stroke.path.moveTo(...first);
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = event => {
    if (stroke?.id !== event.pointerId) return;
    const points = event.getCoalescedEvents?.();
    for (const sample of points?.length ? points : [event]) {
      stroke.last = point(sample);
      stroke.path.lineTo(...stroke.last);
      stroke.count++;
    }
    scheduleRender();
  };
  canvas.onpointerup = event => {
    if (stroke?.id !== event.pointerId) return;
    const {path, count} = stroke;
    stroke = null;
    if (count < 3) {
      hint('请按住拖动画出一块有面积的轮廓。', true);
      render();
      return;
    }
    path.lineTo(...point(event));
    path.closePath();
    push({path, cut:cutting});
  };
  canvas.onlostpointercapture = event => {
    if (stroke?.id === event.pointerId) {
      stroke = null;
      render();
    }
  };
  get('Ref').onchange = render;
  get('Start').onclick = () => {
    const path = new Path2D();
    if (board.outline_mm?.length) {
      for (const ring of [board.outline_mm, ...board.cutouts_mm]) {
        ring.forEach(([x,y], i) => {
          const px = width * x / board.width_mm, py = height * y / board.height_mm;
          if (i) path.lineTo(px, py);
          else path.moveTo(px, py);
        });
        path.closePath();
      }
    } else {
      path.roundRect(0, 0, width, height, board.corner_radius_mm * width / board.width_mm);
    }
    push({reset:true, path});
  };
  get('Add').onclick = () => { cutting = false; updateControls(); hint(); };
  get('Cut').onclick = () => { cutting = true; updateControls(); hint(); };
  get('Clear').onclick = () => push({reset:true});
  get('Undo').onclick = () => { position--; rebuild(); };
  get('Redo').onclick = () => { position++; rebuild(); };
  dialog.onkeydown = event => {
    if (!(event.metaKey || event.ctrlKey) || stroke || saving) return;
    const key = event.key.toLowerCase();
    if (key === 's') {
      event.preventDefault();
      if (!get('Save').disabled) get('Save').click();
      return;
    }
    if (key !== 'z' && key !== 'y') return;
    event.preventDefault();
    get(key === 'y' || event.shiftKey ? 'Redo' : 'Undo').click();
  };
  const closeWithConfirm = () => {
    if (saving) return;
    if (position > 0 && !window.confirm('放弃未应用的板型修改？')) return;
    dialog.close();
  };
  get('Cancel').onclick = closeWithConfirm;
  dialog.oncancel = event => {
    event.preventDefault();
    closeWithConfirm();
  };
  get('Save').onclick = async () => {
    if (saving || stroke || !hasMaterial) return;
    saving = true;
    updateControls();
    hint('正在生成板型并适配图稿…');
    const output = document.createElement('canvas');
    output.width = width;
    output.height = height;
    const png = output.getContext('2d', {alpha:false});
    png.fillStyle = '#000';
    png.fillRect(0, 0, width, height);
    png.drawImage(mask, 0, 0);
    try {
      const blob = await new Promise(resolve => output.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('无法编码板型图片。');
      const file = new File([blob], '手绘板型.png', {type:'image/png'});
      const saved = await onSave(file);
      if (saved) dialog.close();
      else hint('板型没有应用成功。请检查轮廓面积、连通性和开孔，调整后重试。', true);
    } catch (error) {
      hint(error.message, true);
    } finally {
      saving = false;
      updateControls();
    }
  };
  const observer = new ResizeObserver(() => {
    const scale = Math.min((stage.clientWidth - 22) / width, (stage.clientHeight - 22) / height);
    canvas.style.width = Math.max(1, width * scale) + 'px';
    canvas.style.height = Math.max(1, height * scale) + 'px';
  });
  dialog.onclose = () => {
    controller.abort();
    if (renderRaf) cancelAnimationFrame(renderRaf);
    observer.disconnect();
    reference?.close();
    dialog.remove();
  };
  dialog.showModal();
  observer.observe(stage);
  rebuild();
  request(url + '/source.png?side=top&rev=' + session.revision, {signal:controller.signal})
    .then(response => response.blob())
    .then(blob => createImageBitmap(blob))
    .then(image => {
      if (!dialog.open) return image.close();
      reference = image;
      render();
    })
    .catch(() => {
      if (!dialog.open) return;
      get('Ref').checked = false;
      get('Ref').disabled = true;
      hint('原图参考暂时不可用，仍可绘制。', true);
    });
}
