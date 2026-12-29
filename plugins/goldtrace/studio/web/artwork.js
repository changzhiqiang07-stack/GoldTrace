import {readArtwork,writeArtwork} from './artwork-png.js?v=4.13.2';

const $ = id => document.getElementById(id);
const clamp = (n,min,max) => Math.min(max,Math.max(min,n));
const rgb = hex => [1,3,5].map(i => parseInt(hex.slice(i,i+2),16));
const swatch = values => 'rgb(' + values.join(',') + ')';

function surface(width,height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext('2d',{willReadFrequently:true});
}

function markButton(button,active) {
  button.classList.toggle('active',active);
  button.setAttribute('aria-pressed',String(active));
}

function drawPattern(context,pattern) {
  context.beginPath();
  if (pattern === 'heart') {
    context.moveTo(0,46);
    context.bezierCurveTo(-78,-6,-42,-72,0,-30);
    context.bezierCurveTo(42,-72,78,-6,0,46);
  } else if (pattern === 'moon') {
    context.arc(0,0,48,-1.25,1.25,true);
    context.bezierCurveTo(-32,30,-32,-30,48*Math.cos(-1.25),48*Math.sin(-1.25));
  } else if (pattern === 'spark') {
    context.moveTo(0,-50);
    for (let i=0; i<4; i++) {
      context.quadraticCurveTo(6,-6,50,0);
      context.rotate(Math.PI/2);
    }
  } else {
    for (let i=0; i<10; i++) {
      const angle = Math.PI*(i/5-.5), radius = i%2 ? 22 : 49;
      context.lineTo(radius*Math.cos(angle),radius*Math.sin(angle));
    }
  }
  context.closePath();
  context.fill();
}

// Work on straight, unpremultiplied bytes. Only the preview is a Canvas image.
function paintPixels(previous,source,boardPixels,paint,code,picture) {
  const pixels = previous.slice();
  let changed = false;
  for (let i=0; i<pixels.length; i+=4) {
    if (boardPixels[i+3]<128 || source[i+3]<128) continue;
    const r = picture ? source[i] : paint[0];
    const g = picture ? source[i+1] : paint[1];
    const b = picture ? source[i+2] : paint[2];
    if (pixels[i+3]===code && (code===0 || (pixels[i]===r && pixels[i+1]===g && pixels[i+2]===b))) continue;
    pixels[i] = code ? r : 0;
    pixels[i+1] = code ? g : 0;
    pixels[i+2] = code ? b : 0;
    pixels[i+3] = code;
    changed = true;
  }
  return changed ? pixels : previous;
}

export async function openArtwork({url,request,side,revision,board,angle,hasOriginal,color,gold,
                                  maskColor,copperColor,silkColor,maskName,silkName,save}) {
  const dialog = $('artworkEditor'), canvas = $('artCanvas');
  const ctx = canvas.getContext('2d');
  const controller = new AbortController();
  const {signal} = controller;
  const on = (target,name,listener,options={}) => target.addEventListener(name,listener,{...options,signal});
  const buttons = key => dialog.querySelectorAll('[data-art-' + key + ']');
  const materialColors = {
    10:rgb(maskColor), 20:rgb(copperColor),
    30:rgb(silkColor), 40:[224,186,94],
  };
  const names = {10:maskName+'色阻焊',20:'覆油铜',30:silkName+'色丝印',40:'沉金'};
  const images = {};
  const history = [], redo = [];
  let width,height,original,initial,overlay,selection,stamp,current;
  let mode='region', tool=hasOriginal ? 'pick' : 'brush', base=hasOriginal ? 'original' : 'composite';
  let material=30, pattern='star', picture=null, tintedPicture=null, tintedKey='', placing=false;
  let zoom=1, panX=0, panY=0, panTool=false, space=false, drag=null, cursor=null, frame=0;
  let stampX=0, stampY=0, busy=true, saving=false;
  let restoredSelection=false;
  const manual = () => tool==='brush' || tool==='erase';
  const canKeepLines = () => !color && mode==='region' && material!==40;
  const keepPicture = () => color && mode==='pattern' && pattern==='file' && $('artKeepColors').checked;
  const paint = () => color ? rgb($('artColor').value) : materialColors[material];
  const brushSize = () => $('artBrush').valueAsNumber * width/board.width_mm;
  const pending = () => mode==='region' ? Boolean(current?.mask) :
    placing && (mode==='text' ? Boolean($('artText').value.trim()) : pattern!=='file' || Boolean(picture));
  const changed = () => Boolean(current && current.pixels!==initial);
  const applyOnSave = () => pending() && !(mode==='region' && restoredSelection);
  const zoomLabel = () => Math.round(zoom*100)+'%';

  function note(message,error=false) {
    $('artNotice').textContent = message;
    $('artNotice').classList.toggle('error',error);
  }
  function waitFor(message) {
    busy = Boolean(message);
    $('artBusy').textContent = message || '';
    $('artBusy').hidden = !busy;
    sync();
  }
  function sync() {
    const region = mode==='region', file = pattern==='file';
    $('artPanel').disabled = busy;
    $('artRegion').hidden = !region;
    $('artTextBox').hidden = mode!=='text';
    $('artPatternBox').hidden = mode!=='pattern';
    $('artOriginalColors').hidden = !file || !color;
    $('artSmart').hidden = !hasOriginal;
    $('artBrushRow').hidden = !manual();
    $('artToleranceRow').hidden = manual();
    $('artSizeRow').hidden = region;
    if ($('artRotateRow')) $('artRotateRow').hidden = region;
    $('artRGB').hidden = !color || keepPicture();
    $('artShadeRow').hidden = !region;
    $('artMaterials').hidden = color;
    $('artKeepLinesRow').hidden = !canKeepLines();
    $('artLinesHint').textContent = $('artKeepLines').checked
      ? '提交后在成品预览中查看实际避让效果。'
      : '改色将覆盖选区内的线稿。';
    $('artHex').textContent = $('artColor').value.toUpperCase();
    $('artCancel').disabled = saving;
    $('artUndo').disabled = busy || Boolean(drag) || !history.length;
    $('artRedo').disabled = busy || Boolean(drag) || !redo.length;
    $('artReset').disabled = busy || Boolean(drag) || !current?.marked;
    $('artDeselect').disabled = !current?.mask;
    $('artApply').disabled = !pending() || Boolean(drag);
    $('artApply').textContent = region ? '应用改色' : mode==='text' ? '添加文字' : '添加图案';
    $('artRestore').hidden = !region;
    $('artRestore').disabled = !current?.marked || !current?.mask;
    $('artSave').textContent = applyOnSave() ? '应用并提交' : '提交修改';
    $('artSave').disabled = busy || Boolean(drag) || (!changed() && !applyOnSave());
    $('artHint').textContent = region ? (manual()
      ? '在图上拖动，蓝绿色区域为选区。'
      : '点击头发或衣物选中区域。可加选、减选，或刷选修边。')
      : '点击或拖动调整位置，可调节宽度与旋转角度后添加。提交后图文合并到当前面。';
    for (const name of ['Tolerance','Brush','Size']) {
      const input = $('art'+name);
      const value = input.valueAsNumber;
      input.style.setProperty('--fill',100*(value-input.min)/(input.max-input.min)+'%');
      $('art'+name+'Value').textContent = name==='Tolerance' ? value.toFixed(2) :
        (name==='Size' ? value*.01*board.width_mm : value).toFixed(2) + ' mm';
    }
    const rotInput = $('artRotate');
    if (rotInput) {
      const rotVal = rotInput.valueAsNumber || 0;
      rotInput.style.setProperty('--fill',100*(rotVal-rotInput.min)/(rotInput.max-rotInput.min)+'%');
      if ($('artRotateValue')) $('artRotateValue').textContent = Math.round(rotVal) + '°';
      for (const btn of buttons('angle')) markButton(btn, Number(btn.dataset.artAngle) === Math.round(rotVal));
    }
    for (const btn of buttons('tool')) markButton(btn,!panTool && btn.dataset.artTool===tool);
    for (const btn of buttons('alpha')) markButton(btn,Number(btn.dataset.artAlpha)===material);
    for (const btn of buttons('pattern')) markButton(btn,btn.dataset.artPattern===pattern);
    for (const btn of buttons('mode')) markButton(btn,btn.dataset.artMode===mode);
    for (const btn of buttons('view')) {
      btn.hidden = !hasOriginal && btn.dataset.artView==='original';
      markButton(btn,btn.dataset.artView===base);
    }
    markButton($('artPan'),panTool);
    canvas.style.cursor = drag?.kind==='pan' ? 'grabbing' : panTool || space ? 'grab' : region ? 'crosshair' : 'move';
    schedule();
  }

  function transform() {
    const scale = zoom*Math.max(.001,Math.min((canvas.clientWidth-24)/width,(canvas.clientHeight-24)/height));
    return {x:(canvas.clientWidth-width*scale)/2+panX,y:(canvas.clientHeight-height*scale)/2+panY,scale};
  }
  function point(event) {
    const bounds = canvas.getBoundingClientRect();
    const u = (event.clientX-bounds.left)*canvas.clientWidth/bounds.width;
    const v = (event.clientY-bounds.top)*canvas.clientHeight/bounds.height;
    const {x,y,scale} = transform();
    return {u,v,x:(u-x)/scale,y:(v-y)/scale};
  }
  function changeZoom(factor,p) {
    if (drag || busy) return;
    const next = clamp(zoom*factor,1,24), ratio=next/zoom;
    const dx = p ? p.u-canvas.clientWidth/2 : 0;
    const dy = p ? p.v-canvas.clientHeight/2 : 0;
    panX = next===1 ? 0 : dx+(panX-dx)*ratio;
    panY = next===1 ? 0 : dy+(panY-dy)*ratio;
    zoom=next;
    schedule();
  }
  function stampAtCenter() {
    const {x,y,scale} = transform();
    stampX=clamp((canvas.clientWidth/2-x)/scale,0,width);
    stampY=clamp((canvas.clientHeight/2-y)/scale,0,height);
    placing=true;
  }
  function drawStamp(c) {
    const size = width*$('artSize').valueAsNumber/100;
    const rad = (($('artRotate')?.valueAsNumber) || 0) * Math.PI / 180;
    c.save();
    c.translate(stampX,stampY);
    if (rad) c.rotate(rad);
    c.fillStyle=swatch(paint());
    if (mode==='text') {
      const fonts = {sans:'"Microsoft YaHei",sans-serif',serif:'SimSun,serif',kai:'KaiTi,serif'};
      c.font='bold 100px '+fonts[$('artFont').value];
      c.textAlign='center';
      c.textBaseline='middle';
      const text = $('artText').value.trim();
      const rawScale = size/Math.max(1,c.measureText(text).width);
      const scale = Math.min(rawScale, (height*0.42)/100);
      c.scale(scale,scale);
      c.fillText(text,0,0);
    } else if (pattern==='file') {
      const h = size*picture.height/picture.width;
      c.drawImage(picture,-size/2,-h/2,size,h);
    } else {
      c.scale(size/100,size/100);
      drawPattern(c,pattern);
    }
    c.restore();
  }
  function ensureTintedPicture() {
    if (!picture) return null;
    const p = paint();
    const key = p.join(',') + ':' + picture.width + 'x' + picture.height;
    if (tintedPicture && tintedKey === key) return tintedPicture;
    const off = document.createElement('canvas');
    off.width = picture.width;
    off.height = picture.height;
    const oc = off.getContext('2d');
    oc.drawImage(picture, 0, 0);
    oc.globalCompositeOperation = 'source-in';
    oc.fillStyle = swatch(p);
    oc.fillRect(0, 0, off.width, off.height);
    tintedPicture = off;
    tintedKey = key;
    return tintedPicture;
  }
  function buildStamp() {
    stamp.clearRect(0,0,width,height);
    drawStamp(stamp);
    if (pattern==='file' && mode==='pattern' && !keepPicture()) {
      stamp.save();
      stamp.globalCompositeOperation='source-in';
      stamp.fillStyle=swatch(paint());
      stamp.fillRect(0,0,width,height);
      stamp.restore();
    }
  }
  function draw() {
    frame=0;
    if (!current || signal.aborted || !canvas.clientWidth || !canvas.clientHeight) return;
    const cw=canvas.clientWidth, ch=canvas.clientHeight, dpr=window.devicePixelRatio || 1;
    if (canvas.width!==Math.round(cw*dpr) || canvas.height!==Math.round(ch*dpr)) {
      canvas.width=Math.round(cw*dpr);
      canvas.height=Math.round(ch*dpr);
    }
    const {x,y,scale} = transform();
    ctx.setTransform(canvas.width/cw,0,0,canvas.height/ch,0,0);
    ctx.clearRect(0,0,cw,ch);
    ctx.save();
    ctx.translate(x,y);
    ctx.scale(scale,scale);
    ctx.imageSmoothingQuality='high';
    ctx.drawImage(images[base],0,0,width,height);
    ctx.globalCompositeOperation='source-atop';
    ctx.drawImage(overlay.canvas,0,0);
    if (mode==='region') {
      ctx.globalAlpha=.5;
      ctx.drawImage(selection.canvas,0,0);
    } else if (pending()) {
      if (mode==='pattern' && pattern==='file' && !keepPicture()) {
        const tinted = ensureTintedPicture();
        if (tinted) {
          const size = width*$('artSize').valueAsNumber/100;
          const h = size*picture.height/picture.width;
          const rad = (($('artRotate')?.valueAsNumber) || 0) * Math.PI / 180;
          ctx.save();
          ctx.translate(stampX, stampY);
          if (rad) ctx.rotate(rad);
          ctx.drawImage(tinted, -size/2, -h/2, size, h);
          ctx.restore();
        }
      } else drawStamp(ctx);
    }
    ctx.restore();
    if (cursor && mode==='region' && manual() && !panTool && !space) {
      ctx.beginPath();
      ctx.arc(cursor.u,cursor.v,brushSize()*scale/2,0,Math.PI*2);
      ctx.lineWidth=3;
      ctx.strokeStyle='#0b101c';
      ctx.stroke();
      ctx.lineWidth=1.5;
      ctx.strokeStyle=tool==='brush' ? '#43fddb' : '#ff7995';
      ctx.stroke();
    }
    $('artZoom').textContent=zoomLabel();
  }
  function schedule() {
    if (!frame && !signal.aborted) frame=requestAnimationFrame(draw);
  }

  function drawSelection(mask) {
    if (!mask) { selection.clearRect(0,0,width,height); return; }
    const image = selection.createImageData(width,height);
    for (let p=0; p<mask.length; p++) {
      if (!mask[p]) continue;
      const i=p*4;
      image.data[i+1]=237;
      image.data[i+2]=201;
      image.data[i+3]=255;
    }
    selection.putImageData(image,0,0);
  }
  function drawOverlay(pixels) {
    const image=overlay.createImageData(width,height);
    const output=image.data;
    for (let i=0; i<pixels.length; i+=4) {
      const alpha=pixels[i+3];
      if (!alpha) {
        if (initial[i+3] && base==='composite' && hasOriginal) {
          output[i]=original[i]; output[i+1]=original[i+1]; output[i+2]=original[i+2]; output[i+3]=255;
        }
        continue;
      }
      if (color) {
        const light=Math.round(original[i]*.299+original[i+1]*.587+original[i+2]*.114)/255;
        const factor=alpha===200 ? .35+.9*light : 1;
        for (let c=0; c<3; c++) output[i+c]=pixels[i+c]*factor;
      } else {
        // The server applies clearances. Leave saved regions visible in its rendered composite.
        const preserved=alpha===11 || alpha===21 || alpha===31;
        if (preserved && base==='composite' && initial[i+3]===alpha) continue;
        const code=preserved ? alpha-1 : alpha;
        const tint=materialColors[code===40 && !gold ? 30 : code];
        if (tint) output.set(tint,i);
      }
      output[i+3]=255;
    }
    overlay.putImageData(image,0,0);
  }
  function showState(next) {
    if (current?.pixels!==next.pixels) drawOverlay(next.pixels);
    current=next;
    drawSelection(current.mask);
    sync();
  }
  function remember(pixels,mask=null) {
    if (pixels===current.pixels && mask===current.mask) return;
    restoredSelection=false;
    history.push(current);
    redo.length=0;
    // Selection steps share the underlying immutable PNG bytes. Cap undo memory on large boards.
    let cost=0;
    const seen=new Set([pixels,initial]);
    for (let n=history.length-1; n>=0; n--) {
      const entry=history[n];
      cost += entry.mask?.byteLength || 0;
      if (!seen.has(entry.pixels)) cost+=entry.pixels.byteLength;
      seen.add(entry.pixels);
      if (cost>72*1024*1024 || history.length-n>30) { history.splice(0,n+1); break; }
    }
    let marked=false;
    if (pixels===current.pixels) marked=current.marked;
    else for (let i=3; i<pixels.length; i+=4) {
      if (pixels[i]) { marked=true; break; }
    }
    showState({pixels,mask,marked});
  }
  function historyStep(back) {
    const from=back ? history : redo;
    if (busy || drag || !from.length) return;
    (back ? redo : history).push(current);
    placing=false;
    const next=from.pop();
    // Keep a restored selection editable without silently reapplying an undone paint on save.
    restoredSelection=Boolean(next.mask);
    if (next.mask) mode='region';
    showState(next);
    note((back ? '已撤销' : '已重做')+(restoredSelection ? '。如需为恢复的选区改色，点击「应用改色」。' : ''));
  }
  function setMask(mask,method) {
    let count=0;
    for (let i=0;i<mask.length;i++) {
      if (original[4*i+3]<128) mask[i]=0;
      if (mask[i]) count++;
    }
    remember(current.pixels,count ? mask : null);
    const source=method==='color' ? '已按相邻颜色选择' : method==='semantic' ? '已使用智能选区' : '已选中区域';
    note(count ? source+'，可继续修边或应用改色。' : '未选中区域，可调整灵敏度或手动刷选。');
  }
  async function selectAt(p) {
    const params=new URLSearchParams({side,x:(p.x/width).toFixed(6),y:(p.y/height).toFixed(6),tolerance:$('artTolerance').value});
    waitFor('正在识别选区…');
    try {
      const response=await request(url+'/select-region?'+params,{cache:'no-store',signal});
      const method=response.headers.get('X-Selection-Method');
      if (method==='outside') {
        note('请点击板内图像。');
        return;
      }
      const image=await createImageBitmap(await response.blob());
      if (signal.aborted) { image.close(); return; }
      stamp.clearRect(0,0,width,height);
      stamp.drawImage(image,0,0,width,height);
      image.close();
      const data=stamp.getImageData(0,0,width,height).data;
      const next=tool!=='pick' && current.mask ? current.mask.slice() : new Uint8Array(width*height);
      for (let i=0;i<next.length;i++) if (data[i*4]>=128) next[i]=tool==='subtract' ? 0 : 1;
      setMask(next,method);
    } catch (err) {
      if (!signal.aborted) note(err.message || '选区识别失败，请手动刷选。',true);
    } finally { if (!signal.aborted) waitFor(''); }
  }
  function apply(restore=false) {
    if (!pending() || busy || drag) return false;
    const region=mode==='region';
    if (!region) buildStamp();
    const coverage=(region ? selection : stamp).getImageData(0,0,width,height).data;
    const keepLines=!restore && canKeepLines() && $('artKeepLines').checked;
    let code=0;
    if (!restore) {
      if (color) code=region && $('artShade').checked ? 200 : 255;
      else code=keepLines ? material+1 : material;
    }
    const pixels=paintPixels(current.pixels,coverage,original,paint(),code,keepPicture());
    if (pixels===current.pixels) {
      note('没有可应用的变化，请检查选区、颜色和图案位置。',true);
      return false;
    }
    placing=false;
    remember(pixels);
    note(keepLines ? '已应用改色并保留线稿。提交后查看实际避让效果。' :
      '已应用到当前面。可继续编辑，完成后提交修改。');
    return true;
  }

  function brush(from,to) {
    selection.save();
    selection.globalCompositeOperation=tool==='erase' ? 'destination-out' : 'source-over';
    selection.strokeStyle=selection.fillStyle='#00edc9';
    selection.lineCap='round';
    selection.lineWidth=brushSize();
    selection.beginPath();
    if (from.x===to.x && from.y===to.y) {
      selection.arc(to.x,to.y,selection.lineWidth/2,0,Math.PI*2);
      selection.fill();
    } else {
      selection.moveTo(from.x,from.y);
      selection.lineTo(to.x,to.y);
      selection.stroke();
    }
    selection.restore();
  }
  function move(event) {
    if (!current || busy || (drag && event.pointerId!==drag.id)) return;
    cursor=point(event);
    if (drag?.kind==='pan') {
      const {scale}=transform();
      const limitX=Math.max(0,(canvas.clientWidth+width*scale)/2-24);
      const limitY=Math.max(0,(canvas.clientHeight+height*scale)/2-24);
      panX=clamp(drag.x+cursor.u-drag.start.u,-limitX,limitX);
      panY=clamp(drag.y+cursor.v-drag.start.v,-limitY,limitY);
    } else if (drag?.kind==='paint') {
      brush(drag.last,cursor);
      drag.last=cursor;
    } else if (drag?.kind==='place') {
      stampX=clamp(cursor.x,0,width);
      stampY=clamp(cursor.y,0,height);
      placing=true;
    }
    schedule();
  }
  on(canvas,'pointerdown',event=>{
    if (busy || drag || !current || event.button>1) return;
    event.preventDefault();
    const start=point(event);
    const pan=space || panTool || event.button===1;
    if (!pan && (start.x<0 || start.y<0 || start.x>=width || start.y>=height)) return;
    canvas.focus({preventScroll:true});
    if (!pan && mode==='region' && !manual()) {
      if (original[4*(Math.floor(start.y)*width+Math.floor(start.x))+3]<128) {
        note('请点击板内图像。'); return;
      }
      void selectAt(start);
      return;
    }
    drag={kind:pan ? 'pan' : mode==='region' ? 'paint' : 'place',
      id:event.pointerId,start,last:start,x:panX,y:panY};
    canvas.setPointerCapture(event.pointerId);
    move(event);
    sync();
  });
  on(canvas,'pointermove',move);
  on(canvas,'pointerup',event=>{
    if (drag?.id!==event.pointerId) return;
    move(event);
    const paintStroke=drag.kind==='paint';
    drag=null;
    if (paintStroke) {
      const image=selection.getImageData(0,0,width,height).data;
      const mask=new Uint8Array(width*height);
      for (let i=0;i<mask.length;i++) if (image[4*i+3]>=128) mask[i]=1;
      setMask(mask);
    }
    sync();
  });
  on(canvas,'lostpointercapture',event=>{
    if (drag?.id!==event.pointerId) return;
    drag=null;
    drawSelection(current.mask);
    sync();
  });
  on(canvas,'pointerleave',()=>{ cursor=null; schedule(); });
  on(canvas,'wheel',event=>{
    event.preventDefault();
    changeZoom(Math.exp(-clamp(event.deltaY,-400,400)*.002),point(event));
  },{passive:false});
  on($('artPlus'),'click',()=>changeZoom(1.4));
  on($('artMinus'),'click',()=>changeZoom(1/1.4));
  on($('artFit'),'click',()=>changeZoom(0));
  on($('artPan'),'click',()=>{ panTool=!panTool; sync(); });
  on($('artUndo'),'click',()=>historyStep(true));
  on($('artRedo'),'click',()=>historyStep(false));
  on($('artDeselect'),'click',()=>{ remember(current.pixels); note('已取消选区。'); });
  on($('artReset'),'click',()=>{
    placing=false;
    remember(new Uint8Array(initial.length));
    note('已清空当前面的图案和改色，可撤销。');
  });
  on($('artApply'),'click',()=>apply());
  on($('artRestore'),'click',()=>apply(true));
  for (const button of buttons('view')) on(button,'click',()=>{
    if (busy) return;
    base=button.dataset.artView;
    drawOverlay(current.pixels);
    sync();
  });
  for (const button of buttons('tool')) on(button,'click',()=>{
    tool=button.dataset.artTool;
    panTool=false;
    sync();
  });
  for (const button of buttons('mode')) on(button,'click',()=>{
    if (mode===button.dataset.artMode) return;
    mode=button.dataset.artMode;
    panTool=placing=false;
    if (mode==='pattern' || (mode==='text' && $('artText').value.trim())) stampAtCenter();
    sync();
    if (mode==='text') $('artText').focus();
  });
  for (const button of buttons('alpha')) {
    const code=Number(button.dataset.artAlpha);
    button.hidden=code===40 && !gold;
    button.style.setProperty('--material',swatch(materialColors[code]));
    button.textContent=names[code];
    button.title=names[code]+' · '+swatch(materialColors[code]);
    on(button,'click',()=>{
      material=code;
      note('已选择'+names[code]+'。提交后按当前制板工艺生成。');
      sync();
    });
  }
  for (const button of buttons('pattern')) on(button,'click',()=>{
    pattern=button.dataset.artPattern;
    panTool=false;
    if (!placing) stampAtCenter();
    sync();
  });
  for (const button of buttons('angle')) on(button,'click',()=>{
    if ($('artRotate')) $('artRotate').value = button.dataset.artAngle;
    if (mode!=='region' && !placing) stampAtCenter();
    sync();
  });
  for (const id of ['artColor','artShade','artText','artFont','artSize','artRotate','artTolerance','artBrush','artKeepColors','artKeepLines']) {
    if (!$(id)) continue;
    on($(id),'input',()=>{
      if (mode!=='region' && !placing && ['artText','artSize','artFont','artRotate'].includes(id)) stampAtCenter();
      sync();
    });
  }
  on($('artUpload'),'click',()=>$('artFile').click());
  on($('artFile'),'change',async()=>{
    const file=$('artFile').files[0];
    $('artFile').value='';
    if (!file) return;
    waitFor('正在加载图案…');
    try {
      if (file.size>24*1024*1024) throw new Error('图案请使用 24 MB 以内的 PNG。');
      const header=new DataView(await file.slice(0,24).arrayBuffer());
      if (header.byteLength<24 || header.getUint32(0)!==0x89504e47 || header.getUint32(4)!==0x0d0a1a0a) {
        throw new Error('请上传 PNG 格式的图案。');
      }
      if (header.getUint32(16)*header.getUint32(20)>36000000) throw new Error('图案尺寸过大，请使用较小的 PNG。');
      const image=await createImageBitmap(file);
      if (signal.aborted) { image.close(); return; }
      picture?.close();
      picture=image;
      tintedPicture=null;
      tintedKey='';
      pattern='file';
      panTool=false;
      stampAtCenter();
      note(color ? '已加载图案，可拖动定位。' : '按 PNG 的透明轮廓填充所选材质。');
    } catch (err) { if (!signal.aborted) note(err.message || '无法读取图案。',true); }
    finally { if (!signal.aborted) waitFor(''); }
  });

  const resize=new ResizeObserver(schedule);
  function close() {
    controller.abort();
    resize.disconnect();
    cancelAnimationFrame(frame);
    for (const image of Object.values(images)) image.close();
    picture?.close();
    dialog.close();
  }
  function cancel() {
    if (saving) return;
    if ((changed() || pending()) && !window.confirm('放弃本次未提交的修改？')) return;
    close();
  }
  async function submit() {
    if (busy || drag || saving || !current) return;
    if (applyOnSave()) {
      const applied = apply();
      if (!applied && !changed()) return;
    }
    if (!changed()) return;
    saving=true;
    waitFor('正在提交修改…');
    try {
      const file=current.marked ? await writeArtwork(width,height,current.pixels) : null;
      await save(file);
      close();
    } catch (err) {
      saving=false;
      waitFor('');
      note(err.message || '提交失败，请重试。',true);
    }
  }
  on($('artCancel'),'click',cancel);
  on($('artSave'),'click',submit);
  on(dialog,'cancel',e=>{ e.preventDefault(); cancel(); });
  on(dialog,'keydown',event=>{
    const key=event.key.toLowerCase();
    const shortcut=event.ctrlKey || event.metaKey;
    if (shortcut && key==='s') {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) void submit();
    } else if (event.target!==$('artText') && shortcut && (key==='z' || key==='y')) {
      event.preventDefault();
      historyStep(key==='z' && !event.shiftKey);
    } else if (event.code==='Space' && !event.target.closest?.('input,textarea,select')) {
      event.preventDefault();
      if (!event.repeat && !space) { space=true; sync(); }
    }
  });
  on(dialog,'keyup',e=>{ if (e.code==='Space') { space=false; sync(); } });
  on(window,'blur',()=>{ space=false; sync(); });
  on(window,'beforeunload',e=>{
    if (changed() || pending()) { e.preventDefault(); e.returnValue=true; }
  });

  $('artTitle').textContent=(side==='bottom' ? '背面' : '正面')+' · 区域改色 / 加字';
  $('artText').value='';
  $('artTolerance').value='1';
  $('artKeepColors').checked=true;
  $('artKeepLines').checked=true;
  $('artSize').value='26';
  if ($('artRotate')) $('artRotate').value='0';
  note(!hasOriginal ? '自动卡背可手动刷选、添加文字或图案。' :
    color ? '本地预览，提交后更新成品。' : '按当前工艺选材质。OSP 会将沉金图案转为丝印。');
  dialog.showModal();
  canvas.focus({preventScroll:true});
  resize.observe(canvas);
  waitFor('正在加载图稿…');
  try {
    const sources=hasOriginal ? ['composite','original'] : ['composite'];
    const sideQuery=new URLSearchParams({side,rev:revision});
    const loadBase=async view=>{
      const params=new URLSearchParams({side,rev:revision,view,light_angle:angle});
      const response=await request(url+'/render?'+params,{cache:'no-store',signal});
      const bitmap=await createImageBitmap(await response.blob());
      if (signal.aborted) bitmap.close();
      else images[view]=bitmap;
    };
    const loadLayer=async()=>{
      const response=await request(url+'/artwork?'+sideQuery,{cache:'no-store',signal});
      return readArtwork(await response.blob());
    };
    const [layer]=await Promise.all([loadLayer(),...sources.map(loadBase)]);
    if (signal.aborted) return;
    width=layer.width;
    height=layer.height;
    initial=layer.pixels;
    overlay=surface(width,height);
    selection=surface(width,height);
    stamp=surface(width,height);
    stamp.drawImage(images.original || images.composite,0,0,width,height);
    original=stamp.getImageData(0,0,width,height).data;
    let marked=false;
    for (let i=3;i<initial.length;i+=4) {
      if (initial[i]) { marked=true; break; }
    }
    showState({pixels:initial,mask:null,marked});
    waitFor('');
  } catch (err) {
    if (signal.aborted) return;
    close();
    throw err;
  }
}
