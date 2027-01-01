const $ = id => document.getElementById(id);
const $$ = selector => [...document.querySelectorAll(selector)];
const icons = {
  chip:'M5 5h10l4 4v10H9l-4-4z M8 8h6l2 2v6h-6l-2-2z M2 8h3m-3 5h3m14-2h3m-3 5h3M9 2v3m5-3v3m-3 14v3m5-3v3',
  upload:'M12 15V3m-5 5 5-5 5 5M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  copy:'M9 9h11v12H9z M15 6V3H4v13h2',
  gallery:'M3 4h18v16H3z M4 17l6-6 4 4 3-4 4 5 M16 8h.01',
  spark:'m13 3 1.8 5.2L20 10l-5.2 1.8L13 17l-1.8-5.2L6 10l5.2-1.8z M5 15l1 3 3 1-3 1-1 3-1-3-3-1 3-1z',
  layers:'m12 3 10 5-10 5L2 8z M2 12l10 5 10-5M2 16l10 5 10-5',
  chevron:'m6 9 6 6 6-6', viewport:'M3 4h18v16H3z M3 8h18M7 8v12',
  compare:'M3 5h18v14H3z M12 2v20', fit:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  nodes:'M3 16h4v4H3z M17 4h4v4h-4z M7 17C13 17 10 6 17 6 M3 6h6m6 11h6',
  play:'m8 5 11 7-11 7z', plus:'M12 5v14M5 12h14', minus:'M5 12h14',
  sun:'M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2',
  settings:'M3 6h7m4 0h7M3 12h12m4 0h2M3 18h3m4 0h11M10 3v6m5 0v6m-9 0v6',
  tone:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 3v18m3-16v14m3-11v8',
  ruler:'m3 16 13-13 5 5L8 21z M13 6l2 2m-5 1 2 2m-5 1 2 2m-5 1 2 2',
  shield:'m12 2 8 4v6c0 5-5 8-8 10-3-2-8-5-8-10V6z M8 12l3 3 5-6',
  mouse:'M5 10a7 7 0 0 1 14 0v5a7 7 0 0 1-14 0z M12 4v6',
  local:'M3 4h18v13H3z M12 17v3m-5 1h10', close:'m5 5 14 14M19 5 5 19',
  anime:'m2 17 5-13 8 1 6 8-5-3-2 8-5 3-4-5 1-5 3-4-1 6 5-7-1 6 5-4 M8 15h2m3-1h2',
  ink:'M2 20c5-4 8-16 19-18-2 8-6 13-13 15l-6 3z M4 19 18 5m-7 8 1-5m2 3 4-1',
  badge:'m12 2 9 5v10l-9 5-9-5V7z M12 5l6 4v6l-6 4-6-4V9z M12 8l4 5-4 3-4-3z',
  portrait:'M4 21c0-5 2-6 5-7-3-2-4-6-2-9 2-3 7-3 9 0l1 4 2 3-3 1-1 3h-3v3l5 2 M9 5l-1 4m6 1h1m3 6h.1m2 2h.1m-1 3h.1',
};
function icon(name) {
  const el = document.createElement('i');
  el.dataset.icon = name;
  return el;
}
function mountIcons() {
  for (const el of $$('[data-icon]')) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const path = document.createElementNS(svg.namespaceURI, 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', icons[el.dataset.icon]);
    svg.append(path);
    el.append(svg);
  }
}
function makeButton(label, key, value, parent) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.dataset[key] = value;
  btn.setAttribute('aria-pressed', 'false');
  parent.append(btn);
  return btn;
}
function pressed(el, value) {
  el.classList.toggle('active', value);
  el.setAttribute('aria-pressed', String(value));
}
const presets = [
  ['anime_fine','二次元精绘','发丝与细轮廓','anime'], ['ink_gold','国风金线','细线与金饰','ink'],
  ['badge_clean','极简徽章','色块与粗轮廓','badge'], ['portrait_tone','人像层次','细腻明暗过渡','portrait'],
];
// Use the same unlit colors as pcb_art.pipeline for inspector and editor previews.
// Each mask has two colors, over the bare board and over copper.
const colors = {
  black:['黑','#121419','#2c313b'], blue:['蓝','#0b2a6c','#2054a8'], green:['绿','#0c4429','#227648'],
  red:['红','#7e1218','#b02e34'], white:['白','#f2f3ef','#d4d7dd'], purple:['紫','#2c1044','#542c7a'],
  yellow:['黄','#ac8610','#d6b236'],
};
const silkColors = {white:['白','#f5f7fa'],black:['黑','#181a20'],red:['红','#d42e2e'],blue:['蓝','#246ce0'],yellow:['黄','#f4c634']};
const views = {composite:'成品预览',gold_vectors:'沉金图层',top_copper:'顶层铜箔',top_mask:'阻焊开窗',top_silk:'顶层丝印',saliency:'主体识别',drc_overlay:'本地预检'};
const backModes = {
  auto:'自动（异形同图）', auto_card_back:'配套典藏卡背', custom_image:'独立上传背面图',
  solid_copper_gold_frame:'纯色铺铜与边框', backlit_window:'背面透光窗',
};
const fields = [
  ['colorControls', [
    ['color_gold_coverage','原画鎏金范围',.42], ['color_gold_lines_strength','烫金细线强度',.35],
    ['color_copper_emboss','35µm 铜箔微浮雕',true],
  ]],
  ['subtractiveControls', [
    ['subtractive_fill_level','字符高光',.34,0,1,.01],
    ['enable_copper_silhouette','主体覆铜底色',true],
    ['template_accents','正面装饰',false],
  ]],
  ['backControls', [
    ['back_mode','背面方案','auto',backModes],
    ['back_crop_position','背面取景 · 上 / 左 → 下 / 右',.5,0,1,.01],
    ['back_craft_mode','背面工艺','same',{same:'跟随正面',color_silk_enig:'彩印',mask_silk_enig:'阻焊字符',mask_silk_only:'阻焊字符'}],
  ]],
  ...['top','bottom'].map(side => [side + 'MaskControls', [
    [side + '_gold_mask_threshold','线稿密度',.50,.10,.90,.01],
    [side + '_gold_mask_declutter','去繁极简',0],
    [side + '_gold_mask_thicken_mm','线宽微调',0,-.10,.30,.01],
  ]]),
  ['goldControls', [
    ['enable_gold_lines','启用纯艺术沉金勾线',true],
    ['gold_line_sensitivity','线条灵敏度',.52], ['gold_detail_level','细节层次',.45],
    ['primary_line_width_mm','主轮廓线宽',.19,.10,.60,.01], ['secondary_line_width_mm','次细节线宽',.13,.10,.45,.01],
    ['line_smoothness','曲线平滑度',.65], ['min_line_length_mm','最短杂线过滤',.9,.3,5,.1],
    ['protect_smooth_skin','面部 / 光滑高光保护',true],
  ]],
  ['toneControls', [
    ['subject_focus','主体权重聚焦',.78], ['silk_balance','丝印覆盖平衡',.5], ['copper_balance','阻焊敷铜层次',.52],
    ['gold_fill_sensitivity','原图金色区域保留',.38], ['denoise_strength','边缘保真降噪',.35],
    ['halftone_mode','网点过渡模式','none',{none:'无网点',bayer:'有序网点 · Bayer',floyd:'误差扩散 · Floyd'}],
    ['enable_bare_fr4','允许裸露 FR4 基材色',false],
  ]],
  ['shapeControls', [
    ['shape_fit','图稿适配','smart',{smart:'智能适配',contain:'完整容纳',cover:'铺满原图'}],
    ['shape_auto_rotate','自动转向',true],
    ['shape_margin_mm','图稿留边 (mm)',2.5,.8,8,.1],
    ['shape_allow_cutouts','允许内部镂空',true],
    ['shape_lanyard_ear','顶部挂绳耳',false],
  ]],
  ['boardControls', [
    ['board_thickness_mm','板厚 (mm)',1.6,new Map([.8,1,1.2,1.6,2].map(n => [n,n.toFixed(1) + ' mm']))],
    ['board_width_mm','板宽',80,20,300,1], ['corner_radius_mm','圆角半径',3,0,12,.1],
    ['hole_preset','挂孔 / 安装孔','none',{none:'无孔',top_center:'顶部居中',top_corners:'顶部双孔',four_corners:'四角安装孔'}],
    ['hole_diameter_mm','孔径',3.2,1.5,6,.1], ['hole_gold_ring','挂孔沉金装饰环',true], ['back_copper_solid','背面整面铺铜防翘曲',true],
    ['solder_mask_expansion_mm','阻焊开窗扩边',.03,0,.2,.01], ['silk_clearance_mm','丝印避让间距',.05,0,.35,.01],
  ]],
];
const defaults = {board_shape:'rounded_rect',preset:'anime_fine',craft_mode:'color_silk_enig',mask_color:'white',silk_color:'white',back_mask_color:'white',back_silk_color:'white',surface_finish:'enig',
  subtractive_style:'unified',color_ink_mode:'fitted',frame_style:'none',front_label:'ARC',back_title:'GOLDTRACE EDITION',back_subtitle:'COLLECTOR PCB · ENIG',
  mono_shading_mode:'none',mono_shading_strength:55,mono_protect_skin:true,speckle_cleanup_px:0,edge_smooth:0};
const controls = new Map();
let studioVersion = '';
let cfg = {};
let startSingle = new URLSearchParams(location.search).get('images') !== 'dual';
let previousBackMode = null;
let explicitFinish = false;
const singleImage = () => session ? cfg.back_mode === 'single_image' : startSingle;
const usingBackImage = () => ['auto','custom_image'].includes(cfg.back_mode) && Boolean(session?.has_custom_back);
const usingBackDrawing = () => !singleImage() && !session?.has_custom_back && Boolean(session?.has_bottom_gold_mask);
const mirroredBack = () => Boolean(session) && (singleImage() ||
  (cfg.back_mode === 'auto' && cfg.board_shape !== 'rounded_rect' && session.mirrored_back));
const hasBackOriginal = () => usingBackImage() || usingBackDrawing() || mirroredBack();
const usingCardBack = () => ['auto','auto_card_back'].includes(cfg.back_mode) && !hasBackOriginal();
function syncImageMode() {
  const single = singleImage();
  for (const btn of $$('[data-images]')) pressed(btn,btn.dataset.images === (single ? 'single' : 'dual'));
  $('codexSourceInput').multiple = !single;
  $('pickCodexSource').title = single
    ? '选择一张原画，复制请求后粘贴到 Codex。'
    : '可同时选择两张原画，确认正反面后复制一条请求。';
  $('importBackTopBtn').hidden = $('pickStageBack').hidden = $('backDesign').hidden = single;
  $('backFileInput').disabled = single;
  $('importTitle').textContent = single ? '单图生成双面板' : '双图独立设计';
  $('importHint').textContent = single
    ? '导入一张原画，背面随正面镜像。需要不同图稿时，选择左上角「双图」。'
    : 'Codex 精绘可一次选两张图，确认正反面后一起复制。普通导入请先选正面图。';
}
function chooseImageMode(single) {
  if (singleImage() === single) return;
  if (!session) {
    startSingle = single;
    syncImageMode();
    return;
  }
  if (controlsLocked()) return;
  if (single) previousBackMode = cfg.back_mode;
  const restore = previousBackMode || (session.has_custom_back ? 'custom_image' : 'auto_card_back');
  if (!single && isSubtractive(cfg.back_craft_mode) && (explicitFinish || cfg.surface_finish === 'osp')) {
    cfg.back_craft_mode = maskCraft(cfg.surface_finish);
  }
  edit('back_mode', single ? 'single_image' : restore, 0);
  if (single && (session.has_custom_back || session.has_bottom_gold_mask)) {
    toast('已暂存背面图稿，切回双图可恢复。');
  } else if (!single && !session.has_custom_back && !session.has_bottom_gold_mask) {
    toast('请用「导入背面图」添加第二张图。');
  }
}
function backDescription() {
  if (mirroredBack()) return '背面随正面镜像';
  if (usingBackImage()) return '独立背面图';
  if (usingBackDrawing()) return '独立背面线稿';
  return usingCardBack() ? backModes.auto_card_back : backModes[cfg.back_mode];
}
const backCraft = () => singleImage() || cfg.back_craft_mode === 'same' ? cfg.craft_mode : cfg.back_craft_mode;
const silkOnly = () => cfg.craft_mode === 'mask_silk_only' && backCraft() === 'mask_silk_only';
const isSubtractive = craft => craft === 'mask_silk_enig' || craft === 'mask_silk_only';
const printOnly = craft => craft === 'color_silk_enig' && cfg.surface_finish === 'osp';
const maskCraft = finish => finish === 'osp' ? 'mask_silk_only' : 'mask_silk_enig';
function chooseFinish(finish) {
  if (controlsLocked()) return;
  explicitFinish = true;
  cfg.surface_finish = finish;
  if (isSubtractive(cfg.craft_mode)) cfg.craft_mode = maskCraft(finish);
  if (!singleImage() && isSubtractive(cfg.back_craft_mode)) cfg.back_craft_mode = maskCraft(finish);
  if (view === 'gold_vectors' && printOnly(stageMode === 'bottom' ? backCraft() : cfg.craft_mode)) {
    view = 'composite';
  }
  scheduleEdit(0);
}
function fillMode() {
  if (['regions','tone'].includes(cfg.subtractive_style)) return cfg.subtractive_style;
  return cfg.enable_copper_silhouette ? 'unified' : 'lines';
}
const vectorOutlineActive = () => cfg.board_shape === 'custom_mask' && Boolean(session?.has_vector_outline);
const isGerberFile = file => /\.(zip|gko)$/i.test(file.name);
const boardDimensions = board => [board.width_mm,board.height_mm].map(mm => Number(mm.toFixed(3))).join(' × ') + ' mm';
let toneCopper = true;
const savedMaskColors = {top:null,bottom:null};
function setCraftColors(side, craft, hadSubtractiveFace) {
  const mask = side === 'top' ? 'mask_color' : 'back_mask_color';
  const silk = side === 'top' ? 'silk_color' : 'back_silk_color';
  if (craft === 'color_silk_enig') {
    savedMaskColors[side] = [cfg[mask],cfg[silk]];
    cfg[mask] = 'white';
  } else if (craft !== 'same' && cfg[mask] === 'white') {
    const fallback = side === 'bottom' && cfg.mask_color !== 'white'
      ? [cfg.mask_color,cfg.silk_color] : ['white',cfg[silk] === 'white' ? 'black' : cfg[silk]];
    [cfg[mask],cfg[silk]] = savedMaskColors[side] || fallback;
    if (cfg[mask] === cfg[silk]) cfg[silk] = cfg[mask] === 'white' ? 'black' : 'white';
    // Start with bare linework on the first white face. The two faces share
    // their fill setting, so switching the other face must preserve that choice.
    if (!hadSubtractiveFace && !savedMaskColors[side] && cfg[mask] === 'white'
        && isSubtractive(craft) && cfg.subtractive_style === 'unified') {
      cfg.enable_copper_silhouette = false;
    }
  }
}
function rangeFill(input) {
  const span = input.max - input.min;
  input.style.setProperty('--fill', (span > 0 ? 100 * (input.value - input.min) / span : 100) + '%');
}
function buildInspector() {
  for (const [id,label,description,glyph] of presets) {
    const btn = makeButton('', 'preset', id, $('presetGrid'));
    btn.className = 'preset';
    const caption = document.createElement('span');
    const small = document.createElement('small');
    small.textContent = description;
    caption.append(label,small);
    btn.append(icon(glyph),caption);
  }
  for (const [parent,key] of [['maskSwatches','mask_color'],['backSwatches','back_mask_color']]) {
    for (const [id,[label,tint]] of Object.entries(colors)) {
      const btn = makeButton('', 'color', id, $(parent));
      btn.className = 'swatch';
      btn.style.setProperty('--swatch', tint);
      btn.title = label + '色阻焊';
      btn.setAttribute('aria-label',btn.title);
      btn.onclick = () => edit(key,id);
    }
  }
  for (const [parent,key] of [['silkSwatches','silk_color'],['backSilkSwatches','back_silk_color']]) {
    for (const [id,[label,tint]] of Object.entries(silkColors)) {
      const btn = makeButton('', 'color', id, $(parent));
      btn.className = 'swatch';
      btn.style.setProperty('--swatch', tint);
      btn.title = label + '色字符';
      btn.setAttribute('aria-label',btn.title);
      btn.onclick = () => edit(key,id);
    }
  }
  for (const [id,label] of Object.entries({enig:'沉金 ENIG',hasl:'喷锡 HASL',osp:'有机保焊 OSP'})) makeButton(label,'finish',id,$('finishPills'));
  for (const [id,label] of Object.entries({none:'无边框',minimal_gold:'极简金框',ssr_ornate:'SSR 典藏框'})) makeButton(label,'frameStyle',id,$('framePills'));
  for (const [id,label] of Object.entries(views)) makeButton(label,'view',id,$('layerBar'));
  for (const [section,items] of fields) {
    for (const [key,label,value,min=0,max=1,step=.01] of items) {
      defaults[key] = value;
      const row = document.createElement('label');
      const select = typeof min === 'object';
      const input = document.createElement(select ? 'select' : 'input');
      input.id = key;
      let output;
      if (select) {
        for (const [id,text] of (min instanceof Map ? min : Object.entries(min))) input.add(new Option(text,id));
        row.className = 'select-row';
        row.append(label,input);
      } else if (typeof value === 'boolean') {
        row.className = 'toggle-row';
        input.type = 'checkbox';
        input.setAttribute('role','switch');
        row.append(label,input);
      } else {
        row.className = 'control';
        input.type = 'range';
        Object.assign(input,{min,max,step});
        const head = document.createElement('span');
        head.className = 'control-head';
        output = document.createElement('output');
        output.htmlFor.add(key);
        head.append(label,output);
        row.append(head,input);
      }
      input.setAttribute('aria-label',label);
      controls.set(key,{input,output});
      $(section).append(row);
      input.addEventListener(input.type === 'range' ? 'input' : 'change', () => {
        edit(key,input.type === 'checkbox' ? input.checked : typeof value === 'number' ? Number(input.value) : input.value);
      });
      if (key === 'board_width_mm') {
        const sizes = document.createElement('div');
        sizes.className = 'quick-sizes';
        for (const width of [50,80,100]) {
          const btn = document.createElement('button');
          btn.textContent = width + ' mm';
          btn.onclick = () => edit(key,width);
          sizes.append(btn);
        }
        $(section).append(sizes);
      }
    }
  }
}
function syncShapeFit(fixedCard) {
  const rounded = cfg.board_shape === 'rounded_rect';
  const followsSubject = ['auto_silhouette','popout_frame','portrait_frame','open_frame','standee'].includes(cfg.board_shape)
    || (cfg.board_shape === 'custom_mask' && !session?.has_custom_shape_mask && !session?.has_vector_outline);
  const independentBack = usingBackImage() || usingBackDrawing();
  const fitTemplate = rounded || fixedCard || ['circle_badge','gothic_arch','arknights_pass','torii_gate'].includes(cfg.board_shape)
    || (cfg.board_shape === 'custom_mask' && (session?.has_custom_shape_mask || session?.has_vector_outline));
  const showFit = fitTemplate || (followsSubject && independentBack);
  const selector = $('shape_fit');
  const label = selector.closest('label');
  const caption = followsSubject ? '背面图稿适配' : '图稿适配';
  label.hidden = !showFit;
  label.firstChild.textContent = caption;
  selector.setAttribute('aria-label',caption);
  const hasOrientation = typeof session?.config?.shape_auto_rotate === 'boolean';
  $('shape_auto_rotate').closest('label').hidden = !showFit || !hasOrientation || cfg.shape_fit === 'cover';
  $('shape_margin_mm').closest('label').hidden = !followsSubject && !(fitTemplate && cfg.shape_fit !== 'cover');
  const crop = $('back_crop_position');
  crop.closest('label').hidden = !independentBack || (showFit && cfg.shape_fit === 'contain');
  const preferCrop = showFit && cfg.shape_fit === 'smart';
  crop.title = preferCrop ? '智能适配会参考这个位置，并优先避开板边和孔位。' : '拖动滑块调整背面裁切位置。';
  const hint = $('shapeFitHint');
  hint.hidden = !showFit;
  if (!showFit) return;
  const scope = followsSubject ? '正面保持原位，背面按翻面后的板框取景。' : '';
  const auto = hasOrientation && cfg.shape_auto_rotate;
  const current = session?.[stageMode + '_artwork_frame'];
  const turned = auto && current?.[4] === 90 ? '当前面已顺时针旋转 90°。' : '';
  let smart = followsSubject ? '' : '自动寻找可用板面，必要时旋转 90°。';
  if (rounded) smart = '横竖比例差异大时优先保留整幅画面，必要时旋转 90°。';
  if (cfg.board_shape === 'work_badge') smart = '避开挂孔。横放能明显放大整幅图时，会自动旋转 90°。';
  if (hasOrientation && !auto) smart = '保持原方向，优先保留主体。';
  hint.textContent = scope + turned + {
    smart, contain:auto ? '保留完整画面，转向可多利用至少 25% 面积时自动旋转。' : '保持原方向，等比缩小以保留完整画面。',
    cover:'按比例铺满，板边和孔位可能裁掉部分图稿。',
  }[cfg.shape_fit];
}
function syncInspector() {
  syncRegionAndPolishUI();
  syncImageMode();
  for (const button of $$('[data-board-shape]')) pressed(button,button.dataset.boardShape === cfg.board_shape);
  const rounded = cfg.board_shape === 'rounded_rect';
  const fixedCard = ['chamfer_card','work_badge'].includes(cfg.board_shape);
  syncShapeFit(fixedCard);
  const exact = vectorOutlineActive();
  $('shape_lanyard_ear').closest('label').hidden = rounded || fixedCard;
  $('shape_allow_cutouts').closest('label').hidden = rounded || cfg.board_shape === 'chamfer_card';
  for (const key of ['shape_lanyard_ear','hole_preset','hole_diameter_mm','hole_gold_ring','corner_radius_mm']) {
    const {input} = controls.get(key);
    input.disabled = exact || fixedCard;
    input.closest('label').title = exact ? 'Gerber 板框按原始轮廓生成，不附加钻孔或圆角。' :
      fixedCard ? '圆角和孔位由横向卡片模板确定。' : '';
  }
  controls.get('board_width_mm').input.step = exact || !Number.isInteger(cfg.board_width_mm) ? '.001' : '1';
  for (const [key,{input,output}] of controls) {
    if (input.type === 'checkbox') input.checked = cfg[key];
    else input.value = cfg[key];
    if (!output) continue;
    rangeFill(input);
    const digits = (input.step.split('.')[1] || '').length;
    output.textContent = key.endsWith('_mm') ? Number(cfg[key]).toFixed(digits) + ' mm' : Math.round(cfg[key] * 100) + '%';
    input.setAttribute('aria-valuetext',output.textContent);
  }
  for (const [parent,data,key] of [['presetGrid','preset','preset'],['maskSwatches','color','mask_color'],
    ['backSwatches','color','back_mask_color'],['silkSwatches','color','silk_color'],['backSilkSwatches','color','back_silk_color'],
    ['finishPills','finish','surface_finish'],['framePills','frameStyle','frame_style'],
    ['inkEdgeModes','inkMode','color_ink_mode']]) {
    for (const btn of $(parent).children) pressed(btn,btn.dataset[data] === cfg[key]);
  }
  const ssr = cfg.craft_mode === 'color_silk_enig';
  const pureColor = printOnly(cfg.craft_mode);
  for (const btn of $('craftModes').children) {
    pressed(btn,btn.dataset.craft === 'color' ? ssr : isSubtractive(cfg.craft_mode));
  }
  $('enigChoice').checked = cfg.surface_finish === 'enig';
  $('finishLabel').textContent = {enig:'沉金 ENIG',osp:'有机保焊 OSP',hasl:'喷锡 HASL'}[cfg.surface_finish];
  for (const option of $('back_craft_mode').options) {
    if (!isSubtractive(option.value)) continue;
    const active = option.value === cfg.back_craft_mode;
    const followsFinish = option.value === maskCraft(cfg.surface_finish);
    option.hidden = !active && !followsFinish;
    option.disabled = !followsFinish;
    option.textContent = followsFinish ? '阻焊字符' : '原有独立线稿';
  }
  $('hole_gold_ring').closest('label').hidden = cfg.surface_finish === 'osp';
  const backColor = backCraft() === 'color_silk_enig';
  const frontFitted = ssr && !pureColor && session?.has_top_proof;
  const backFitted = backColor && !printOnly(backCraft()) && session?.has_bottom_proof;
  const hasColor = frontFitted || backFitted;
  const reserveGap = hasColor && cfg.color_ink_mode === 'clearance';
  $('inkEdgeControls').hidden = !hasColor;
  $('inkEdgeSide').textContent = frontFitted && backFitted ? '双面' : frontFitted ? '仅正面' : '仅背面';
  $('inkEdgeHint').textContent = reserveGap
    ? '按丝印间距避让，预留区域会露出白油。'
    : '按金线覆盖范围避让，不额外扩边。制板前需复核对位风险。';
  // Reuse the project's existing physical clearance setting, including on mixed boards.
  const clearanceRow = controls.get('silk_clearance_mm').input.closest('label');
  const clearanceParent = reserveGap ? $('inkClearance') : $('boardControls');
  if (clearanceRow.parentElement !== clearanceParent) clearanceParent.append(clearanceRow);
  clearanceRow.hidden = frontFitted && backFitted && !reserveGap;
  $('inkClearance').hidden = !reserveGap;
  const subtractive = isSubtractive(cfg.craft_mode);
  const backFill = (usingBackImage() || mirroredBack()) && isSubtractive(backCraft());
  const mode = fillMode();
  $('fillOptions').hidden = !subtractive && !backFill;
  const scope = subtractive && backFill ? '双面' : subtractive ? '仅正面' : '仅背面';
  const regions = mode === 'regions';
  const materials = craft => craft === 'mask_silk_only' ? 3 : 4;
  const count = subtractive && backFill && cfg.craft_mode !== backCraft()
    ? '正面 ' + materials(cfg.craft_mode) + ' 种 · 背面 ' + materials(backCraft()) + ' 种材质'
    : scope + ' · ' + materials(subtractive ? cfg.craft_mode : backCraft()) + ' 种材质';
  $('fillSide').textContent = regions ? count : scope;
  for (const btn of $('fillModes').children) pressed(btn,btn.dataset.fillMode === mode);
  const labelCard = cfg.board_shape === 'chamfer_card' && cfg.craft_mode === 'mask_silk_enig';
  const frameLayout = ['open_frame','portrait_frame'].includes(cfg.board_shape);
  const accents = subtractive && ((labelCard && regions) || (frameLayout && (regions || mode === 'lines')));
  $('subtractiveControls').hidden = mode !== 'tone' && !regions && !accents;
  $('subtractive_fill_level').closest('label').hidden = !regions && mode !== 'tone';
  $('enable_copper_silhouette').closest('label').hidden = mode !== 'tone';
  $('template_accents').closest('label').hidden = !accents;
  $('frontLabelRow').hidden = !(accents && labelCard && cfg.template_accents);
  const highlights = $('subtractive_fill_level'), label = regions ? '色块面积' : '字符高光';
  highlights.setAttribute('aria-label',label);
  highlights.closest('label').querySelector('.control-head').firstChild.textContent = label;
  $('maskHint').hidden = !ssr;
  $('frameLabel').textContent = subtractive ? '卡背边框' : '烫金卡框';
  $('framePills').parentElement.hidden = pureColor || (subtractive && (hasBackOriginal() || silkOnly() || cfg.back_mode === 'backlit_window'));
  $('silkColorBox').hidden = !subtractive;
  for (const btn of $('maskSwatches').children) {
    btn.disabled = ssr;
    btn.hidden = ssr && btn.dataset.color !== 'white';
  }
  $('craftBadge').hidden = subtractive;
  $('craftBadge').textContent = {
    color_silk_enig:pureColor ? '纯彩印，不开金属窗口。已有线稿会保留。' : '白油打底，彩印保留原画，线稿区域露铜。',
    zero_silk_4tone:'不用彩印，铜皮/开窗/丝印直出 4 色动漫板',
    pure_gold_lineart:'纯色哑光阻焊 + 镜面沉金线稿',
    classic_5color:'单色阻焊 + 覆铜 + 丝印',
  }[cfg.craft_mode] || '';
  $('craftTitle').textContent = singleImage() || cfg.back_craft_mode === 'same' ? '双面制板工艺' : '正面制板工艺';
  const finishWarning = $('finishWarning');
  const needsMetal = [cfg.craft_mode,backCraft()].some(craft => craft !== 'mask_silk_only' && !printOnly(craft));
  finishWarning.hidden = needsMetal ? cfg.surface_finish === 'enig' : cfg.surface_finish === 'osp';
  finishWarning.textContent = silkOnly()
    ? '表面处理已手动调整。阻焊字符方案通常选用 OSP。'
    : '表面处理对整板生效。当前开窗不会呈现金色，需沉金请选 ENIG。';
  $('backTitles').hidden = singleImage() || !usingCardBack();
  $('backControls').hidden = singleImage();
  $('back_copper_solid').closest('label').hidden = mirroredBack();
  $('clearBack').hidden = !session?.has_custom_back;
  for (const key of ['back_title','back_subtitle','front_label']) {
    if ($(key).value !== cfg[key] && !$(key).matches('[data-composing]')) $(key).value = cfg[key];
  }
  $('colorName').textContent = colors[cfg.mask_color][0] + '色';
  $('silkColorName').textContent = (silkColors[cfg.silk_color]?.[0] || '白') + '色';
  const showBackColors = ['mask_silk_enig','mask_silk_only','pure_gold_lineart','zero_silk_4tone','classic_5color'].includes(cfg.back_craft_mode);
  $('backMaskColor').hidden = singleImage() || !showBackColors;
  $('backSilkBox').hidden = !isSubtractive(cfg.back_craft_mode);
  $('backColorName').textContent = colors[cfg.back_mask_color][0] + '色';
  $('backSilkColorName').textContent = (silkColors[cfg.back_silk_color]?.[0] || '白') + '色';
  syncLineart();
  syncRegionAndPolishUI();
  syncMonoShadingUI();
  syncMonoShadingUI();
}

// Each session has one mutation lane. An aborted HTTP request cannot cancel a
// running Python pipeline, so a later write must wait for the committed response.
let session = null, recommendedConfig, opening = false, mutationLabel = '', exporting = false;
let exportProgress = '';
let savedRevision = null;
const hasUnsavedChanges = () => Boolean(session && (dirty || writeTask || session.revision !== savedRevision));
let openController, writeTask, dirty = false, editTimer, editDue = 0, lightTimer;
let processController = null;
const defaultLightAngle = 35;
let view = 'composite', angle = defaultLightAngle, compare = false, vectorOverlay = false;
let stageMode = 'top', viewer3d = null, autoRotate = false;
let zoom = 1, panX = 0, panY = 0, split = .5;
let frame = null, original = null, vectors = null;
let proofTile = null, proofTimer = null, proofKey = '';
let proofOverlay = '';
let pinMode = false, pinDrag = null;
const hasProof = () => stageMode !== '3d' && Boolean(session?.['has_' + stageMode + '_proof']);
const showingProof = () => view === 'gold_vectors' && hasProof();
const supportsRegistration = () => {
  const parts = (studioVersion || '').split('.').map(Number);
  return parts.length === 3 && (parts[0] > 4 || (parts[0] === 4 && parts[1] >= 9));
};
const hasColorProof = () => supportsRegistration() && hasProof() && proofMaterial() === 'color';
const proofSelected = () => showingProof() && !(hasColorProof() && proofOverlay);
// At inspection zoom, use the original curves instead of magnifying the preview pixels.
// Keep the shaded render for lighting controls, split view and independent overlays.
function zoomOverlay() {
  if (view !== 'composite' || zoom < 1.6 || !hasProof() || compare || vectorOverlay
      || angle !== defaultLightAngle || $('followLight').checked
      || (stageMode === 'bottom' && !hasBackOriginal())) return '';
  return proofMaterial();
}
function proofCraft() {
  const config = session?.config;
  const back = stageMode === 'bottom' && !session?.single_image && config?.back_craft_mode && config.back_craft_mode !== 'same';
  return back ? config.back_craft_mode : config?.craft_mode;
}
const isSilkLineart = () => session?.[stageMode + '_silk_lineart'] ?? (proofCraft() === 'mask_silk_only');
function availableProofOverlay() {
  return showingProof() ? proofMaterial() : '';
}
function proofMaterial() {
  const craft = proofCraft();
  if (isSubtractive(craft)) return 'materials';
  if (craft === 'color_silk_enig' && session['has_' + stageMode + '_color']) return 'color';
  return '';
}
const reads = new Map();
const sessionUrl = () => '/api/session/' + encodeURIComponent(session.session_id);
const jsonPost = body => ({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
function isSupportedStudioVersion(ver) {
  if (typeof ver !== 'string') return false;
  const parts = ver.split('.').map(n => Number(n));
  if (parts.length !== 3 || parts.some(n => !Number.isInteger(n) || n < 0)) return false;
  const min = [4, 7, 0];
  for (let i = 0; i < 3; i++) {
    if (parts[i] !== min[i]) return parts[i] > min[i];
  }
  return true;
}
async function checkStudioVersion(signal) {
  const response = await request('/api/health',{signal,cache:'no-store'});
  const health = await response.json();
  if (health.service !== 'goldtrace-local' || !isSupportedStudioVersion(health.version)) {
    throw new Error('服务版本不匹配，请从 ' + location.host + ' 打开最新版 GoldTrace。');
  }
  if (studioVersion === health.version) return;
  studioVersion = health.version;
  $('studioVersion').textContent = ' · v' + studioVersion;
  document.title = 'GoldTrace Studio v' + studioVersion + ' · 本地 AI 艺术板工作室';
  // The same saved fields mean different things in the two color engines.
  const fullDrawing = supportsRegistration();
  const labels = fullDrawing ? {master:'原始线稿',registered:'整稿对位'} : {master:'完整线稿',registered:'贴合原图'};
  for (const button of $('colorLineModes').children) button.textContent = labels[button.dataset.colorLineMode];
  for (const [id,label] of [['colorLineWidth',fullDrawing ? '线宽微调' : '金线宽度'],
                            ['colorLineDensity',fullDrawing ? '局部校准力度' : '金线密度']]) {
    const input = $(id);
    input.closest('label').querySelector('.control-head').firstChild.textContent = label;
    input.setAttribute('aria-label',label);
  }
  $('colorLineWidth').closest('label').title = fullDrawing ? '相对于原稿的参考增减量。细节密集处会减少调整，保留笔触变化。' : '';
}
async function request(url, options = {}) {
  const response = await fetch(url,options);
  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).detail; } catch { /* A proxy may return plain text. */ }
    if (response.status === 404 && url.includes('/session/')) throw new Error('图稿会话已失效，请重新导入或加载示例。');
    if (typeof detail === 'string' && detail.startsWith('Cannot decode image')) throw new Error('无法解码这张图片，请尝试 PNG 或 JPEG 图稿。');
    if (detail === 'Uploaded file is empty.') throw new Error('所选图片为空。');
    throw new Error(typeof detail === 'string' ? detail : '请求失败（HTTP ' + response.status + '）');
  }
  return response;
}
function toast(message,error=false,duration=null) {
  const el = document.createElement('div');
  el.className = 'toast' + (error ? ' error' : '');
  el.textContent = message;
  $('toastRegion').append(el);
  setTimeout(() => el.remove(),duration ?? (error ? 6500 : 3500));
}
function notifyError(action,err) {
  if (err.name === 'AbortError') return;
  const isNetwork = err instanceof TypeError && /fetch|network|load failed/i.test(err.message || '');
  toast(action + '失败。' + (isNetwork ? '请检查本地服务是否正在运行。' : err.message),true);
}
function cancelRead(slot) {
  reads.get(slot)?.abort();
  reads.delete(slot);
}
function cancelReads() { for (const key of [...reads.keys()]) cancelRead(key); }
const controlsLocked = () => !session || opening || Boolean(mutationLabel) || exporting || Boolean(extractAbortController);
function syncStatus() {
  const working = opening || Boolean(mutationLabel) || Boolean(writeTask) || dirty;
  const locked = controlsLocked();
  for (const id of ['importBtn','importBackTopBtn','batchImportBtn','importShapeBtn','openProject','pickStageBack','demoBtn','pickEmpty','demoEmpty','pickCodexSource']) {
    if ($(id)) $(id).disabled = opening || Boolean(mutationLabel) || exporting;
  }
  $('inspectorFields').disabled = locked;
  for (const btn of $$('[data-images]')) btn.disabled = opening || Boolean(mutationLabel) || exporting;
  $('autoBtn').disabled = locked;
  $('generateBoard').disabled = locked || exporting;
  $('copyCodexRequest').disabled = locked || working;
  $('copyCodexPair').disabled = locked || working || !usingBackImage();
  $('openInkCheck').disabled = locked || working;
  if (working || !session) $('edaDownloadNotice').hidden = true;
  $('saveProject').classList.toggle('unsaved',hasUnsavedChanges());
  for (const id of ['gerberBtn','artpackBtn','btn-export-epro','saveLineart','saveCorrected','editLineart','saveProject','editArtwork','drawShape']) $(id).disabled = locked || working || exporting;
  for (const id of ['zoomIn','zoomOut','fitBtn']) $(id).disabled = !session;
  const noOriginal = stageMode === 'bottom' && !hasBackOriginal();
  $('compareBtn').disabled = !session || noOriginal;
  $('compareBtn').title = noOriginal ? '当前背面方案没有原图' : '左右拖动对比原图和成品';
  const available = availableProofOverlay();
  if (proofOverlay !== available) proofOverlay = '';
  syncPinControls(working || locked);
  $('proofToggle').hidden = !hasProof();
  $('proofToggle').title = proofSelected() ? '返回成品预览' : hasColorProof()
    ? '隐藏彩印，单独查看高清金线。滚轮放大，拖动平移。' : '按当前视野从矢量图层重绘，滚轮放大、拖动平移';
  $('proofLabel').textContent = hasColorProof() ? '单独看金线' : isSilkLineart() ? '高清字符' : '高清金线';
  pressed($('proofToggle'),proofSelected());
  const materials = available === 'materials';
  const toggle = $('proofColorToggle');
  toggle.hidden = !available;
  toggle.disabled = working;
  toggle.textContent = materials ? '叠加底色' : '叠加彩印';
  toggle.title = materials ? '在高清线稿下显示阻焊、覆油铜和字符色' : '本地模拟彩印与金线叠合，保留倍率和位置';
  pressed(toggle,Boolean(proofOverlay));
  $('proofColorHint').hidden = !proofOverlay;
  $('proofColorHint').textContent = materials ? '底色为本地模拟，实际颜色以打样为准。' :
    '彩印叠合为本地模拟，实际对位和色差需打样确认。';
  $('proofZoom').hidden = !showingProof();
  $('lightBox').hidden = showingProof();
  for (const id of ['vectorBtn','followLight']) $(id).disabled = !session || view !== 'composite';
  $('lightAngle').disabled = !session || (stageMode !== '3d' && view !== 'composite');
  const cameraReady = stageMode === '3d' && Boolean(viewer3d?.gl) && !$('canvas3d').classList.contains('pending');
  $('flipBtn').disabled = !session || (stageMode === '3d' && !cameraReady);
  for (const btn of $$('[data-camera],#autoRotate')) btn.disabled = !cameraReady;
  for (const btn of $$('[data-stage]')) {
    btn.disabled = !session;
    pressed(btn,btn.dataset.stage === stageMode);
  }
  for (const btn of $$('[data-view]')) {
    btn.disabled = !session;
    pressed(btn,btn.dataset.view === view);
  }
  const pending = working || reads.has('frame') || reads.has('textures') || reads.has('proof') || exporting;
  const preparing = session && (dirty || writeTask) && missingLineart();
  const progress = preparing ? '本机正在提取' + preparing + '线稿，首次约需 1 分钟' : '正在更新工艺';
  const text = opening ? ($('pendingArtwork').hidden ? '正在导入图稿' : lineProgress) :
    mutationLabel || (working ? progress : exporting ? exportProgress :
    reads.has('proof') ? '正在重绘高清线稿' : '正在渲染预览');
  $('loading').hidden = !pending;
  $('loading').lastElementChild.textContent = text;
  $('statusText').textContent = pending ? text : hasUnsavedChanges() ? '有修改未保存' : session ? '图稿已就绪' : '工作室就绪';
  const report = session?.drc_report;
  const warn = report && (!report.passed || report.checks.some(c => c.status === 'warn'));
  $('drcBtn').className = 'drc-pill' + (report && !working ? warn ? ' warn' : ' pass' : '');
  $('drcBtn').disabled = working || !report;
  $('drcList').hidden = working;
  if (working && !$('drcPopup').hidden) toggleReport(false);
  $('drcLabel').textContent = working ? '本地预检中' : !report ? '本地预检' :
    warn ? '本地预检 · 有提示' : '本地预检 · 已完成';
}
const checkNames = {
  'Board dimensions / JLCPCB 100 × 100 mm promo':'板框尺寸', 'Minimum ENIG gold trace width':'沉金线条最小线宽',
  'Minimum copper spacing and gold framing':'最小铜间距与金线边框','Silkscreen-to-mask knockout':'丝印避让阻焊开窗',
  'Board-edge copper keepout':'板边与钻孔铜箔避让','Micro-island and sliver cleanup':'孤岛与碎铜清理',
  'Shaped board CNC outline & cutouts':'异形板 CNC 轮廓与内窗镂空',
};
function renderReport() {
  const items = session.drc_report.checks.map(check => {
    const li = document.createElement('li');
    const head = document.createElement('div');
    head.className = 'check-head';
    const dot = document.createElement('span'), status = document.createElement('small');
    dot.className = 'check-dot check-' + check.status;
    status.className = 'check-' + check.status;
    status.textContent = {pass:'通过',fixed:'已修正',warn:'提示'}[check.status];
    head.append(dot,checkNames[check.name] || check.name,status);
    // Preserve the server's exact wording as a tooltip and unknown checks verbatim.
    const detail = check.detail
      .replace(/; inside the promo envelope\./,'，在 100 × 100 mm 范围内。')
      .replace(/; outside the promo envelope\./,'，超出 100 × 100 mm 范围。')
      .replace(/Narrowest vector stroke: (.+)\./,'最细矢量线宽为 $1。')
      .replace(/No vector strokes; configured copper minimum (.+)\./,'本图无矢量线，最小铜线宽设为 $1。')
      .replace(/Selected spacing (.+); masked copper cleared (.+) around exposed gold\./,'设定间距为 $1，覆阻焊铜箔距露金区域 $2。')
      .replace(/(.+) clearance; (\d+) overlapping silk pixels removed\./,'避让距离 $1，已移除 $2 个重叠丝印像素。')
      .replace(/(.+) at the outline and around drills, with drill-side exceptions for annular rings\./,'板边和孔边避让 $1，孔边装饰环除外。')
      .replace(/(\d+) islands below (.+) removed; stroke opening removed (\d+) silk and (\d+) copper pixels\./,'已清除 $1 个小于 $2 的孤岛，以及 $3 个细碎丝印像素和 $4 个细碎铜箔像素。');
    li.title = check.detail;
    li.append(head,detail);
    return li;
  });
  $('drcList').replaceChildren(...items);
  $('drcPopupList').replaceChildren(...items.map(item => item.cloneNode(true)));
}
function updateSummary(data) {
  if (data.lineart_notice) toast(data.lineart_notice, true);
  if (data.upload_warning) toast(data.upload_warning, true, 9500);
  const changedShape = session?.session_id === data.session_id && session.config.board_shape !== data.config.board_shape;
  session = data;
  if (changedShape) fitBoard();
  const {board,gold_stats:gold} = data;
  $('hud').hidden = false;
  $('hudSize').textContent = boardDimensions(board);
  $('hudStrokes').textContent = gold.primary_count + ' / ' + gold.secondary_count;
  $('hudTime').textContent = Math.round(data.elapsed_ms) + ' ms';
  renderReport();
}
function chooseFillMode(mode) {
  if (controlsLocked() || mode === fillMode()) return;
  if (fillMode() === 'tone') toneCopper = cfg.enable_copper_silhouette;
  cfg.subtractive_style = ['tone','regions'].includes(mode) ? mode : 'unified';
  cfg.enable_copper_silhouette = mode === 'tone' ? toneCopper : mode !== 'lines';
  scheduleEdit(0);
}
function edit(key,value,debounce=150) {
  if (controlsLocked() || cfg[key] === value) return;
  if (key === 'back_mode' && value === 'custom_image' && !session.has_custom_back) {
    controls.get(key).input.value = cfg[key];
    $('backFileInput').click();
    return;
  }
  const hadSubtractiveFace = isSubtractive(cfg.craft_mode) || ((usingBackImage() || mirroredBack()) && isSubtractive(backCraft()));
  cfg[key] = value;
  if (key === 'craft_mode' || key === 'back_craft_mode') {
    setCraftColors(key === 'craft_mode' ? 'top' : 'bottom',value,hadSubtractiveFace);
  }
  if (key === 'mask_color' && value === cfg.silk_color) cfg.silk_color = value === 'white' ? 'black' : 'white';
  if (key === 'back_mask_color' && value === cfg.back_silk_color) cfg.back_silk_color = value === 'white' ? 'black' : 'white';
  scheduleEdit(debounce);
}
function scheduleEdit(debounce) {
  cancelRead('frame');
  cancelPendingProof();
  clearTimeout(lightTimer);
  dirty = true;
  syncInspector();
  syncStatus();
  clearTimeout(editTimer);
  editDue = performance.now()+debounce;
  editTimer = setTimeout(flushEdits,debounce);
}
async function flushEdits(force=false) {
  clearTimeout(editTimer);
  while (writeTask) {
    const succeeded = await writeTask;
    if (!succeeded && !dirty) return false;
  }
  if (!session || opening) return false;
  if (!dirty) return true;
  const delay = editDue - performance.now();
  if (!force && delay > 1) {
    clearTimeout(editTimer);
    editTimer = setTimeout(flushEdits,delay);
    return;
  }
  dirty = false;
  const id = session.session_id;
  const task = (async () => {
    try {
      processController?.abort();
      const ctrl = new AbortController();
      processController = ctrl;
      const response = await request(sessionUrl() + '/process?prepare_lines=true',{...jsonPost(cfg),signal:ctrl.signal});
      const data = await response.json();
      if (ctrl.signal.aborted || session?.session_id !== id) return;
      updateSummary(data);
      if (!dirty) {
        cfg = {...defaults,...data.config};
        syncInspector();
        refreshRevision();
      }
      return true;
    } catch (err) {
      if (err?.name === 'AbortError') return true;
      if (!dirty && session?.session_id === id) {
        cfg = {...defaults,...session.config};
        syncInspector();
        refreshRevision();
      }
      notifyError('更新工艺',err);
      return false;
    }
  })();
  writeTask = task;
  syncStatus();
  const succeeded = await task;
  if (writeTask === task) writeTask = null;
  syncStatus();
  return succeeded;
}
function setInitialView(proof) {
  view = 'composite';
  proofOverlay = '';
  if (!supportsRegistration() || stageMode === '3d' || session.codex_source ||
      !['lines','overlay'].includes(proof)) return;
  const overlay = proof === 'overlay' ? proofMaterial() : '';
  if (!hasProof() || (proof === 'overlay' && !overlay)) {
    toast('当前面无法显示指定校样，已打开成品预览。');
    return;
  }
  view = 'gold_vectors';
  proofOverlay = overlay;
}
async function openSession(url,options,mode='top',backFile=null,proof=null) {
  if (mutationLabel || exporting) return;
  openController?.abort();
  const controller = new AbortController();
  openController = controller;
  opening = true;
  syncStatus();
  try {
    const [response] = await Promise.all([
      request(url,{...options,signal:controller.signal}),
      checkStudioVersion(controller.signal),
    ]);
    let data = await response.json();
    // Only expose a two-image draft after both faces share the final revision.
    if (backFile) {
      const path = '/api/session/' + encodeURIComponent(data.session_id) + '/upload-back?prepare_lines=false';
      const back = await request(path,{...filePost(backFile),signal:controller.signal});
      data = await back.json();
      if (!data.has_custom_back || data.single_image || data.mirrored_back) {
        throw new Error('未能建立独立背面，请重新选择背面图。');
      }
    }
    if (controller.signal.aborted) return;
    cancelReads();
    processController?.abort();
    processController = null;
    extractAbortController?.abort();
    extractAbortController = null;
    stopExtractTimer();
    stopHotReloadPoll();
    if ($('hotReloadToggle')) $('hotReloadToggle').checked = false;
    setRegionPickMode(false);
    setRegionOverlay(null, null);
    updateSelectionBar({has_selection:false, pixels:0, can_undo:false});
    bridgePasteArmed = false;
    if ($('bridgePasteHint')) $('bridgePasteHint').hidden = true;
    viewer3d?.setTextures({topAlbedoImg:null,topMetalImg:null,bottomAlbedoImg:null,bottomMetalImg:null});
    clearTimeout(editTimer);
    dirty = false;
    savedRevision = data.revision;
    savedMaskColors.top = savedMaskColors.bottom = null;
    explicitFinish = false;
    previousBackMode = null;
    toneCopper = true;
    recommendedConfig = {...data.config};
    cfg = {...defaults,...data.config};
    frame?.bitmap.close();
    frame = null;
    updateSummary(data);
    syncInspector();
    $('emptyState').hidden = true;
    $('boardCanvas').classList.add('ready');
    viewer3d?.stop();
    stageMode = mode;
    setInitialView(proof);
    setCompare(false);
    fitBoard();
    refreshRevision();
    if (data.reopened_snapshot) {
      toast('已从本机存档恢复。继续修改后，请点「保存项目」另存新版。');
    }
    // A quick import has no finished master yet. Show the source beside the draft.
    if (data.codex_source && mode !== '3d') {
      split = .7;
      setCompare(true);
    }
    return data;
  } catch (err) {
    if (backFile) throw err;
    notifyError('导入图稿',err);
  }
  finally {
    if (openController === controller) {
      opening = false;
      syncStatus();
      if (dirty) void flushEdits();
    }
  }
}
function applySessionUpdate(data,onSuccess) {
  cfg = {...defaults,...data.config};
  updateSummary(data);
  syncInspector();
  onSuccess?.();
  refreshRevision();
}
async function mutateSession(label,send,onSuccess,{throwOnError=false}={}) {
  if (!session || opening || mutationLabel || exporting) return;
  mutationLabel = label;
  const sessionId = session.session_id;
  syncStatus();
  try {
    if (!await flushEdits(true)) return;
    if (session.session_id !== sessionId || opening) return;
    const data = await (await send(sessionUrl())).json();
    if (session.session_id !== sessionId) return;
    applySessionUpdate(data,onSuccess);
    return true;
  } catch (err) {
    if (throwOnError) throw err;
    notifyError(label,err);
  }
  finally { mutationLabel = ''; syncStatus(); }
}
function optimizeArtwork() {
  // Limit presets to visual settings, preserving dimensions, holes, artwork and both sides' edits.
  return mutateSession('正在自动优化',url => {
    const next = {...cfg,preset:recommendedConfig.preset};
    for (const [section,items] of fields) {
      if (!['colorControls','goldControls','toneControls'].includes(section)) continue;
      for (const [key] of items) next[key] = recommendedConfig[key] ?? cfg[key];
    }
    return request(url + '/process?prepare_lines=true',jsonPost(next));
  },() => toast('已恢复导入时的画面参数，保留当前板型和尺寸。'));
}
function missingLineart() {
  const missing = [];
  const needsTop = !printOnly(cfg.craft_mode) || (mirroredBack() && !printOnly(backCraft()));
  if (needsTop && !session.has_top_gold_mask) missing.push('正面');
  if (usingBackImage() && !printOnly(backCraft()) && !session.has_bottom_gold_mask) missing.push('背面');
  return missing.join('、');
}
const generateBoard = url => request(url + '/generate',{method:'POST'});
async function exportFile(kind) {
  if (!session || exporting || opening || mutationLabel) return;
  exporting = true;
  if (kind === 'epro') $('edaDownloadNotice').hidden = true;
  const label = $('eproLabel'), original = label.textContent;
  exportProgress = '正在生成导出文件';
  let generating = false;
  syncStatus();
  try {
    if (!await flushEdits(true)) return;
    if (kind === 'epro') {
      const missing = missingLineart();
      if (missing) {
        generating = true;
        exportProgress = '正在补生成' + missing + '线稿';
        label.textContent = '正在补生成线稿…';
        syncStatus();
        // Keep a single export lock through generation and download. The server only fills missing sides.
        const data = await (await generateBoard(sessionUrl())).json();
        applySessionUpdate(data);
        const remaining = missingLineart();
        if (remaining) throw new Error('仍缺少' + remaining + '线稿，已停止下载。');
        generating = false;
      }
      exportProgress = '正在打包 .epro';
      label.textContent = exportProgress + '…';
      syncStatus();
    }
    const exportedSession = session;
    const revision = session.revision;
    const lineart = kind === 'lineart' || kind === 'corrected';
    const version = kind === 'corrected' ? '&corrected=true&revision=' + revision : '';
    const endpoint = lineart ? '/lineart.png?side=' + stageMode + version :
      kind === 'project' ? '/project' : '/export/' + kind;
    const options = lineart || ['epro','project'].includes(kind) ? {method:'GET', cache:'no-store'} : jsonPost(cfg);
    const response = await request(sessionUrl() + endpoint,options);
    if (response.headers.get('X-Gerber-Valid') === 'false') throw new Error('Gerber 文件未通过服务端校验。');
    const blob = await response.blob();
    if (!blob.size) throw new Error('服务端返回了空文件。');
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const fallback = {lineart:'GoldTrace_Lineart.png',corrected:'GoldTrace_Corrected.png',project:'GoldTrace.gtpcb',
      epro:'GoldTrace_EasyEDA_Pro.epro'}[kind] || 'GoldTrace_' + kind + '.zip';
    link.download = response.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/i)?.[1] || fallback;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url),30000);
    if (kind === 'project') {
      savedRevision = revision;
      toast('已请求下载项目，含正反面图稿和局部修改。请确认浏览器已保存文件。');
    } else if (kind === 'epro') {
      // The browser owns the save dialog. Only offer navigation after handing it the file.
      if (session === exportedSession && session.revision === revision) {
        $('edaFilename').textContent = link.download;
        $('edaDownloadNotice').hidden = false;
      }
    } else if (kind === 'corrected') {
      toast('已下载校正稿。上板对位和笔刷修改请用「保存项目」保留。');
    } else if (kind === 'lineart' && (session.has_top_edits || session.has_bottom_edits)) {
      toast('已下载原始线稿。局部修改保存在工作室中，请用「保存项目」存档。');
    } else if (kind === 'gerber' && [cfg.craft_mode,backCraft()].includes('color_silk_enig')) {
      toast('已开始下载 Gerber。包内彩印图仅供参考，生产用彩色丝印请从立创 EDA 专业版导出。');
    } else toast('已开始下载 ' + link.download);
  } catch (err) { notifyError(generating ? '补生成线稿' : '导出',err); }
  finally { label.textContent = original; exporting = false; exportProgress = ''; syncStatus(); }
}

async function readAsset(slot, loader, apply) {
  cancelRead(slot);
  if (!session) return;
  const controller = new AbortController();
  reads.set(slot,controller);
  const url = sessionUrl(), revision = session.revision;
  syncStatus();
  try {
    const asset = await loader(url, revision, controller.signal);
    if (controller.signal.aborted || url !== sessionUrl() || revision !== session.revision) {
      asset.close?.();
      return;
    }
    apply(asset);
    scheduleDraw();
  } catch (err) {
    if (!controller.signal.aborted) {
      if (['frame','textures','proof'].includes(slot)) $('retryFrame').hidden = false;
      if (slot === 'proof') {
        proofTile?.bitmap.close();
        proofTile = null;
        scheduleDraw();
        $('viewName').textContent = layerName(view) + ' · 普通预览';
        const overlay = zoomOverlay() || proofOverlay;
        const label = overlay === 'materials' ? '底色叠合' : overlay === 'color' ? '彩印叠合' : '高清线稿';
        toast(label + '加载失败。可点「重新加载预览」重试。',true);
      } else notifyError('读取预览',err);
    }
  } finally {
    if (reads.get(slot) === controller) reads.delete(slot);
    syncStatus();
  }
}
function renderImage(layer,light,side=stageMode) {
  return async (url,rev,signal) => {
    const query = new URLSearchParams({view:layer,side,rev,light_angle:light});
    const response = await request(url + '/render?' + query,{signal});
    return createImageBitmap(await response.blob());
  };
}
function loadFrame() {
  const layer = view, light = angle;
  $('retryFrame').hidden = true;
  const source = layer === 'gold_vectors' && isSilkLineart() ? 'top_silk' : layer;
  return readAsset('frame',renderImage(source,light),bitmap => {
    frame?.bitmap.close();
    frame = {bitmap,layer,light,revision:session.revision};
    if (!showingProof() || !proofTile) $('viewName').textContent = layerName(layer);
  });
}
function loadOriginal() {
  if (compare && stageMode !== '3d' && !original && !reads.has('original')) {
    void readAsset('original',renderImage('original',35),bitmap => { original = bitmap; });
  }
}
function loadVectors() {
  if (vectors || reads.has('vectors') || !session || view !== 'composite') return;
  void readAsset('vectors',async (url,rev,signal) => {
    const data = await (await request(url + '/vectors?side=' + stageMode + '&rev=' + rev,{signal})).json();
    const groups = new Map();
    for (const line of data.polylines) {
      if (!line.pts?.length) continue;
      const key = line.tier + ':' + line.w;
      if (!groups.has(key)) groups.set(key,{width:line.w,tier:line.tier,path:new Path2D()});
      const path = groups.get(key).path;
      path.moveTo(...line.pts[0]);
      for (let i=1; i<line.pts.length; i++) path.lineTo(...line.pts[i]);
      if (line.closed) path.closePath();
    }
    return [...groups.values()];
  },groups => { vectors = groups; });
}
function layerName(layer) {
  if (layer === 'gold_vectors' && isSilkLineart()) return '字符线稿';
  if (stageMode === 'bottom' && layer === 'top_copper') return '底层铜箔';
  if (stageMode === 'bottom' && layer === 'top_silk') return '底层丝印';
  return views[layer];
}
// Only an active, independent rear image has its own source. A 3D camera
// position, a decorative card back or a parked image must not select it.
function codexSourceSide() {
  return stageMode === 'bottom' && usingBackImage() ? 'bottom' : 'top';
}
function syncCodexAction() {
  $('codexActions').hidden = !session;
  if ($('codexOptional')) $('codexOptional').hidden = !session;
  $('copyCodexPair').hidden = !usingBackImage();
  if (!session) return;
  const side = codexSourceSide();
  const bottom = side === 'bottom';
  const faceEl = $('codexFace');
  if (faceEl) faceEl.textContent = bottom ? '背面原图' : '正面原图';
  const hints = [];
  if (stageMode === '3d' && usingBackImage()) hints.push('需要背面时，请先切到 2D 背面。');
  if (printOnly(bottom ? backCraft() : cfg.craft_mode)) {
    hints.push(session[side + '_gold_mask_name'] === 'Codex_Illustration.png'
      ? '已暂存 Codex 精绘线稿，切换到阻焊字符可查看。'
      : '纯彩印会暂存线稿，切换到阻焊字符可查看。');
  }
  hints.push(document.documentElement.dataset.pluginMode === 'antigravity'
    ? '只复制文字和本机链接，请粘贴到 Antigravity 继续。'
    : '只复制文字和本机链接，请粘贴到 Codex 继续。');
  $('codexHint').textContent = hints.join('');
}
async function copyCodexRequest(both=false) {
  if (controlsLocked() || dirty || writeTask) return;
  if (both && !usingBackImage()) return toast('请先导入独立背面图。',true);
  const {session_id,revision} = session;
  if (!/^[0-9a-f]{16}$/.test(session_id) || !Number.isSafeInteger(revision) || revision < 1) {
    return toast('无法确认画稿版本，请重新打开项目。',true);
  }
  const side = codexSourceSide();
  const face = side === 'bottom' ? '背面' : '正面';
  const link = view => location.origin + '/?' + new URLSearchParams({session:session_id,view,revision});
  const check = supportsRegistration()
    ? '用 goldtrace_proof 按 proof_layers 检查校样，彩印沉金分别查看单独金线和叠色。' : '';
  const hostName = document.documentElement.dataset.pluginMode === 'antigravity' ? 'Antigravity' : 'Codex';
  const text = both
    ? '请用 GoldTrace 和 ' + hostName + ' 内置图像生成，把两张独立原图分别精绘成 PCB 黑白线稿，保留构图、外貌和姿态。' +
      '按正面、背面顺序分别用 goldtrace_source 读取原图并精绘。保留原工程和工艺，先将正面线稿用 goldtrace_apply 导入副本，' +
      '再用这一步返回的新 back 链接导入背面线稿。' + check + '检查最终副本的两面，返回同一工程的正反面编辑链接。\n' +
      '正面原图 ' + link('top') + '\n背面原图 ' + link('bottom')
    : '请用 GoldTrace 插件和 ' + hostName + ' 内置图像生成，将当前画稿的' + face +
      '原图精绘成适合 PCB 的黑白线稿，保留原构图、人物外貌和姿态。请保留原稿，将线稿导入新会话并返回新会话链接。' + check + '\n' +
      link(side);
  try {
    await navigator.clipboard.writeText(text);
    toast(both ? '已复制正反两面请求，粘贴到 ' + hostName + ' 继续' : '已复制，粘贴到 ' + hostName + ' 继续');
  } catch {
    const field = $('codexRequestText');
    field.value = text;
    $('codexCopyDialog').showModal();
    field.focus();
    field.select();
  }
}
function bindCodexPicker() {
  const picker = $('codexSourceInput');
  const replace = $('codexReplaceInput');
  const dialog = $('codexPairDialog');
  const faces = $$('#codexPairDialog .pair-face');
  const swap = $('swapCodexPair');
  const submit = $('submitCodexPair');
  const cancel = $('cancelCodexPair');
  const hint = $('codexPairHint');
  let files = [];
  let replacing = 0;

  function clearPreviews() {
    for (const image of dialog.querySelectorAll('img[src]')) {
      URL.revokeObjectURL(image.src);
      image.removeAttribute('src');
    }
  }
  function preview() {
    clearPreviews();
    faces.forEach((face,index) => {
      const file = files[index];
      const image = face.querySelector('img');
      image.hidden = !file;
      if (file) image.src = URL.createObjectURL(file);
      face.querySelector('span').textContent = file ? file.name : '选择背面图';
    });
    swap.disabled = submit.disabled = !files[1];
    hint.classList.remove('error');
    hint.textContent = files[1] ? '点击图片可更换。复制后，请粘贴到 Codex 继续。' : '请再选择一张背面图。';
  }

  $('copyCodexRequest').onclick = () => copyCodexRequest();
  $('copyCodexPair').onclick = () => copyCodexRequest(true);
  $('pickCodexSource').onclick = () => picker.click();
  picker.onchange = async () => {
    const selected = Array.from(picker.files);
    picker.value = '';
    if (!selected.length || session || opening) return;
    if (startSingle) {
      if (selected.length !== 1) return toast('单图模式请选择一张原画。',true);
      const opened = await openSession('/api/upload?codex_source=true&single_image=true',filePost(selected[0]));
      if (opened && opened === session) await copyCodexRequest();
      return;
    }
    if (selected.length > 2) return toast('双图模式最多选择两张原画。',true);
    files = selected;
    preview();
    dialog.showModal();
  };
  faces.forEach((face,index) => {
    face.onclick = () => { replacing = index; replace.click(); };
  });
  replace.onchange = () => {
    const file = replace.files[0];
    replace.value = '';
    if (!file || !dialog.open || opening) return;
    files[replacing] = file;
    preview();
  };
  swap.onclick = () => { files.reverse(); preview(); };
  cancel.onclick = () => dialog.close();
  dialog.oncancel = event => { if (opening) event.preventDefault(); };
  dialog.onclose = () => { clearPreviews(); files = []; };
  submit.onclick = async () => {
    if (!files[1] || session || opening || startSingle) return;
    const buttons = [...faces,swap,cancel,submit];
    for (const button of buttons) button.disabled = true;
    hint.classList.remove('error');
    hint.textContent = '正在导入正面和背面原图…';
    try {
      const opened = await openSession('/api/upload?codex_source=true&single_image=false',filePost(files[0]),'top',files[1]);
      if (!opened || opened !== session) return;
      dialog.close();
      await copyCodexRequest(true);
    } catch (error) {
      hint.classList.add('error');
      hint.textContent = '导入失败。' + (error instanceof TypeError ? '请检查本机工作室连接。' : error.message);
    } finally {
      for (const button of buttons) button.disabled = false;
    }
  };
}
// One set of sliders follows the current face. Keep these optional settings
// out of the shared defaults so 4.7 projects never receive unsupported keys.
function syncColorLines(available, registered) {
  $('colorLineControls').hidden = !available;
  $('colorLineInputs').hidden = !registered;
  if (!available) return;
  for (const button of $('colorLineModes').children) {
    pressed(button,button.dataset.colorLineMode === cfg[stageMode + '_color_line_mode']);
  }
  const fullDrawing = supportsRegistration();
  $('colorLineHint').textContent = fullDrawing
    ? (registered ? '保留整幅线稿，沿原画轮廓微调位置。' : '保持当前线稿的笔触和相对位置。')
    : (registered ? '沿原画轮廓布置金线，减少重影。' : '保留线稿中的笔触和细节。');
  if (!registered) return;

  const width = $('colorLineWidth');
  const density = $('colorLineDensity');
  // A saved rule can fall between two 0.01 mm slider steps. Show the
  // actual effective width while limiting edits to manufacturable steps.
  const minimum = Math.max(.13,cfg.min_copper_width_mm ?? .13);
  const effective = Math.max(minimum,cfg[stageMode + '_color_line_width_mm'] ?? .14);
  const adjustment = effective - .14;
  const widthText = fullDrawing
    ? (Math.abs(adjustment) < .0005 ? '原稿' : (adjustment > 0 ? '+' : '') + adjustment.toFixed(3).replace(/0$/,'') + ' mm')
    : effective.toFixed(3).replace(/0$/,'') + ' mm';
  width.min = Math.min(.30,Math.ceil(minimum * 100 - 1e-8) / 100);
  width.disabled = Number(width.min) >= .30;
  width.value = effective;
  density.value = cfg[stageMode + '_color_line_density'] ?? .50;
  if (width.disabled) $('colorLineHint').textContent = fullDrawing
    ? '线宽微调受制板下限限制，仍可调节校准力度。' : '金线宽度受制板下限限制，仍可调节密度。';
  for (const input of [width,density]) {
    const text = input === width ? widthText : Math.round(Number(density.value) * 100) + '%';
    input.closest('label').querySelector('output').textContent = text;
    input.setAttribute('aria-valuetext',text);
    rangeFill(input);
  }
}
function syncInkGuard(source,hasMask,mirror) {
  const show = hasMask && session?.supports_ink_guard && session[source + '_ink_available'];
  $('inkGuardControls').hidden = !show;
  $('saveCorrected').hidden = !show || !session[source + '_ink_report']?.checked;
  if (!show) return;
  const key = source + '_ink_guard';
  const mode = cfg[key];
  for (const button of $('inkGuardModes').children) {
    pressed(button,button.dataset.inkGuard === mode);
    button.disabled = mirror;
  }
  const report = session[source + '_ink_report'];
  const summary = report?.checked ? '轮廓校正 ' + report.restored + ' 处 · 减密 ' + report.crowded +
    ' 处 · 待复核 ' + report.flagged + ' 处' : '';
  const message = mode !== session.config[key] ? '正在更新校正结果' :
    mode === 'off' ? '使用精绘母稿，不做轮廓校正或减密。' :
    [summary,report?.notice].filter(Boolean).join('。') || '当前工艺不使用线稿。';
  $('inkGuardReport').textContent = (mirror ? '跟随正面。' : '') + message;
  $('inkPinHint').hidden = mode === 'off' || !cfg[source + '_color_line_pins']?.length ||
    cfg[source + '_color_line_mode'] !== 'registered' || !hasColorProof();
}
function bindInkCheck() {
  const dialog = $('inkCheckDialog'), image = $('inkCheckImage'), zoom = $('inkCheckZoom');
  const status = $('inkCheckStatus'), body = $('inkCheckBody');
  let controller;
  zoom.onclick = () => {
    const actual = body.classList.toggle('actual');
    zoom.textContent = actual ? '适应窗口' : '原始大小';
  };
  dialog.onclose = () => {
    controller?.abort();
    if (image.src) URL.revokeObjectURL(image.src);
    image.removeAttribute('src');
    image.hidden = zoom.hidden = true;
    body.classList.remove('actual');
    zoom.textContent = '原始大小';
  };
  $('openInkCheck').onclick = async () => {
    if (modalOpen() || $('inkGuardControls').hidden || $('openInkCheck').disabled) return;
    const side = stageMode, current = session;
    const params = new URLSearchParams({side,revision:current.revision});
    controller = new AbortController();
    const {signal} = controller;
    $('inkCheckTitle').textContent = (side === 'bottom' && !mirroredBack() ? '背面' : '正面') + '精绘核对图';
    status.hidden = false;
    status.textContent = '正在生成核对图';
    dialog.showModal();
    try {
      const response = await request(sessionUrl() + '/ink-check.png?' + params,{signal,cache:'no-store'});
      const blob = await response.blob();
      if (signal.aborted || !dialog.open) return;
      image.src = URL.createObjectURL(blob);
      await image.decode();
      if (signal.aborted || !dialog.open) return;
      if (current !== session || side !== stageMode) throw new Error('工程已更新，请重新打开核对图。');
      image.hidden = zoom.hidden = false;
      status.hidden = true;
    } catch (error) {
      if (!signal.aborted) status.textContent = error instanceof TypeError ? '无法连接本机工作室。' : error.message;
    }
  };
  for (const button of $('inkGuardModes').children) button.onclick = () => {
    if (!$('inkGuardControls').hidden && !button.disabled) edit(stageMode + '_ink_guard',button.dataset.inkGuard,0);
  };
}

const LINEART_SOURCE_LABELS = {
  Codex_Illustration: 'Codex 精绘线稿',
  Local_Offline_Lineart: '本地离线精绘线稿 (ONNX)',
  ZeroGPU_Kontext_Aligned: 'ZeroGPU 高精线稿',
  ModelScope_Qwen_Aligned: '魔搭 ModelScope 高精线稿',
  NvidiaNIM_Kontext_Aligned: 'NVIDIA NIM 高精线稿',
  Gemini_Aligned: 'Gemini 高精线稿',
  OpenAI_Aligned: 'OpenAI 兼容 高精线稿',
  WebBridge_Aligned: '网页会员线稿（已自动贴合）',
  WebBridge_Lineart: '网页会员线稿',
  BuiltIn_Local_Lineart: '内置本地线稿（免网）',
  原图黑白线稿: '内置本地线稿（免网）',
};

function syncZerogpuCard(info) {
  const cta = $('zerogpuExtractBtn'), badge = $('lineartSourceBadge'), sideTag = $('zerogpuExtractSide');
  if (!cta || !badge) return;
  const base = '✨ 一键高精提线';
  const busyExtract = Boolean(extractAbortController);
  if (!session || !info) {
    cta.disabled = true;
    cta.firstChild.textContent = base;
    if (sideTag) sideTag.textContent = '';
    badge.textContent = '当前：普通边缘预览（请点上方一键高精提线）';
    badge.classList.remove('zerogpu');
    badge.classList.add('preview');
    const bBtn = $('builtinExtractBtn');
    if (bBtn) bBtn.disabled = true;
    return;
  }
  const {is3d, bottom, mirror, source, hasMask, hiddenBackArtwork, inactiveBack} = info;
  cta.hidden = Boolean(mirror);
  const special = hiddenBackArtwork ? '恢复独立背面图' : inactiveBack ? '先导入背面图' : '';
  cta.firstChild.textContent = special || base;
  cta.disabled = Boolean(is3d) || busyExtract;
  cta.title = is3d ? '请先切换到 2D 正面或背面再提线' : '用所选云端引擎提取当前面的高精线稿，并在本机 comb8 贴合';
  const bBtn = $('builtinExtractBtn');
  const dualBoth = Boolean(session.has_custom_back && !singleImage() && usingBackImage());
  if (sideTag) sideTag.textContent = (special || is3d) ? '' : (dualBoth ? ' · 双面' : (bottom ? ' · 背面' : ' · 正面'));
  if (bBtn) {
    bBtn.hidden = Boolean(mirror);
    bBtn.disabled = Boolean(is3d) || busyExtract;
    bBtn.textContent = dualBoth ? '⚡ 内置本地提线 · 双面（免网）' : '⚡ 内置本地提线（简单图免网）';
  }
  const name = session[source + '_gold_mask_name'] || '';
  const stem = name.replace(/\.png$/, '');
  const label = LINEART_SOURCE_LABELS[stem];
  const isBuiltin = Boolean(hasMask) && (stem === 'BuiltIn_Local_Lineart' || stem === '原图黑白线稿');
  const isGood = Boolean(hasMask) && Boolean(label);
  badge.classList.toggle('zerogpu', isGood);
  badge.classList.toggle('preview', !isGood);
  badge.textContent = isGood
    ? '当前：' + label
    : isBuiltin
    ? '当前：内置本地线稿（免网）'
    : '当前：普通边缘预览（请点上方提线）';
}

function syncLineart() {
  syncCodexAction();
  const is3d = stageMode === '3d', bottom = stageMode === 'bottom';
  const craft = bottom ? backCraft() : cfg.craft_mode;
  const inactiveBack = bottom && !usingBackImage();
  const mirror = bottom && mirroredBack();
  const source = mirror ? 'top' : stageMode;
  const hiddenBackArtwork = inactiveBack && !mirror && session?.has_custom_back;
  const hasMask = !is3d && !hiddenBackArtwork && Boolean(session?.['has_' + source + '_gold_mask']);
  const subtractive = isSubtractive(craft);
  const nativeMask = subtractive || (cfg.vector_engine === 'native_image' &&
    ['color_silk_enig','pure_gold_lineart'].includes(craft));
  const usesAutoLines = !is3d && !inactiveBack && !hasMask && !subtractive && !printOnly(craft) && craft !== 'zero_silk_4tone';
  if (session) {
    const back = backDescription();
    const missing = missingLineart();
    const hint = missing ? ' · 缺少' + missing + '线稿，可点「一键生成双面板」补齐。' :
      hasColorProof() ? ' · 点画布下方「单独看金线」可检查线稿，再点「叠加彩印」核对位置。' :
      hasProof() ? ' · 画布下方可查看' + (isSilkLineart() ? '高清字符。' : '高清金线。') :
      ' · 可继续编辑或下载 .epro 工程。';
    $('generateHint').textContent = session.codex_source ? '待 Codex 精绘，当前板面为临时预览。' : back + hint;
  }
  const shapeHint = $('shapeHint');
  shapeHint.classList.toggle('gerber',vectorOutlineActive());
  if (vectorOutlineActive()) {
    shapeHint.textContent = 'Gerber 板框 · ' + boardDimensions(session.board) + ' · ' +
      session.board.cutouts_mm.length + ' 个内窗。仅导入板框，请在本地预检中核对窄桥风险。手绘会重新平滑轮廓。';
    shapeHint.title = session.custom_shape_name || '';
  } else {
    shapeHint.title = '';
    shapeHint.textContent = cfg.board_shape === 'custom_mask' && session?.custom_shape_name ?
      '当前轮廓 · ' + session.custom_shape_name : '透明图取轮廓，黑白图保留白色。Gerber ZIP / GKO 仅导入板框和内窗。';
  }
  $('colorControls').hidden = !usesAutoLines || craft !== 'color_silk_enig';
  $('goldControls').closest('details').hidden = !usesAutoLines;
  $('toneControls').closest('details').hidden = !usesAutoLines && craft !== 'classic_5color';
  $('goldMaskCard').hidden = printOnly(craft) || (!is3d && craft === 'zero_silk_4tone');
  $('goldMaskSide').textContent = is3d ? '切换到 2D 编辑' : mirror ? '镜像正面' : bottom ? '背面' : '正面';
  if (hasMask && session['has_' + source + '_edits']) $('goldMaskSide').textContent += ' · 已局部修改';
  $('lineartChooseSide').hidden = !is3d;
  $('editBottom').textContent = mirroredBack() ? '查看背面' : '编辑背面';
  $('lineartEdit').hidden = is3d;
  $('editMirrorSource').hidden = !mirror;
  $('localLineart').hidden = mirror;
  $('localLineartLabel').textContent = hiddenBackArtwork ? '恢复独立背面图' : inactiveBack ? '先导入背面图' : '独立 AI 提线';
  syncZerogpuCard({is3d, bottom, mirror, source, hasMask, hiddenBackArtwork, inactiveBack});
  $('uploadGoldMask').hidden = hiddenBackArtwork || (bottom && singleImage());
  $('uploadGoldMaskLabel').textContent = mirror ? '导入独立背稿' : '导入线稿';
  $('lineartEdit').classList.toggle('single-action',Boolean(hiddenBackArtwork || (bottom && singleImage())));
  $('lineartFileActions').hidden = $('goldMaskInfo').hidden = !hasMask;
  $('clearGoldMask').hidden = mirror;
  $('editLineart').hidden = !hasMask || mirror;
  $('editArtwork').hidden = is3d || mirror;
  const standaloneCard = bottom && usingBackDrawing() && cfg.back_mode === 'auto_card_back';
  $('editHint').hidden = is3d || (hasMask && !mirror && !standaloneCard);
  $('editHint').textContent = mirror ? '正面修改会同步到背面，文字也会反向。切换到双图可独立编辑。' :
    standaloneCard ? '独立背稿优先。清除背面线稿后，才会显示配套卡背。' :
    hiddenBackArtwork ? '已保留原来的背面图和线稿。恢复后可继续编辑。' : inactiveBack ?
    '使用独立背面图后可提线和局部编辑。' : '提取或导入线稿后，可以局部补线和擦除。';
  syncInkGuard(source,hasMask,mirror);
  const colorLines = (studioVersion === '4.8.0' || supportsRegistration()) && hasMask && !mirror && !inactiveBack && !session.codex_source &&
    craft === 'color_silk_enig' && cfg.surface_finish === 'enig' && cfg.vector_engine === 'native_image';
  const registered = colorLines && cfg[stageMode + '_color_line_mode'] === 'registered';
  syncColorLines(colorLines,registered);
  if (colorLines && supportsRegistration()) {
    $('colorLineModes').firstElementChild.textContent = $('inkGuardControls').hidden ? '原始线稿' : '保持位置';
  }
  $('topMaskControls').hidden = !hasMask || bottom || registered;
  $('bottomMaskControls').hidden = !hasMask || !bottom || mirror || registered;
  if (!hasMask) return;

  const key = stageMode + '_gold_mask_';
  $(key + 'declutter').closest('label').hidden = false;
  $(key + 'thicken_mm').closest('label').hidden = nativeMask;
  const threshold = $(key + 'threshold');
  const label = nativeMask ? '线稿密度' : '线稿阈值';
  threshold.setAttribute('aria-label',label);
  threshold.closest('label').querySelector('.control-head').firstChild.textContent = label;
  const name = session[source + '_gold_mask_name'] || '已导入线稿';
  $('goldMaskName').title = name;
  const curves = session[stageMode + '_curve_count'];
  const sourceName = LINEART_SOURCE_LABELS[name.replace(/\.png$/, '')] ||
    (session[source + '_local_lineart'] ? '本地 AI 线稿' : name);
  $('goldMaskName').textContent = sourceName + (curves ? ' · ' + curves + ' 条曲线' : '');
  const polarity = session[stageMode + '_mask_polarity'];
  $('goldMaskPolarity').textContent = {dark_on_light:'浅底深线',light_on_dark:'深底浅线'}[polarity] || '极性待识别';
}
function syncStage() {
  const is3d = stageMode === '3d', bottom = stageMode === 'bottom';
  syncShapeFit(['chamfer_card','work_badge'].includes(cfg.board_shape));
  syncLineart();
  syncRegionAndPolishUI();
  syncMonoShadingUI();
  const inactiveBack = bottom && !usingBackImage();
  if (bottom && !hasBackOriginal() && compare) setCompare(false);
  $('autoBackPill').hidden = !inactiveBack;
  $('backSummary').textContent = backDescription();
  $('pickStageBack').textContent = session.has_custom_back ? '恢复独立背面图' : '导入独立背面图';
  // Keep the same inputs and listeners when moving the active side's settings into reach.
  $('activeBackControls').hidden = !bottom || singleImage();
  const target = bottom ? $('activeBackControls') : $('backSettings');
  if ($('backControls').parentElement !== target) target.prepend($('backControls'),$('backMaskColor'),$('backTitles'));
  let filename = session.filename;
  if (bottom && !mirroredBack()) {
    filename = usingBackImage() ? session.back_filename : usingBackDrawing() ? session.bottom_gold_mask_name : backDescription();
  }
  $('fileName').title = $('fileName').textContent = filename;
  $('stage').classList.toggle('is-3d',is3d);
  $('boardCanvas').hidden = $('tools2d').hidden = $('layerBar').hidden = is3d;
  $('canvas3d').hidden = $('tools3d').hidden = !is3d;
  $('compareHandle').hidden = true;
  $('stageBadge').textContent = is3d ? '3D 立体成品 · ' + session.board.thickness_mm.toFixed(1) + 'mm FR4' :
    bottom ? '底视图 · 背面' : '顶视图 · 正面';
  $('viewName').textContent = layerName(view);
  $('dragHint').textContent = is3d ? '拖动旋转' : '拖动平移';
  $('resetHint').textContent = is3d ? '双击恢复展示角度' : '双击适应窗口';
  $('hudStrokes').parentElement.hidden = bottom || session.has_top_gold_mask || !session.gold_stats.stroke_count;
  const area = session.drc_report[stageMode + '_enig_area_pct'];
  $('hudAreaSide').textContent = (is3d ? '双面' : bottom ? '背面' : '正面') + '预计露铜';
  const exposed = is3d ? session.drc_report.total_enig_area_pct : area;
  $('hudArea').textContent = Number.isFinite(exposed) ? exposed.toFixed(2) + '%' : '—';
  for (const btn of $$('[data-view]')) {
    btn.textContent = layerName(btn.dataset.view);
    btn.hidden = (bottom && btn.dataset.view === 'saliency') ||
      (btn.dataset.view === 'gold_vectors' && printOnly(bottom ? backCraft() : cfg.craft_mode));
  }
}
function changeStage(mode) {
  if (!session || stageMode === mode) return;
  pinMode = false;
  cancelPin();
  if (mode === '3d' || (mode === 'bottom' && mirroredBack())) setRegionPickMode(false);
  viewer3d?.stop();
  stageMode = mode;
  if (mode === 'bottom' && view === 'saliency') view = 'composite';
  frame?.bitmap.close();
  frame = null;
  if (mode === 'top' || mode === 'bottom') {
    const hasSel = Boolean(session['has_' + mode + '_selection']);
    updateSelectionBar({has_selection: hasSel, pixels: 0, can_undo: false});
    if (hasSel) void refreshRegionOverlay(mode);
    else setRegionOverlay(null, null);
  } else {
    setRegionOverlay(null, null);
  }
  refreshRevision();
}
async function loadTextures(url,rev,signal) {
  const slots = [
    ['topAlbedoImg','pbr_albedo','top'], ['topMetalImg','pbr_metal','top'],
    ['bottomAlbedoImg','pbr_albedo','bottom'], ['bottomMetalImg','pbr_metal','bottom'],
  ];
  const entries = await Promise.all(slots.map(async ([slot,layer,side]) => {
    const query = new URLSearchParams({view:layer,side,rev});
    const response = await request(url + '/render?' + query,{signal});
    const source = URL.createObjectURL(await response.blob());
    const img = new Image();
    try {
      img.src = source;
      await img.decode();
      return [slot,img];
    } finally { URL.revokeObjectURL(source); }
  }));
  return Object.fromEntries(entries);
}
function load3d() {
  viewer3d?.stop();
  $('canvas3d').classList.add('pending');
  void readAsset('textures',loadTextures,textures => {
    try {
      const firstEntry = !viewer3d;
      if (firstEntry) viewer3d = new window.GoldTrace3D($('canvas3d'));
      const effBackMask = session.config.back_craft_mode !== 'same' ? session.config.back_mask_color : session.config.mask_color;
      viewer3d.setBoardSpec({finish:session.config.surface_finish,maskColor:session.config.mask_color,backMaskColor:effBackMask});
      viewer3d.setBoardGeometry(session.board);
      viewer3d.setTextures(textures);
      if (firstEntry) viewer3d.setPresetView('hero');
      viewer3d.setLightAngle(angle);
      viewer3d.setAutoRotate(autoRotate);
      viewer3d.resize();
      viewer3d.start();
    } catch (err) {
      notifyError('初始化 3D 预览', err);
    } finally {
      $('canvas3d').classList.remove('pending');
    }
  });
}
function refreshRevision() {
  resetProof();
  cancelReads();
  if (view === 'gold_vectors' && !hasProof() && printOnly(stageMode === 'bottom' ? backCraft() : cfg.craft_mode)) {
    view = 'composite';
  }
  clearTimeout(lightTimer);
  if (frame && frame.revision !== session.revision) {
    frame.bitmap.close();
    frame = null;
  }
  original?.close();
  original = vectors = null;
  $('retryFrame').hidden = true;
  syncStage();
  if (stageMode === '3d') {
    load3d();
    return;
  }
  keepProofVisible();
  void loadFrame();
  loadOriginal();
  if (vectorOverlay) loadVectors();
  scheduleDraw();
}
function changeView(layer,overlay='') {
  if (!session || stageMode === '3d') return;
  resetProof();
  clearTimeout(lightTimer);
  if (layer === 'gold_vectors' && hasColorProof()) proofOverlay = overlay;
  view = layer;
  keepProofVisible();
  if (view !== 'composite') setCompare(false);
  void loadFrame();
  if (vectorOverlay) loadVectors();
  syncStatus();
  scheduleDraw();
}
function setCompare(enabled) {
  if (enabled && (stageMode === '3d' || (stageMode === 'bottom' && !hasBackOriginal()))) return;
  compare = enabled;
  if (enabled && view !== 'composite') changeView('composite');
  if (enabled) loadOriginal();
  else cancelRead('original');
  pressed($('compareBtn'),enabled);
  scheduleDraw();
}
function setLight(degrees) {
  angle = Math.round(degrees);
  $('lightAngle').value = angle;
  $('lightValue').textContent = angle + '°';
  rangeFill($('lightAngle'));
  if (stageMode === '3d') {
    viewer3d?.setLightAngle(angle);
    return;
  }
  if (!session || view !== 'composite') return;
  // Keep the board interactive while the high-quality directional render settles.
  if (frame?.layer === 'composite') cancelRead('frame');
  loadVectors();
  scheduleDraw();
  clearTimeout(lightTimer);
  lightTimer = setTimeout(loadFrame,220);
}
const canvas = $('boardCanvas'), ctx = canvas.getContext('2d');
let frameRequest = 0;
const clamp = (v,min,max) => Math.min(max,Math.max(min,v));
function boardRect() {
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  const board = session?.board || {width_mm:80,height_mm:98};
  const scale = Math.max(.01,Math.min((cw-48)/board.width_mm,(ch-82)/board.height_mm)) * zoom;
  const w = board.width_mm * scale, h = board.height_mm * scale;
  return {cw,ch,scale,w,h,x:(cw-w)/2 + panX,y:(ch-h)/2 + panY};
}
function cancelPendingProof() {
  clearTimeout(proofTimer);
  proofKey = '';
  if (reads.has('proof')) {
    cancelRead('proof');
    syncStatus();
  }
}
function resetProof() {
  cancelPendingProof();
  proofTile?.bitmap.close();
  proofTile = null;
}
function proofWindow(r,board,pixelRatio) {
  if (!r.cw || !r.ch || r.x >= r.cw || r.y >= r.ch || r.x+r.w <= 0 || r.y+r.h <= 0) return null;
  // Extra pixels let small pans reuse the current proof while a new one renders.
  // Both faces use the same upright, top-left origin as the local editing canvas.
  const margin = 36;
  const mm = (px,limit) => Number(clamp(px / r.scale,0,limit).toFixed(6));
  let x0 = mm(-r.x-margin,board.width_mm);
  let x1 = mm(r.cw-r.x+margin,board.width_mm);
  const y0 = mm(-r.y-margin,board.height_mm);
  const y1 = mm(r.ch-r.y+margin,board.height_mm);
  if (x1 <= x0 || y1 <= y0) return null;
  // Expand a narrow sliver at the edge to respect both server dimension limits.
  const minWidth = 128;
  const minSpan = minWidth * (y1-y0) / 2590;
  if (x1-x0 < minSpan) {
    x0 = Math.max(0,Number((x1-minSpan).toFixed(6)));
    x1 = Math.min(board.width_mm,Number((x0+minSpan).toFixed(6)));
  }
  const maxWidth = Math.min(2200,Math.floor(2598*(x1-x0)/(y1-y0)));
  if (maxWidth < minWidth) return null;
  const width = clamp(Math.ceil((x1-x0) * r.scale * Math.max(2,pixelRatio)),minWidth,maxWidth);
  return {x0,y0,x1,y1,width};
}
function updateProof(r, overlay) {
  if (opening || dirty || writeTask) return;
  const area = proofWindow(r,session.board,window.devicePixelRatio || 1);
  if (!area) {
    cancelPendingProof();
    return;
  }
  const params = new URLSearchParams({side:stageMode,...area,rev:session.revision});
  if (overlay) params.set(overlay,'true');
  const query = params.toString();
  if (query === proofKey) return;
  cancelPendingProof();
  proofKey = query;
  if (proofTile?.query === query) return;
  proofTimer = setTimeout(() => {
    if (proofKey !== query || !(showingProof() || zoomOverlay())) return;
    $('retryFrame').hidden = true;
    void readAsset('proof',async (url,rev,signal) => {
      const response = await request(url + '/proof.png?' + query,{signal,cache:'no-store'});
      return createImageBitmap(await response.blob());
    },bitmap => {
      proofTile?.bitmap.close();
      proofTile = {...area,bitmap,query,overlay};
    });
  },180);
}
function drawProof(r, overlay = proofOverlay) {
  updateProof(r, overlay);
  if (!proofTile || proofTile.overlay !== overlay) return false;
  const {bitmap,x0,y0,x1,y1} = proofTile;
  const left = r.x + x0*r.scale, top = r.y + y0*r.scale;
  const right = r.x + x1*r.scale, bottom = r.y + y1*r.scale;
  // A tile only replaces the fallback when it covers the whole visible board.
  if (left > Math.max(0,r.x)+.01 || top > Math.max(0,r.y)+.01 ||
      right < Math.min(r.cw,r.x+r.w)-.01 || bottom < Math.min(r.ch,r.y+r.h)-.01) return false;
  ctx.drawImage(bitmap,left,top,right-left,bottom-top);
  $('viewName').textContent = overlay === 'materials' ? '底色叠合 · 模拟' :
    overlay === 'color' ? '彩印叠合 · 模拟' : isSilkLineart() ? '高清字符' : '高清金线';
  return true;
}
function setupSurface(surface) {
  const w = surface.clientWidth, h = surface.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!w || !h) return null;
  if (surface.width !== Math.round(w*dpr) || surface.height !== Math.round(h*dpr)) {
    surface.width = Math.round(w*dpr);
    surface.height = Math.round(h*dpr);
  }
  const context = surface.getContext('2d');
  context.setTransform(surface.width/w,0,0,surface.height/h,0,0);
  context.clearRect(0,0,w,h);
  return context;
}
function drawRuler(id,horizontal,origin,scale) {
  const surface = $(id), c = setupSurface(surface);
  if (!c) return;
  const len = horizontal ? surface.clientWidth : surface.clientHeight;
  const thickness = horizontal ? surface.clientHeight : surface.clientWidth;
  const target = 48 / scale, magnitude = 10 ** Math.floor(Math.log10(target));
  const unit = ([1,2,5,10].find(n => n*magnitude >= target) || 10) * magnitude / 5;
  const px = unit * scale;
  c.font = '9px Consolas, monospace';
  c.fillStyle = '#87909b'; c.strokeStyle = '#424952'; c.lineWidth = 1;
  c.beginPath();
  for (let i=Math.ceil(-origin/px); i<=(len-origin)/px; i++) {
    const pos = Math.round(origin + px*i) + .5, major = i%5 === 0;
    const size = major ? 6 : 3;
    if (horizontal) { c.moveTo(pos,thickness); c.lineTo(pos,thickness-size); }
    else { c.moveTo(thickness,pos); c.lineTo(thickness-size,pos); }
    if (!major) continue;
    const label = String(Number((i*unit).toFixed(2)));
    if (horizontal) c.fillText(label,pos+3,10);
    else {
      c.save(); c.translate(10,pos-2); c.rotate(-Math.PI/2); c.fillText(label,0,0); c.restore();
    }
  }
  c.stroke();
}
function drawSheen(r,previewLight) {
  const live = previewLight !== angle;
  if (!live && !vectorOverlay) return;
  const rad = angle * Math.PI / 180;
  const dx = Math.cos(rad)*r.w/2, dy = Math.sin(rad)*r.h/2;
  const cx = r.x+r.w/2, cy = r.y+r.h/2;
  ctx.save();
  ctx.globalCompositeOperation = 'source-atop'; // Preserve PNG cutouts, including drills.
  if (live) {
    const sheen = ctx.createLinearGradient(cx-dx,cy-dy,cx+dx,cy+dy);
    sheen.addColorStop(0,'#ffffff00'); sheen.addColorStop(.38,'#ffffff00');
    sheen.addColorStop(.56,'#fff8e014'); sheen.addColorStop(.75,'#ffffff00');
    ctx.fillStyle = sheen;
    ctx.fillRect(r.x,r.y,r.w,r.h);
  }
  if (vectors && frame.revision === session.revision) {
    const finish = session.config.surface_finish;
    const base = {enig:'#bd903f',hasl:'#adb8c1',osp:'#c48667'}[finish];
    const shine = ctx.createLinearGradient(cx-dx,cy-dy,cx+dx,cy+dy);
    shine.addColorStop(0,base); shine.addColorStop(.32,base); shine.addColorStop(.57,'#fff7de'); shine.addColorStop(1,base);
    ctx.strokeStyle = shine; ctx.lineJoin = ctx.lineCap = 'round';
    ctx.translate(r.x,r.y); ctx.scale(r.scale,r.scale);
    for (const group of vectors) {
      ctx.lineWidth = group.width;
      ctx.globalAlpha = (vectorOverlay ? .95 : .52) * (group.tier === 'primary' ? 1 : .82);
      ctx.stroke(group.path);
    }
  }
  ctx.restore();
}
function drawRegionOverlayAndBrush(r) {
  if (regionOverlayBitmap && regionOverlaySide === stageMode) {
    const ar = artworkRect(r, stageMode);
    ctx.drawImage(regionOverlayBitmap, ar.x, ar.y, ar.w, ar.h);
  }
  if (regionBrushStroke && regionBrushStroke.side === stageMode) {
    const ar = artworkRect(r, stageMode);
    const erase = regionBrushStroke.mode === 'erase';
    ctx.save();
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.strokeStyle = erase ? 'rgba(255,95,120,0.72)' : 'rgba(245,196,74,0.72)';
    const scaleX = ar.w / Math.max(1, session.board.width_px || 1000);
    ctx.lineWidth = Math.max(2, regionBrushStroke.radius_px * 2 * scaleX);
    if (regionBrushStroke.points.length >= 2) {
      ctx.beginPath();
      regionBrushStroke.points.forEach(([nx, ny], i) => {
        const px = ar.x + nx * ar.w, py = ar.y + ny * ar.h;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    const last = regionBrushStroke.points[regionBrushStroke.points.length - 1];
    if (last) {
      ctx.beginPath();
      ctx.arc(ar.x + last[0] * ar.w, ar.y + last[1] * ar.h, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  }
}

function artworkRect(r, side) {
  const f = session?.[side + '_artwork_frame'];
  if (Array.isArray(f) && f.length >= 4 && f.slice(0, 4).every(Number.isFinite) && f[2] > 0 && f[3] > 0) {
    return {x: r.x + f[0] * r.w, y: r.y + f[1] * r.h, w: f[2] * r.w, h: f[3] * r.h, rot: f[4] === 90 ? 90 : 0};
  }
  return {x: r.x, y: r.y, w: r.w, h: r.h, rot: 0};
}

function canvasPointToArtworkNorm(pt, r, side) {
  const ar = artworkRect(r, side);
  const u = (pt.x - ar.x) / Math.max(1, ar.w);
  const v = (pt.y - ar.y) / Math.max(1, ar.h);
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  if (ar.rot === 90) return {nx: v, ny: 1 - u};
  return {nx: u, ny: v};
}

function drawScene() {
  frameRequest = 0;
  if (stageMode === '3d') return;
  const r = boardRect();
  if (!setupSurface(canvas)) return;
  drawRuler('rulerX',true,session ? r.x : 18,session ? r.scale : 5);
  drawRuler('rulerY',false,session ? r.y : 18,session ? r.scale : 5);
  $('zoomReadout').textContent = Math.round(zoom*100) + '%';
  const showSplit = compare && original && frame?.layer === 'composite' && frame.revision === session?.revision;
  const dividerX = r.x + r.w*split;
  const handle = $('compareHandle');
  handle.hidden = !showSplit || dividerX<0 || dividerX>r.cw || r.y+r.h<=0 || r.y>=r.ch;
  ctx.imageSmoothingQuality = 'high';
  if (view === 'composite') {
    const overlay = zoomOverlay();
    if (overlay) {
      if (drawProof(r, overlay)) { drawRegionOverlayAndBrush(r); return; }
      if ($('retryFrame').hidden) $('viewName').textContent = overlay === 'color' ? '正在叠加彩印' : '正在叠加底色';
    } else {
      if (proofKey) cancelPendingProof();
      $('viewName').textContent = layerName(view);
    }
  }
  if (showingProof()) {
    for (const btn of $$('[data-proof-zoom]')) pressed(btn,Math.abs(zoom-Number(btn.dataset.proofZoom)) < .001);
    if (drawProof(r)) { drawRegionOverlayAndBrush(r); return; }
    if (proofOverlay && $('retryFrame').hidden) {
      $('viewName').textContent = proofOverlay === 'materials' ? '正在叠加底色' : '金线预览 · 等待彩印';
    }
  }
  if (!frame || frame.layer !== view || frame.revision !== session?.revision) return;
  ctx.drawImage(frame.bitmap,r.x,r.y,r.w,r.h);
  if (frame.layer === 'composite') drawSheen(r,frame.light);
  drawRegionOverlayAndBrush(r);
  if (showSplit) {
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x,r.y,r.w*split,r.h); ctx.clip();
    ctx.drawImage(original,r.x,r.y,r.w,r.h); ctx.restore();
    handle.style.left = dividerX + 'px';
    handle.style.top = Math.max(0,r.y) + 'px';
    handle.style.bottom = Math.max(0,r.ch-r.y-r.h) + 'px';
    handle.setAttribute('aria-valuenow',String(Math.round(split*100)));
    ctx.font = '11px "Microsoft YaHei",sans-serif';
    const originalLabel = stageMode === 'top' ? '正面原图' : mirroredBack() ? '镜像原图' : usingBackDrawing() ? '独立背稿' : '背面原图';
    const labelX = dividerX - ctx.measureText(originalLabel).width - 18;
    const boardLabel = session.codex_source ? '临时预览' : 'PCB 成品效果';
    for (const [label,x,visible] of [[originalLabel,labelX,split>.05],[boardLabel,dividerX+6,split<.95]]) {
      if (!visible) continue;
      const y = Math.max(r.y,0)+8, w = ctx.measureText(label).width+12;
      ctx.fillStyle = '#171b23e8'; ctx.fillRect(x,y,w,21);
      ctx.fillStyle = '#e4d4ac'; ctx.fillText(label,x+6,y+14);
    }
  }
}
function scheduleDraw() { if (!frameRequest) frameRequest = requestAnimationFrame(drawScene); }
function fitBoard() {
  zoom = 1; panX = panY = 0; scheduleDraw();
}
function keepProofVisible() {
  if (!showingProof()) return;
  const {cw,ch,w,h} = boardRect();
  const limitX = Math.max(0,(cw+w)/2-Math.min(w,48));
  const limitY = Math.max(0,(ch+h)/2-Math.min(h,48));
  panX = clamp(panX,-limitX,limitX);
  panY = clamp(panY,-limitY,limitY);
}
function zoomAt(factor,x=canvas.clientWidth/2,y=canvas.clientHeight/2) {
  if (!session || pinDrag) return;
  if (showingProof()) {
    const r = boardRect();
    x = clamp(x,r.x,r.x+r.w);
    y = clamp(y,r.y,r.y+r.h);
  }
  const next = clamp(zoom*factor,.25,showingProof() ? 32 : Math.max(zoom,8)), ratio = next/zoom;
  panX = (x-canvas.clientWidth/2)*(1-ratio) + panX*ratio;
  panY = (y-canvas.clientHeight/2)*(1-ratio) + panY*ratio;
  zoom = next;
  keepProofVisible();
  scheduleDraw();
}
function localPoint(event) {
  const bounds = canvas.getBoundingClientRect();
  return {
    x:(event.clientX-bounds.left) * canvas.clientWidth / bounds.width,
    y:(event.clientY-bounds.top) * canvas.clientHeight / bounds.height,
  };
}
const pinKey = () => stageMode + '_color_line_pins';
const currentPins = () => cfg[pinKey()] || [];
function cancelPin() {
  pinDrag = null;
  $('pinArrow').hidden = true;
}
function syncPinControls(busy) {
  const frame = session?.[stageMode + '_artwork_frame'];
  const visible = hasColorProof() && !$('colorLineInputs').hidden && Array.isArray(frame) &&
    frame.every(Number.isFinite) && frame[2] > 0 && frame[3] > 0 &&
    (frame.length === 4 || (frame.length === 5 && frame[4] === 90));
  $('pinControls').hidden = !visible;
  if (!visible || opening || !showingProof() || proofOverlay !== 'color') pinMode = false;
  else if (pinMode && regionSelectActive) setRegionPickMode(false);
  if (pinDrag && (!pinMode || busy || session !== pinDrag.session || stageMode !== pinDrag.side)) cancelPin();
  canvas.classList.toggle('pinning',pinMode);
  if (stageMode !== '3d') $('dragHint').textContent = pinMode ? '拖动金线微调' : '拖动平移';
  if (!visible) return;
  const count = currentPins().length;
  const full = count >= 24;
  pressed($('pinToggle'),pinMode);
  $('pinToggle').textContent = pinMode ? '退出微调' : '微调对位';
  $('pinToggle').disabled = busy || (full && !pinMode);
  $('pinUndo').disabled = $('pinReset').disabled = busy || !count;
  $('pinHint').hidden = !pinMode && !count;
  const tip = full ? '已达上限，请先撤销或复原。' : pinMode ? '将金线拖到原画轮廓，松手应用。中键平移，Esc 退出。' : '';
  $('pinHint').textContent = '已微调 ' + count + ' / 24 处。' + tip;
}
function pinPosition(point,rect,frame) {
  const {x,y} = point;
  if (!(x >= 0 && x < rect.cw && y >= 0 && y < rect.ch)) return null;
  const bx = (x - rect.x) / rect.w, by = (y - rect.y) / rect.h;
  const u = (bx - frame[0]) / frame[2], v = (by - frame[1]) / frame[3];
  if (![bx,by,u,v].every(value => value >= 0 && value <= 1)) return null;
  // The overlay retains board alpha, including cutouts and drill holes.
  const px = Math.floor(x * canvas.width / rect.cw), py = Math.floor(y * canvas.height / rect.ch);
  if (ctx.getImageData(px,py,1,1).data[3] < 128) return null;
  // The back proof is upright. Undo only the layout's optional clockwise turn.
  return frame[4] === 90 ? [v,1-u] : [u,v];
}
function startPin(event) {
  if (controlsLocked() || dirty || writeTask || proofTile?.overlay !== 'color' || proofTile.query !== proofKey) {
    return toast('请等彩印叠色加载完成再微调。');
  }
  if (currentPins().length >= 24) return toast('当前面最多微调 24 处，请先撤销或复原。');
  const rect = boardRect(), frame = session[stageMode + '_artwork_frame'];
  const start = localPoint(event);
  const source = pinPosition(start,rect,frame);
  if (!source) return toast('请从板面原图内的金线开始拖动。');
  // The screen and the board share one scale on both axes, even after zoom.
  const limit = .05 * Math.max(frame[2] * rect.w,frame[3] * rect.h);
  pinDrag = {id:event.pointerId,session,side:stageMode,revision:session.revision,rect,frame,start,source,limit};
  canvas.setPointerCapture(event.pointerId);
}
function movePin(event) {
  const {start,limit} = pinDrag, end = localPoint(event);
  const dx = end.x - start.x, dy = end.y - start.y;
  const length = Math.hypot(dx,dy);
  const arrow = $('pinArrow');
  arrow.hidden = length < 1;
  arrow.classList.toggle('over-limit',length > limit);
  Object.assign(arrow.style,{left:start.x + 'px',top:(start.y-1) + 'px',width:length + 'px',
    transform:'rotate(' + Math.atan2(dy,dx) + 'rad)'});
}
function finishPin(event) {
  if (pinDrag?.id !== event.pointerId) return;
  const drag = pinDrag;
  cancelPin();
  if (!pinMode || session !== drag.session || session.revision !== drag.revision || stageMode !== drag.side ||
      controlsLocked() || dirty || writeTask || currentPins().length >= 24) return;
  const rect = boardRect();
  if (['x','y','w','h','cw','ch'].some(key => rect[key] !== drag.rect[key])) return;
  const end = localPoint(event);
  const target = pinPosition(end,rect,drag.frame);
  if (!target) return toast('落点超出画布或板面原图，本次微调已取消。');
  const distance = Math.hypot(end.x - drag.start.x,end.y - drag.start.y);
  if (distance < 1) return;
  if (distance > drag.limit + 1e-7) return toast('单次微调不能超过原图长边的 5%，请缩短拖动距离。',true);
  edit(pinKey(),[...currentPins(),[...drag.source,...target]],0);
}
function bindViewport() {
  $('pinToggle').onclick = () => {
    if ($('pinControls').hidden || $('pinToggle').disabled) return;
    if (!pinMode && (!showingProof() || proofOverlay !== 'color')) changeView('gold_vectors','color');
    pinMode = !pinMode;
    syncStatus();
    canvas.focus({preventScroll:true});
  };
  $('pinUndo').onclick = () => {
    if (!$('pinControls').hidden && !$('pinUndo').disabled) edit(pinKey(),currentPins().slice(0,-1),0);
  };
  $('pinReset').onclick = () => {
    if (!$('pinControls').hidden && !$('pinReset').disabled) edit(pinKey(),[],0);
  };
  $('retryFrame').onclick = refreshRevision;
  $('proofToggle').onclick = () => {
    if (hasProof()) changeView(proofSelected() ? 'composite' : 'gold_vectors');
  };
  $('proofColorToggle').onclick = () => {
    const available = availableProofOverlay();
    if (!available || $('proofColorToggle').disabled) return;
    proofOverlay = proofOverlay ? '' : available;
    resetProof();
    $('retryFrame').hidden = true;
    $('viewName').textContent = layerName(view);
    syncStatus();
    scheduleDraw();
  };
  for (const button of $$('[data-proof-zoom]')) {
    button.onclick = () => {
      const target = Number(button.dataset.proofZoom);
      if (target === 1) fitBoard();
      else zoomAt(target/zoom);
    };
  }
  for (const btn of $$('[data-stage]')) btn.onclick = () => changeStage(btn.dataset.stage);
  $('flipBtn').onclick = () => {
    if (stageMode === '3d') viewer3d?.setPresetView('flip');
    else changeStage(stageMode === 'top' ? 'bottom' : 'top');
  };
  for (const btn of $$('[data-camera]')) btn.onclick = () => viewer3d?.setPresetView(btn.dataset.camera);
  $('autoRotate').onclick = () => {
    autoRotate = !autoRotate;
    viewer3d?.setAutoRotate(autoRotate);
    pressed($('autoRotate'),autoRotate);
  };
  new ResizeObserver(() => { keepProofVisible(); scheduleDraw(); }).observe($('viewport'));
  canvas.addEventListener('wheel',event => {
    if (!session) return;
    event.preventDefault();
    const {x,y} = localPoint(event);
    const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
    zoomAt(Math.exp(-clamp(pixels,-400,400)*.0018),x,y);
  },{passive:false});
  let drag = null;
  canvas.onpointerdown = event => {
    if (!session || drag || pinDrag || ![0,1].includes(event.button)) return;
    event.preventDefault();
    canvas.focus({preventScroll:true});
    if (pinMode && event.button === 0) return startPin(event);
    if (regionSelectActive && event.button === 0 && stageMode !== '3d') {
      if (regionTool === 'brush_add' || regionTool === 'brush_erase') return startRegionBrush(event);
      return handleRegionCanvasClick(event);
    }
    canvas.setPointerCapture(event.pointerId);
    drag = {id:event.pointerId,x:event.clientX-panX,y:event.clientY-panY};
    canvas.classList.add('dragging');
  };
  canvas.onpointermove = event => {
    if (pinDrag?.id === event.pointerId) return movePin(event);
    if (drag?.id === event.pointerId) {
      panX = event.clientX-drag.x; panY = event.clientY-drag.y;
      keepProofVisible();
      scheduleDraw();
    } else if (!regionBrushStroke && session && view === 'composite' && $('followLight').checked) {
      const {x,y} = localPoint(event), r = boardRect();
      setLight((Math.atan2(y-r.y-r.h/2,x-r.x-r.w/2)*180/Math.PI+360)%360);
    }
  };
  canvas.onpointerup = finishPin;
  canvas.onpointercancel = canvas.onlostpointercapture = event => {
    if (pinDrag?.id === event.pointerId) cancelPin();
    if (drag?.id === event.pointerId) { drag = null; canvas.classList.remove('dragging'); }
  };
  canvas.ondblclick = () => { if (!pinMode) fitBoard(); };
  canvas.onkeydown = e => {
    if (e.code === 'Space') e.preventDefault();
    if (e.key === '+' || e.key === '=') zoomAt(1.25);
    if (e.key === '-') zoomAt(.8);
    if (e.key === '0') fitBoard();
  };
  const handle = $('compareHandle');
  handle.onpointerdown = e => { e.preventDefault(); handle.focus(); handle.setPointerCapture(e.pointerId); };
  handle.onpointermove = e => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    const r = boardRect();
    split = clamp((localPoint(e).x-r.x)/r.w,0,1);
    scheduleDraw();
  };
  handle.onkeydown = e => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
    e.preventDefault();
    split = e.key === 'Home' ? 0 : e.key === 'End' ? 1 : clamp(split + (e.key === 'ArrowLeft' ? -.02 : .02),0,1);
    scheduleDraw();
  };
  $('zoomIn').onclick = () => zoomAt(1.25);
  $('zoomOut').onclick = () => zoomAt(.8);
  $('fitBtn').onclick = fitBoard;
  $('compareBtn').onclick = () => setCompare(!compare);
  $('vectorBtn').onclick = () => {
    vectorOverlay = !vectorOverlay;
    pressed($('vectorBtn'),vectorOverlay);
    if (vectorOverlay) loadVectors();
    scheduleDraw();
  };
  $('lightAngle').oninput = e => setLight(e.target.valueAsNumber);
  $('followLight').onchange = () => {
    if ($('followLight').checked) loadVectors();
    scheduleDraw();
  };
}

// A locally drawn presentation board keeps the empty workspace fully offline.
// Fine engraved feathers, vias and staggered copper edges remain sharp at HiDPI.
function drawSample() {
  const c = $('sampleArt').getContext('2d');
  c.save();
  c.scale(2,2);
  c.translate(189,105);
  c.transform(1,-.17,.42,.85,0,0);
  const metal = c.createLinearGradient(-100,-90,110,60);
  metal.addColorStop(0,'#8e672b'); metal.addColorStop(.31,'#ebc977');
  metal.addColorStop(.52,'#fff1b3'); metal.addColorStop(.75,'#b18a41'); metal.addColorStop(1,'#eed89d');
  const plate = (x,y,w,h,r,fill,stroke) => {
    c.beginPath(); c.roundRect(x,y,w,h,r);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.strokeStyle = stroke; c.stroke(); }
  };
  const line = (path,width=1,color=metal) => { c.strokeStyle=color; c.lineWidth=width; c.stroke(new Path2D(path)); };
  const disc = (x,y,r,fill,stroke) => {
    c.beginPath(); c.arc(x,y,r,0,Math.PI*2);
    if (fill) { c.fillStyle=fill; c.fill(); }
    if (stroke) { c.strokeStyle=stroke; c.stroke(); }
  };
  c.lineWidth = 1;
  c.shadowColor='#000b'; c.shadowBlur=14; c.shadowOffsetY=8;
  plate(-110,-77,220,154,8,'#191c21','#736850');
  c.shadowBlur=c.shadowOffsetY=0;
  for (let y=4;y>=0;y--) plate(-110,-82+y,220,154,8,y%2 ? '#544a32' : '#34342d',null);
  const enamel = c.createLinearGradient(-80,-70,65,90);
  enamel.addColorStop(0,'#282e32'); enamel.addColorStop(.48,'#161d22'); enamel.addColorStop(1,'#252c30');
  plate(-110,-82,220,154,8,enamel,metal);
  c.save();
  c.beginPath(); c.roundRect(-108,-80,216,150,7); c.clip();
  for (let x=-180;x<170;x+=3) line('M'+x+' -83l100 158',.35,'#ffffff07');
  // Symmetric routed corners frame the circular engraving.
  for (const dir of [-1,1]) {
    c.save(); c.scale(dir,1);
    for (let j=0;j<5;j++) {
      const y=-57+j*8, x=66+j*3;
      line('M108 '+y+'H'+(x+10)+'l-10 10h-9',.8,'#998254');
      disc(x-9,y+10,1.4,'#282e31','#bb9e61');
      line('M109 '+(49-j*5)+'h-19l-13 -13h-8',.7,'#786c4c');
    }
    c.restore();
  }
  c.lineWidth=.75;
  plate(-105,-77,210,144,6,null,'#aa8e54');
  c.translate(0,-6);
  disc(0,0,58,'#1c2225',metal); disc(0,0,55,null,'#8f794d');
  for (let n=0;n<72;n++) {
    c.save(); c.rotate(n*Math.PI/36); line('M0 -54v'+(n%6===0 ? 4 : 1.6),.65,'#b3975c'); c.restore();
  }
  // Crescent and stylised crane in flight.
  const crescent = new Path2D('M-38 -12C-36 -41 -7 -53 17 -41C-7 -47 -28 -29 -28 -10C-28 7 -19 18 -9 24C-28 21 -38 7 -38 -12Z');
  c.fillStyle=metal; c.fill(crescent);
  line('M-43 26Q-18 29 -2 19Q8 14 22 13M-40 32Q-20 36 1 25Q19 16 36 20M-34 38Q-17 41 3 31Q17 24 31 26',.8,'#a58e5b');
  const bird = new Path2D('M-40 10Q-23 9 -13 4Q-29 -3 -40 -22Q-19 -11 -2 -6Q-1 -24 26 -44Q16 -26 16 -12Q21 -19 28 -19Q34 -20 34 -14L45 -12L33 -11Q27 -12 23 -5Q15 10 -1 11Q-17 17 -40 10Z');
  c.fillStyle = '#202428'; c.fill(bird); c.strokeStyle = metal; c.lineWidth=1.6; c.stroke(bird);
  for (let i=0;i<7;i++) {
    line('M'+(-9+i*2.8)+' '+(7-i*.7)+'Q'+(-5+i*2)+' '+(-13+i)+' '+(23-i*.95)+' '+(-39+i*2.2),.72);
    line('M'+(-13+i*2)+' '+(4+i*.3)+'Q-25 -4 '+(-37+i*2.5)+' '+(-18+i*2.2),.66);
  }
  line('M-4 8Q7 9 16 0Q23 -9 28 -13M-21 10l-15 2m18 0-13 4',.85);
  disc(30,-15,.95,metal);
  for (const [x,y] of [[-43,-8],[-17,-34],[34,7],[39,-29],[-2,-39]]) {
    line('M'+(x-1.7)+' '+y+'h3.4M'+x+' '+(y-1.7)+'v3.4',.65,'#e3c67f');
  }
  c.restore();
  for (const x of [-99,99]) for (const y of [-71,61]) {
    c.lineWidth=1.1; disc(x,y,4.1,metal); disc(x,y,2.3,'#111519','#705b31');
  }
  c.fillStyle='#c6b07a'; c.font='5px Consolas, monospace'; c.fillText('GOLDTRACE',-91,61);
  for (let j=0;j<9;j++) plate(46+j*4,59,2.3,5,.5,metal);
  c.restore();
}
function positionReport() {
  const rect = $('drcBtn').getBoundingClientRect(), pop = $('drcPopup');
  pop.style.left = clamp(rect.left,6,innerWidth-pop.offsetWidth-6) + 'px';
  pop.style.top = Math.min(rect.bottom+5,innerHeight-pop.offsetHeight-6) + 'px';
}
function toggleReport(open) {
  $('drcPopup').hidden = !open;
  $('drcBtn').setAttribute('aria-expanded',String(open));
  if (open) { positionReport(); $('drcClose').focus(); }
}
function filePost(file) {
  const body = new FormData();
  body.append('file',file,file.name || 'clipboard.png');
  return {method:'POST',body};
}
function importOutline(file) {
  if (!session) return toast('请先导入正面图，再导入板框。');
  if (controlsLocked()) return toast('正在处理图稿，请稍后再导入板框。');
  const gerber = isGerberFile(file);
  return mutateSession(gerber ? '正在读取 Gerber 板框' : '正在导入异形轮廓',
    url => request(url + '/upload-shape-mask',filePost(file)),() => {
      if (gerber) toast('仅导入 Gerber 板框 · ' + boardDimensions(session.board) + '。请在本地预检中复核窄桥。');
      else toast('已应用异形轮廓 · ' + file.name);
    });
}
function confirmReplace(side, action,replaceImage=false) {
  if (!side && hasUnsavedChanges()) {
    return window.confirm(action + '将替换当前未保存的项目。建议先用「保存项目」下载 .gtpcb 文件。继续吗？');
  }
  if (!side) return true;
  const hasEdits = session?.['has_' + side + '_edits'];
  const hasImportedLines = session?.['has_' + side + '_gold_mask'] && !session[side + '_local_lineart'];
  const hasArtwork = replaceImage && session?.['has_' + side + '_artwork'];
  if (!hasEdits && !hasImportedLines && !hasArtwork) return true;
  const target = side === 'top' ? '正面' : '背面';
  const removed = [hasImportedLines && '已导入的精绘线稿', hasEdits && '局部修改',hasArtwork && '改色和贴图'].filter(Boolean);
  return window.confirm(action + '将移除' + target + removed.join('和') + '。可先保存项目以便恢复。继续吗？');
}
async function editCurrentLineart() {
  const side = stageMode;
  const current = session;
  if (side === '3d' || !current?.['has_' + side + '_gold_mask']) return;
  try {
    const {openEditor} = await import('./editor.js?v=4.14.1');
    if (current !== session || side !== stageMode || $('lineEditor').open || $('editLineart').disabled) return;
    await openEditor({
      url:sessionUrl(), side, revision:current.revision, board:current.board, angle, request,
      hasOriginal:side === 'top' || hasBackOriginal(),
      save:async file => {
        if (session !== current) throw new Error('当前图稿已变更，请重新打开编辑器。');
        const options = file ? filePost(file) : {method:'DELETE'};
        const saved = await mutateSession('正在更新局部线稿',
          url => request(url + '/edits?side=' + side,options),null,{throwOnError:true});
        if (!saved) throw new Error('工作室正忙，请稍后重试。');
        toast(file ? '已应用局部修改' : '已清空当前面的局部修改');
      },
    });
  } catch (err) { notifyError('打开编辑器',err); }
}
const modalOpen = () => Boolean(document.querySelector('dialog[open]'));
async function editArtwork() {
  const current = session, side = stageMode;
  if (!current || side === '3d' || (side === 'bottom' && mirroredBack())) return;
  const back = side === 'bottom' && cfg.back_craft_mode !== 'same';
  const craft = back ? cfg.back_craft_mode : cfg.craft_mode;
  const autoCard = side === 'bottom' && usingCardBack() &&
    ['work_badge','chamfer_card'].includes(cfg.board_shape);
  if (craft !== 'color_silk_enig' && !autoCard) {
    if (side === 'bottom' && !usingBackImage() && (current.has_custom_back || !current.has_bottom_gold_mask)) {
      return toast('普通工艺的背面请先导入独立背面图或背面线稿。');
    }
    if (!current['has_' + side + '_gold_mask']) return toast('请先点击「一键生成双面板」提取线稿，再进行区域改色。');
  }
  try {
    const {openArtwork} = await import('./artwork.js?v=4.14.1');
    if (modalOpen() || session !== current || side !== stageMode || $('editArtwork').disabled) return;
    const mask = back ? cfg.back_mask_color : cfg.mask_color;
    const silk = back ? cfg.back_silk_color : cfg.silk_color;
    await openArtwork({
      url:sessionUrl(), request, side, board:current.board, revision:current.revision, angle,
      hasOriginal:side === 'top' || hasBackOriginal(),
      color:craft === 'color_silk_enig',
      gold:craft !== 'mask_silk_only' && cfg.surface_finish === 'enig',
      maskColor:colors[mask][1], copperColor:colors[mask][2], silkColor:silkColors[silk][1],
      maskName:colors[mask][0], silkName:silkColors[silk][0],
      save:async file => {
        if (session !== current || side !== stageMode) throw new Error('图稿已变更，请重新打开编辑器。');
        const saved = await mutateSession('正在更新图案',url =>
          request(url + '/artwork?side=' + side,file ? filePost(file) : {method:'DELETE'}),() => {
            view = 'composite';
            setCompare(false);
          },{throwOnError:true});
        if (!saved) throw new Error('工作室正忙，请稍后重试。');
        toast('已更新' + (side === 'bottom' ? '背面' : '正面') + '。可用「保存项目」保留修改。');
      },
    });
  } catch (err) { notifyError('打开区域编辑器',err); }
}
const lineProgress = '正在独立提线并贴合原图（约 35–60 秒）';
async function importArtwork(file,side) {
  if (opening || mutationLabel || exporting) return toast('正在处理图稿，请稍后再导入');
  if (side === 'bottom' && singleImage()) return toast('单图模式只使用正面原画。请先切换到「双图」。');
  const bottom = side === 'bottom';
  if (!session && bottom) return toast('请先导入正面图，再导入背面图');
  if (session && !confirmReplace(side,bottom ? '更换背面图' : '更换正面图',true)) return;
  const original = $('pendingArtwork');
  const source = URL.createObjectURL(file);
  original.src = source;
  original.hidden = false;
  try {
    if (!session) {
      await openSession('/api/upload?prepare_lines=true&single_image=' + startSingle,filePost(file));
      return;
    }
    const endpoint = bottom ? '/upload-back' : '/upload-front';
    const status = printOnly(bottom ? backCraft() : cfg.craft_mode) ? '正在导入彩印原图' : lineProgress;
    await mutateSession(status,url => request(url + endpoint + '?prepare_lines=true',filePost(file)),() => {
        viewer3d?.stop();
        stageMode = side;
        view = 'composite';
        frame?.bitmap.close();
        frame = null;
        setCompare(false);
        fitBoard();
        toast((bottom ? '已导入背面图 · ' : '已导入正面图 · ') + file.name);
      });
  } finally {
    original.hidden = true;
    original.removeAttribute('src');
    URL.revokeObjectURL(source);
  }
}
function bindActions() {
  $('dismissEdaNotice').onclick = () => {
    $('edaDownloadNotice').hidden = true;
    $('btn-export-epro').focus();
  };
  const projectInput = $('projectInput');
  $('openProject').onclick = () => projectInput.click();
  projectInput.onchange = () => {
    const file = projectInput.files[0];
    projectInput.value = '';
    if (file && confirmReplace(null,'打开项目')) void openSession('/api/project',filePost(file));
  };
  $('saveProject').onclick = () => exportFile('project');
  $('editLineart').onclick = editCurrentLineart;
  $('editArtwork').onclick = editArtwork;
  $('drawShape').onclick = async () => {
    const current = session;
    try {
      const {drawShape} = await import('./shape-draw.js?v=4.14.1');
      if (!current || current !== session || modalOpen() || $('drawShape').disabled) return;
      await drawShape({session,request,url:sessionUrl(),
        onSave:file => mutateSession('正在生成手绘板型',url => request(url+'/upload-shape-mask',filePost(file)),
          null,{throwOnError:true}),
      });
    } catch (err) { notifyError('绘制板型',err); }
  };
  $('restoreWhiteBoard').onclick = () => mutateSession('正在恢复白板',
    url => request(url + '/generate?layout=white_relief&reset_board=true', {method:'POST'}),
    () => {
      explicitFinish = true;
      savedMaskColors.top = null;
      if (!singleImage()) savedMaskColors.bottom = null;
      viewer3d?.stop();
      if (stageMode !== 'bottom' || !hasBackOriginal()) stageMode = 'top';
      view = 'composite';
      setCompare(false);
      fitBoard();
      toast('已恢复白板 · ' + boardDimensions(session.board));
    });
  $('generateBoard').onclick = () => mutateSession('正在生成双面板',generateBoard,() => {
    view = 'composite';
    setCompare(false);
    toast('已生成双面板。翻面检查后，可点击「下载嘉立创工程 .epro」。');
  });
  const shapeFile = $('shapeMaskInput');
  for (const button of $$('[data-board-shape]')) {
    button.onclick = () => {
      if (button.dataset.boardShape === 'custom_mask' && !session.has_custom_shape_mask && !session.has_vector_outline) return shapeFile.click();
      if (button.dataset.boardShape === 'rounded_rect' && cfg.board_shape !== 'rounded_rect') cfg.hole_preset = 'none';
      edit('board_shape',button.dataset.boardShape,0);
    };
  }
  $('uploadShapeMask').onclick = $('importShapeBtn').onclick = () => {
    if (!session) return toast('请先导入正面图，再选择轮廓图或 Gerber ZIP / GKO 板框。');
    shapeFile.click();
  };
  shapeFile.onchange = () => {
    const file = shapeFile.files[0];
    shapeFile.value = '';
    if (file) void importOutline(file);
  };
  const fileInput = $('fileInput');
  bindCodexPicker();
  for (const btn of $$('[data-images]')) btn.onclick = () => chooseImageMode(btn.dataset.images === 'single');
  $('importBtn').onclick = $('pickEmpty').onclick = () => fileInput.click();
  $('emptyState').onclick = e => { if (!e.target.closest('button')) fileInput.click(); };
let pairImporting = false;
async function importImagePair(files) {
  if (pairImporting || opening || mutationLabel || exporting) return;
  const imgs = [...files].filter(f => f && (f.type.startsWith('image/') || (!f.type && /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name))));
  if (imgs.length < 2) {
    if (imgs.length === 1) return importArtwork(imgs[0], 'top');
    return toast('请选择两张图片（第一张正面、第二张背面）。', true);
  }
  const [front, back] = imgs;
  if (session && !confirmReplace(null, '批量导入正反两张图')) return;
  const fd = new FormData();
  fd.append('front', front, front.name || 'front.png');
  fd.append('back', back, back.name || 'back.png');
  pairImporting = true;
  try {
    const data = await openSession('/api/upload-pair?auto_optimize=true&prepare_lines=false', {method:'POST', body:fd}, 'top');
    if (data) toast('已批量导入正面与背面原图，自动切换为双图模式。');
  } finally {
    pairImporting = false;
  }
}

  const batchFileInput = $('batchFileInput');
  if ($('batchImportBtn') && batchFileInput) {
    $('batchImportBtn').onclick = () => batchFileInput.click();
    batchFileInput.onchange = () => {
      const files = [...batchFileInput.files];
      batchFileInput.value = '';
      if (files.length >= 2) void importImagePair(files);
      else if (files.length === 1) void importArtwork(files[0], 'top');
    };
  }
  fileInput.onchange = () => {
    const files = [...fileInput.files];
    fileInput.value = '';
    if (files.length >= 2) void importImagePair(files);
    else if (files[0]) void importArtwork(files[0],'top');
  };
  $('demoBtn').onclick = $('demoEmpty').onclick = () => {
    if (confirmReplace(null,'加载示例')) return openSession('/api/demo?fine=true&layout=white_relief',{method:'POST'});
  };
  $('autoBtn').onclick = optimizeArtwork;
  $('artpackBtn').onclick = () => exportFile('artpack');
  $('btn-export-epro').onclick = () => exportFile('epro');
  $('gerberBtn').onclick = () => exportFile('gerber');
  for (const btn of $$('[data-preset]')) btn.onclick = () => mutateSession('正在应用预设',
    url => request(url + '/preset/' + btn.dataset.preset,{method:'POST'}));
  for (const btn of $$('[data-craft]')) btn.onclick = () =>
    edit('craft_mode',btn.dataset.craft === 'color' ? 'color_silk_enig' : maskCraft(cfg.surface_finish),0);
  $('enigChoice').onchange = () => chooseFinish($('enigChoice').checked ? 'enig' : 'osp');
  for (const btn of $$('[data-fill-mode]')) btn.onclick = () => chooseFillMode(btn.dataset.fillMode);
  for (const btn of $$('[data-ink-mode]')) btn.onclick = () => edit('color_ink_mode',btn.dataset.inkMode);
  for (const btn of $$('[data-color-line-mode]')) btn.onclick = () => {
    if (!$('colorLineControls').hidden) edit(stageMode + '_color_line_mode',btn.dataset.colorLineMode,0);
  };
  for (const [id,key] of [['colorLineWidth','width_mm'],['colorLineDensity','density']]) {
    $(id).oninput = () => {
      if (!$('colorLineInputs').hidden) edit(stageMode + '_color_line_' + key,Number($(id).value));
    };
  }
  for (const btn of $$('[data-frame-style]')) btn.onclick = () => edit('frame_style',btn.dataset.frameStyle);
  const backFile = $('backFileInput');
  $('uploadBack').onclick = $('importBackTopBtn').onclick = () => {
    if (singleImage()) return;
    if (session) backFile.click();
    else toast('请先导入正面图，再导入背面图');
  };
  $('pickStageBack').onclick = () => {
    if (singleImage()) return;
    if (session?.has_custom_back) edit('back_mode','custom_image',0);
    else backFile.click();
  };
  backFile.onchange = () => {
    const file = backFile.files[0];
    backFile.value = '';
    if (file) void importArtwork(file,'bottom');
  };
  const goldFile = $('goldMaskInput');
  $('editTop').onclick = $('editMirrorSource').onclick = () => changeStage('top');
  $('editBottom').onclick = () => changeStage('bottom');
  if ($('zerogpuExtractBtn')) $('zerogpuExtractBtn').onclick = () => runSelectedProviderExtraction().catch(err => notifyError('高精提线', err));
  if ($('localLineart')) $('localLineart').onclick = () => runSelectedProviderExtraction().catch(err => notifyError('高精提线', err));
  if ($('builtinExtractBtn')) $('builtinExtractBtn').onclick = () => runLineartExtraction('builtin').catch(err => notifyError('内置本地提线', err));

  $('saveLineart').onclick = () => exportFile('lineart');
  $('saveCorrected').onclick = () => exportFile('corrected');
  $('uploadGoldMask').onclick = () => {
    if (stageMode === 'bottom' && singleImage()) return;
    goldFile.dataset.side = stageMode;
    goldFile.click();
  };
  goldFile.onchange = () => {
    const file = goldFile.files[0], side = goldFile.dataset.side;
    goldFile.value = '';
    if (file && confirmReplace(side,'替换线稿')) {
      void mutateSession('正在导入线稿',url => request(url + '/upload-gold-mask?side=' + side,filePost(file)));
    }
  };
  $('clearGoldMask').onclick = () => {
    const side = stageMode;
    if (!confirmReplace(side,'清除线稿')) return;
    return mutateSession('正在清除线稿',url => request(url + '/gold-mask?side=' + side,{method:'DELETE'}));
  };
  $('clearBack').onclick = () => {
    if (!confirmReplace('bottom','清除背面图',true)) return;
    return mutateSession('正在清除背面图',
      url => request(url + '/back-image',{method:'DELETE'}),() => toast('已恢复自动方案 · ' + backDescription()));
  };
  for (const key of ['back_title','back_subtitle','front_label']) {
    const input = $(key);
    input.oncompositionstart = () => { input.dataset.composing = ''; };
    input.oncompositionend = () => { delete input.dataset.composing; edit(key,input.value,400); };
    input.oninput = e => { if (!e.isComposing) edit(key,input.value,400); };
  }
  for (const btn of $$('[data-finish]')) btn.onclick = () => chooseFinish(btn.dataset.finish);
  for (const btn of $$('[data-view]')) btn.onclick = () => changeView(btn.dataset.view);
  $('drcBtn').onclick = () => toggleReport($('drcPopup').hidden);
  const closeReport = () => { toggleReport(false); $('drcBtn').focus(); };
  $('drcClose').onclick = closeReport;
  document.addEventListener('pointerdown',e => {
    if (!$('drcPopup').hidden && !e.target.closest('#drcPopup,#drcBtn')) toggleReport(false);
  });
  document.addEventListener('keydown',event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's' && !event.altKey) {
      event.preventDefault();
      if (!event.repeat && !modalOpen()) void exportFile('project');
      return;
    }
    if (event.key !== 'Escape') return;
    if (!$('drcPopup').hidden) closeReport();
    else if (bridgePasteArmed) {
      bridgePasteArmed = false;
      if ($('bridgePasteHint')) $('bridgePasteHint').hidden = true;
      toast('已取消网页线稿粘贴等待。');
    } else if (regionSelectActive && !modalOpen()) {
      setRegionPickMode(false);
    } else if (pinMode && !modalOpen()) { pinMode = false; syncStatus(); }
  });
  window.addEventListener('beforeunload',event => {
    if (hasUnsavedChanges()) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  window.addEventListener('resize',() => { if (!$('drcPopup').hidden) positionReport(); });
  window.addEventListener('paste',e => {
    if (modalOpen() || e.target.closest?.('input,textarea,[contenteditable]')) return;
    const items = [...(e.clipboardData?.items || [])].filter(item => item.kind === 'file' && item.type.startsWith('image/'));
    if (items.length > 1) {
      e.preventDefault();
      return toast(singleImage() ? '单图模式请只粘贴一张原画。' : '请在正面和背面分别粘贴一张原画。');
    }
    const file = items[0]?.getAsFile();
    if (file) { e.preventDefault(); void importArtwork(file,stageMode === 'bottom' && session ? 'bottom' : 'top'); }
  });
  const hasFiles = e => e.dataTransfer?.types.includes('Files');
  let depth = 0;
  window.addEventListener('dragenter',e => {
    if (hasFiles(e) && !modalOpen()) { e.preventDefault(); depth++; $('dropOverlay').hidden = false; }
  });
  window.addEventListener('dragover',e => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  window.addEventListener('dragleave',() => { depth = Math.max(0,depth-1); if (!depth) $('dropOverlay').hidden = true; });
  window.addEventListener('drop',e => {
    depth = 0; $('dropOverlay').hidden = true;
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (modalOpen()) return;
    if (e.dataTransfer.files.length >= 2) {
      const imgs = [...e.dataTransfer.files].filter(f => f.type.startsWith('image/') || (!f.type && /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name)));
      if (imgs.length >= 2) return void importImagePair(imgs);
      return toast('请拖入两张图片（正面和背面）。', true);
    }
    const file = [...e.dataTransfer.files].find(f => isGerberFile(f) || f.type.startsWith('image/') ||
      (!f.type && /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name)));
    if (!file) return toast('请选择图片或 Gerber ZIP / GKO 板框。',true);
    if (isGerberFile(file)) void importOutline(file);
    else void importArtwork(file,stageMode === 'bottom' && session ? 'bottom' : 'top');
  });
}
function pinCompactActions() {
  const compact = window.matchMedia('(max-width: 850px)');
  function arrangeButtons() {
    if (compact.matches) {
      $('compactActions').append($('generateBoard'),$('editArtwork'),$('editLineart'));
    } else {
      $('generateHint').before($('generateBoard'),$('editArtwork'));
      $('lineartFileActions').before($('editLineart'));
    }
  }
  compact.addEventListener('change',arrangeButtons);
  arrangeButtons();
}

const PROVIDER_SHORT = {modelscope:'魔搭', nvidia_nim:'NVIDIA NIM', zerogpu:'ZeroGPU', gemini:'Gemini', openai_compat:'OpenAI 兼容'};
const PROVIDER_DEFAULTS = {
  modelscope: {model:'Qwen/Qwen-Image-Edit-2511', base:'', link:'https://modelscope.cn/my/myaccesstoken', hint:'粘贴魔搭 Access Token', note:'国内直连免费额度，需绑定已实名阿里云账号。'},
  nvidia_nim: {model:'black-forest-labs/flux.1-kontext-dev', base:'', link:'https://build.nvidia.com/black-forest-labs/flux_1-kontext-dev', hint:'粘贴 NVIDIA API Key（nvapi-…）', note:'同款 FLUX.1-Kontext-Dev，免费约 40 次/分钟。'},
  zerogpu: {model:'black-forest-labs/FLUX.1-Kontext-Dev', base:'', link:'https://huggingface.co/settings/tokens', hint:'可选：粘贴免费 HF Token（留空可匿名试跑）', note:'Token 可选，免费账号每天约 5 分钟。'},
  gemini: {model:'gemini-2.5-flash-image', base:'', link:'https://aistudio.google.com/apikey', hint:'粘贴 Gemini API Key', note:'模型 ID 可改成 gemini-nano-banana-3 等新模型。'},
  openai_compat: {model:'gpt-image-1', base:'https://api.openai.com/v1', link:'https://platform.openai.com/api-keys', hint:'粘贴 OpenAI 或中转站 API Key', note:'调用 Base URL + /images/edits，可填中转站。'},
};
let providerStatus = null;
let bridgePrompt = '';
let bridgePasteArmed = false;
let extractAbortController = null;
let extractTimerId = null;
let extractStartedAt = 0;

function stopExtractTimer() {
  if (extractTimerId) { clearInterval(extractTimerId); extractTimerId = null; }
  const bar = $('extractProgressBar');
  if (bar) bar.hidden = true;
}

function startExtractTimer(label) {
  stopExtractTimer();
  extractStartedAt = Date.now();
  const bar = $('extractProgressBar'), text = $('extractProgressText'), timer = $('extractTimer');
  if (text) text.textContent = label || '正在提取…';
  if (timer) timer.textContent = '0s';
  if (bar) bar.hidden = false;
  extractTimerId = setInterval(() => {
    if (timer) timer.textContent = Math.max(0, Math.floor((Date.now() - extractStartedAt) / 1000)) + 's';
  }, 1000);
}

function showExtractError(message) {
  const box = $('extractErrorBox'), text = $('extractErrorText');
  if (text) text.textContent = message || '提取失败，请检查网络或 API Key 后重试。';
  if (box) box.hidden = false;
}

function hideExtractError() {
  const box = $('extractErrorBox');
  if (box) box.hidden = true;
}

function currentProvider() {
  return $('lineartProvider')?.value || 'zerogpu';
}

function providerInfo(id) {
  return (providerStatus?.providers || []).find(p => p.id === id) || null;
}

function renderProviderFields() {
  const id = currentProvider();
  const info = providerInfo(id);
  const d = PROVIDER_DEFAULTS[id] || PROVIDER_DEFAULTS.zerogpu;
  const input = $('hfTokenInput');
  if (input) {
    input.placeholder = info?.has_key ? '已保存 ' + (info.masked_key || '') + '（留空保持不变）' : (info?.key_hint || d.hint);
    input.value = '';
  }
  const link = $('providerKeyLink');
  if (link) link.href = info?.doc_url || d.link;
  const note = $('providerNote');
  if (note) note.textContent = info?.note || d.note;
  const model = $('providerModel');
  if (model) {
    model.value = info?.model && info.model !== (info.default_model || d.model) ? info.model : '';
    model.placeholder = '默认：' + (info?.default_model || d.model);
  }
  const baseRow = $('providerBaseUrlRow'), base = $('providerBaseUrl');
  if (baseRow) baseRow.hidden = id !== 'openai_compat';
  if (base) {
    base.value = info?.base_url && info.base_url !== (info.default_base_url || d.base) ? info.base_url : '';
    base.placeholder = info?.default_base_url || d.base;
  }
  const badge = $('hfTokenBadge');
  if (badge) {
    if (info?.has_key) {
      badge.textContent = '已保存 ' + (info.masked_key || 'Key');
      badge.classList.add('ok');
    } else {
      badge.textContent = id === 'zerogpu' ? '匿名试跑' : '未填 Key';
      badge.classList.remove('ok');
    }
  }
}

function applyPluginModeUI(pluginMode) {
  const mode = (pluginMode || '').trim().toLowerCase();
  const isPlugin = mode === 'antigravity' || mode === 'codex';
  const isAntigravity = mode === 'antigravity';
  document.documentElement.dataset.pluginMode = mode;

  const details = $('standaloneDetails');
  const title = $('standaloneTitle');
  const codexOpt = $('codexOptional');
  if (details) details.open = !isPlugin;
  if (title) title.textContent = isPlugin ? '✨ 可选：外置 API / 本地提线' : '✨ 独立高精提线';
  if (codexOpt) codexOpt.open = isPlugin;

  // Never hide standalone/local capabilities in plugin mode: users get 100% parity on demand.
  for (const id of ['standaloneBox', 'builtinExtractBtn']) {
    const el = $(id);
    if (el) el.hidden = false;
  }

  if (isAntigravity) {
    const replaceCodex = (el) => {
      if (!el) return;
      for (const node of el.childNodes) {
        if (node.nodeType === Node.TEXT_NODE && node.nodeValue.includes('Codex')) {
          node.nodeValue = node.nodeValue.replace(/Codex/g, 'Antigravity');
        }
      }
    };
    const codexSum = document.querySelector('#codexOptional > summary');
    replaceCodex(codexSum);
    const pick = $('pickCodexSource');
    if (pick) {
      pick.title = '跳过本地提线，选图后只复制请求和本机链接。请粘贴到 Antigravity 继续。';
      replaceCodex(pick);
    }
    const hint = $('codexHint');
    if (hint && hint.textContent.includes('Codex')) {
      hint.textContent = hint.textContent.replace(/Codex/g, 'Antigravity');
    }
    replaceCodex($('copyCodexRequest'));
    const dlgP = document.querySelector('#codexCopyDialog p');
    if (dlgP && dlgP.textContent.includes('Codex')) {
      dlgP.textContent = dlgP.textContent.replace(/Codex/g, 'Antigravity');
    }
    const reqTxt = $('codexRequestText');
    if (reqTxt) reqTxt.setAttribute('aria-label', 'Antigravity 精绘请求和本机链接');
  }
}

function applyEngineUI(data) {
  if (data && typeof data.plugin_mode === 'string') {
    applyPluginModeUI(data.plugin_mode);
  }
  if (data && Array.isArray(data.providers)) {
    providerStatus = data;
    if (data.bridge_prompt) bridgePrompt = data.bridge_prompt;
    const sel = $('lineartProvider');
    if (sel && data.provider && [...sel.options].some(o => o.value === data.provider)) sel.value = data.provider;
  }
  renderProviderFields();
}

async function refreshStandaloneStatus() {
  try {
    const res = await request('/api/standalone-lineart/status',{cache:'no-store'});
    applyEngineUI(await res.json());
  } catch {
    const badge = $('hfTokenBadge');
    if (badge) badge.textContent = '状态未知';
  }
}

function providerPayload(includeKey, includeEmptyAdvanced = false) {
  const id = currentProvider();
  const body = {provider: id};
  const key = $('hfTokenInput')?.value.trim();
  if (includeKey && key) body.api_key = key;
  const model = ($('providerModel')?.value ?? '').trim();
  if (includeEmptyAdvanced || model) body.model = model;
  const base = ($('providerBaseUrl')?.value ?? '').trim();
  if (id === 'openai_compat' && (includeEmptyAdvanced || base)) body.base_url = base;
  return body;
}

async function saveProviderConfig(extra = {}, includeEmptyAdvanced = false) {
  const res = await request('/api/standalone-lineart/config', jsonPost({...providerPayload(true, includeEmptyAdvanced), ...extra}));
  const data = await res.json();
  applyEngineUI(data);
  return data;
}

async function runLineartExtraction(engineParam, requestBody) {
  if (!session) return toast('请先导入原图再提取线稿。', true);
  if (extractAbortController) return;
  const dualBoth = Boolean(session?.has_custom_back && !singleImage() && usingBackImage());
  const side = stageMode === '3d' ? 'top' : stageMode;
  if (!dualBoth && side === 'bottom' && !usingBackImage()) return $('pickStageBack').click();
  if (dualBoth) {
    if (!confirmReplace('top', '重新提线') || !confirmReplace('bottom', '重新提线')) return;
  } else if (!confirmReplace(side, '重新提线')) {
    return;
  }
  hideExtractError();
  const cloud = Boolean(requestBody);
  const engQ = engineParam && !cloud ? '&engine=' + encodeURIComponent(engineParam) : '';
  const engLabel = engineParam === 'builtin' ? '内置本地' : cloud ? (PROVIDER_SHORT[requestBody.provider] || '高精') + ' 高精' : 'ZeroGPU 高精';
  const targetSide = dualBoth ? 'both' : (side === 'bottom' ? 'bottom' : 'top');
  const controller = new AbortController();
  extractAbortController = controller;
  startExtractTimer(dualBoth ? '正在双面提线 · ' + engLabel : '正在提取' + (side === 'bottom' ? '背面' : '正面') + ' · ' + engLabel);
  syncLineart();
  try {
    const res = cloud
      ? await request(sessionUrl() + '/extract-standalone-lineart', {
          ...jsonPost({...requestBody, side: targetSide}),
          signal: controller.signal,
        })
      : await request(sessionUrl() + '/local-lineart?side=' + targetSide + engQ, {
          method: 'POST',
          signal: controller.signal,
        });
    const data = await res.json();
    if (!controller.signal.aborted) {
      applySessionUpdate(data, () => toast(dualBoth ? '已完成正反双面' + engLabel + '提线！' : '已提取' + (side === 'bottom' ? '背面' : '正面') + engLabel + '线稿并完成 1:1 边缘贴合。'));
    }
  } catch (err) {
    if (err.name === 'AbortError') {
      toast('已取消本次提线。');
    } else {
      const msg = err instanceof TypeError ? '无法连接本地服务，请确认 GoldTrace 正在运行。' : (err.message || '未知错误');
      showExtractError(msg);
      toast('提线失败：' + msg, true);
    }
  } finally {
    if (extractAbortController === controller) {
      extractAbortController = null;
      stopExtractTimer();
      syncLineart();
      syncStatus();
    }
  }
}

async function runSelectedProviderExtraction() {
  const body = providerPayload(true);
  const info = providerInfo(body.provider);
  if (info?.needs_key && !info.has_key && !body.api_key) {
    toast('请先在上方填写并保存 ' + (PROVIDER_SHORT[body.provider] || '') + ' 的 API Key，或改用网页会员直连 / 内置本地提线。', true);
    $('hfTokenInput')?.focus();
    return;
  }
  try { await saveProviderConfig(); } catch { /* extraction still sends the typed values */ }
  return runLineartExtraction(body.provider, body);
}

function bridgeSide() {
  return stageMode === 'bottom' ? 'bottom' : 'top';
}

async function importBridgeLineart(file) {
  if (!file) return;
  if (!session) return toast('请先导入原图，再粘贴网页生成的线稿。', true);
  const side = bridgeSide();
  if (side === 'bottom' && !usingBackImage()) return toast('背面当前没有独立背面图，请先切换到正面或导入背面图。', true);
  if (!confirmReplace(side, '替换线稿')) return;
  bridgePasteArmed = false;
  if ($('bridgePasteHint')) $('bridgePasteHint').hidden = true;
  const face = side === 'bottom' ? '背面' : '正面';
  return mutateSession('正在贴合网页线稿到' + face + '…', url => {
    const body = new FormData();
    body.append('file', file, file.name || 'web-lineart.png');
    body.append('side', side);
    body.append('apply_comb8', 'true');
    return request(url + '/import-external-lineart?side=' + side + '&apply_comb8=true', {method:'POST', body});
  }, () => toast('已导入网页线稿，并自动贴合到' + face + '原图。'));
}

async function copyBridgePrompt() {
  const text = bridgePrompt || 'Convert this image into clean pure black-and-white line art on a pure white background, keeping the composition 1:1.';
  try {
    await navigator.clipboard.writeText(text);
    toast('已复制提线提示词，把它和原图一起发给 Gemini / ChatGPT 网页版。');
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text; document.body.append(ta); ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    toast(ok ? '已复制提线提示词。' : '复制失败，请手动复制提示词。', !ok);
  }
}

async function bindStandaloneToken() {
  const saveBtn = $('hfTokenSave'), clearBtn = $('hfTokenClear'), input = $('hfTokenInput'), sel = $('lineartProvider');
  const advSave = $('providerAdvSave'), modelIn = $('providerModel'), baseIn = $('providerBaseUrl');
  if (sel) sel.onchange = async () => {
    renderProviderFields();
    try { await saveProviderConfig({}, false); } catch (err) { notifyError('切换引擎', err); }
  };
  if (saveBtn && input) {
    saveBtn.onclick = async () => {
      saveBtn.disabled = true;
      try {
        const typed = input.value.trim();
        await saveProviderConfig({}, true);
        const info = providerInfo(currentProvider());
        toast(typed ? '已保存本机 ' + (PROVIDER_SHORT[currentProvider()] || '') + ' 设置（' + (info?.masked_key || '') + '）。' : '已保存当前引擎设置。');
      } catch (err) {
        notifyError('保存设置', err);
      } finally {
        saveBtn.disabled = false;
      }
    };
    input.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); saveBtn.click(); } };
  }
  if (clearBtn) {
    clearBtn.onclick = async () => {
      const id = currentProvider();
      clearBtn.disabled = true;
      try {
        await saveProviderConfig({clear_key: true}, false);
        toast('已清除 ' + (PROVIDER_SHORT[id] || '') + ' 已保存的 Key。');
      } catch (err) {
        notifyError('清除 Key', err);
      } finally {
        clearBtn.disabled = false;
      }
    };
  }
  const saveAdvanced = async () => {
    if (advSave) advSave.disabled = true;
    try {
      await saveProviderConfig({}, true);
      toast('已保存高级设置（留空已恢复默认值）。');
    } catch (err) {
      notifyError('保存高级设置', err);
    } finally {
      if (advSave) advSave.disabled = false;
    }
  };
  if (advSave) advSave.onclick = () => void saveAdvanced();
  for (const el of [modelIn, baseIn]) {
    if (!el) continue;
    el.onchange = () => void saveAdvanced();
    el.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); void saveAdvanced(); } };
  }
  if ($('extractCancelBtn')) $('extractCancelBtn').onclick = () => {
    extractAbortController?.abort();
  };
  if ($('extractFallbackLocal')) $('extractFallbackLocal').onclick = () => {
    hideExtractError();
    void runLineartExtraction('builtin', null);
  };
  if ($('extractCopyError')) $('extractCopyError').onclick = async () => {
    const txt = $('extractErrorText')?.textContent || '';
    if (!txt) return;
    try { await navigator.clipboard.writeText(txt); toast('已复制错误信息。'); }
    catch { toast('复制失败，请手动选中复制。', true); }
  };
  if ($('extractCloseError')) $('extractCloseError').onclick = hideExtractError;
  if ($('copyBridgePrompt')) $('copyBridgePrompt').onclick = () => void copyBridgePrompt();
  const pasteBtn = $('pasteBridgeLineart'), fileInput = $('bridgeFileInput');
  if (pasteBtn && fileInput) {
    pasteBtn.onclick = async () => {
      if (!session) return toast('请先导入原图，再粘贴网页生成的线稿。', true);
      if (bridgePasteArmed) {
        bridgePasteArmed = false;
        if ($('bridgePasteHint')) $('bridgePasteHint').hidden = true;
        fileInput.click();
        return;
      }
      // Try reading an image straight from the clipboard (needs permission); otherwise arm Ctrl+V.
      try {
        if (navigator.clipboard?.read) {
          const items = await navigator.clipboard.read();
          for (const item of items) {
            const type = item.types.find(t => t.startsWith('image/'));
            if (type) {
              const blob = await item.getType(type);
              return void importBridgeLineart(new File([blob], 'clipboard.' + (type.split('/')[1] || 'png'), {type}));
            }
          }
        }
      } catch { /* permission denied: fall back to Ctrl+V or file picker */ }
      bridgePasteArmed = true;
      if ($('bridgePasteHint')) $('bridgePasteHint').hidden = false;
      pasteBtn.focus();
      toast('请按 Ctrl+V 粘贴网页生成的线稿；再点一次此按钮可选择文件。');
    };
    pasteBtn.onpaste = e => {
      const file = [...(e.clipboardData?.items || [])].find(i => i.kind === 'file' && i.type.startsWith('image/'))?.getAsFile();
      if (file) { e.preventDefault(); e.stopPropagation(); void importBridgeLineart(file); }
    };
    fileInput.onchange = () => {
      const file = fileInput.files[0];
      fileInput.value = '';
      if (file) void importBridgeLineart(file);
    };
  }
  window.addEventListener('paste', e => {
    if (!bridgePasteArmed) return;
    const file = [...(e.clipboardData?.items || [])].find(i => i.kind === 'file' && i.type.startsWith('image/'))?.getAsFile();
    if (!file) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    void importBridgeLineart(file);
  }, true);
  await refreshStandaloneStatus();
}


let regionSelectActive = false;
let regionSelectMode = 'enclosed';
let regionTool = 'pick'; // 'pick' | 'brush_add' | 'brush_erase'
let regionBrushStroke = null;
let regionOverlayBitmap = null;
let regionOverlaySide = null;
let regionOverlayController = null;
let hotReloadTimer = null;

function setRegionOverlay(bitmap, side) {
  if (regionOverlayBitmap && regionOverlayBitmap !== bitmap) {
    try { regionOverlayBitmap.close(); } catch { /* already closed */ }
  }
  regionOverlayBitmap = bitmap || null;
  regionOverlaySide = bitmap ? side : null;
  scheduleDraw();
}

function setRegionPickMode(active) {
  const blocked = stageMode === '3d' || (stageMode === 'bottom' && mirroredBack());
  regionSelectActive = Boolean(active) && !blocked;
  if (regionSelectActive && pinMode) {
    pinMode = false;
    cancelPin();
    syncPinControls(controlsLocked());
  }
  const btn = $('regionSelectToggle');
  if (btn) {
    btn.disabled = !session || blocked;
    btn.classList.toggle('active', regionSelectActive);
    btn.setAttribute('aria-pressed', String(regionSelectActive));
    btn.textContent = regionSelectActive ? '点选模式已开启（点击关闭）' : '开启画布点选区域';
  }
  canvas.classList.toggle('region-pick-mode', regionSelectActive);
  canvas.classList.toggle('region-brush-mode', regionSelectActive && (regionTool === 'brush_add' || regionTool === 'brush_erase'));
}

async function refreshRegionOverlay(side) {
  regionOverlayController?.abort();
  if (!session) { setRegionOverlay(null, null); return; }
  const sid = session.session_id;
  const ctrl = new AbortController();
  regionOverlayController = ctrl;
  try {
    const res = await fetch('/api/session/' + encodeURIComponent(sid) + '/region-selection.png?side=' + side + '&t=' + Date.now(), {
      cache: 'no-store',
      signal: ctrl.signal,
    });
    if (ctrl.signal.aborted || session?.session_id !== sid) return;
    if (!res.ok) {
      setRegionOverlay(null, null);
    } else {
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      if (ctrl.signal.aborted || session?.session_id !== sid) {
        bmp.close();
        return;
      }
      setRegionOverlay(bmp, side);
    }
  } catch (err) {
    if (err.name !== 'AbortError') setRegionOverlay(null, null);
  } finally {
    if (regionOverlayController === ctrl) regionOverlayController = null;
  }
}

function updateSelectionBar(info) {
  const bar = $('regionActiveBar');
  if (!bar) return;
  const has = Boolean(info?.has_selection);
  bar.hidden = !has;
  if (has) {
    const pct = info.area_pct != null ? ' (' + info.area_pct + '%)' : '';
    $('regionSelStats').textContent = '已选 ' + (info.pixels || 0).toLocaleString() + ' px' + pct;
  }
  const undoBtn = $('regionSelUndo');
  if (undoBtn) undoBtn.disabled = !info?.can_undo;
}


function startRegionBrush(event) {
  if (!session || stageMode === '3d') return;
  const pt = localPoint(event), r = boardRect();
  const norm = canvasPointToArtworkNorm(pt, r, stageMode);
  if (!norm) return;
  canvas.setPointerCapture(event.pointerId);
  const side = stageMode;
  const mode = regionTool === 'brush_erase' ? 'erase' : 'add';
  const radius_px = Number($('regionBrushSize')?.value || 18);
  const points = [[norm.nx, norm.ny]];
  regionBrushStroke = {id: event.pointerId, side, mode, radius_px, points};
  scheduleDraw();

  const cleanup = () => {
    canvas.removeEventListener('pointermove', onMove);
    canvas.removeEventListener('pointerup', onUp);
    canvas.removeEventListener('pointercancel', onCancel);
    canvas.removeEventListener('lostpointercapture', onCancel);
  };
  const onMove = ev => {
    if (!regionBrushStroke || ev.pointerId !== regionBrushStroke.id) return;
    const p = localPoint(ev), br = boardRect();
    const ar = artworkRect(br, side);
    let u = Math.max(0, Math.min(1, (p.x - ar.x) / Math.max(1, ar.w)));
    let v = Math.max(0, Math.min(1, (p.y - ar.y) / Math.max(1, ar.h)));
    const x = ar.rot === 90 ? v : u;
    const y = ar.rot === 90 ? 1 - u : v;
    const last = points[points.length - 1];
    if (Math.hypot(x - last[0], y - last[1]) > 0.002) {
      points.push([x, y]);
      scheduleDraw();
    }
  };
  const onCancel = ev => {
    if (!regionBrushStroke || ev.pointerId !== regionBrushStroke.id) return;
    cleanup();
    regionBrushStroke = null;
    scheduleDraw();
  };
  const onUp = async ev => {
    if (!regionBrushStroke || ev.pointerId !== regionBrushStroke.id) return;
    cleanup();
    const stroke = regionBrushStroke;
    regionBrushStroke = null;
    scheduleDraw();
    try {
      const res = await request('/api/session/' + encodeURIComponent(session.session_id) + '/region-selection/brush', jsonPost({
        side: stroke.side, mode: stroke.mode, radius_px: stroke.radius_px, points: stroke.points,
      }));
      const data = await res.json();
      updateSelectionBar(data);
      await refreshRegionOverlay(stroke.side);
    } catch (err) {
      notifyError('画笔微调选区', err);
    }
  };
  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onCancel);
  canvas.addEventListener('lostpointercapture', onCancel);
}

async function handleRegionCanvasClick(event) {
  if (!session || stageMode === '3d') return;
  const side = stageMode;
  const pt = localPoint(event), r = boardRect();
  const norm = canvasPointToArtworkNorm(pt, r, side);
  if (!norm) return;
  const op = event.shiftKey ? 'add' : event.altKey ? 'subtract' : 'replace';
  const tolerance = Number($('regionTol')?.value || 22);
  const global_similar = Boolean($('regionGlobalSimilar')?.checked);
  try {
    const res = await request('/api/session/' + encodeURIComponent(session.session_id) + '/region-select', jsonPost({
      side, nx: norm.nx, ny: norm.ny, mode: regionSelectMode, tolerance, op, global_similar,
    }));
    const data = await res.json();
    updateSelectionBar(data);
    await refreshRegionOverlay(side);
  } catch (err) {
    notifyError('区域点选', err);
  }
}

function renderRegionLayerList() {
  const list = $('regionLayerList');
  if (!list) return;
  const side = stageMode === 'bottom' ? 'bottom' : 'top';
  const sideTag = $('regionSideTag');
  if (sideTag) sideTag.textContent = side === 'bottom' ? '背面' : '正面';
  const items = session ? (session[side + '_region_overrides'] || []) : [];
  list.innerHTML = '';
  for (const ov of items) {
    const row = document.createElement('div');
    row.className = 'region-layer-item' + (ov.enabled ? '' : ' disabled');
    const top = document.createElement('div');
    top.className = 'region-layer-top';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = Boolean(ov.enabled);
    cb.title = '启用/停用该区域工艺';
    cb.setAttribute('aria-label', '启用区域 ' + ov.name);
    cb.onchange = () => void patchRegionLayer(side, ov.id, {enabled: cb.checked});
    const nameIn = document.createElement('input');
    nameIn.type = 'text';
    nameIn.className = 'region-layer-name';
    nameIn.value = ov.name;
    nameIn.setAttribute('aria-label', '区域名称');
    nameIn.onchange = () => {
      const val = nameIn.value.trim();
      if (val && val !== ov.name) void patchRegionLayer(side, ov.id, {name: val});
    };
    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'region-del-btn';
    delBtn.textContent = '×';
    delBtn.title = '删除区域图层';
    delBtn.setAttribute('aria-label', '删除区域 ' + ov.name);
    delBtn.onclick = () => void deleteRegionLayer(side, ov.id);
    top.append(cb, nameIn, delBtn);

    const bot = document.createElement('div');
    bot.className = 'region-layer-bottom';
    const meta = document.createElement('span');
    meta.textContent = ov.area_pct + '% (' + ov.pixels.toLocaleString() + ' px)';
    const sel = document.createElement('select');
    sel.setAttribute('aria-label', '区域工艺 ' + ov.name);
    for (const [val, label] of [['solid_gold','整体沉金'],['line_only','仅留金线'],['suppress','屏蔽沉金']]) {
      const opt = document.createElement('option');
      opt.value = val; opt.textContent = label;
      if (ov.action === val) opt.selected = true;
      sel.append(opt);
    }
    sel.onchange = () => void patchRegionLayer(side, ov.id, {action: sel.value});
    bot.append(meta, sel);
    row.append(top, bot);
    list.append(row);
  }
}

async function patchRegionLayer(side, regionId, patch) {
  return mutateSession('正在更新区域工艺', url => request(url + '/regions/' + encodeURIComponent(regionId), {
    method: 'PATCH',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({side, ...patch}),
  }));
}

async function deleteRegionLayer(side, regionId) {
  return mutateSession('正在删除区域图层', url => request(url + '/regions/' + encodeURIComponent(regionId) + '?side=' + side, {
    method: 'DELETE',
  }), () => toast('已删除区域图层。'));
}

function syncRegionAndPolishUI() {
  const is3d = stageMode === '3d';
  const side = stageMode === 'bottom' ? 'bottom' : 'top';
  const mirror = side === 'bottom' && mirroredBack();
  const blocked = !session || is3d || mirror;
  const activeCraft = side === 'bottom' ? backCraft() : cfg.craft_mode;
  const hasMask = Boolean(session?.['has_' + side + '_gold_mask']) && !mirror;
  const polishDisabled = blocked || !hasMask || printOnly(activeCraft);

  const toggleBtn = $('regionSelectToggle');
  if (toggleBtn) toggleBtn.disabled = blocked;
  if (blocked && regionSelectActive) setRegionPickMode(false);

  const bSize = $('regionBrushSize');
  if (bSize) rangeFill(bSize);
  const tol = $('regionTol');
  if (tol) rangeFill(tol);

  const sp = $('speckleCleanup'), spVal = $('speckleVal');
  if (sp && spVal) {
    const v = Number(cfg.speckle_cleanup_px || 0);
    sp.value = String(v);
    sp.disabled = polishDisabled;
    spVal.textContent = v + ' px';
    rangeFill(sp);
  }
  const sm = $('edgeSmooth'), smVal = $('edgeSmoothVal');
  if (sm && smVal) {
    const v = Number(cfg.edge_smooth || 0);
    sm.value = String(v);
    sm.disabled = polishDisabled;
    smVal.textContent = String(v);
    rangeFill(sm);
  }
  const openExt = $('openExternalLineart'), ht = $('hotReloadToggle');
  if (openExt) openExt.disabled = blocked || !hasMask;
  if (ht) ht.disabled = blocked || !hasMask;
  const hp = $('hotReloadPath');
  if (hp) {
    const p = session?.[side + '_hotreload_path'];
    hp.hidden = !p;
    if (p) hp.textContent = '监听文件: ' + p;
  }
  renderRegionLayerList();
}

function startHotReloadPoll() {
  stopHotReloadPoll();
  const schedule = () => {
    if (!$('hotReloadToggle')?.checked) return;
    hotReloadTimer = setTimeout(async () => {
      hotReloadTimer = null;
      if (!$('hotReloadToggle')?.checked) return;
      if (session && stageMode !== '3d' && !opening && !mutationLabel && !dirty && !writeTask && !exporting) {
        const side = stageMode === 'bottom' ? 'bottom' : 'top';
        const sid = session.session_id;
        try {
          const res = await request('/api/session/' + encodeURIComponent(sid) + '/lineart-watch?side=' + side, {cache:'no-store'});
          const data = await res.json();
          if (data.changed && data.session && session?.session_id === sid) {
            applySessionUpdate(data.session, () => toast('检测到外部画图保存，已自动热重载线稿！'));
          }
        } catch {
          // Ignore transient poll errors while editing
        }
      }
      schedule();
    }, 1200);
  };
  schedule();
}

function stopHotReloadPoll() {
  if (hotReloadTimer) { clearTimeout(hotReloadTimer); hotReloadTimer = null; }
}

function syncMonoShadingUI() {
  const mode = cfg.mono_shading_mode || 'none';
  const activeCraft = stageMode === 'bottom' ? backCraft() : cfg.craft_mode;
  const isColor = activeCraft === 'color_silk_enig';
  const note = $('monoShadingDisabledNote');
  if (note) note.hidden = !isColor;
  for (const b of $$('#monoShadingModes [data-mono-shading]')) {
    pressed(b, b.dataset.monoShading === mode);
    b.disabled = !session || isColor;
  }
  const sEl = $('monoShadingStrength'), sVal = $('monoShadingStrengthVal');
  if (sEl) {
    sEl.value = String(cfg.mono_shading_strength ?? 55);
    sEl.disabled = !session || isColor;
    rangeFill(sEl);
  }
  if (sVal) sVal.textContent = String(cfg.mono_shading_strength ?? 55);
  const skinEl = $('monoProtectSkin');
  if (skinEl) {
    skinEl.checked = cfg.mono_protect_skin !== false;
    skinEl.disabled = !session || isColor;
  }
  const card = $('monoShadingCard');
  if (card) card.classList.toggle('active-nonuv', !isColor);
}

function bindRegionAndPolish() {
  const syncRegionSubopts = () => {
    const isBrush = regionTool === 'brush_add' || regionTool === 'brush_erase';
    if ($('regionBrushOpts')) $('regionBrushOpts').hidden = !isBrush;
    if ($('regionModeRow')) $('regionModeRow').hidden = isBrush;
    // Keep color tolerance visible for both 'enclosed' and 'subject'; hide in brush mode.
    if ($('regionSubjectOpts')) $('regionSubjectOpts').hidden = isBrush;
    if ($('regionGlobalRow')) $('regionGlobalRow').hidden = isBrush || regionSelectMode !== 'subject';
  };
  for (const b of $$('#regionToolRow [data-region-tool]')) {
    b.onclick = () => {
      regionTool = b.dataset.regionTool || 'pick';
      for (const x of $$('#regionToolRow [data-region-tool]')) pressed(x, x === b);
      const isBrush = regionTool === 'brush_add' || regionTool === 'brush_erase';
      syncRegionSubopts();
      if (isBrush && !regionSelectActive) setRegionPickMode(true);
      canvas.classList.toggle('region-brush-mode', regionSelectActive && isBrush);
      const hint = $('regionSelectHint');
      if (hint) {
        hint.textContent = regionTool === 'brush_add'
          ? '在画布上按住左键涂抹加选区域。'
          : regionTool === 'brush_erase'
          ? '在画布上按住左键擦除多余选区。'
          : '点击画布选区（线稿+色差双围栏防漏色）；Shift+点加选，Alt+点减选。';
      }
    };
  }
  const bSize = $('regionBrushSize');
  if (bSize) {
    bSize.oninput = () => {
      if ($('regionBrushVal')) $('regionBrushVal').textContent = bSize.value + ' px';
      rangeFill(bSize);
    };
  }
  if ($('switchToMonoCraftBtn')) {
    $('switchToMonoCraftBtn').onclick = () => {
      if (!session) return;
      const targetCraft = maskCraft(cfg.surface_finish);
      if (stageMode === 'bottom' && !singleImage()) edit('back_craft_mode', targetCraft, 0);
      else edit('craft_mode', targetCraft, 0);
    };
  }
  for (const b of $$('#monoShadingModes [data-mono-shading]')) {
    b.onclick = () => {
      const m = b.dataset.monoShading || 'none';
      for (const x of $$('#monoShadingModes [data-mono-shading]')) pressed(x, x === b);
      edit('mono_shading_mode', m, 0);
    };
  }
  const msStr = $('monoShadingStrength');
  if (msStr) {
    msStr.oninput = () => {
      if ($('monoShadingStrengthVal')) $('monoShadingStrengthVal').textContent = msStr.value;
      rangeFill(msStr);
      edit('mono_shading_strength', Number(msStr.value), 180);
    };
  }
  const msSkin = $('monoProtectSkin');
  if (msSkin) {
    msSkin.onchange = () => edit('mono_protect_skin', Boolean(msSkin.checked), 0);
  }

  const toggleBtn = $('regionSelectToggle');
  if (toggleBtn) toggleBtn.onclick = () => {
    if (!session) return toast('请先导入原图。', true);
    setRegionPickMode(!regionSelectActive);
  };
  for (const btn of $$('[data-region-mode]')) {
    btn.onclick = () => {
      regionSelectMode = btn.dataset.regionMode;
      for (const b of $$('[data-region-mode]')) pressed(b, b.dataset.regionMode === regionSelectMode);
      syncRegionSubopts();
    };
  }
  const tol = $('regionTol'), tolVal = $('regionTolVal');
  if (tol && tolVal) tol.oninput = () => {
    tolVal.textContent = tol.value;
    rangeFill(tol);
  };
  syncRegionSubopts();

  const undoBtn = $('regionSelUndo');
  if (undoBtn) undoBtn.onclick = async () => {
    if (!session) return;
    const side = stageMode === 'bottom' ? 'bottom' : 'top';
    try {
      const res = await request('/api/session/' + encodeURIComponent(session.session_id) + '/region-selection/undo?side=' + side, {method:'POST'});
      const data = await res.json();
      updateSelectionBar(data);
      await refreshRegionOverlay(side);
    } catch (err) {
      notifyError('撤销选区', err);
    }
  };
  const clearBtn = $('regionSelClear');
  if (clearBtn) clearBtn.onclick = async () => {
    if (!session) return;
    const side = stageMode === 'bottom' ? 'bottom' : 'top';
    try {
      await request('/api/session/' + encodeURIComponent(session.session_id) + '/region-selection?side=' + side, {method:'DELETE'});
      updateSelectionBar({has_selection:false, pixels:0, can_undo:false});
      setRegionOverlay(null, null);
    } catch (err) {
      notifyError('清除选区', err);
    }
  };
  for (const btn of $$('.region-apply')) {
    btn.onclick = async () => {
      if (!session) return;
      const side = stageMode === 'bottom' ? 'bottom' : 'top';
      const action = btn.dataset.regionAction;
      await mutateSession('正在应用区域工艺', url => request(url + '/regions', jsonPost({side, action})), () => {
        updateSelectionBar({has_selection:false, pixels:0, can_undo:false});
        setRegionOverlay(null, null);
        toast('已创建区域工艺图层并更新预览。');
      });
    };
  }

  const sp = $('speckleCleanup'), spVal = $('speckleVal');
  if (sp && spVal) {
    sp.oninput = () => {
      const v = Number(sp.value);
      spVal.textContent = v + ' px';
      rangeFill(sp);
      edit('speckle_cleanup_px', v, 260);
    };
  }
  const sm = $('edgeSmooth'), smVal = $('edgeSmoothVal');
  if (sm && smVal) {
    sm.oninput = () => {
      const v = Number(sm.value);
      smVal.textContent = String(v);
      rangeFill(sm);
      edit('edge_smooth', v, 260);
    };
  }

  const openExt = $('openExternalLineart');
  if (openExt) {
    openExt.onclick = async () => {
      if (!session) return toast('请先导入原图并提取线稿。', true);
      const side = stageMode === 'bottom' ? 'bottom' : 'top';
      try {
        const res = await request('/api/session/' + session.session_id + '/open-lineart?side=' + side + '&launch=true', {method:'POST'});
        const data = await res.json();
        const hp = $('hotReloadPath');
        if (hp) { hp.hidden = false; hp.textContent = '监听文件: ' + data.path; }
        const ht = $('hotReloadToggle');
        if (ht) { ht.checked = true; startHotReloadPoll(); }
        toast(data.launched ? '已用外部画图软件打开线稿，Ctrl+S 保存后自动刷新！' : '已导出线稿到 ' + data.path + '，保存后自动刷新。');
      } catch (err) {
        notifyError('打开外部线稿', err);
      }
    };
  }
  const ht = $('hotReloadToggle');
  if (ht) {
    ht.onchange = () => {
      if (ht.checked) startHotReloadPoll();
      else stopHotReloadPoll();
    };
  }
}

function init() {
  buildInspector();
  pinCompactActions();
  cfg = {...defaults};
  syncInspector();
  mountIcons();
  drawSample();
  bindViewport();
  bindActions();
  bindInkCheck();
  void bindStandaloneToken();
  bindRegionAndPolish();
  rangeFill($('lightAngle'));
  syncStatus();
  scheduleDraw();
  const params = new URLSearchParams(location.search);
  const sid = params.get('session');
  // Older bookmarks can still open the bundled examples directly.
  const demoLayouts = ['white_relief','auto_silhouette','open_frame','portrait_frame','chamfer_card','work_badge'];
  const initialMode = ['bottom', '3d'].includes(params.get('view')) ? params.get('view') : 'top';
  if (sid) {
    void openSession('/api/session/' + encodeURIComponent(sid),{method:'GET',cache:'no-store'},initialMode,null,params.get('proof'));
  } else if (params.has('example')) {
    const query = new URLSearchParams({example: params.get('example')});
    if (params.get('craft') === 'mask_silk_enig') query.set('craft', 'mask_silk_enig');
    void openSession('/api/demo?' + query,{method:'POST'},initialMode,null,params.get('proof'));
  } else if (demoLayouts.includes(params.get('layout'))) {
    void openSession('/api/demo?layout=' + params.get('layout'),{method:'POST'},initialMode);
  } else if (params.get('sample') === '1') {
    const craft = params.get('craft');
    const suffix = ['mask_silk_enig','mask_silk_only'].includes(craft) ? '&craft=' + craft : '';
    void openSession('/api/demo?fine=true' + suffix,{method:'POST'});
  } else {
    Promise.all([request('/api/presets').then(r => r.json()),checkStudioVersion()]).then(([data]) => {
      if (!session && !opening) { cfg = {...defaults,...data.default_config}; syncInspector(); }
    }).catch(err => notifyError('读取默认工艺',err));
  }
}
init();
