import * as THREE from 'three';
import {SparkRenderer, SplatMesh} from './vendor/spark/spark.module.js';
import {PlaybackClock} from './playback.js';
import {SceneView} from './scene-view.js?v=10';
import {DepthFilter} from './depth-filter.js?v=11';

const $ = id => document.getElementById(id);
let lang = 'en', cap = {}, busy = false, jobState = '', jobError = '';
let queuePosition = null, tasksAhead = null;
let jobStages = [];
let sceneReady = false, presentedFrame = -1, frameKinds = [], originalFrameFor = [];
let gsLoading = null, progressPending = false;
let selectedFiles = [], objectUrls = [], gpuSnapshot = null, connected = false, loadedDynamic = null;
const t = (en, zh) => lang === 'en' ? en : zh;
for (const select of document.querySelectorAll('.precision')) {
  select.innerHTML = '<option selected value="0.001" data-en="High" data-zh="精细"></option><option value="0.002" data-en="Medium" data-zh="适中"></option><option value="0.004" data-en="Coarse" data-zh="粗糙"></option>';
}
function queueMessage() {
  if (!Number.isInteger(queuePosition) || queuePosition < 1) return t('Queued · waiting for the model', '正在排队 · 等待模型推理');
  const ahead = Number.isInteger(tasksAhead) ? tasksAhead : 0;
  return t(
    `Queued · #${queuePosition} in the waiting queue\n${ahead} task${ahead === 1 ? '' : 's'} ahead (including the running task)`,
    `正在排队 · 等待队列第 ${queuePosition} 位\n前方还有 ${ahead} 个任务（含正在执行的任务）`
  );
}
function applyJobStatus(job) {
  jobState = job.status;
  jobStages = job.stages ?? [];
  queuePosition = job.queue_position ?? null;
  tasksAhead = job.tasks_ahead ?? null;
  updateStatus();
}
function updateStatus() {
  const badge = $('model-state');
  badge.className = 'badge' + (connected && cap.ready ? ' ready' : cap.error || !connected ? ' error' : '');
  badge.textContent = !connected ? t('Connecting…', '连接服务中…') : cap.ready ? t('Model ready', '模型已就绪') : cap.error ? t('Model unavailable', '模型不可用') : t('Loading model', '模型加载中');
  $('run').disabled = !connected || !cap.ready || busy;
  controls();
  $('status').className = 'status' + (jobError || cap.error ? ' error' : busy ? ' busy' : '');
  $('stage-log').hidden = jobStages.length === 0;
  $('stage-entries').replaceChildren(...jobStages.map(stage => {
    const entry = document.createElement('li');
    const time = new Date(stage.at * 1000).toLocaleTimeString(lang, {hour12:false});
    entry.textContent = `${time} · ${stage[lang]}`;
    return entry;
  }));
  const runningStage = jobStages[jobStages.length - 1]?.[lang] || t('Waiting for the first reconstruction stage…', '正在等待首个重建阶段…');
  $('status').textContent = jobError || cap.error || ({uploading:t('Uploading media…', '正在上传素材…'), queued:queueMessage(), running:runningStage, viewing:t('Preparing the 3D viewer…', '正在加载三维场景…'), done:t('Scene ready. Drag to explore.', '场景已就绪，拖动即可探索。')}[jobState]) || (cap.ready ? t('Ready when you are.', '已就绪，等待上传素材。') : t('Waiting for the inference service…', '正在等待推理服务…'));
  $('run-label').textContent = !busy ? t('Reconstruct scene', '开始重建场景') : jobState === 'queued' ? t('Queued…', '正在排队…') : jobState === 'uploading' ? t('Uploading…', '正在上传…') : t('Reconstructing…', '正在重建…');
}
function controls() {
  const dynamic = $('dynamic').value === 'true';
  for (const element of $('settings-fields').querySelectorAll('input, select, button')) element.disabled = busy;
  $('clear-input').disabled = busy || selectedFiles.length === 0;
  document.querySelectorAll('[data-dynamic-only]').forEach(element => element.hidden = !dynamic);
  document.querySelector('.quality-fields').classList.toggle('static-mode', !dynamic);
  $('mask-panel').hidden = !dynamic || loadedDynamic === false;
  $('playback').hidden = !dynamic || loadedDynamic !== true;
  $('playback-note').hidden = $('playback').hidden;
  if (!dynamic) { $('preview').pause(); playing = false; playbackClock.pause(); }
  $('scale_percentile').disabled = busy || !$('scale_filter').checked;
  $('mask').disabled = busy || !dynamic;
  $('dynamic_precision').disabled = busy || !dynamic;
  $('frames').disabled = busy || !dynamic;
  $('interpolate').disabled = busy || !dynamic || !cap.interpolation;
  if (!dynamic || !cap.interpolation) $('interpolate').checked = false;
  $('factor-field').hidden = !dynamic || !$('interpolate').checked;
  $('layer-controls').hidden = !dynamic || loadedDynamic !== true;
  $('interpolated-layer').hidden = !frameKinds.includes('interpolated');
  for (const id of ['show-static', 'show-dynamic', 'show-interpolated']) $(id).disabled = !sceneReady;
  $('factor').disabled = busy || !dynamic || !cap.interpolation || !$('interpolate').checked;
  $('sky').disabled = busy || !cap.sky;
  $('depth-threshold').disabled = false;
  $('mask').options[1].disabled = !cap.gmos;
  document.querySelectorAll('[data-mode]').forEach(button => {
    const selected = button.dataset.mode === $('dynamic').value;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  });
}
function translate() {
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-en]').forEach(e => e.textContent = e.dataset[lang]);
  $('language').textContent = t('中文', 'English');
  $('tracking-note').textContent = cap.interpolation ? '' : t('CoTracker3 weights or dependencies unavailable', 'CoTracker3 权重或依赖未安装');
  $('sky-note').textContent = cap.sky ? '' : t('Sky segmentation weights or dependencies unavailable', '天空分割权重或依赖未安装');
  $('gmos-note').textContent = cap.gmos ? '' : t('GMOS source or weights unavailable', 'GMOS 代码或权重未安装');
  $('fullscreen').setAttribute('aria-label', t('Toggle fullscreen', '切换全屏'));
  $('timeline').setAttribute('aria-label', t('Scene frame', '场景帧'));
  $('playback-note').textContent = t('1× = 12 original GS frames/s · Interpolation preserves duration', '1× = 每秒 12 个原始 GS 帧 · 内插不改变时长');
  updateStatus(); controls(); renderGpu(); updatePlayback(); renderLoadProgress();
}
$('language').onclick = () => { lang = lang === 'en' ? 'zh' : 'en'; translate(); renderFiles(); };
$('dynamic').onchange = controls;
$('interpolate').onchange = controls;
$('scale_filter').onchange = controls;
for (const button of document.querySelectorAll('[data-mode]')) {
  button.onclick = () => { $('dynamic').value = button.dataset.mode; controls(); };
}
async function pollStatus() {
  try {
    const response = await fetch('/api/status', {signal:AbortSignal.timeout(8000)});
    if (!response.ok) throw Error();
    cap = await response.json(); connected = true;
    if (!cap.sky) $('sky').checked = false;
    if (!cap.gmos) $('mask').value = 'model';
  } catch { connected = false; }
  translate();
  setTimeout(pollStatus, 4000);
}

function renderFiles() {
  objectUrls.forEach(url => URL.revokeObjectURL(url)); objectUrls = [];
  $('file-list').replaceChildren();
  $('clear-input').disabled = busy || selectedFiles.length === 0;
  selectedFiles.forEach((file, index) => {
    const row = document.createElement('div'); row.className = 'file-item';
    const thumb = document.createElement(file.type.startsWith('image/') ? 'img' : 'span');
    thumb.className = 'file-thumb';
    if (thumb.tagName === 'IMG') { const url = URL.createObjectURL(file); objectUrls.push(url); thumb.src = url; thumb.alt = ''; }
    else thumb.textContent = '▷';
    const info = document.createElement('div'); info.className = 'file-info';
    const name = document.createElement('span'); name.className = 'file-name'; name.textContent = file.name; name.title = file.name;
    const size = document.createElement('span'); size.className = 'file-size'; size.textContent = (file.size / 1024 / 1024).toFixed(1) + ' MB';
    info.append(name, size);
    const remove = document.createElement('button'); remove.className = 'file-remove'; remove.type = 'button'; remove.disabled = busy; remove.textContent = '×'; remove.setAttribute('aria-label', t('Remove ', '移除 ') + file.name);
    remove.onclick = () => { selectedFiles.splice(index, 1); renderFiles(); };
    row.append(thumb, info, remove); $('file-list').append(row);
  });
}
function addFiles(files) {
  if (busy) return;
  for (const file of files) {
    if (!selectedFiles.some(f => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified)) selectedFiles.push(file);
  }
  jobError = ''; renderFiles(); updateStatus();
}
$('clear-input').onclick = () => {
  if (busy) return;
  selectedFiles = [];
  $('files').value = '';
  jobError = '';
  renderFiles(); updateStatus();
};
$('files').onchange = () => { addFiles($('files').files); $('files').value = ''; };
$('dropzone').onkeydown = e => { if ((e.key === 'Enter' || e.key === ' ') && !busy) { e.preventDefault(); $('files').click(); } };
for (const event of ['dragenter', 'dragover']) $('dropzone').addEventListener(event, e => { e.preventDefault(); if (!busy) $('dropzone').classList.add('dragover'); });
for (const event of ['dragleave', 'drop']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.remove('dragover'); });
$('dropzone').addEventListener('drop', e => addFiles(e.dataTransfer.files));

function renderGpu() {
  const root = $('gpu-cards'); root.replaceChildren();
  const available = gpuSnapshot?.available;
  root.closest('.gpu-panel').classList.toggle('unavailable', !available);
  $('gpu-updated').textContent = available ? t('Live · 3s refresh', '实时 · 每 3 秒刷新') : t('Unavailable', '暂不可用');
  const gpuErrors = {
    timeout:t('GPU status query timed out; retrying automatically.', 'GPU 状态查询超时，将自动重试。'),
    command_missing:t('nvidia-smi is missing on the inference host.', '推理服务器未找到 nvidia-smi。'),
    device_unavailable:t('Waiting for the service GPU to initialize.', '正在等待服务使用的 GPU 初始化。'),
    query_failed:t('nvidia-smi could not query the service GPU.', 'nvidia-smi 无法查询服务使用的 GPU。'),
    no_gpu:t('The service GPU was not found in the query results.', '查询结果中未匹配到服务使用的 GPU。'),
  };
  $('gpu-note').textContent = available ? t('Service GPU · Device: ', '服务使用显卡 · 推理设备：') + gpuSnapshot.device : gpuErrors[gpuSnapshot?.error] || t('GPU telemetry is unavailable. Reconstruction can still run when the model is ready.', '暂时无法获取 GPU 状态，模型就绪后仍可正常重建。');
  if (!available) return;
  const number = (value, suffix = '', digits = 0) => Number.isFinite(value) ? value.toFixed(digits) + suffix : '—';
  for (const gpu of gpuSnapshot.gpus) {
    const card = document.createElement('div'); card.className = 'gpu-card';
    const heading = document.createElement('div'); heading.className = 'gpu-name';
    const index = document.createElement('span'); index.className = 'gpu-index'; index.textContent = 'GPU ' + gpu.index;
    const name = document.createElement('span'); name.textContent = gpu.name;
    heading.append(index, name);
    const metrics = document.createElement('div'); metrics.className = 'gpu-metrics';
    const memory = Number.isFinite(gpu.memory_used_mib) && gpu.memory_total_mib > 0;
    const values = [
      [t('Utilization', '利用率'), number(gpu.utilization_percent, '%'), gpu.utilization_percent],
      [t('VRAM', '显存'), memory ? `${(gpu.memory_used_mib / 1024).toFixed(1)} / ${(gpu.memory_total_mib / 1024).toFixed(1)} GiB` : '—', memory ? gpu.memory_used_mib / gpu.memory_total_mib * 100 : null],
      [t('Temperature', '温度'), number(gpu.temperature_c, ' °C')],
      [t('Power', '功耗'), number(gpu.power_watts, ' W')],
    ];
    values.forEach(([label, value, percent], i) => {
      const metric = document.createElement('div');
      const title = document.createElement('span'); title.className = 'metric-label'; title.textContent = label;
      const text = document.createElement('span'); text.className = 'metric-value'; text.textContent = value;
      metric.append(title, text);
      if (i < 2) { const bar = document.createElement('div'); bar.className = 'metric-bar' + (i === 1 ? ' memory-bar' : ''); const fill = document.createElement('span'); fill.style.width = `${Number.isFinite(percent) ? Math.min(100, Math.max(0, percent)) : 0}%`; bar.append(fill); metric.append(bar); }
      metrics.append(metric);
    });
    card.append(heading, metrics); root.append(card);
  }
}
async function pollGpu() {
  try {
    const response = await fetch('/api/gpu', {signal:AbortSignal.timeout(12000)});
    if (!response.ok) throw Error();
    gpuSnapshot = await response.json();
  } catch { gpuSnapshot = null; }
  renderGpu(); setTimeout(pollGpu, 3000);
}

const container = $('viewer'), renderer = new THREE.WebGLRenderer({antialias:false});
renderer.setSize(container.clientWidth, container.clientHeight);
container.append(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(55, container.clientWidth / container.clientHeight, .01, 1000);
scene.add(new SparkRenderer({renderer, onDirty:() => requestAnimationFrame(requestRender)}));
const sceneGroup = new THREE.Group(); scene.add(sceneGroup);
const view = new SceneView(camera, sceneGroup), depthFilter = new DepthFilter();
const playbackClock = new PlaybackClock(); let playbackHandle = null;
let drag = null;
renderer.domElement.oncontextmenu = e => e.preventDefault();
renderer.domElement.onpointerdown = e => { e.preventDefault(); drag = {x:e.clientX, y:e.clientY, pan:e.button === 2 || e.shiftKey}; renderer.domElement.setPointerCapture(e.pointerId); };
renderer.domElement.onpointerup = renderer.domElement.onpointercancel = () => drag = null;
renderer.domElement.onpointermove = e => {
  if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (drag.pan) view.pan(dx, dy, container.clientWidth, container.clientHeight); else view.orbit(dx, dy); drag.x = e.clientX; drag.y = e.clientY; requestRender(); }
};
renderer.domElement.onwheel = e => { e.preventDefault(); view.zoom(e.deltaY); requestRender(); };
new ResizeObserver(() => { renderer.setSize(container.clientWidth, container.clientHeight); view.resize(container.clientWidth, container.clientHeight); requestRender(); }).observe(container);
let renderPending = false;
function requestRender() {
  if (renderPending) return; renderPending = true;
  requestAnimationFrame(() => { renderPending = false; renderer.render(scene, camera); });
}
function resetRotation() {
  for (const axis of ['x','y','z']) { $('rotation-' + axis).value = 0; $('rotation-' + axis + '-value').textContent = '0°'; }
  view.rotateScene(0, 0, 0); requestRender();
}
for (const axis of ['x','y','z']) $('rotation-' + axis).oninput = () => {
  $('rotation-' + axis + '-value').textContent = $('rotation-' + axis).value + '°';
  view.rotateScene(...['x','y','z'].map(a => Number($('rotation-' + a).value))); requestRender();
};
$('reset-rotation').onclick = resetRotation;
$('reset-view').onclick = () => { view.reset(); resetRotation(); view.resize(container.clientWidth, container.clientHeight); requestRender(); };
// Shifted logarithmic scale: zero is supported, with 0.07 at the midpoint.
function depthThresholdFromPosition(position) {
  const midpoint = 0.07, maximum = 0.5;
  const base = maximum / midpoint - 1;
  return midpoint * Math.expm1(2 * position * Math.log(base)) / (base - 1);
}
function updateDepth() {
  const threshold = depthThresholdFromPosition(Number($('depth-threshold').value));
  $('depth-threshold').setAttribute('aria-valuetext', threshold.toFixed(3));
  $('depth-threshold-value').textContent = threshold.toFixed(3);
  depthFilter.update(true, threshold); requestRender();
}
$('depth-threshold').oninput = updateDepth;
$('fullscreen').onclick = async () => {
  try { if (document.fullscreenElement) await document.exitFullscreen(); else await $('viewer-panel').requestFullscreen(); }
  catch { jobError = t('Fullscreen is unavailable in this browser.', '当前浏览器不支持全屏。'); updateStatus(); }
};
requestRender();
let staticMeshes = [], dynamicUrls = [], dynamicMeshes = [], playing = false, desiredFrame = 0, sceneVersion = 0;
function renderLoadProgress() {
  $('gs-load').hidden = !gsLoading;
  if (!gsLoading) return;
  const {stage, index, loaded, total, initialDone, initialTotal, initializing} = gsLoading;
  const layer = index === null ? t('static GS', '静态 GS') : t(`dynamic frame ${index + 1}/${dynamicUrls.length}`, `动态帧 ${index + 1}/${dynamicUrls.length}`);
  const labels = {
    downloading:t(`Loading ${layer}`, `正在加载${layer}`),
    decoding:t(`Decoding ${layer}`, `正在解析${layer}`),
    preparing:t(`Preparing ${layer} for display`, `正在准备显示${layer}`),
    ready:initializing ? t('Preparing the initial scene', '正在准备初始场景') : t('GS ready', 'GS 已就绪'),
    error:t(`Failed to load ${layer}`, `${layer}加载失败`),
  };
  $('gs-load').classList.toggle('error', stage === 'error');
  $('gs-load-label').textContent = labels[stage] || labels.ready;
  const bytes = value => (value / 1048576).toFixed(1) + ' MB';
  const progress = stage === 'downloading' && total > 0 ? Math.min(1, loaded / total) : null;
  $('gs-load-detail').textContent = stage === 'downloading'
    ? (progress === null ? bytes(loaded) : `${Math.floor(progress * 100)}% · ${bytes(loaded)} / ${bytes(total)}`)
    : initializing ? t(`Initial scene ${initialDone}/${initialTotal} groups`, `初始场景 ${initialDone}/${initialTotal} 组`)
    : dynamicUrls.length ? t(`All ${dynamicUrls.length} dynamic frames loaded`, `全部 ${dynamicUrls.length} 个动态帧已加载`)
    : t('Static scene loaded', '静态场景加载完成');
  const bar = $('gs-load-bar');
  if (progress !== null) bar.value = progress;
  else if (stage === 'ready' && !initializing) bar.value = 1;
  else bar.removeAttribute('value');
}
function reportLoad(version, values) {
  if (version !== sceneVersion || !gsLoading) return;
  Object.assign(gsLoading, values);
  if (!progressPending) { progressPending = true; requestAnimationFrame(() => { progressPending = false; renderLoadProgress(); }); }
}
function visibleFrame(index) {
  return $('show-interpolated').checked ? index : originalFrameFor[index] ?? index;
}
function applyLayerVisibility() {
  for (const mesh of staticMeshes) mesh.visible = !loadedDynamic || $('show-static').checked;
  if (dynamicMeshes[presentedFrame]) dynamicMeshes[presentedFrame].visible = $('show-dynamic').checked;
  requestRender();
}
for (const id of ['show-static', 'show-dynamic', 'show-interpolated']) $(id).onchange = () => {
  showFrame();
};
function updatePlayback() {
  $('play').disabled = !sceneReady || dynamicUrls.length < 2;
  $('timeline').disabled = !sceneReady || dynamicUrls.length < 2;
  $('play').textContent = playing ? 'Ⅱ' : '▶';
  $('play').setAttribute('aria-label', playing ? t('Pause', '暂停') : t('Play', '播放'));
  $('frame-label').textContent = dynamicUrls.length ? `${Math.max(0, presentedFrame) + 1} / ${dynamicUrls.length}` : '— / —';
  if (staticMeshes.length || dynamicUrls.length) $('scene-badge').textContent = dynamicUrls.length ? t('Dynamic scene', '动态场景') : t('Static scene', '静态场景');
}
function disposeMesh(mesh) {
  sceneGroup.remove(mesh); depthFilter.release(mesh); mesh.dispose();
}
async function loadMesh(url, index = null) {
  const version = sceneVersion;
  reportLoad(version, {stage:'downloading', index, loaded:0, total:0});
  const mesh = new SplatMesh({url, onProgress:event => reportLoad(version, {
    stage:event.total > 0 && event.loaded >= event.total ? 'decoding' : 'downloading',
    index, loaded:event.loaded, total:event.total,
  })});
  try {
    await mesh.initialized;
    reportLoad(version, {stage:'preparing', index});
    await depthFilter.attach(mesh, url);
    if (version === sceneVersion && gsLoading?.initializing) gsLoading.initialDone++;
    reportLoad(version, {stage:'ready', index});
    return mesh;
  } catch (error) { reportLoad(version, {stage:'error', index}); disposeMesh(mesh); throw error; }
}
function showFrame() {
  if (!sceneReady) return;
  const index = dynamicMeshes.length ? visibleFrame(desiredFrame) : -1;
  if (index !== presentedFrame) {
    if (dynamicMeshes[presentedFrame]) sceneGroup.remove(dynamicMeshes[presentedFrame]);
    if (dynamicMeshes[index]) sceneGroup.add(dynamicMeshes[index]);
    presentedFrame = index;
  }
  applyLayerVisibility();
  updatePlayback();
}
renderer.domElement.ondblclick = e => {
  if (!sceneReady || !view.initial) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2((e.clientX - rect.left) / rect.width * 2 - 1, 1 - (e.clientY - rect.top) / rect.height * 2);
  camera.updateMatrixWorld(true);
  const raycaster = new THREE.Raycaster(); raycaster.setFromCamera(pointer, camera);
  const meshes = sceneGroup.children.filter(mesh => mesh.visible);
  const point = depthFilter.pick(raycaster, meshes);
  if (point) { view.recenter(point); requestRender(); }
};
function animatePlayback() {
  playbackHandle = null;
  if (!playing) return;
  const index = playbackClock.frame();
  if (index !== desiredFrame) { desiredFrame = index; $('timeline').value = index; showFrame(); }
  playbackHandle = requestAnimationFrame(animatePlayback);
}
$('play').onclick = () => {
  playing = !playing;
  if (playing) { playbackClock.play(); if (playbackHandle === null) animatePlayback(); }
  else playbackClock.pause();
  updatePlayback();
};
$('timeline').oninput = () => { desiredFrame = Number($('timeline').value); playbackClock.seek(desiredFrame); showFrame(); };
$('playback-speed').oninput = () => { playbackClock.setSpeed(Number($('playback-speed').value)); };
$('playback-speed').onchange = () => { if (!playbackClock.setSpeed(Number($('playback-speed').value))) $('playback-speed').value = playbackClock.speed; };
function clearMeshes() {
  for (const mesh of [...staticMeshes, ...dynamicMeshes]) disposeMesh(mesh);
  staticMeshes = []; dynamicMeshes = [];
}
async function display(files, metadata, depthInfo, timing) {
  sceneVersion++; sceneReady = false; presentedFrame = -1; playing = false; playbackClock.pause();
  clearMeshes(); requestRender();
  sceneGroup.position.set(0, 0, 0); sceneGroup.rotation.set(0, 0, 0);
  depthFilter.configure(depthInfo); dynamicUrls = files.filter(url => url.includes('/dynamic/'));
  const staticUrls = files.filter(url => url.includes('/static/'));
  frameKinds = dynamicUrls.map(url => url.includes('_interpolated.ply') ? 'interpolated' : 'original');
  let originalIndex = 0; originalFrameFor = frameKinds.map((kind, index) => { if (kind === 'original') originalIndex = index; return originalIndex; });
  for (const id of ['show-static', 'show-dynamic', 'show-interpolated']) $(id).checked = true;
  gsLoading = {initializing:true, initialDone:0, initialTotal:staticUrls.length + dynamicUrls.length, stage:'downloading', index:null, loaded:0, total:0};
  controls(); updatePlayback(); renderLoadProgress();
  try {
    for (const url of staticUrls) staticMeshes.push(await loadMesh(url));
    for (const [index, url] of dynamicUrls.entries()) dynamicMeshes.push(await loadMesh(url, index));
  } catch (error) {
    clearMeshes();
    throw error;
  }
  playbackClock.configure(timing, dynamicUrls.length);
  $('playback-speed').value = Number(playbackClock.speed.toPrecision(8));
  $('timeline').max = Math.max(0, dynamicUrls.length - 1); $('timeline').value = 0; desiredFrame = 0;
  const bounds = new THREE.Box3();
  for (const mesh of staticMeshes) { bounds.union(mesh.getBoundingBox()); sceneGroup.add(mesh); }
  if (dynamicMeshes.length) bounds.union(dynamicMeshes[0].getBoundingBox());
  view.setInitial(metadata, bounds); view.resize(container.clientWidth, container.clientHeight); resetRotation();
  $('reset-view').disabled = false; $('reset-rotation').disabled = false;
  for (const axis of ['x','y','z']) $('rotation-' + axis).disabled = false;
  updateDepth();
  $('viewer-empty').hidden = true; container.classList.add('has-scene');
  sceneReady = true; gsLoading.initializing = false; reportLoad(sceneVersion, {stage:'ready'});
  controls(); showFrame();
}
$('run').onclick = async () => {
  jobError = ''; jobStages = []; queuePosition = null; tasksAhead = null; jobState = 'uploading'; busy = true; updateStatus();
  try {
    if (!selectedFiles.length) throw Error(t('Choose images or videos to start.', '请先选择图片或视频。'));
    const isDynamic = $('dynamic').value === 'true';
    const options = {mask_method:isDynamic ? $('mask').value : 'model', dynamic:isDynamic, frames:isDynamic ? Number($('frames').value) : 12, static_precision:Number($('static_precision').value), dynamic_precision:Number($('dynamic_precision').value), interpolation:$('interpolate').checked ? Number($('factor').value) : 1, scale_percentile:Number($('scale_percentile').value)};
    if (!(options.scale_percentile > 0 && options.scale_percentile <= 100)) throw Error(t('Scale percentile must be greater than 0 and at most 100.', '尺度百分位必须大于 0 且不超过 100。'));
    if (!Number.isInteger(options.frames) || options.frames < 1) throw Error(t('Sampled frames must be a positive integer.', '抽帧数必须为正整数。'));
    for (const key of ['sky', 'scale_filter']) options[key] = $(key).checked;
    options.depth_filter = true;
    const form = new FormData();
    for (const file of selectedFiles) form.append('files', file);
    form.append('options', JSON.stringify(options));
    const response = await fetch('/api/infer', {method:'POST', body:form});
    const data = await response.json(); if (!response.ok) throw Error(data.detail);
    applyJobStatus(data);
    for (;;) {
      const result = await fetch('/api/jobs/' + data.job, {cache:'no-store'});
      if (!result.ok) throw Error(t('Unable to read reconstruction status.', '无法获取重建状态。'));
      const job = await result.json(); applyJobStatus(job);
      if (job.status === 'error') throw Error(job.error);
      if (job.status === 'done') {
        loadedDynamic = job.dynamic ?? isDynamic;
        if (loadedDynamic && job.mask) { $('preview').src = job.mask; $('preview').hidden = false; $('mask-empty').hidden = true; }
        else { $('preview').removeAttribute('src'); $('preview').hidden = true; $('mask-empty').hidden = false; }
        jobState = 'viewing'; updateStatus(); await display(job.files, job.initial_camera, job.depth_filter, job.playback); jobState = 'done'; controls(); break;
      }
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  } catch (error) { jobError = error.message; jobState = ''; }
  finally { busy = false; updateStatus(); controls(); }
};
translate(); pollStatus(); pollGpu();
