// Mosaic Mirror: camera (or photo) in, live mosaic out. Everything runs in this page.
import { Engine } from './engine.js';

const $ = (id) => document.getElementById(id);
const stage = $('stage'), canvas = $('view'), msg = $('msg');
const params = new URLSearchParams(location.search);

const S = {
  mode: 'idle',            // idle | live | frozen
  kind: null,              // camera | photo | demo
  source: null,            // <video>, <img>-like bitmap, or demo canvas
  gw: 128, gh: 72,         // fine grid
  lib: null, museum: null, // tile libraries
  engine: null,
  view: { x: 0.5, y: 0.5, z: 1 },
  frameData: null,         // last sampled frame (for re-analysis while frozen)
  exporting: false,
  stats: { fps: 0, analyzeMs: 0, drawMs: 0, tiles: 0, frames: 0 },
};
window.__mosaic = S;       // lets the automated browser check read the state

// ------------------------------------------------------------------ WebGL

const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
const VS = `#version 300 es
in vec2 p; out vec2 uv;
void main(){ uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); gl_Position = vec4(p, 0.0, 1.0); }`;
const FS = `#version 300 es
precision highp float;
uniform sampler2D uAtlas, uIndex, uColor;
uniform vec2 uGrid, uAtlasGrid;      // fine grid size; atlas columns and rows
uniform float uTilePx, uTint, uGap;
uniform vec3 uView;                  // centre x, centre y, zoom
in vec2 uv; out vec4 o;
void main(){
  vec2 q = (uv - 0.5) / uView.z + uView.xy;
  if (q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) { o = vec4(0.03, 0.03, 0.025, 1.0); return; }
  vec2 cell = q * uGrid;
  ivec2 fc = ivec2(min(floor(cell), uGrid - 1.0));
  vec4 d = texelFetch(uIndex, fc, 0);
  float id = floor(d.r * 255.0 + 0.5) + 256.0 * floor(d.g * 255.0 + 0.5);
  float size = exp2(floor(d.b * 255.0 + 0.5));
  vec2 local = fract(cell / size);                         // position inside the tile, 0..1
  vec2 gx = dFdx(cell) / size, gy = dFdy(cell) / size;     // smooth derivatives (fract() would break mipmaps)
  float texels = max(1.0, max(length(gx), length(gy)) * uTilePx);
  float m = min(0.5, texels / uTilePx);                    // stay inside the tile, also at the next coarser mip level
  vec2 tile = vec2(mod(id, uAtlasGrid.x), floor(id / uAtlasGrid.x));
  vec3 c = textureGrad(uAtlas, (tile + clamp(local, m, 1.0 - m)) / uAtlasGrid, gx / uAtlasGrid, gy / uAtlasGrid).rgb;
  c = mix(c, texelFetch(uColor, fc, 0).rgb, uTint);
  vec2 edge = min(local, 1.0 - local) / max(vec2(length(gx), length(gy)), 1e-6);   // distance to the tile edge in screen pixels
  c *= mix(1.0 - uGap, 1.0, smoothstep(0.0, 0.8, min(edge.x, edge.y)));
  o = vec4(c, 1.0);
}`;

function shader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
let prog, U = {}, tex = {};
function initGL() {
  prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);   // one big triangle
  const loc = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  for (const n of ['uAtlas', 'uIndex', 'uColor', 'uGrid', 'uAtlasGrid', 'uTilePx', 'uTint', 'uGap', 'uView']) U[n] = gl.getUniformLocation(prog, n);
  ['atlas', 'index', 'color'].forEach((n, i) => {
    tex[n] = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(gl.TEXTURE_2D, tex[n]);
    gl.uniform1i(U['u' + n[0].toUpperCase() + n.slice(1)], i);
  });
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
}

function uploadAtlas(lib) {
  gl.activeTexture(gl.TEXTURE0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, lib.image);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.uniform2f(U.uAtlasGrid, lib.cols, lib.rows);
  gl.uniform1f(U.uTilePx, lib.tile);
}

function allocGridTextures() {
  for (const [i, n] of [[1, 'index'], [2, 'color']]) {
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S.gw, S.gh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }
  gl.uniform2f(U.uGrid, S.gw, S.gh);
}

function draw() {
  const e = S.engine;
  gl.activeTexture(gl.TEXTURE1);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S.gw, S.gh, gl.RGBA, gl.UNSIGNED_BYTE, e.index);
  gl.activeTexture(gl.TEXTURE2);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S.gw, S.gh, gl.RGBA, gl.UNSIGNED_BYTE, e.color);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform1f(U.uTint, $('tint').value / 100);
  gl.uniform1f(U.uGap, $('gaps').checked ? 0.55 : 0);
  gl.uniform3f(U.uView, S.view.x, S.view.y, S.view.z);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function fitCanvas() {
  if (S.exporting) return false;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(2, Math.round(canvas.clientWidth * dpr)), h = Math.max(2, Math.round(canvas.clientHeight * dpr));
  if (canvas.width === w && canvas.height === h) return false;
  canvas.width = w; canvas.height = h;
  return true;
}

// ------------------------------------------------------------------ tiles

async function loadMuseum() {
  const info = await (await fetch('tiles/tiles.json')).json();
  const image = new Image();
  image.src = 'tiles/atlas.jpg';
  await image.decode();
  const rgb = new Float64Array(info.tiles.length * 3);
  info.tiles.forEach((t, i) => rgb.set(t.rgb, 3 * i));
  return { kind: 'museum', n: info.tiles.length, cols: info.cols, rows: info.rows, tile: info.tile, rgb, meta: info.tiles, image, artworkUrl: info.artwork_url };
}

// Build a tile library from the visitor's own pictures. Files are read locally and never leave the page.
async function libraryFromFiles(files, onProgress) {
  const T = 64, cols = 64, maxTiles = 4096;
  files = [...files].filter((f) => f.type.startsWith('image/')).slice(0, maxTiles);
  if (!files.length) throw new Error('No image files found.');
  const rows = Math.ceil(files.length / cols);
  const atlas = document.createElement('canvas');
  atlas.width = cols * T; atlas.height = rows * T;
  const ctx = atlas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  const rgb = [], meta = [];
  for (const f of files) {
    let bmp;
    try { bmp = await createImageBitmap(f); } catch { continue; }       // skip files the browser cannot decode
    const i = meta.length, m = Math.min(bmp.width, bmp.height);
    const dx = (i % cols) * T, dy = Math.floor(i / cols) * T;
    ctx.drawImage(bmp, (bmp.width - m) / 2, (bmp.height - m) / 2, m, m, dx, dy, T, T);
    bmp.close();
    const px = ctx.getImageData(dx, dy, T, T).data;
    let r = 0, g = 0, b = 0;
    for (let p = 0; p < px.length; p += 4) { r += px[p]; g += px[p + 1]; b += px[p + 2]; }
    rgb.push(r / (T * T), g / (T * T), b / (T * T));
    meta.push({ t: f.name });
    if (i % 20 === 0) { onProgress(i, files.length); await new Promise(requestAnimationFrame); }
  }
  if (!meta.length) throw new Error('None of those files could be read as images.');
  return { kind: 'custom', n: meta.length, cols, rows, tile: T, rgb: new Float64Array(rgb), meta, image: atlas };
}

function useLibrary(lib) {
  S.lib = lib;
  uploadAtlas(lib);
  S.engine = new Engine(S.gw, S.gh, lib.rgb);
  $('museum').hidden = lib.kind === 'museum';
  $('hint').innerHTML = lib.kind === 'museum'
    ? 'Tiles: <a href="https://www.artic.edu/open-access/open-access-images" target="_blank" rel="noopener">Art Institute of Chicago, open access (CC0)</a>.'
    : `Tiles: ${lib.n.toLocaleString()} of your own pictures. They stay on this device.` + (lib.n < 200 ? ' Add 200 or more for a sharper result.' : '');
  S.dirty = true;
  if (S.frameData && S.mode !== 'idle') reanalyze();
}

// ------------------------------------------------------------------ sampling the source

const mid = document.createElement('canvas'), small = document.createElement('canvas');
let midCtx, smallCtx;
function setGrid(aspect) {
  const portrait = aspect < 1;
  S.gw = portrait ? 72 : 128; S.gh = portrait ? 128 : 72;
  stage.style.setProperty('--ar', (S.gw / S.gh).toFixed(4));
  mid.width = S.gw * 4; mid.height = S.gh * 4;
  small.width = S.gw; small.height = S.gh;
  midCtx = mid.getContext('2d'); smallCtx = small.getContext('2d', { willReadFrequently: true });
  midCtx.imageSmoothingQuality = smallCtx.imageSmoothingQuality = 'high';
  allocGridTextures();
  S.engine = new Engine(S.gw, S.gh, S.lib.rgb);
}

function sourceSize() {
  const s = S.source;
  return [s.videoWidth || s.naturalWidth || s.width, s.videoHeight || s.naturalHeight || s.height];
}

// Centre-crop the source to the grid's shape and shrink it in two steps (less aliasing than one big jump).
function sample() {
  const [sw, sh] = sourceSize(), ar = S.gw / S.gh;
  let cw = sw, ch = sh;
  if (sw / sh > ar) cw = sh * ar; else ch = sw / ar;
  midCtx.save();
  if (S.kind === 'camera') { midCtx.translate(mid.width, 0); midCtx.scale(-1, 1); }      // mirror, like a mirror
  midCtx.drawImage(S.source, (sw - cw) / 2, (sh - ch) / 2, cw, ch, 0, 0, mid.width, mid.height);
  midCtx.restore();
  smallCtx.drawImage(mid, 0, 0, S.gw, S.gh);
  return smallCtx.getImageData(0, 0, S.gw, S.gh).data;
}

const options = (live) => ({ threshold: 26 - $('detail').value, penalty: true, hysteresis: live, splitStick: live ? 0.85 : 1 });

function reanalyze() {
  if (!S.frameData) return;
  S.engine.resetMemory();
  S.stats.tiles = S.engine.analyze(S.frameData, options(false));
  draw();
}

// ------------------------------------------------------------------ main loop

let last = 0;
function loop(t) {
  requestAnimationFrame(loop);
  if (S.mode !== 'live' || !S.source) return;
  if (S.kind === 'camera' && S.source.readyState < 2) return;
  if (S.kind === 'demo') drawDemo(t);
  const resized = fitCanvas();
  if (S.kind === 'photo') {                              // a still picture: work only when something changed
    if (!S.dirty) { if (resized) draw(); return; }
    S.dirty = false;
  }
  const t0 = performance.now();
  S.frameData = sample();
  S.stats.tiles = S.engine.analyze(S.frameData, options(S.kind !== 'photo'));
  const t1 = performance.now();
  draw();
  const t2 = performance.now();
  const st = S.stats;
  st.analyzeMs += 0.1 * (t1 - t0 - st.analyzeMs); st.drawMs += 0.1 * (t2 - t1 - st.drawMs);
  if (last) st.fps += 0.1 * (1000 / (t - last) - st.fps);
  last = t; st.frames++;
  if (!$('fps').hidden) $('fps').textContent = `${st.fps.toFixed(0)} fps · ${st.tiles} tiles · ${(st.analyzeMs + st.drawMs).toFixed(1)} ms`;
}

// A synthetic moving picture, for people without a camera and for the automated check.
const demo = document.createElement('canvas');
demo.width = 640; demo.height = 360;
function drawDemo(t) {
  const c = demo.getContext('2d'), s = t / 1000;
  const g = c.createLinearGradient(0, 0, 640, 360);
  g.addColorStop(0, `hsl(${(s * 12) % 360} 45% 30%)`); g.addColorStop(1, `hsl(${(s * 12 + 140) % 360} 55% 65%)`);
  c.fillStyle = g; c.fillRect(0, 0, 640, 360);
  for (let i = 0; i < 3; i++) {
    c.fillStyle = `hsl(${(i * 110 + s * 30) % 360} 70% ${40 + 15 * i}%)`;
    c.beginPath();
    c.arc(320 + 220 * Math.cos(s * (0.5 + 0.2 * i) + i * 2), 180 + 110 * Math.sin(s * (0.7 + 0.15 * i) + i), 50 + 18 * i, 0, 7);
    c.fill();
  }
}

// ------------------------------------------------------------------ modes

function goLive(kind, source) {
  S.kind = kind; S.source = source; S.mode = 'live'; S.dirty = true;
  const [w, h] = sourceSize();
  setGrid(w / h);
  S.view = { x: 0.5, y: 0.5, z: 1 };
  $('start').hidden = true; $('controls').hidden = false;
  $('rec').hidden = !(canvas.captureStream && window.MediaRecorder);
  setFrozen(false);
}

function setFrozen(on) {
  S.mode = on ? 'frozen' : 'live';
  stage.classList.toggle('frozen', on);
  $('badge').hidden = !on; $('badge').textContent = 'Your print · zoom in, tap a tile';
  $('snap').hidden = on; $('back').hidden = !on; $('save').hidden = !on; $('credit').hidden = true;
  if (!on) { S.view = { x: 0.5, y: 0.5, z: 1 }; S.engine && S.engine.resetMemory(); }
}

let starting = false;
async function startCamera() {
  if (starting || !S.lib) return;
  starting = true;
  msg.textContent = 'Waiting for the camera…';
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
    const v = document.createElement('video');
    v.muted = true; v.playsInline = true; v.srcObject = stream;
    await v.play();
    releaseSource();
    goLive('camera', v);
    msg.textContent = '';
  } catch (e) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    msg.textContent = e && e.name === 'NotAllowedError' ? 'Camera permission was refused. You can still use a photo.' : 'The camera could not be started. You can still use a photo.';
  }
  starting = false;
}

async function usePhoto(file) {
  if (!S.lib) return;
  try {
    const bmp = await createImageBitmap(file);
    releaseSource();
    goLive('photo', bmp);
  } catch { msg.textContent = 'That file could not be read as an image.'; }
}

// Let go of the current source: stop the camera, free a photo.
function releaseSource() {
  if (S.kind === 'camera' && S.source && S.source.srcObject) S.source.srcObject.getTracks().forEach((t) => t.stop());
  if (S.kind === 'photo' && S.source && S.source.close) S.source.close();
  S.source = null; S.kind = null;
}

function goHome() {
  if (recorder) recorder.stop();
  setFrozen(false);
  releaseSource();
  S.mode = 'idle'; S.frameData = null;
  $('start').hidden = false; $('controls').hidden = true; msg.textContent = '';
}

// ------------------------------------------------------------------ print, recording

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function savePrint() {
  // Re-draw the frozen frame large (up to 32 px per fine cell), then add a credit strip under it.
  const max = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), 4096);
  const cell = Math.max(8, Math.min(32, Math.floor(max / Math.max(S.gw, S.gh))));
  const keep = { w: canvas.width, h: canvas.height, view: S.view };
  S.exporting = true;
  canvas.width = S.gw * cell; canvas.height = S.gh * cell; S.view = { x: 0.5, y: 0.5, z: 1 };
  draw();
  const out = document.createElement('canvas'), strip = Math.round(canvas.height * 0.035);
  out.width = canvas.width; out.height = canvas.height + strip;
  const c = out.getContext('2d');
  c.drawImage(canvas, 0, 0);
  c.fillStyle = '#0f0e0c'; c.fillRect(0, canvas.height, out.width, strip);
  c.fillStyle = '#efe9dc'; c.font = `${Math.round(strip * 0.5)}px Georgia, serif`; c.textBaseline = 'middle';
  c.fillText('Mosaic Mirror', strip * 0.5, canvas.height + strip / 2);
  c.textAlign = 'right'; c.fillStyle = '#9c9484';
  c.fillText(S.lib.kind === 'museum' ? `${S.stats.tiles.toLocaleString()} tiles · artworks: Art Institute of Chicago, open access (CC0)` : `${S.stats.tiles.toLocaleString()} tiles`, out.width - strip * 0.5, canvas.height + strip / 2);
  canvas.width = keep.w; canvas.height = keep.h; S.view = keep.view;
  S.exporting = false;
  draw();
  out.toBlob((b) => download(b, 'mosaic-mirror.png'), 'image/png');
}

let recorder = null, recTimer = 0;
function record() {
  if (recorder) { recorder.stop(); return; }
  const type = ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find((t) => MediaRecorder.isTypeSupported(t));
  if (!type) return;
  const chunks = [];
  recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 8e6 });
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    download(new Blob(chunks, { type }), 'mosaic-mirror.' + (type.includes('mp4') ? 'mp4' : 'webm'));
    clearTimeout(recTimer);
    recorder = null; $('rec').textContent = 'Record 10 s';
  };
  recorder.start();
  $('rec').textContent = 'Stop recording';
  recTimer = setTimeout(() => recorder && recorder.state === 'recording' && recorder.stop(), 10000);
}

// ------------------------------------------------------------------ zoom, pan, tile credits (frozen only)

const pointers = new Map();
let moved = 0, pinch = 0;
function clampView() {
  const v = S.view;
  v.z = Math.max(1, Math.min(40, v.z));
  const half = 0.5 / v.z;
  v.x = Math.max(half, Math.min(1 - half, v.x)); v.y = Math.max(half, Math.min(1 - half, v.y));
}
function zoomAt(px, py, factor) {
  const r = canvas.getBoundingClientRect(), v = S.view;
  const ux = (px - r.left) / r.width - 0.5, uy = (py - r.top) / r.height - 0.5;
  const wx = ux / v.z + v.x, wy = uy / v.z + v.y;          // point under the cursor stays put
  v.z *= factor; clampView();
  v.x = wx - ux / v.z; v.y = wy - uy / v.z; clampView();
  draw();
}
canvas.addEventListener('wheel', (e) => {
  if (S.mode !== 'frozen') return;
  e.preventDefault();
  zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * 0.0015));
}, { passive: false });
canvas.addEventListener('pointerdown', (e) => {
  if (S.mode !== 'frozen') return;
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 1) moved = 0;
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); }
});
canvas.addEventListener('pointermove', (e) => {
  if (!pointers.has(e.pointerId)) return;
  const prev = pointers.get(e.pointerId), r = canvas.getBoundingClientRect();
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 1) {
    moved += Math.abs(e.clientX - prev[0]) + Math.abs(e.clientY - prev[1]);
    S.view.x -= (e.clientX - prev[0]) / r.width / S.view.z; S.view.y -= (e.clientY - prev[1]) / r.height / S.view.z;
    clampView(); draw();
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (pinch > 0) zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, d / pinch);
    pinch = d; moved = 99;
  }
});
const endPointer = (e) => {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (e.type === 'pointerup' && pointers.size === 0 && moved < 6) showCredit(e.clientX, e.clientY);
};
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);

function showCredit(px, py) {
  const r = canvas.getBoundingClientRect(), v = S.view;
  const qx = ((px - r.left) / r.width - 0.5) / v.z + v.x, qy = ((py - r.top) / r.height - 0.5) / v.z + v.y;
  const cx = Math.min(S.gw - 1, Math.max(0, Math.floor(qx * S.gw))), cy = Math.min(S.gh - 1, Math.max(0, Math.floor(qy * S.gh)));
  const m = S.lib.meta[S.engine.owner[cy * S.gw + cx]];
  if (!m) return;
  const box = $('credit');
  box.textContent = '';
  const title = document.createElement('b'); title.textContent = m.t; box.appendChild(title);
  if (S.lib.kind === 'museum') {
    const who = document.createElement('span'); who.textContent = [m.a, m.d].filter(Boolean).join(', '); box.appendChild(who);
    const a = document.createElement('a');
    a.href = S.lib.artworkUrl + m.id; a.target = '_blank'; a.rel = 'noopener'; a.textContent = 'See it at the Art Institute of Chicago';
    box.appendChild(a);
  }
  box.hidden = false;
}

// ------------------------------------------------------------------ wiring

$('camBtn').onclick = startCamera;
$('demoBtn').onclick = () => { if (S.lib) { releaseSource(); goLive('demo', demo); } };
$('home').onclick = goHome;
$('full').hidden = !stage.requestFullscreen;
$('full').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen()).catch(() => {});
addEventListener('fullscreenchange', () => { if (S.mode === 'frozen') { fitCanvas(); draw(); } });
$('photoIn').onchange = (e) => e.target.files[0] && usePhoto(e.target.files[0]);
$('snap').onclick = () => S.mode === 'live' && setFrozen(true);
$('back').onclick = () => setFrozen(false);
$('save').onclick = savePrint;
$('rec').onclick = record;
$('museum').onclick = () => useLibrary(S.museum);
$('tilesIn').onchange = async (e) => {
  const hint = $('hint');
  try {
    useLibrary(await libraryFromFiles(e.target.files, (i, n) => { hint.textContent = `Reading your pictures… ${i} of ${n}`; }));
  } catch (err) { hint.textContent = err.message; }
  e.target.value = '';
};
// Detail changes which tiles exist, so it re-runs the match. Tint and gaps only change how tiles are drawn.
$('detail').oninput = () => { S.dirty = true; if (S.mode === 'frozen') reanalyze(); };
for (const id of ['tint', 'gaps']) $(id).oninput = () => { if (S.mode === 'frozen' || S.kind === 'photo') draw(); };
addEventListener('keydown', (e) => {
  if (e.key !== 'Enter' || e.target.closest('button, a, input, label') || S.mode === 'idle') return;
  setFrozen(S.mode === 'live');
});
addEventListener('resize', () => { if (S.mode === 'frozen') { fitCanvas(); draw(); } });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {                      // drop one picture to use it as the subject
  e.preventDefault();
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith('image/'));
  if (f) usePhoto(f);
});

(async function boot() {
  if (!gl) { msg.textContent = 'This browser does not support WebGL 2, which the mosaic needs.'; return; }
  try {
    initGL();
    S.museum = await loadMuseum();
    S.lib = S.museum;
    uploadAtlas(S.lib);
    $('count').textContent = S.lib.n.toLocaleString();
    msg.textContent = '';
    $('fps').hidden = !params.has('debug');
    $('demoBtn').disabled = false; $('photoIn').disabled = false;
    $('camBtn').disabled = !(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    requestAnimationFrame(loop);
    if (params.has('demo')) goLive('demo', demo);
    else if (params.has('camera')) startCamera();
  } catch (e) {
    msg.textContent = 'The tiles could not be loaded. Serve this folder over http (see the README).';
    console.error(e);
  }
})();
