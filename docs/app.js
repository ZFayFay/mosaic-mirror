// Mosaic Mirror: camera (or photo) in, live mosaic out. Everything runs in this page.
import { Engine } from './engine.js';
import * as words from './words.js';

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
  subset: null,            // tile numbers chosen with words (null = all tiles)
  wordsText: '',
  unique: false,           // "each artwork once" is on (frozen only)
  uniqueInfo: null,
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
  const rgb = new Float64Array(info.tiles.length * 3), quarters = new Float64Array(info.tiles.length * 12);
  info.tiles.forEach((t, i) => { rgb.set(t.rgb, 3 * i); quarters.set(t.q, 12 * i); });
  return { kind: 'museum', n: info.tiles.length, cols: info.cols, rows: info.rows, tile: info.tile, rgb, quarters, meta: info.tiles, image, artworkUrl: info.artwork_url };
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
  const rgb = [], quarters = [], meta = [];
  for (const f of files) {
    let bmp;
    try { bmp = await createImageBitmap(f); } catch { continue; }       // skip files the browser cannot decode
    const i = meta.length, m = Math.min(bmp.width, bmp.height);
    const dx = (i % cols) * T, dy = Math.floor(i / cols) * T;
    ctx.drawImage(bmp, (bmp.width - m) / 2, (bmp.height - m) / 2, m, m, dx, dy, T, T);
    bmp.close();
    const px = ctx.getImageData(dx, dy, T, T).data;
    const q = new Float64Array(12);                     // quarter colours: TL, TR, BL, BR
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
      const p = 4 * (y * T + x), k = 3 * (2 * (y >= T / 2) + (x >= T / 2));
      q[k] += px[p]; q[k + 1] += px[p + 1]; q[k + 2] += px[p + 2];
    }
    const per = (T * T) / 4;
    for (let k = 0; k < 12; k++) q[k] /= per;
    rgb.push((q[0] + q[3] + q[6] + q[9]) / 4, (q[1] + q[4] + q[7] + q[10]) / 4, (q[2] + q[5] + q[8] + q[11]) / 4);
    quarters.push(...q);
    meta.push({ t: f.name });
    if (i % 20 === 0) { onProgress(i, files.length); await new Promise(requestAnimationFrame); }
  }
  if (!meta.length) throw new Error('None of those files could be read as images.');
  return { kind: 'custom', n: meta.length, cols, rows, tile: T, rgb: new Float64Array(rgb), quarters: new Float64Array(quarters), meta, image: atlas };
}

// The engine works on the whole library, or on the tiles chosen with words.
// Lookup tables are cached per (library, subset), so switching camera or photo does not rebuild them.
function makeEngine() {
  const L = S.lib, ids = S.subset;
  const key = ids ? ids.join(',') : 'all';
  L.engines ||= new Map();
  let part = L.engines.get(key);
  if (!part) {
    if (!ids) part = { rgb: L.rgb, quarters: L.quarters };
    else {
      part = { rgb: new Float64Array(ids.length * 3), quarters: new Float64Array(ids.length * 12) };
      ids.forEach((t, i) => { part.rgb.set(L.rgb.subarray(3 * t, 3 * t + 3), 3 * i); part.quarters.set(L.quarters.subarray(12 * t, 12 * t + 12), 12 * i); });
    }
    if (L.engines.size > 6) L.engines.clear();
    L.engines.set(key, part);
  }
  S.engine = new Engine(S.gw, S.gh, part, ids);
  part.lut = S.engine.lut;                     // reuse next time (Engine reads lib.lut if present)
}

function showHint() {
  const L = S.lib, hint = $('hint');
  let text = L.kind === 'museum'
    ? 'Tiles: <a href="https://www.artic.edu/open-access/open-access-images" target="_blank" rel="noopener">Art Institute of Chicago, open access (CC0)</a>.'
    : `Tiles: ${L.n.toLocaleString()} of your own pictures. They stay on this device.` + (L.n < 200 ? ' Add 200 or more for a sharper result.' : '');
  if (S.subset) text += ` Made of <b>${escapeHtml(S.wordsText)}</b>: the ${S.subset.length.toLocaleString()} closest tiles.`;
  hint.innerHTML = text;
}
const escapeHtml = (t) => t.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function useLibrary(lib) {
  S.lib = lib;
  S.subset = null; S.wordsText = ''; $('wordsClear').hidden = true;
  uploadAtlas(lib);
  makeEngine();
  $('museum').hidden = lib.kind === 'museum';
  showHint();
  S.dirty = true;
  if (S.frameData && S.mode !== 'idle') reanalyze();
}

// ------------------------------------------------------------------ sampling the source

const mid = document.createElement('canvas'), small = document.createElement('canvas');   // small = 2 px per fine cell
let midCtx, smallCtx;
function setGrid(aspect) {
  const portrait = aspect < 1;
  S.gw = portrait ? 72 : 128; S.gh = portrait ? 128 : 72;
  stage.style.setProperty('--ar', (S.gw / S.gh).toFixed(4));
  mid.width = S.gw * 4; mid.height = S.gh * 4;
  small.width = 2 * S.gw; small.height = 2 * S.gh;
  midCtx = mid.getContext('2d'); smallCtx = small.getContext('2d', { willReadFrequently: true });
  midCtx.imageSmoothingQuality = smallCtx.imageSmoothingQuality = 'high';
  allocGridTextures();
  makeEngine();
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
  smallCtx.drawImage(mid, 0, 0, small.width, small.height);
  return smallCtx.getImageData(0, 0, small.width, small.height).data;
}

const options = (live) => ({ threshold: 26 - $('detail').value, pattern: $('sharp').checked, penalty: true, hysteresis: live, splitStick: live ? 0.85 : 1 });

function reanalyze() {
  if (!S.frameData) return;
  S.engine.resetMemory();
  S.stats.tiles = S.engine.analyze(S.frameData, options(false));
  draw();
  if (S.mode === 'frozen' && S.unique) runUnique();
}

// ------------------------------------------------------------------ each artwork once (frozen only)

let worker = null, uniqueJob = 0;
function stopUnique() { if (worker) { worker.terminate(); worker = null; } }

// Re-cut the frozen frame into as many slots as there are tiles (or as few as the grid allows),
// so that every slot can really get its own artwork. Returns the slot count.
function fitSlotsToTiles() {
  const e = S.engine, base = options(false), cap = Math.max(e.n, (S.gw >> 2) * (S.gh >> 2));
  let lo = 0, hi = 200, best = null;
  for (let it = 0; it < 22; it++) {                // bisection on the detail threshold
    const mid = (lo + hi) / 2;
    e.resetMemory();
    const n = e.analyze(S.frameData, { ...base, threshold: mid });
    if (n <= cap) { best = mid; hi = mid; } else lo = mid;
  }
  e.resetMemory();
  return e.analyze(S.frameData, { ...base, threshold: best ?? 200 });
}

function runUnique() {
  stopUnique();
  const e = S.engine, job = ++uniqueJob;
  const n = fitSlotsToTiles();
  S.stats.tiles = n;
  draw();
  $('badge').textContent = `Placing ${n.toLocaleString()} artworks, each once… (can take 5–15 s)`;
  $('save').disabled = true;
  worker = new Worker('assign-worker.js', { type: 'module' });
  worker.onmessage = (m) => {
    if (job !== uniqueJob || S.mode !== 'frozen') return;
    e.setTiles(m.data.tiles);
    S.uniqueInfo = { uses: m.data.uses, ms: m.data.ms };
    $('badge').textContent = m.data.uses === 1 ? `Each artwork used once · ${n.toLocaleString()} artworks` : `Each picture used at most ${m.data.uses} times`;
    $('save').disabled = false;
    stopUnique();
    draw();
  };
  worker.onerror = () => { $('badge').textContent = 'Could not place the artworks.'; $('save').disabled = false; stopUnique(); };
  worker.postMessage({ slotQLab: e.slotQLab.slice(0, 12 * n), n, tileQLab: e.tileQLab, nTiles: e.n });
}
function setUnique(on) {
  S.unique = on;
  $('unique').setAttribute('aria-pressed', on);
  $('unique').classList.toggle('on', on);
  $('detail').disabled = on;                       // the slot count is set by the number of tiles
  if (on) { S.snapped = S.engine.snapshot(); S.snappedTiles = S.stats.tiles; runUnique(); }
  else {
    stopUnique(); uniqueJob++;
    $('save').disabled = false; $('badge').textContent = 'Your print · zoom in, tap a tile';
    if (S.snapped) { S.engine.restore(S.snapped); S.stats.tiles = S.snappedTiles; S.snapped = null; draw(); }   // the print as it was snapped
  }
}

// ------------------------------------------------------------------ choose tiles with words

let wordsBusy = false;
async function applyWords(text) {
  text = text.trim();
  if (!text || wordsBusy) return;
  wordsBusy = true;
  const hint = $('hint'), L = S.lib, say = (t) => { hint.textContent = t; };
  $('wordsGo').disabled = true;
  try {
    say('Reading your words…');
    const tv = await words.textVector((L.kind === 'museum' ? 'a painting of ' : 'a photo of ') + text, say);
    if (S.lib !== L) throw new Error('library changed');            // the visitor switched tiles while we waited
    const vec = L.vectors || (L.kind === 'museum' ? await words.museumVectors(L.n) : await words.photoVectors(L.image, L.n, L.cols, L.tile, say));
    L.vectors = vec;
    if (S.lib !== L) throw new Error('library changed');
    const want = +$('keep').value;
    const keep = L.kind === 'museum' ? Math.min(want, L.n) : Math.min(want, Math.max(8, Math.round(L.n / 2)));
    S.subset = words.closest(L.vectors, L.n, tv, keep);
    S.wordsText = text;
    $('wordsClear').hidden = false;
    makeEngine(); showHint();
    S.dirty = true;
    if (S.mode === 'frozen') reanalyze();
  } catch (err) {
    if (err.message === 'library changed') showHint();
    else { console.error(err); say('The word model could not be loaded. It needs an internet connection the first time.'); }
  }
  $('wordsGo').disabled = false;
  wordsBusy = false;
}
function clearWords() {
  S.subset = null; S.wordsText = ''; $('wordsClear').hidden = true; $('words').value = '';
  makeEngine(); showHint(); S.dirty = true;
  if (S.mode === 'frozen') reanalyze();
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
  if (!on) {
    stopUnique(); uniqueJob++; S.unique = false; S.snapped = null;
    $('unique').classList.remove('on'); $('unique').setAttribute('aria-pressed', false); $('save').disabled = false; $('detail').disabled = false;
  }
  S.mode = on ? 'frozen' : 'live';
  stage.classList.toggle('frozen', on);
  $('badge').hidden = !on; $('badge').textContent = 'Your print · zoom in, tap a tile';
  $('snap').hidden = on; $('back').hidden = !on; $('save').hidden = !on; $('unique').hidden = !on; $('credit').hidden = true;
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
  const parts = [`${S.stats.tiles.toLocaleString()} tiles`];
  if (S.unique && S.uniqueInfo) parts.push(S.uniqueInfo.uses === 1 ? 'each used once' : `each used at most ${S.uniqueInfo.uses} times`);
  if (S.subset) parts.push(`made of “${S.wordsText}”`);
  if (S.lib.kind === 'museum') parts.push('artworks: Art Institute of Chicago, open access (CC0)');
  c.fillText(parts.join(' · '), out.width - strip * 0.5, canvas.height + strip / 2);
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
$('sharp').onchange = () => { S.dirty = true; if (S.mode === 'frozen') reanalyze(); };
$('unique').onclick = () => S.mode === 'frozen' && setUnique(!S.unique);
$('wordsForm').onsubmit = (e) => { e.preventDefault(); applyWords($('words').value); };
$('wordsClear').onclick = clearWords;
$('keep').onchange = () => { if (S.subset) applyWords(S.wordsText); };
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
