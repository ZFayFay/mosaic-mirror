// Mosaic Mirror: camera (or photo) in, live mosaic out, on the whole screen. Everything runs in this page.
//
// Booth layout: tiny tiles inside the print frame (and wherever there is detail), tiles growing in steps of 2x
// toward the edges of the screen, each small picture recoloured toward the colour it stands for,
// and a slow colour shift over the whole picture.
// '?v7' makes browsers fetch the new files after an update instead of an old saved copy.
import { Engine } from './engine.js?v7';
import * as words from './words.js?v7';

const $ = (id) => document.getElementById(id);
const stage = $('stage'), canvas = $('view'), msg = $('msg'), frameEl = $('frame');
const params = new URLSearchParams(location.search);

const MAX_LEVEL = 4;                 // biggest tile = 16 x 16 fine cells
const HD_FROM = 3;                   // tiles of 8 x 8 cells and more use the high-resolution set
const CELL_CSS = +(params.get('cell') || 11);   // size of the smallest tile on screen, in CSS pixels
const SHIFT_PERIOD = 45;             // seconds for one full turn of the colour shift
const SHIFT_SAT = 1.25;              // colour boost while shifting
const VIVID_SAT = 1.35;              // "Vivid": colour boost after stretching the contrast

const S = {
  mode: 'idle',            // idle | live | frozen
  kind: null,              // camera | photo | demo
  source: null,            // <video>, bitmap, or demo canvas
  gw: 128, gh: 80,         // fine grid (multiples of 16)
  lib: null, museum: null, // current tile library; the default (museum) set
  sets: {}, custom: null,  // built-in tile sets loaded so far; the visitor's own photos
  engine: null,
  view: { x: 0, y: 0, w: 1, h: 1 },   // part of the grid on screen (0..1)
  frame: null,             // print frame in fine cells: { x, y, w, h }
  shape: 'group',          // group (landscape print) | solo (portrait print)
  frameData: null,         // last sampled frame (for re-analysis while frozen)
  subset: null, wordsText: '',
  unique: false, uniqueInfo: null,
  exporting: false,
  t0: performance.now(),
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
uniform sampler2D uAtlas, uIndex, uColor, uHd, uHdMap;
uniform vec2 uGrid, uAtlasGrid, uHdGrid;  // fine grid size; atlas columns and rows; HD atlas columns and rows
uniform float uTilePx, uHdPx, uTint, uGap, uHdFrom, uHasHd;
uniform vec4 uView;                       // x, y, w, h of the visible part of the grid (0..1)
in vec2 uv; out vec4 o;

// One tile of an atlas: sharp texture (mipmapped, never bleeding into the neighbour) and the tile's mean colour.
vec3 tileColor(sampler2D atlas, vec2 grid, float px, vec2 tile, vec2 local, vec2 gx, vec2 gy, out vec3 mean) {
  float texels = max(1.0, max(length(gx), length(gy)) * px);
  float m = min(0.5, texels / px);
  mean = textureLod(atlas, (tile + 0.5) / grid, log2(px)).rgb;       // the 1-texel mip level = the tile's mean
  return textureGrad(atlas, (tile + clamp(local, m, 1.0 - m)) / grid, gx / grid, gy / grid).rgb;
}

void main(){
  vec2 q = uView.xy + uv * uView.zw;
  if (q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) { o = vec4(0.03, 0.03, 0.025, 1.0); return; }
  vec2 cell = q * uGrid;
  ivec2 fc = ivec2(min(floor(cell), uGrid - 1.0));
  vec4 d = texelFetch(uIndex, fc, 0);
  float id = floor(d.r * 255.0 + 0.5) + 256.0 * floor(d.g * 255.0 + 0.5);
  float level = floor(d.b * 255.0 + 0.5);
  float size = exp2(level);
  vec2 local = fract(cell / size);                         // position inside the tile, 0..1
  vec2 gx = dFdx(cell) / size, gy = dFdy(cell) / size;     // smooth derivatives (fract() would break mipmaps)
  vec3 mean, c;
  vec4 hd = uHasHd > 0.5 ? texelFetch(uHdMap, ivec2(int(id), 0), 0) : vec4(0.0);
  if (level >= uHdFrom && hd.b > 0.5) {
    c = tileColor(uHd, uHdGrid, uHdPx, floor(hd.rg * 255.0 + 0.5), local, gx, gy, mean);
  } else {
    c = tileColor(uAtlas, uAtlasGrid, uTilePx, vec2(mod(id, uAtlasGrid.x), floor(id / uAtlasGrid.x)), local, gx, gy, mean);
  }
  // recolour: keep the picture's detail, move its mean colour toward the colour this tile stands for
  c = clamp(c + (texelFetch(uColor, fc, 0).rgb - mean) * uTint, 0.0, 1.0);
  // grout: a thin dark line around every tile, about 1.5 screen pixels wide
  vec2 edge = min(local, 1.0 - local) / max(vec2(length(gx), length(gy)), 1e-6);
  c *= mix(1.0 - uGap, 1.0, smoothstep(0.35, 1.5, min(edge.x, edge.y)));
  o = vec4(c, 1.0);
}`;

function shader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
let prog, U = {}, tex = {};
const UNITS = { atlas: 0, index: 1, color: 2, hd: 3, hdMap: 4 };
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
  for (const n of ['uAtlas', 'uIndex', 'uColor', 'uHd', 'uHdMap', 'uGrid', 'uAtlasGrid', 'uHdGrid', 'uTilePx', 'uHdPx', 'uTint', 'uGap', 'uHdFrom', 'uHasHd', 'uView'])
    U[n] = gl.getUniformLocation(prog, n);
  for (const [n, unit] of Object.entries(UNITS)) {
    tex[n] = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex[n]);
    gl.uniform1i(U['u' + n[0].toUpperCase() + n.slice(1)], unit);
    nearest();
  }
  gl.uniform1f(U.uHdFrom, HD_FROM);
  gl.uniform1f(U.uHasHd, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
}
function nearest() {
  for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}
function mipmapped(image) {
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

function uploadAtlas(lib) {
  gl.activeTexture(gl.TEXTURE0 + UNITS.atlas);
  mipmapped(lib.image);
  gl.uniform2f(U.uAtlasGrid, lib.cols, lib.rows);
  gl.uniform1f(U.uTilePx, lib.tile);
  uploadHd(lib);
}

// High-resolution versions of some tiles, used for the big tiles. hdMap: per atlas tile, where its HD copy is.
function uploadHd(lib) {
  const hd = lib.hd;
  gl.uniform1f(U.uHasHd, hd && hd.image ? 1 : 0);
  if (!hd || !hd.image) return;
  gl.activeTexture(gl.TEXTURE0 + UNITS.hd);
  mipmapped(hd.image);
  gl.uniform2f(U.uHdGrid, hd.cols, hd.rows || hd.cols);
  gl.uniform1f(U.uHdPx, hd.tile);
  const map = new Uint8Array(lib.n * 4);
  hd.ids.forEach((id, k) => { map[4 * id] = k % hd.cols; map[4 * id + 1] = Math.floor(k / hd.cols); map[4 * id + 2] = 255; map[4 * id + 3] = 255; });
  gl.activeTexture(gl.TEXTURE0 + UNITS.hdMap);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, lib.n, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, map);
  nearest();
}

function allocGridTextures() {
  for (const n of ['index', 'color']) {
    gl.activeTexture(gl.TEXTURE0 + UNITS[n]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S.gw, S.gh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    nearest();
  }
  gl.uniform2f(U.uGrid, S.gw, S.gh);
}

function draw() {
  const e = S.engine;
  gl.activeTexture(gl.TEXTURE0 + UNITS.index);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S.gw, S.gh, gl.RGBA, gl.UNSIGNED_BYTE, e.index);
  gl.activeTexture(gl.TEXTURE0 + UNITS.color);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, S.gw, S.gh, gl.RGBA, gl.UNSIGNED_BYTE, e.color);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform1f(U.uTint, $('tint').value / 100);
  gl.uniform1f(U.uGap, $('gaps').checked ? 0.8 : 0);
  gl.uniform4f(U.uView, S.view.x, S.view.y, S.view.w, S.view.h);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ------------------------------------------------------------------ layout: grid, canvas, print frame, tile-size caps

// The grid follows the window: smallest tile about CELL_CSS pixels, both sides multiples of 16.
function gridForWindow() {
  const W = innerWidth, H = innerHeight, step = 1 << MAX_LEVEL;
  const gh = Math.max(48, Math.min(192, Math.round(H / CELL_CSS / step) * step));
  const gw = Math.max(48, Math.min(256, Math.round((gh * W / H) / step) * step));
  return [gw, gh];
}

function fitCanvas() {
  if (S.exporting) return false;
  const W = innerWidth, H = innerHeight, ar = S.gw / S.gh;
  const cw = Math.max(W, H * ar), ch = cw / ar;                     // cover: the wall fills the window, a few cells may fall off the edges
  canvas.style.width = cw + 'px'; canvas.style.height = ch + 'px';
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(cw * dpr), h = Math.round(ch * dpr);
  placeFrame();
  if (canvas.width === w && canvas.height === h) return false;
  canvas.width = w; canvas.height = h;
  return true;
}

// Print frame, in fine cells, centred. Group = landscape 3:2, Solo = portrait 4:5.
function computeFrame() {
  const { gw, gh } = S;
  let h, w;
  if (S.shape === 'solo') { h = Math.round(gh * 0.72); w = Math.round(h * 0.8); }
  else { h = Math.round(gh * 0.6); w = Math.round(h * 1.5); }
  if (w > gw * 0.66) { w = Math.round(gw * 0.66); h = Math.round(S.shape === 'solo' ? w / 0.8 : w / 1.5); }
  w -= w % 4; h -= h % 4;                                        // aligned to 4 cells, so 4x4 tiles never cross its edge
  const x = Math.round((gw - w) / 8) * 4, y = Math.round((gh - h) / 8) * 4;
  S.frame = { x, y, w, h };
}

// Allowed tile sizes per fine cell. Inside the frame: the two smallest sizes; then bigger steps away from it.
// A small random wobble per 16-cell block keeps the rings from looking like rings.
function computeCaps() {
  const { gw, gh, frame: f } = S;
  const minC = new Uint8Array(gw * gh), maxC = new Uint8Array(gw * gh);
  const hash = (bx, by) => { const v = Math.sin(bx * 127.1 + by * 311.7) * 43758.5453; return v - Math.floor(v); };
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const dx = Math.max(f.x - x, 0, x - (f.x + f.w - 1)), dy = Math.max(f.y - y, 0, y - (f.y + f.h - 1));
    const d = Math.hypot(dx, dy) / f.h;
    let [lo, hi] = d === 0 ? [0, 1] : d < 0.1 ? [0, 2] : d < 0.25 ? [1, 3] : d < 0.45 ? [2, 4] : [3, 4];
    if (d > 0) {
      const r = hash(x >> MAX_LEVEL, y >> MAX_LEVEL);
      if (r < 0.35) lo = Math.max(0, lo - 1);
      if (r > 0.8) hi = Math.max(lo, hi - 1);
    }
    minC[y * gw + x] = lo; maxC[y * gw + x] = hi;
  }
  S.engine.setCaps(minC, maxC);
}

// Where the frame sits on screen, given the current view.
function placeFrame() {
  const f = S.frame;
  if (!f || S.mode === 'idle') { frameEl.hidden = true; return; }
  const r = canvas.getBoundingClientRect(), v = S.view;
  const sx = (cx) => r.left + ((cx / S.gw - v.x) / v.w) * r.width, sy = (cy) => r.top + ((cy / S.gh - v.y) / v.h) * r.height;
  Object.assign(frameEl.style, { left: sx(f.x) + 'px', top: sy(f.y) + 'px', width: sx(f.x + f.w) - sx(f.x) + 'px', height: sy(f.y + f.h) - sy(f.y) + 'px' });
  frameEl.hidden = false;
}

function setShape(shape) {
  S.shape = shape;
  $('solo').setAttribute('aria-pressed', shape === 'solo'); $('group').setAttribute('aria-pressed', shape === 'group');
  if (S.mode === 'idle') return;
  computeFrame(); computeCaps(); S.engine.resetMemory(); S.dirty = true;
  if (S.mode === 'frozen') { S.view = viewForFrame(); reanalyze(); }
  placeFrame();
}

// ------------------------------------------------------------------ tiles

async function loadImage(src) { const im = new Image(); im.src = src; await im.decode(); return im; }

// Built-in tile sets. Each lives in its own folder with the same files (tiles.json, atlas.jpg, hd.json, atlas_hd.jpg, clip.bin).
const SETS = {
  art: { dir: 'tiles/', prompt: 'a painting of ', linkText: 'See it at the Art Institute of Chicago',
         credit: 'Tiles: <a href="https://www.artic.edu/open-access/open-access-images" target="_blank" rel="noopener">Art Institute of Chicago, open access (CC0)</a>.',
         print: 'artworks: Art Institute of Chicago, open access (CC0)' },
  nasa: { dir: 'tiles/nasa/', prompt: 'a photo of ', linkText: 'See it in the NASA library',
          credit: 'Tiles: <a href="https://images.nasa.gov/" target="_blank" rel="noopener">NASA Image and Video Library</a> (not endorsed by NASA).',
          print: 'images: NASA Image and Video Library (not endorsed by NASA)' },
};

async function loadSet(id) {
  if (S.sets[id]) return S.sets[id];
  const def = SETS[id], info = await (await fetch(def.dir + 'tiles.json?v7')).json();
  const image = await loadImage(def.dir + 'atlas.jpg');
  const rgb = new Float64Array(info.tiles.length * 3), quarters = new Float64Array(info.tiles.length * 12);
  info.tiles.forEach((t, i) => { rgb.set(t.rgb, 3 * i); quarters.set(t.q, 12 * i); });
  const lib = { kind: 'set', set: id, ...def, n: info.tiles.length, cols: info.cols, rows: info.rows, tile: info.tile, rgb, quarters,
                meta: info.tiles, image, artworkUrl: info.artwork_url, hd: null };
  // the HD set loads in the background; the wall works without it
  (async () => {
    try {
      const hd = await (await fetch(def.dir + 'hd.json?v7')).json();
      lib.hd = { ids: hd.ids, cols: hd.cols, tile: hd.tile, image: await loadImage(def.dir + 'atlas_hd.jpg') };
      if (S.lib === lib) {
        uploadHd(lib);
        if (S.mode === 'live') { makeEngine(); S.dirty = true; }
        else if (S.mode === 'frozen') S.rebuildOnLive = true;    // never swap the engine under a frozen print
      }
    } catch (e) { console.warn('HD tiles not loaded', e); }
  })();
  S.sets[id] = lib;
  return lib;
}

// The tile set menu: Art, NASA, and "My photos" once the visitor has picked some.
async function chooseSet(value) {
  const hint = $('hint');
  if (value === 'mine') { if (S.custom) useLibrary(S.custom); else $('folderIn').click(); syncSetMenu(); return; }
  try {
    if (!S.sets[value]) hint.textContent = 'Loading tiles…';
    useLibrary(await loadSet(value));
  } catch (e) { console.error(e); hint.textContent = 'Those tiles could not be loaded.'; }
}
function syncSetMenu() {
  const sel = $('tileset');
  sel.querySelector('option[value="mine"]').textContent = S.custom ? `My photos (${S.custom.n.toLocaleString()})` : 'My photos…';
  sel.value = S.lib.kind === 'custom' ? 'mine' : S.lib.set;
}

// Build a tile library from the visitor's own pictures (picked one by one, as a folder, or dropped).
// Files are read on this device and never leave the page. Up to 4,096 photos; from a bigger folder,
// 4,096 are taken evenly across it. 256 of them, spread across the set, also get a 256 px copy for big tiles.
const IMAGE_EXT = /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif|tiff?)$/i;
const isImage = (f) => (f.type.startsWith('image/') || IMAGE_EXT.test(f.name)) && !f.name.startsWith('.')
  && !(f.webkitRelativePath || f.relPath || '').split('/').some((part) => part.startsWith('.'));   // skip hidden files and folders

async function decode(file, width) {
  try { return await createImageBitmap(file, { resizeWidth: width, resizeQuality: 'medium' }); }   // fast: decodes small
  catch { return await createImageBitmap(file); }                                                  // browsers without resize options
}

async function libraryFromFiles(fileList, onProgress) {
  const T = 64, cols = 64, maxTiles = 4096, HT = 256, HC = 16, HD_MAX = HC * HC;
  let files = [...fileList].filter(isImage);
  if (!files.length) throw new Error('No photos found there.');
  if (files.length > maxTiles) { const step = files.length / maxTiles; files = Array.from({ length: maxTiles }, (_, k) => files[Math.floor(k * step)]); }
  const hdStride = Math.max(1, Math.ceil(files.length / HD_MAX));
  const rows = Math.ceil(files.length / cols);
  const atlas = document.createElement('canvas');
  atlas.width = cols * T; atlas.height = rows * T;
  const ctx = atlas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  const hdRows = Math.ceil(Math.min(HD_MAX, Math.ceil(files.length / hdStride)) / HC);
  const hdCanvas = document.createElement('canvas');
  hdCanvas.width = HC * HT; hdCanvas.height = hdRows * HT;
  const hctx = hdCanvas.getContext('2d');
  hctx.imageSmoothingQuality = 'high';
  const rgb = [], quarters = [], meta = [], hdIds = [];
  let skipped = 0;
  const B = 6;                                          // decode a few at a time
  for (let b = 0; b < files.length; b += B) {
    const batch = files.slice(b, b + B);
    const bmps = await Promise.all(batch.map((f, j) => decode(f, (b + j) % hdStride === 0 ? 384 : 128).catch(() => null)));
    bmps.forEach((bmp, j) => {
      if (!bmp) { skipped++; return; }                  // a file the browser cannot read (for example HEIC outside Safari)
      const f = batch[j], i = meta.length, m = Math.min(bmp.width, bmp.height), sx = (bmp.width - m) / 2, sy = (bmp.height - m) / 2;
      const dx = (i % cols) * T, dy = Math.floor(i / cols) * T;
      ctx.drawImage(bmp, sx, sy, m, m, dx, dy, T, T);
      if ((b + j) % hdStride === 0 && hdIds.length < hdRows * HC) {
        const k = hdIds.length; hctx.drawImage(bmp, sx, sy, m, m, (k % HC) * HT, Math.floor(k / HC) * HT, HT, HT); hdIds.push(i);
      }
      bmp.close();
      const px = ctx.getImageData(dx, dy, T, T).data;
      const q = new Float64Array(12);                   // quarter colours: TL, TR, BL, BR
      for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
        const p = 4 * (y * T + x), k = 3 * (2 * (y >= T / 2) + (x >= T / 2));
        q[k] += px[p]; q[k + 1] += px[p + 1]; q[k + 2] += px[p + 2];
      }
      const per = (T * T) / 4;
      for (let k = 0; k < 12; k++) q[k] /= per;
      rgb.push((q[0] + q[3] + q[6] + q[9]) / 4, (q[1] + q[4] + q[7] + q[10]) / 4, (q[2] + q[5] + q[8] + q[11]) / 4);
      quarters.push(...q);
      meta.push({ t: f.webkitRelativePath || f.relPath || f.name });
    });
    onProgress(Math.min(files.length, b + B), files.length);
    await new Promise(requestAnimationFrame);
  }
  if (!meta.length) throw new Error(`None of those ${files.length} files could be read. HEIC photos open in Safari, or export them as JPEG.`);
  return { kind: 'custom', n: meta.length, cols, rows, tile: T, rgb: new Float64Array(rgb), quarters: new Float64Array(quarters), meta, image: atlas, skipped,
           hd: { ids: hdIds, cols: HC, rows: hdRows, tile: HT, image: hdCanvas } };
}

// All files inside dropped folders (and loose dropped files), walking subfolders.
async function filesFromDrop(items) {
  const out = [], walk = async (entry, path) => {
    if (entry.isFile) { const f = await new Promise((res, rej) => entry.file(res, rej)).catch(() => null); if (f) { f.relPath = path + f.name; out.push(f); } return; }
    if (!entry.isDirectory) return;
    const reader = entry.createReader();
    for (;;) {                                          // readEntries returns the folder in chunks
      const batch = await new Promise((res, rej) => reader.readEntries(res, rej)).catch(() => []);
      if (!batch.length) break;
      for (const e of batch) await walk(e, path + entry.name + '/');
    }
  };
  for (const e of items.map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean)) await walk(e, '');
  return out;
}

async function loadOwnPhotos(files) {
  const hint = $('hint');
  try {
    const lib = await libraryFromFiles(files, (i, n) => { hint.textContent = `Reading your photos… ${i.toLocaleString()} of ${n.toLocaleString()}`; });
    S.custom = lib;
    useLibrary(lib);
    if (lib.skipped) hint.textContent += ` ${lib.skipped} ${lib.skipped === 1 ? 'file' : 'files'} could not be read (HEIC photos open in Safari).`;
  } catch (err) { hint.textContent = err.message; }
}

// The engine works on the whole library, or on the tiles chosen with words.
// Lookup tables are cached per (library, subset), so switching source or window size does not rebuild them.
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
  if (L.hd && !part.hd) {                        // HD tiles, as tile numbers inside this (sub)library (may arrive later)
    const has = new Set(L.hd.ids), local = [];
    (ids || Array.from({ length: L.n }, (_, i) => i)).forEach((t, i) => { if (has.has(t)) local.push(i); });
    part.hd = { local, fromLevel: HD_FROM };
  }
  S.engine = new Engine(S.gw, S.gh, part, ids, { maxLevel: MAX_LEVEL, hd: part.hd, penaltyRadius: 4 });
  part.lut = S.engine.lut;                     // reuse next time (the Engine also stores the HD table in part.hd.lut)
  if (S.frame) computeCaps();
}

function showHint() {
  const L = S.lib, hint = $('hint');
  let text = L.kind === 'set'
    ? L.credit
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
  syncSetMenu();
  showHint();
  S.dirty = true;
  if (S.frameData && S.mode !== 'idle') reanalyze();
}

// ------------------------------------------------------------------ sampling the source

const mid = document.createElement('canvas'), small = document.createElement('canvas');   // small = 2 px per fine cell
let midCtx, smallCtx;
function setGrid(gw, gh) {
  S.gw = gw; S.gh = gh;
  mid.width = S.gw * 4; mid.height = S.gh * 4;
  small.width = 2 * S.gw; small.height = 2 * S.gh;
  midCtx = mid.getContext('2d'); smallCtx = small.getContext('2d', { willReadFrequently: true });
  midCtx.imageSmoothingQuality = smallCtx.imageSmoothingQuality = 'high';
  allocGridTextures();
  computeFrame();
  makeEngine();
  S.view = { x: 0, y: 0, w: 1, h: 1 };
  S.frameData = null; S.dirty = true;            // the old frame has the old size
  fitCanvas();
}

function sourceSize() {
  const s = S.source;
  return [s.videoWidth || s.naturalWidth || s.width, s.videoHeight || s.naturalHeight || s.height];
}

// Hue rotation and saturation as 3 x 3 matrices on sRGB values (the same matrices as CSS filters).
function shiftMatrix(deg, sat) {
  const a = Math.cos(deg * Math.PI / 180), b = Math.sin(deg * Math.PI / 180);
  const H = [0.213 + 0.787 * a - 0.213 * b, 0.715 - 0.715 * a - 0.715 * b, 0.072 - 0.072 * a + 0.928 * b,
             0.213 - 0.213 * a + 0.143 * b, 0.715 + 0.285 * a + 0.140 * b, 0.072 - 0.072 * a - 0.283 * b,
             0.213 - 0.213 * a - 0.787 * b, 0.715 - 0.715 * a + 0.715 * b, 0.072 + 0.928 * a + 0.072 * b];
  const s = sat, Sm = [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s,
                       0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s,
                       0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s];
  const M = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[3 * r + c] = Sm[3 * r] * H[c] + Sm[3 * r + 1] * H[3 + c] + Sm[3 * r + 2] * H[6 + c];
  return M;
}
function applyShift(px, t) {
  const M = shiftMatrix((360 * t / SHIFT_PERIOD) % 360, SHIFT_SAT);
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i], g = px[i + 1], b = px[i + 2];
    px[i] = M[0] * r + M[1] * g + M[2] * b; px[i + 1] = M[3] * r + M[4] * g + M[5] * b; px[i + 2] = M[6] * r + M[7] * g + M[8] * b;   // Uint8Clamped clamps
  }
}

// "Vivid": webcam pictures are flat. Stretch the brightness so the darkest 2% become black and the brightest 2%
// white (the same stretch for R, G and B, so hues stay put), then boost colour. The stretch is smoothed over
// frames so it does not pump. This helps an orange bag, a blue shirt and skin come out as different colours.
const levels = { lo: 0, hi: 255 };
function applyVivid(px, smooth) {
  const hist = new Uint32Array(256);
  for (let i = 0; i < px.length; i += 4) hist[(px[i] * 77 + px[i + 1] * 150 + px[i + 2] * 29) >> 8]++;
  const n = px.length / 4;
  let acc = 0, lo = 0, hi = 255;
  for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= n * 0.02) { lo = v; break; } }
  acc = 0;
  for (let v = 255; v >= 0; v--) { acc += hist[v]; if (acc >= n * 0.02) { hi = v; break; } }
  if (hi - lo < 40) { const m = (hi + lo) / 2; lo = m - 20; hi = m + 20; }        // never stretch a flat picture to noise
  const k = smooth ? 0.15 : 1;
  levels.lo += k * (lo - levels.lo); levels.hi += k * (hi - levels.hi);
  const a = 255 / (levels.hi - levels.lo), b = -levels.lo * a, M = shiftMatrix(0, VIVID_SAT);
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i] * a + b, g = px[i + 1] * a + b, bl = px[i + 2] * a + b;
    px[i] = M[0] * r + M[1] * g + M[2] * bl; px[i + 1] = M[3] * r + M[4] * g + M[5] * bl; px[i + 2] = M[6] * r + M[7] * g + M[8] * bl;
  }
}

// Fill the grid with the source ("cover" crop), shrink it in two steps, then boost and shift its colours if asked.
function sample() {
  const [sw, sh] = sourceSize(), ar = S.gw / S.gh;
  let cw = sw, ch = sh;
  if (sw / sh > ar) cw = sh * ar; else ch = sw / ar;
  midCtx.save();
  if (S.kind === 'camera') { midCtx.translate(mid.width, 0); midCtx.scale(-1, 1); }      // mirror, like a mirror
  midCtx.drawImage(S.source, (sw - cw) / 2, (sh - ch) / 2, cw, ch, 0, 0, mid.width, mid.height);
  midCtx.restore();
  smallCtx.drawImage(mid, 0, 0, small.width, small.height);
  const px = smallCtx.getImageData(0, 0, small.width, small.height).data;
  if ($('vivid').checked) applyVivid(px, S.kind !== 'photo');
  if ($('shift').checked) applyShift(px, (performance.now() - S.t0) / 1000);
  return px;
}

const options = (live) => ({ threshold: 26 - $('detail').value, pattern: $('sharp').checked, penalty: true, hysteresis: live, splitStick: live ? 0.85 : 1 });

function reanalyze() {
  if (!S.frameData || S.frameData.length !== 16 * S.gw * S.gh) return;
  S.engine.resetMemory();
  S.stats.tiles = S.engine.analyze(S.frameData, options(false));
  draw();
  if (S.mode === 'frozen' && S.unique) { S.snapped = S.engine.snapshot(); S.snappedTiles = S.stats.tiles; runUnique(); }
}

// ------------------------------------------------------------------ each artwork once (frozen only)

let worker = null, uniqueJob = 0;
function stopUnique() { if (worker) { worker.terminate(); worker = null; } }

function setBadge(text) { frameEl.querySelector('span').textContent = text; }

// The slots that make up the print: every slot that touches the print frame.
function printSlots() {
  const e = S.engine, f = S.frame, out = [];
  for (let c = 0; c < e.count; c++) {
    const x = e.slots[3 * c], y = e.slots[3 * c + 1], sz = 1 << e.slots[3 * c + 2];
    if (x < f.x + f.w && x + sz > f.x && y < f.y + f.h && y + sz > f.y) out.push(c);
  }
  return out;
}

// Each artwork once, inside the print: the slots keep their sizes, only the choice of artworks changes.
// With more slots than artworks, each artwork is used as few times as possible.
function runUnique() {
  stopUnique();
  const e = S.engine, job = ++uniqueJob, ids = printSlots(), n = ids.length;
  const q = new Float64Array(12 * n);
  ids.forEach((c, k) => q.set(e.slotQLab.subarray(12 * c, 12 * c + 12), 12 * k));
  setBadge(`PLACING ${n.toLocaleString()} ARTWORKS… (5–20 S)`);
  $('save').disabled = true;
  worker = new Worker('assign-worker.js?v7', { type: 'module' });
  worker.onmessage = (m) => {
    if (job !== uniqueJob || S.mode !== 'frozen') return;
    e.setTilesAt(ids, m.data.tiles);
    S.uniqueInfo = { uses: m.data.uses, ms: m.data.ms, slots: n };
    setBadge(m.data.uses === 1 ? 'EACH ARTWORK ONCE' : `EACH USED ≤ ${m.data.uses} TIMES`);
    $('save').disabled = false;
    stopUnique();
    draw();
  };
  worker.onerror = () => { setBadge('COULD NOT PLACE THE ARTWORKS'); $('save').disabled = false; stopUnique(); };
  worker.postMessage({ slotQLab: q, n, tileQLab: e.tileQLab, nTiles: e.n });
}
function setUnique(on) {
  S.unique = on;
  $('unique').setAttribute('aria-pressed', on);
  $('unique').classList.toggle('on', on);
  if (on) { S.snapped = S.engine.snapshot(); S.snappedTiles = S.stats.tiles; runUnique(); }
  else {
    stopUnique(); uniqueJob++;
    $('save').disabled = false; setBadge('YOUR PRINT');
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
    const tv = await words.textVector((L.kind === 'set' ? L.prompt : 'a photo of ') + text, say);
    if (S.lib !== L) throw new Error('library changed');            // the visitor switched tiles while we waited
    const vec = L.vectors || (L.kind === 'set' ? await words.setVectors(L.dir, L.n) : await words.photoVectors(L.image, L.n, L.cols, L.tile, say));
    L.vectors = vec;
    if (S.lib !== L) throw new Error('library changed');
    const want = +$('keep').value;
    const keep = L.kind === 'set' ? Math.min(want, L.n) : Math.min(want, Math.max(8, Math.round(L.n / 2)));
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
  if (S.kind === 'photo' && !$('shift').checked) {       // a still picture without colour shift: work only when something changed
    if (!S.dirty) { if (resized) draw(); return; }
    S.dirty = false;
  }
  const t0 = performance.now();
  S.frameData = sample();
  S.stats.tiles = S.engine.analyze(S.frameData, options(true));
  const t1 = performance.now();
  draw();
  const t2 = performance.now();
  const st = S.stats;
  st.analyzeMs += 0.1 * (t1 - t0 - st.analyzeMs); st.drawMs += 0.1 * (t2 - t1 - st.drawMs);
  if (last) st.fps += 0.1 * (1000 / (t - last) - st.fps);
  last = t; st.frames++;
  if (!$('fps').hidden) $('fps').textContent = `${st.fps.toFixed(0)} fps · ${st.tiles} tiles · ${S.gw}x${S.gh} grid · ${(st.analyzeMs + st.drawMs).toFixed(1)} ms`;
}

// A synthetic moving picture, for people without a camera and for the automated check.
const demo = document.createElement('canvas');
demo.width = 640; demo.height = 400;
function drawDemo(t) {
  const c = demo.getContext('2d'), s = t / 1000, W = demo.width, H = demo.height;
  const g = c.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, '#d8c9a8'); g.addColorStop(1, '#5d7f8f');
  c.fillStyle = g; c.fillRect(0, 0, W, H);
  // a head and shoulders that sway a little
  const x = W / 2 + 30 * Math.sin(s * 0.6);
  c.fillStyle = '#2b2622'; c.beginPath(); c.ellipse(x, H * 1.02, 170, 120, 0, Math.PI, 0); c.fill();
  c.fillStyle = '#c98f6b'; c.beginPath(); c.ellipse(x, H * 0.48, 70, 92, 0, 0, 7); c.fill();
  c.fillStyle = '#3a2a1f'; c.beginPath(); c.ellipse(x, H * 0.34, 76, 42, 0, Math.PI, 0); c.fill();
  c.fillStyle = '#251c16'; for (const dx of [-26, 26]) { c.beginPath(); c.arc(x + dx, H * 0.47, 7, 0, 7); c.fill(); }
  c.strokeStyle = '#8a4d3d'; c.lineWidth = 5; c.beginPath(); c.arc(x, H * 0.55, 22, 0.2, Math.PI - 0.2); c.stroke();
}

// ------------------------------------------------------------------ modes

function goLive(kind, source) {
  S.kind = kind; S.source = source; S.mode = 'live'; S.dirty = true;
  setGrid(...gridForWindow());
  for (const id of ['start']) $(id).hidden = true;
  for (const id of ['dock', 'bar']) $(id).hidden = false;
  $('rec').hidden = !(canvas.captureStream && window.MediaRecorder);
  setFrozen(false);
}

// The view that shows the whole print frame, with a margin. The canvas has the grid's shape, so w = h keeps it.
function viewForFrame() {
  const r = canvas.getBoundingClientRect();
  const visW = Math.min(1, innerWidth / r.width), visH = Math.min(1, innerHeight / r.height);   // part of the canvas inside the window
  const f = S.frame, s = Math.min(1, Math.max(f.w / S.gw / visW, f.h / S.gh / visH) * 1.12);
  const cx = (f.x + f.w / 2) / S.gw, cy = (f.y + f.h / 2) / S.gh;
  return { w: s, h: s, x: Math.max(0, Math.min(1 - s, cx - s / 2)), y: Math.max(0, Math.min(1 - s, cy - s / 2)) };
}

function setFrozen(on) {
  if (!on) {
    stopUnique(); uniqueJob++; S.unique = false; S.snapped = null;
    $('unique').classList.remove('on'); $('unique').setAttribute('aria-pressed', false); $('save').disabled = false;
  }
  S.mode = on ? 'frozen' : 'live';
  stage.classList.toggle('frozen', on);
  setBadge('YOUR PRINT');
  $('dock').hidden = on; $('printbar').hidden = !on; $('credit').hidden = true;
  frameEl.classList.add('animate');
  setTimeout(() => frameEl.classList.remove('animate'), 500);
  if (on) { S.view = viewForFrame(); draw(); }
  else {
    S.view = { x: 0, y: 0, w: 1, h: 1 };
    if (S.rebuildOnLive) { S.rebuildOnLive = false; makeEngine(); }
    S.engine && S.engine.resetMemory();
  }
  placeFrame();
}

let starting = false;
async function startCamera() {
  if (starting || !S.lib) return;
  starting = true;
  msg.textContent = 'Waiting for the camera…';
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: 'user' }, audio: false });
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
  setStudio(false);
  $('start').hidden = false; $('dock').hidden = true; $('printbar').hidden = true; $('bar').hidden = true; frameEl.hidden = true;
  msg.textContent = '';
}

function setStudio(open) {
  $('studio').classList.toggle('open', open);
  $('studioBtn').setAttribute('aria-expanded', open);
}

// ------------------------------------------------------------------ print, recording

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function savePrint() {
  // Re-draw only the print frame, large (up to 64 px per fine cell, 4,096 px on the long side), with a credit strip.
  const f = S.frame, max = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), 4096);
  const cell = Math.max(8, Math.min(64, Math.floor(max / Math.max(f.w, f.h))));
  const keep = { w: canvas.width, h: canvas.height, view: S.view };
  S.exporting = true;
  try {
  canvas.width = f.w * cell; canvas.height = f.h * cell;
  if (gl.drawingBufferWidth < canvas.width || gl.drawingBufferHeight < canvas.height) {   // the browser gave a smaller buffer
    const k = Math.min(gl.drawingBufferWidth / canvas.width, gl.drawingBufferHeight / canvas.height);
    canvas.width = Math.floor(canvas.width * k); canvas.height = Math.floor(canvas.height * k);
  }
  S.view = { x: f.x / S.gw, y: f.y / S.gh, w: f.w / S.gw, h: f.h / S.gh };
  draw();
  const out = document.createElement('canvas'), strip = Math.round(Math.max(canvas.width, canvas.height) * 0.03);
  out.width = canvas.width; out.height = canvas.height + strip;
  const c = out.getContext('2d');
  c.drawImage(canvas, 0, 0);
  c.fillStyle = '#0b0a08'; c.fillRect(0, canvas.height, out.width, strip);
  c.fillStyle = '#efe9dc'; c.font = `${Math.round(strip * 0.5)}px Georgia, serif`; c.textBaseline = 'middle';
  c.fillText('Mosaic Mirror', strip * 0.5, canvas.height + strip / 2);
  c.textAlign = 'right'; c.fillStyle = '#a39a88'; c.font = `${Math.round(strip * 0.36)}px system-ui, sans-serif`;
  const parts = [];
  if (S.unique && S.uniqueInfo) parts.push(S.uniqueInfo.uses === 1 ? 'each artwork used once' : `each used at most ${S.uniqueInfo.uses} times`);
  if (S.subset) parts.push(`made of “${S.wordsText}”`);
  if (S.lib.kind === 'set') parts.push(S.lib.print);
  c.fillText(parts.join(' · '), out.width - strip * 0.5, canvas.height + strip / 2);
  S.lastPrint = [out.width, out.height];
  out.toBlob((b) => download(b, 'mosaic-mirror-print.png'), 'image/png');
  } finally {
    canvas.width = keep.w; canvas.height = keep.h; S.view = keep.view;
    S.exporting = false;
    draw();
  }
}

let recorder = null, recTimer = 0;
function record() {
  if (recorder) { recorder.stop(); return; }
  const type = ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find((t) => MediaRecorder.isTypeSupported(t));
  if (!type) return;
  const chunks = [];
  recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 10e6 });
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
  const v = S.view, ratio = v.h / v.w;
  v.w = Math.max(1 / 60, Math.min(1, v.w)); v.h = v.w * ratio;
  if (v.h > 1) { v.h = 1; v.w = 1 / ratio; }
  v.x = Math.max(0, Math.min(1 - v.w, v.x)); v.y = Math.max(0, Math.min(1 - v.h, v.y));
}
function zoomAt(px, py, factor) {
  const r = canvas.getBoundingClientRect(), v = S.view;
  const ux = (px - r.left) / r.width, uy = (py - r.top) / r.height;
  const wx = v.x + ux * v.w, wy = v.y + uy * v.h;          // the point under the cursor stays put
  v.w /= factor; v.h /= factor; clampView();
  v.x = wx - ux * v.w; v.y = wy - uy * v.h; clampView();
  draw(); placeFrame();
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
    S.view.x -= (e.clientX - prev[0]) / r.width * S.view.w; S.view.y -= (e.clientY - prev[1]) / r.height * S.view.h;
    clampView(); draw(); placeFrame();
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
  const qx = v.x + ((px - r.left) / r.width) * v.w, qy = v.y + ((py - r.top) / r.height) * v.h;
  const cx = Math.min(S.gw - 1, Math.max(0, Math.floor(qx * S.gw))), cy = Math.min(S.gh - 1, Math.max(0, Math.floor(qy * S.gh)));
  const m = S.lib.meta[S.engine.owner[cy * S.gw + cx]];
  if (!m) return;
  const box = $('credit');
  box.textContent = '';
  const title = document.createElement('b'); title.textContent = m.t; box.appendChild(title);
  if (S.lib.kind === 'set') {
    const who = document.createElement('span'); who.textContent = [m.a, m.d].filter(Boolean).join(', '); box.appendChild(who);
    const a = document.createElement('a');
    a.href = S.lib.artworkUrl + encodeURIComponent(m.id); a.target = '_blank'; a.rel = 'noopener'; a.textContent = S.lib.linkText;
    box.appendChild(a);
  }
  box.hidden = false;
}

// ------------------------------------------------------------------ wiring

$('camBtn').onclick = startCamera;
$('demoBtn').onclick = () => { if (S.lib) { releaseSource(); goLive('demo', demo); } };
$('home').onclick = goHome;
$('studioBtn').onclick = () => setStudio(!$('studio').classList.contains('open'));
$('studioClose').onclick = () => setStudio(false);
$('solo').onclick = () => setShape('solo');
$('group').onclick = () => setShape('group');
$('full').hidden = !document.documentElement.requestFullscreen;
$('full').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {});
$('photoIn').onchange = (e) => e.target.files[0] && usePhoto(e.target.files[0]);
$('snap').onclick = () => S.mode === 'live' && setFrozen(true);
$('back').onclick = () => setFrozen(false);
$('save').onclick = savePrint;
$('rec').onclick = record;
$('tileset').onchange = (e) => chooseSet(e.target.value);
for (const id of ['tilesIn', 'folderIn']) $(id).onchange = async (e) => { const files = [...e.target.files]; e.target.value = ''; if (files.length) await loadOwnPhotos(files); };
// Detail changes which tiles exist, so it re-runs the match. Colour match and grout only change how tiles are drawn.
$('detail').oninput = () => { S.dirty = true; if (S.mode === 'frozen') reanalyze(); };
$('sharp').onchange = () => { S.dirty = true; if (S.mode === 'frozen') reanalyze(); };
for (const id of ['shift', 'vivid']) $(id).onchange = () => { S.dirty = true; if (S.mode === 'frozen') S.dirty = true; };
$('unique').onclick = () => S.mode === 'frozen' && setUnique(!S.unique);
$('wordsForm').onsubmit = (e) => { e.preventDefault(); applyWords($('words').value); };
$('wordsClear').onclick = clearWords;
$('keep').onchange = () => { if (S.subset) applyWords(S.wordsText); };
for (const id of ['tint', 'gaps']) $(id).oninput = () => { if (S.mode === 'frozen' || S.kind === 'photo') draw(); };
addEventListener('keydown', (e) => {
  if (S.mode === 'idle') return;
  if (e.key === 'Escape') { if ($('studio').classList.contains('open')) setStudio(false); else if (S.mode === 'frozen') setFrozen(false); return; }
  if (e.key !== 'Enter' || e.repeat || e.target.closest('button, a, label, input, select, textarea')) return;
  setFrozen(S.mode === 'live');
});
let resizeTimer = 0;
addEventListener('resize', () => {
  if (S.mode === 'idle') return;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {                       // a new window size gets a new grid (lookup tables are reused)
    const [gw, gh] = gridForWindow();
    if (gw !== S.gw || gh !== S.gh) { if (S.mode === 'frozen') setFrozen(false); setGrid(gw, gh); }   // a new grid means a new picture
    else { fitCanvas(); if (S.mode === 'frozen') draw(); }
  }, 150);
});
addEventListener('dragover', (e) => e.preventDefault());
// Drop a folder (or several photos) to use them as tiles; drop one photo to use it as the subject.
addEventListener('drop', async (e) => {
  e.preventDefault();
  const items = [...e.dataTransfer.items];
  const hasFolder = items.some((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()?.isDirectory);
  const images = [...e.dataTransfer.files].filter(isImage);
  if (hasFolder) { if (S.lib) await loadOwnPhotos(await filesFromDrop(items)); }
  else if (images.length > 1) { if (S.lib) await loadOwnPhotos(images); }
  else if (images.length === 1) usePhoto(images[0]);
});

(async function boot() {
  if (!gl) { msg.textContent = 'This browser does not support WebGL 2, which the mosaic needs.'; return; }
  try {
    initGL();
    const first = SETS[params.get('tiles')] ? params.get('tiles') : 'art';
    S.museum = await loadSet(first);
    S.lib = S.museum;
    uploadAtlas(S.lib);
    syncSetMenu(); showHint();
    $('count').textContent = S.lib.n.toLocaleString();
    msg.textContent = '';
    $('fps').hidden = !params.has('debug');
    if (params.has('shift')) $('shift').checked = true;
    if (params.has('novivid')) $('vivid').checked = false;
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
