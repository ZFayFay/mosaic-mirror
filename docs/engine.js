// Mosaic engine for the browser. Same steps as mosaic/core.py, so the two can be checked against each other.
// Input: the frame at 2 pixels per fine cell. Fine cells are the 2 x 2 averages.
// Pattern matching (default): a slot and a tile are compared on the colours of their four quarters.
// No DOM here: tests/engine_check.mjs runs this file in Node.

export const MAX_LEVEL = 2;        // level 0 = 1 fine cell, level 1 = 2x2, level 2 = 4x4
export const LUT_BINS = 32;        // colour lookup table: 32 x 32 x 32 RGB bins
export const TOP_K = 8;            // candidates kept per slot (mean-colour matching)
export const TOP_K_PATTERN = 32;   // candidates taken from the lookup table, then re-ranked by pattern
export const PENALTY_RADIUS = 2;   // repeat penalty looks this many fine cells around a slot
export const HYSTERESIS = 3.0;     // CIELAB units a new tile must win by to replace last frame's tile

// sRGB (0-255) to CIELAB, D65 white. Writes 3 numbers into out at offset o.
export function rgb2lab(r, g, b, out, o) {
  r /= 255; g /= 255; b /= 255;
  r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92;
  g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92;
  b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;
  let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
  let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
  const e = 216 / 24389, k = 24389 / 27;
  x = x > e ? Math.cbrt(x) : (k * x + 16) / 116;
  y = y > e ? Math.cbrt(y) : (k * y + 16) / 116;
  z = z > e ? Math.cbrt(z) : (k * z + 16) / 116;
  out[o] = 116 * y - 16; out[o + 1] = 500 * (x - y); out[o + 2] = 200 * (y - z);
}

// For every RGB bin, the k tiles nearest (in CIELAB) to the bin's centre.
export function buildLut(tileLab, n, k = TOP_K, bins = LUT_BINS) {
  k = Math.min(k, n);
  const lut = new Uint16Array(bins * bins * bins * k);
  const step = 256 / bins, c = new Float64Array(3);
  const bestD = new Float64Array(k), bestI = new Int32Array(k);
  let p = 0;
  for (let r = 0; r < bins; r++) for (let g = 0; g < bins; g++) for (let b = 0; b < bins; b++) {
    rgb2lab((r + 0.5) * step, (g + 0.5) * step, (b + 0.5) * step, c, 0);
    bestD.fill(Infinity);
    for (let t = 0; t < n; t++) {
      const dl = tileLab[3 * t] - c[0], da = tileLab[3 * t + 1] - c[1], db = tileLab[3 * t + 2] - c[2];
      const d = dl * dl + da * da + db * db;
      if (d < bestD[k - 1]) {                       // insert into the sorted short list
        let j = k - 1;
        while (j > 0 && bestD[j - 1] > d) { bestD[j] = bestD[j - 1]; bestI[j] = bestI[j - 1]; j--; }
        bestD[j] = d; bestI[j] = t;
      }
    }
    for (let j = 0; j < k; j++) lut[p++] = bestI[j];
  }
  return lut;
}

export class Engine {
  // gw, gh: fine grid size (multiples of 4).
  // lib.rgb: mean colour of every tile (n * 3). lib.quarters: colours of the 4 quarters (n * 12, TL TR BL BR).
  // ids (optional): the global atlas index of each tile, when the engine only uses a subset of the library.
  // opts.maxLevel: biggest tile = 2^maxLevel fine cells (default 2; the booth uses 4). gw, gh: multiples of 2^maxLevel.
  // opts.hd: { local: tile numbers (in this library) that have a high-resolution version, fromLevel }:
  //          tiles at fromLevel and above are chosen among those only, so big tiles stay sharp.
  constructor(gw, gh, lib, ids = null, opts = {}) {
    this.gw = gw; this.gh = gh;
    this.maxLevel = opts.maxLevel ?? MAX_LEVEL;
    this.penaltyRadius = opts.penaltyRadius ?? PENALTY_RADIUS;   // the booth uses a wider radius: more different pictures side by side
    this.minCap = null; this.maxCap = null;
    const step = 1 << this.maxLevel;
    if (gw % step || gh % step) throw new Error(`grid ${gw}x${gh} must be a multiple of ${step}`);
    const n = this.n = lib.rgb.length / 3;
    this.ids = ids || Int32Array.from({ length: n }, (_, i) => i);
    this.kMean = Math.min(TOP_K, n); this.kPat = Math.min(TOP_K_PATTERN, n);
    this.tileLab = new Float64Array(n * 3);
    this.tileQLab = new Float64Array(n * 12);
    for (let t = 0; t < n; t++) {
      rgb2lab(lib.rgb[3 * t], lib.rgb[3 * t + 1], lib.rgb[3 * t + 2], this.tileLab, 3 * t);
      for (let q = 0; q < 4; q++) { const o = 12 * t + 3 * q; rgb2lab(lib.quarters[o], lib.quarters[o + 1], lib.quarters[o + 2], this.tileQLab, o); }
    }
    // sorted, so its first kMean entries are the mean-colour list. Reused if the caller kept one for this library.
    this.lut = lib.lut && lib.lut.length === LUT_BINS ** 3 * this.kPat ? lib.lut : buildLut(this.tileLab, n, this.kPat);
    this.hd = null;
    if (opts.hd && opts.hd.local.length >= 8) {
      const loc = Int32Array.from(opts.hd.local), m = loc.length, lab = new Float64Array(m * 3);
      loc.forEach((t, i) => lab.set(this.tileLab.subarray(3 * t, 3 * t + 3), 3 * i));
      const k = Math.min(TOP_K_PATTERN, m);
      const lut = opts.hd.lut && opts.hd.lut.length === LUT_BINS ** 3 * k ? opts.hd.lut : buildLut(lab, m, k);
      opts.hd.lut = lut;                                  // the caller may keep it for next time
      this.hd = { local: loc, lut, k, fromLevel: opts.hd.fromLevel ?? 3 };
    }
    const cells = gw * gh;
    this.index = new Uint8Array(cells * 4);        // per fine cell: atlas index (2 bytes), level, 255
    this.color = new Uint8Array(cells * 4);        // per fine cell: mean colour of its slot
    this.owner = new Int32Array(cells);            // per fine cell: atlas index (for the repeat penalty and for clicks)
    this.slots = new Int32Array(cells * 3);        // x, y, level
    this.tiles = new Int32Array(cells);            // atlas index per slot
    this.local = new Int32Array(cells);            // tile number inside this engine's library, per slot
    this.slotQLab = new Float64Array(cells * 12);  // quarter colours of every slot, CIELAB (for "each artwork once")
    this.count = 0;
    this.frame = 0;
    // sums per level: r g b L a b L2 a2 b2
    this.sum = [];
    this.prevTile = []; this.prevStamp = []; this.wasSplit = [];
    for (let lv = 0; lv <= this.maxLevel; lv++) {
      const m = (gw >> lv) * (gh >> lv);
      this.sum.push(new Float64Array(m * 9));
      this.prevTile.push(new Int32Array(m).fill(-1));
      this.prevStamp.push(new Int32Array(m).fill(-10));
      this.wasSplit.push(new Uint8Array(m));
    }
    this._lab = new Float64Array(3); this._q = new Float64Array(12); this._qrgb = new Float64Array(12);
    this._cd = new Float64Array(TOP_K_PATTERN); this._ci = new Int32Array(TOP_K_PATTERN);
  }

  // Allowed tile sizes per fine cell (levels). A block is always split above maxCap, and never split at or below minCap;
  // in between, it splits where the picture has detail. Pass null to go back to detail only.
  // The max cap of a block is the smallest over all its cells, so a big tile never spills into a zone of small tiles.
  setCaps(minCap, maxCap) {
    this.minCap = minCap; this.maxCap = maxCap; this.maxCapBlock = null;
    if (!maxCap) return;
    const { gw, gh } = this, blocks = [maxCap];
    for (let lv = 1; lv <= this.maxLevel; lv++) {
      const w = gw >> lv, h = gh >> lv, cw = gw >> (lv - 1), src = blocks[lv - 1], dst = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const a = 2 * y * cw + 2 * x;
        dst[y * w + x] = Math.min(src[a], src[a + 1], src[a + cw], src[a + cw + 1]);
      }
      blocks.push(dst);
    }
    this.maxCapBlock = blocks;
  }

  resetMemory() { for (const p of this.prevStamp) p.fill(-10); for (const w of this.wasSplit) w.fill(0); }

  // rgba2: (2 gw) * (2 gh) * 4 bytes, the frame at 2 pixels per fine cell.
  // opts: threshold (detail needed to split), pattern, penalty, hysteresis, splitStick (app-only: < 1 keeps split blocks split)
  analyze(rgba2, { threshold = 9, pattern = true, penalty = true, hysteresis = true, splitStick = 1 } = {}) {
    const { gw, gh, sum } = this, W2 = 2 * gw;
    this.px = rgba2; this.frame++;
    // 1. level 0: each fine cell = mean of its 2 x 2 pixels; keep its colour and CIELAB
    const s0 = sum[0], lab = this._lab;
    for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
      const a = 4 * (2 * y * W2 + 2 * x), b = a + 4, c = a + 4 * W2, d = c + 4, o = 9 * (y * gw + x);
      const r = (rgba2[a] + rgba2[b] + rgba2[c] + rgba2[d]) / 4;
      const g = (rgba2[a + 1] + rgba2[b + 1] + rgba2[c + 1] + rgba2[d + 1]) / 4;
      const bl = (rgba2[a + 2] + rgba2[b + 2] + rgba2[c + 2] + rgba2[d + 2]) / 4;
      rgb2lab(r, g, bl, lab, 0);
      s0[o] = r; s0[o + 1] = g; s0[o + 2] = bl;
      s0[o + 3] = lab[0]; s0[o + 4] = lab[1]; s0[o + 5] = lab[2];
      s0[o + 6] = lab[0] * lab[0]; s0[o + 7] = lab[1] * lab[1]; s0[o + 8] = lab[2] * lab[2];
    }
    // 2. coarser levels: add up the four children
    for (let lv = 1; lv <= this.maxLevel; lv++) {
      const w = gw >> lv, h = gh >> lv, cw = gw >> (lv - 1), src = sum[lv - 1], dst = sum[lv];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const o = 9 * (y * w + x), a = 9 * (2 * y * cw + 2 * x), b = a + 9, c = a + 9 * cw, d = c + 9;
        for (let j = 0; j < 9; j++) dst[o + j] = src[a + j] + src[b + j] + src[c + j] + src[d + j];
      }
    }
    // 3. quadtree, in drawing order, choosing a tile for each slot as we go
    this.count = 0;
    this.owner.fill(-1);
    this._opts = { threshold, pattern, penalty, hysteresis, splitStick };
    const top = 1 << this.maxLevel;
    for (let y = 0; y < gh; y += top) for (let x = 0; x < gw; x += top) this._visit(x, y, this.maxLevel);
    return this.count;
  }

  _visit(x, y, lv) {
    const s = 1 << lv, w = this.gw >> lv, bi = (y >> lv) * w + (x >> lv), o = 9 * bi, sm = this.sum[lv], cells = s * s;
    if (lv > 0 && this.maxCap) {
      const h = s >> 1, c = (y + h) * this.gw + x + h;          // min cap at the block's centre, max cap over the whole block
      if (lv > this.maxCapBlock[lv][bi]) { this._split(x, y, lv, bi); return; }
      if (lv <= this.minCap[c]) { this.wasSplit[lv][bi] = 0; this._place(x, y, lv, sm[o] / cells, sm[o + 1] / cells, sm[o + 2] / cells, bi); return; }
    }
    if (lv > 0) {
      // detail = RMS CIELAB distance of the fine cells to the block mean
      let v = 0;
      for (let j = 0; j < 3; j++) { const m = sm[o + 3 + j] / cells; v += sm[o + 6 + j] / cells - m * m; }
      const detail = Math.sqrt(Math.max(0, v));
      const thr = this._opts.threshold * (this.wasSplit[lv][bi] ? this._opts.splitStick : 1);
      if (detail > thr) {
        this.wasSplit[lv][bi] = 1;
        const h = s >> 1;
        this._visit(x, y, lv - 1); this._visit(x + h, y, lv - 1); this._visit(x, y + h, lv - 1); this._visit(x + h, y + h, lv - 1);
        return;
      }
      this.wasSplit[lv][bi] = 0;
    }
    this._place(x, y, lv, sm[o] / cells, sm[o + 1] / cells, sm[o + 2] / cells, bi);
  }

  // Colours of the 4 quarters of a slot, in RGB (into this._qrgb) and CIELAB (into this._q).
  _quarters(x, y, lv) {
    const qr = this._qrgb, q = this._q;
    if (lv === 0) {                                  // a quarter is one pixel of the 2x frame
      const W2 = 2 * this.gw, px = this.px;
      for (let k = 0; k < 4; k++) {
        const p = 4 * ((2 * y + (k >> 1)) * W2 + 2 * x + (k & 1));
        qr[3 * k] = px[p]; qr[3 * k + 1] = px[p + 1]; qr[3 * k + 2] = px[p + 2];
      }
    } else {                                         // a quarter is one block of the level below
      const c = this.sum[lv - 1], w = this.gw >> (lv - 1), h = 1 << (lv - 1), cells = h * h;
      for (let k = 0; k < 4; k++) {
        const o = 9 * (((y >> (lv - 1)) + (k >> 1)) * w + (x >> (lv - 1)) + (k & 1));
        qr[3 * k] = c[o] / cells; qr[3 * k + 1] = c[o + 1] / cells; qr[3 * k + 2] = c[o + 2] / cells;
      }
    }
    for (let k = 0; k < 4; k++) rgb2lab(qr[3 * k], qr[3 * k + 1], qr[3 * k + 2], q, 3 * k);
  }

  _dist(t) {                                         // distance from the current slot to local tile t
    if (this._opts.pattern) {
      const q = this._q, tq = this.tileQLab, o = 12 * t;
      let s = 0;
      for (let k = 0; k < 12; k++) { const d = q[k] - tq[o + k]; s += d * d; }
      return Math.sqrt(s / 4);
    }
    const lab = this._lab, tl = this.tileLab, o = 3 * t;
    const dl = tl[o] - lab[0], da = tl[o + 1] - lab[1], db = tl[o + 2] - lab[2];
    return Math.sqrt(dl * dl + da * da + db * db);
  }

  _split(x, y, lv, bi) {
    this.wasSplit[lv][bi] = 1;
    const h = 1 << (lv - 1);
    this._visit(x, y, lv - 1); this._visit(x + h, y, lv - 1); this._visit(x, y + h, lv - 1); this._visit(x + h, y + h, lv - 1);
  }

  _place(x, y, lv, r, g, b, bi) {
    const { gw, gh, owner, ids, _cd: cd, _ci: ci } = this;
    const big = this.hd && lv >= this.hd.fromLevel;
    const lut = big ? this.hd.lut : this.lut, kLut = big ? this.hd.k : this.kPat;
    const s = 1 << lv, B = LUT_BINS, k = big ? this.hd.k : this._opts.pattern ? this.kPat : this.kMean;
    rgb2lab(r, g, b, this._lab, 0);
    this._quarters(x, y, lv);
    // candidates from the lookup table, re-ranked by true distance (stable insertion sort)
    const q = (Math.min(B - 1, Math.floor(r * B / 256)) * B + Math.min(B - 1, Math.floor(g * B / 256))) * B + Math.min(B - 1, Math.floor(b * B / 256));
    for (let j = 0; j < k; j++) {
      const t = big ? this.hd.local[lut[q * kLut + j]] : lut[q * kLut + j], d = this._dist(t);
      let i = j;
      while (i > 0 && cd[i - 1] > d) { cd[i] = cd[i - 1]; ci[i] = ci[i - 1]; i--; }
      cd[i] = d; ci[i] = t;
    }
    let pick = ci[0], pickD = cd[0];
    if (this._opts.penalty) {
      const R = Math.max(this.penaltyRadius, s), x0 = Math.max(0, x - R), x1 = Math.min(gw, x + s + R), y0 = Math.max(0, y - R), y1 = Math.min(gh, y + s + R);
      for (let j = 0; j < k; j++) {
        const t = ids[ci[j]];
        let used = false;
        for (let yy = y0; yy < y1 && !used; yy++) for (let xx = x0; xx < x1; xx++) if (owner[yy * gw + xx] === t) { used = true; break; }
        if (!used) { pick = ci[j]; pickD = cd[j]; break; }
      }
    }
    if (this._opts.hysteresis && this.prevStamp[lv][bi] === this.frame - 1) {
      // keep last frame's tile if it is still close enough, unless a neighbour now shows the same artwork
      const p = this.prevTile[lv][bi];
      if (this._dist(p) <= pickD + HYSTERESIS && !(this._opts.penalty && this._usedNear(x, y, s, ids[p]))) pick = p;
    }
    this.prevTile[lv][bi] = pick; this.prevStamp[lv][bi] = this.frame;
    const c = this.count++;
    this.slots[3 * c] = x; this.slots[3 * c + 1] = y; this.slots[3 * c + 2] = lv;
    this.local[c] = pick;
    this.slotQLab.set(this._q, 12 * c);
    this._paint(c, ids[pick], Math.round(r), Math.round(g), Math.round(b));
  }

  _usedNear(x, y, s, atlasId) {
    const { gw, gh, owner } = this, R = Math.max(this.penaltyRadius, s);
    for (let yy = Math.max(0, y - R); yy < Math.min(gh, y + s + R); yy++)
      for (let xx = Math.max(0, x - R); xx < Math.min(gw, x + s + R); xx++) if (owner[yy * gw + xx] === atlasId) return true;
    return false;
  }

  _paint(c, atlasId, rr, gg, bb) {
    const x = this.slots[3 * c], y = this.slots[3 * c + 1], lv = this.slots[3 * c + 2], s = 1 << lv, gw = this.gw;
    this.tiles[c] = atlasId;
    const lo = atlasId & 255, hi = atlasId >> 8;
    for (let yy = y; yy < y + s; yy++) for (let xx = x; xx < x + s; xx++) {
      const i = yy * gw + xx, p4 = 4 * i;
      this.owner[i] = atlasId;
      this.index[p4] = lo; this.index[p4 + 1] = hi; this.index[p4 + 2] = lv; this.index[p4 + 3] = 255;
      if (rr !== undefined) { this.color[p4] = rr; this.color[p4 + 1] = gg; this.color[p4 + 2] = bb; this.color[p4 + 3] = 255; }
    }
  }

  // Copy of everything a drawn frame needs, to put a snapped print back exactly as it was.
  snapshot() {
    const c = this.count;
    return { count: c, index: this.index.slice(), color: this.color.slice(), owner: this.owner.slice(),
             slots: this.slots.slice(0, 3 * c), tiles: this.tiles.slice(0, c), local: this.local.slice(0, c), q: this.slotQLab.slice(0, 12 * c) };
  }
  restore(s) {
    this.count = s.count;
    this.index.set(s.index); this.color.set(s.color); this.owner.set(s.owner);
    this.slots.set(s.slots); this.tiles.set(s.tiles); this.local.set(s.local); this.slotQLab.set(s.q);
  }

  // Replace the tiles of some slots (slot numbers, local tile numbers), e.g. with the "each artwork once" answer.
  setTilesAt(slotIds, localTiles) {
    slotIds.forEach((c, k) => { this.local[c] = localTiles[k]; this._paint(c, this.ids[localTiles[k]]); });
  }

  // Replace the tile of every slot (local tile numbers), e.g. with the "each artwork once" answer.
  setTiles(localTiles) {
    for (let c = 0; c < this.count; c++) { this.local[c] = localTiles[c]; this._paint(c, this.ids[localTiles[c]]); }
  }
}
