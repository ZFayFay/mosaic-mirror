"""Photomosaic engine. The browser app (docs/app.js) follows the same steps.

A frame is cut into a fine grid of cells. A tile covers 1x1, 2x2 or 4x4 cells.
Each tile slot gets the artwork that matches it best: by mean colour (round 1), or by the colours of
its four quarters (round 2, "pattern" matching, the default).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

GRID_W, GRID_H = 128, 72     # fine cells (16:9)
MAX_LEVEL = 2                # level 0 = 1 cell, level 1 = 2x2 cells, level 2 = 4x4 cells
LUT_BINS = 32                # colour lookup table: 32 x 32 x 32 RGB bins
TOP_K = 8                    # candidates kept per slot (mean-colour matching)
TOP_K_PATTERN = 32           # candidates taken from the lookup table, then re-ranked by pattern
PENALTY_RADIUS = 2           # repeat penalty looks this many fine cells around a slot
HYSTERESIS = 3.0             # CIELAB units a new tile must win by to replace the old one


# ---------------------------------------------------------------- colour

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) to CIELAB, D65 white. Works on any array whose last axis is RGB."""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ---------------------------------------------------------------- tiles

@dataclass
class TileLibrary:
    pixels: np.ndarray        # (N, S, S, 3) uint8
    rgb: np.ndarray           # (N, 3) mean colour
    lab: np.ndarray           # (N, 3) mean colour in CIELAB
    meta: list
    quarters: np.ndarray = None   # (N, 4, 3) mean colour of each quarter: top-left, top-right, bottom-left, bottom-right

    def __post_init__(self):
        if self.quarters is None:
            self.quarters = quarter_colours(self.pixels)
        self.qlab = rgb_to_lab(self.quarters)

    def __len__(self) -> int:
        return len(self.rgb)

    @classmethod
    def load(cls, folder: str | Path = None) -> "TileLibrary":
        """Load the atlas the browser app uses (docs/tiles)."""
        folder = Path(folder) if folder else Path(__file__).resolve().parent.parent / "docs" / "tiles"
        info = json.loads((folder / "tiles.json").read_text())
        s, cols, rows = info["tile"], info["cols"], info["rows"]
        atlas = np.asarray(Image.open(folder / "atlas.jpg").convert("RGB"))
        px = atlas.reshape(rows, s, cols, s, 3).swapaxes(1, 2).reshape(-1, s, s, 3)[:len(info["tiles"])]
        rgb = np.array([t["rgb"] for t in info["tiles"]], np.float64)
        q = np.array([t["q"] for t in info["tiles"]], np.float64).reshape(-1, 4, 3) if "q" in info["tiles"][0] else None
        return cls(px, rgb, rgb_to_lab(rgb), info["tiles"], q)

    @classmethod
    def from_folder(cls, folder: str | Path, size: int = 64) -> "TileLibrary":
        """Use your own photos as tiles."""
        px, meta = [], []
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            im = Image.open(p).convert("RGB")
            w, h = im.size
            m = min(w, h)
            im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((size, size), Image.LANCZOS)
            px.append(np.asarray(im))
            meta.append({"t": p.name})
        if not px:
            raise ValueError(f"no images found in {folder}")
        px = np.stack(px)
        rgb = px.reshape(len(px), -1, 3).mean(1)
        return cls(px, rgb, rgb_to_lab(rgb), meta)

    def subset(self, idx: np.ndarray) -> "TileLibrary":
        return TileLibrary(self.pixels[idx], self.rgb[idx], self.lab[idx], [self.meta[i] for i in idx], self.quarters[idx])

    def resized(self, px: int) -> np.ndarray:
        """All tiles box-averaged to px x px (px must divide the tile size)."""
        cache = self.__dict__.setdefault("_cache", {})
        if px not in cache:
            s = self.pixels.shape[1]
            if s % px:
                raise ValueError(f"{px} does not divide the tile size {s}")
            f = s // px
            cache[px] = self.pixels.reshape(len(self), px, f, px, f, 3).mean((2, 4)).round().astype(np.uint8)
        return cache[px]


def quarter_colours(pixels: np.ndarray) -> np.ndarray:
    """Mean colour of each quarter of each tile. (N, S, S, 3) -> (N, 4, 3), order TL, TR, BL, BR."""
    n, s = len(pixels), pixels.shape[1]
    q = pixels.reshape(n, 2, s // 2, 2, s // 2, 3).mean((2, 4), dtype=np.float64)
    return q.reshape(n, 4, 3)


# ---------------------------------------------------------------- frame -> slots

def to_grid(image: Image.Image, w: int = GRID_W, h: int = GRID_H) -> np.ndarray:
    """Crop to the grid's shape and average down to one colour per fine cell. Returns (h, w, 3) float."""
    iw, ih = image.size
    r = w / h
    if iw / ih > r:
        nw = round(ih * r)
        image = image.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
    else:
        nh = round(iw / r)
        image = image.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
    return np.asarray(image.convert("RGB").resize((w, h), Image.BOX), np.float64)


def to_grids(image: Image.Image, w: int = GRID_W, h: int = GRID_H):
    """The frame at 2 px per fine cell (for patterns) and the fine grid made from it.

    The browser does the same: it samples 2 px per cell, then averages each 2 x 2 block.
    """
    grid2 = to_grid(image, 2 * w, 2 * h)
    return grid2, grid2.reshape(h, 2, w, 2, 3).mean((1, 3))


def slot_quarters(grid2: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Mean colour of each quarter of each slot, read from the 2 px-per-cell frame. (n, 4, 3)."""
    out = np.empty((len(slots), 4, 3))
    H2, W2 = grid2.shape[:2]
    for lv in np.unique(slots[:, 2]):
        s = 1 << int(lv)                                   # a quarter is s x s pixels at this resolution
        q = grid2.reshape(H2 // s, s, W2 // s, s, 3).mean((1, 3))
        m = slots[:, 2] == lv
        qx, qy = 2 * slots[m, 0] // s, 2 * slots[m, 1] // s
        out[m] = np.stack([q[qy, qx], q[qy, qx + 1], q[qy + 1, qx], q[qy + 1, qx + 1]], 1)
    return out


def _block_stats(grid_rgb: np.ndarray, grid_lab: np.ndarray, level: int):
    """Mean colour of every level-`level` block, and its detail (RMS CIELAB distance to that mean)."""
    s = 1 << level
    h, w = grid_rgb.shape[0] // s, grid_rgb.shape[1] // s
    rgb = grid_rgb.reshape(h, s, w, s, 3).mean((1, 3))
    lab = grid_lab.reshape(h, s, w, s, 3)
    mean = lab.mean((1, 3), keepdims=True)
    detail = np.sqrt(((lab - mean) ** 2).sum(-1).mean((1, 3)))
    return rgb, detail


def quadtree(grid_rgb: np.ndarray, threshold: float, max_level: int = MAX_LEVEL):
    """Split blocks that hold more detail than `threshold`.

    Returns slots (n, 3) int [x, y, level] in drawing order (parents left-to-right, top-to-bottom,
    children the same inside their parent) and the slots' mean colours (n, 3).
    """
    grid_lab = rgb_to_lab(grid_rgb)
    stats = {lv: _block_stats(grid_rgb, grid_lab, lv) for lv in range(max_level + 1)}
    slots, colours = [], []

    def visit(x: int, y: int, level: int) -> None:
        rgb, detail = stats[level]
        s = 1 << level
        if level > 0 and detail[y // s, x // s] > threshold:
            half = s >> 1
            for dy in (0, half):
                for dx in (0, half):
                    visit(x + dx, y + dy, level - 1)
        else:
            slots.append((x, y, level))
            colours.append(rgb[y // s, x // s])

    top = 1 << max_level
    for y in range(0, grid_rgb.shape[0], top):
        for x in range(0, grid_rgb.shape[1], top):
            visit(x, y, max_level)
    return np.array(slots, np.int32), np.array(colours)


def uniform(grid_rgb: np.ndarray, level: int = 1):
    """Same-size tiles everywhere."""
    rgb, _ = _block_stats(grid_rgb, rgb_to_lab(grid_rgb), level)
    s = 1 << level
    ys, xs = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    slots = np.stack([xs.ravel() * s, ys.ravel() * s, np.full(xs.size, level)], 1).astype(np.int32)
    return slots, rgb.reshape(-1, 3)


def quadtree_for_count(grid_rgb: np.ndarray, n_tiles: int, tol: float = 0.02):
    """Find the threshold whose quadtree has about n_tiles slots (bisection)."""
    lo, hi = 0.0, 100.0
    best = None
    for _ in range(40):
        mid = (lo + hi) / 2
        slots, colours = quadtree(grid_rgb, mid)
        if best is None or abs(len(slots) - n_tiles) < abs(len(best[0]) - n_tiles):
            best = (slots, colours, mid)
        if abs(len(slots) - n_tiles) <= tol * n_tiles:
            break
        if len(slots) > n_tiles:
            lo = mid            # too many tiles: raise the threshold
        else:
            hi = mid
    return best


# ---------------------------------------------------------------- matching

def match_exact(colours_rgb: np.ndarray, lib: TileLibrary, space: str = "lab", k: int = TOP_K):
    """The k nearest tiles for every slot, by brute force. Returns (indices, distances), nearest first."""
    if space == "lab":
        a, b = rgb_to_lab(colours_rgb), lib.lab
    elif space == "rgb":
        a, b = np.asarray(colours_rgb, np.float64), lib.rgb
    else:
        raise ValueError(space)
    k = min(k, len(lib))
    idx = np.empty((len(a), k), np.int32)
    dist = np.empty((len(a), k))
    for i in range(0, len(a), 2048):
        d = np.sqrt(((a[i:i + 2048, None, :] - b[None, :, :]) ** 2).sum(-1))
        part = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else np.tile(np.arange(k), (len(d), 1))
        pd = np.take_along_axis(d, part, 1)
        order = np.argsort(pd, 1, kind="stable")
        idx[i:i + 2048] = np.take_along_axis(part, order, 1)
        dist[i:i + 2048] = np.take_along_axis(pd, order, 1)
    return idx, dist


def build_lut(lib: TileLibrary, bins: int = LUT_BINS, k: int = TOP_K) -> np.ndarray:
    """For every RGB bin, the k tiles nearest (in CIELAB) to the bin's centre. Shape (bins^3, k)."""
    step = 256 / bins
    c = (np.arange(bins) + 0.5) * step
    r, g, b = np.meshgrid(c, c, c, indexing="ij")
    centres = np.stack([r.ravel(), g.ravel(), b.ravel()], 1)
    return match_exact(centres, lib, "lab", k)[0]


def match_lut(colours_rgb: np.ndarray, lib: TileLibrary, lut: np.ndarray, bins: int = LUT_BINS):
    """Candidates come from the lookup table, then they are re-ranked by true CIELAB distance."""
    q = np.clip((np.asarray(colours_rgb) * bins / 256).astype(np.int64), 0, bins - 1)
    cand = lut[(q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]]
    d = np.sqrt(((rgb_to_lab(colours_rgb)[:, None, :] - lib.lab[cand]) ** 2).sum(-1))
    order = np.argsort(d, 1, kind="stable")
    return np.take_along_axis(cand, order, 1).astype(np.int32), np.take_along_axis(d, order, 1)


def pattern_distance(q_lab: np.ndarray, tile_qlab: np.ndarray) -> np.ndarray:
    """Root of the mean, over the 4 quarters, of the squared CIELAB distance. Broadcasts over leading axes."""
    return np.sqrt(((q_lab - tile_qlab) ** 2).sum(-1).mean(-1))


def match_pattern(quarters_rgb: np.ndarray, lib: TileLibrary, lut: np.ndarray, bins: int = LUT_BINS):
    """Pattern shortcut: lookup-table candidates by mean colour, re-ranked by pattern distance.

    The lut must be built with k = TOP_K_PATTERN. Returns (indices, distances), best first.
    """
    mean = quarters_rgb.mean(1)
    q = np.clip((mean * bins / 256).astype(np.int64), 0, bins - 1)
    cand = lut[(q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]]
    d = pattern_distance(rgb_to_lab(quarters_rgb)[:, None], lib.qlab[cand])
    order = np.argsort(d, 1, kind="stable")
    return np.take_along_axis(cand, order, 1).astype(np.int32), np.take_along_axis(d, order, 1)


def match_pattern_exact(quarters_rgb: np.ndarray, lib: TileLibrary, k: int = TOP_K_PATTERN):
    """Exact pattern search over every tile (slow, for checking the shortcut)."""
    qlab = rgb_to_lab(quarters_rgb)
    k = min(k, len(lib))
    idx = np.empty((len(qlab), k), np.int32)
    dist = np.empty((len(qlab), k))
    for i in range(0, len(qlab), 512):
        d = pattern_distance(qlab[i:i + 512, None], lib.qlab[None])
        part = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else np.tile(np.arange(k), (len(d), 1))
        pd = np.take_along_axis(d, part, 1)
        order = np.argsort(pd, 1, kind="stable")
        idx[i:i + 512] = np.take_along_axis(part, order, 1)
        dist[i:i + 512] = np.take_along_axis(pd, order, 1)
    return idx, dist


def pattern_cost(quarters_rgb: np.ndarray, lib: TileLibrary) -> np.ndarray:
    """Pattern distance from every slot to every tile, (n_slots, n_tiles)."""
    qlab = rgb_to_lab(quarters_rgb)
    out = np.empty((len(qlab), len(lib)))
    for i in range(0, len(qlab), 512):
        out[i:i + 512] = pattern_distance(qlab[i:i + 512, None], lib.qlab[None])
    return out


def max_uses(n_slots: int, n_tiles: int) -> int:
    """How many times each tile may be used so that every slot can be filled."""
    return max(1, -(-n_slots // n_tiles))


def assign_unique(cost: np.ndarray) -> np.ndarray:
    """Each tile used once (or the fewest times possible), lowest total cost. Exact (Jonker-Volgenant)."""
    from scipy.optimize import linear_sum_assignment
    n, m = cost.shape
    k = max_uses(n, m)
    rows, cols = linear_sum_assignment(np.tile(cost, (1, k)) if k > 1 else cost)
    out = np.empty(n, np.int32)
    out[rows] = cols % m
    return out


def greedy_unique(cost: np.ndarray) -> np.ndarray:
    """Slots in drawing order, each takes the cheapest tile that has uses left."""
    n, m = cost.shape
    left = np.full(m, max_uses(n, m))
    out = np.empty(n, np.int32)
    for i in range(n):
        c = np.where(left > 0, cost[i], np.inf)
        out[i] = int(np.argmin(c))
        left[out[i]] -= 1
    return out


def choose(slots: np.ndarray, cand: np.ndarray, grid_shape, penalty: bool = True,
           radius: int = PENALTY_RADIUS) -> np.ndarray:
    """Pick one tile per slot. With the repeat penalty, skip candidates already placed nearby."""
    if not penalty:
        return cand[:, 0].copy()
    h, w = grid_shape
    owner = np.full((h, w), -1, np.int64)
    out = np.empty(len(slots), np.int32)
    for i, (x, y, lv) in enumerate(slots):
        s = 1 << lv
        r = max(radius, s)          # a big tile looks one whole tile around itself
        near = owner[max(0, y - r):y + s + r, max(0, x - r):x + s + r]
        used = set(near[near >= 0].tolist())
        pick = cand[i, 0]
        for c in cand[i]:
            if c not in used:
                pick = c
                break
        out[i] = pick
        owner[y:y + s, x:x + s] = pick
    return out


def hysteresis(prev: np.ndarray, new: np.ndarray, colours_rgb: np.ndarray, lib: TileLibrary,
               margin: float = HYSTERESIS) -> np.ndarray:
    """Keep last frame's tile unless the new tile is closer by more than `margin` CIELAB units."""
    lab = rgb_to_lab(colours_rgb)
    d_prev = np.sqrt(((lab - lib.lab[prev]) ** 2).sum(-1))
    d_new = np.sqrt(((lab - lib.lab[new]) ** 2).sum(-1))
    return np.where(d_prev <= d_new + margin, prev, new).astype(np.int32)


# ---------------------------------------------------------------- drawing

def render(slots: np.ndarray, tiles: np.ndarray, lib: TileLibrary, grid_shape, cell_px: int = 16) -> np.ndarray:
    """Draw the mosaic. A level-0 tile is cell_px wide, level 1 twice that, level 2 four times."""
    h, w = grid_shape
    out = np.zeros((h * cell_px, w * cell_px, 3), np.uint8)
    for lv in np.unique(slots[:, 2]):
        px = cell_px << int(lv)
        if px > lib.pixels.shape[1]:
            raise ValueError(f"cell_px={cell_px} needs {px}px tiles but the library has {lib.pixels.shape[1]}px")
        small = lib.resized(px)
        for (x, y, _), t in zip(slots[slots[:, 2] == lv], tiles[slots[:, 2] == lv]):
            out[y * cell_px:y * cell_px + px, x * cell_px:x * cell_px + px] = small[t]
    return out


def mosaic(image: Image.Image, lib: TileLibrary = None, threshold: float = 5.0, penalty: bool = True,
           cell_px: int = 16, lut: np.ndarray = None, pattern: bool = True, unique: bool = False) -> Image.Image:
    """One call: picture in, mosaic out.

    pattern: match the four quarters of each tile (default) instead of its mean colour only.
    unique:  use each tile once (or as few times as possible), solved exactly. Slower; for prints.
    lut:     a lookup table from build_lut(lib, k=TOP_K_PATTERN if pattern else TOP_K), to reuse across calls.
    """
    lib = lib or TileLibrary.load()
    grid2, grid = to_grids(image)
    slots, colours = quadtree(grid, threshold)
    if unique:
        tiles = assign_unique(pattern_cost(slot_quarters(grid2, slots), lib))
    elif pattern:
        cand, _ = match_pattern(slot_quarters(grid2, slots), lib, lut if lut is not None else build_lut(lib, k=TOP_K_PATTERN))
        tiles = choose(slots, cand, grid.shape[:2], penalty)
    else:
        cand, _ = match_lut(colours, lib, lut if lut is not None else build_lut(lib))
        tiles = choose(slots, cand, grid.shape[:2], penalty)
    return Image.fromarray(render(slots, tiles, lib, grid.shape[:2], cell_px))


def live_step(grid: np.ndarray, lib: TileLibrary, lut: np.ndarray, prev: dict, threshold: float = 5.0,
              margin: float = HYSTERESIS, grid2: np.ndarray = None):
    """One video frame, same order of operations as docs/engine.js.

    For each slot in drawing order: repeat penalty first, then hysteresis, and the tile that is kept
    counts as "already used" for the slots that follow.
    `prev` maps (x, y, level) to last frame's tile; the new mapping is returned.
    With grid2 (the frame at 2 px per cell) it uses pattern matching; lut must then have k = TOP_K_PATTERN.
    """
    slots, colours = quadtree(grid, threshold)
    if grid2 is not None:
        quarters = slot_quarters(grid2, slots)
        cand, dist = match_pattern(quarters, lib, lut)
        qlab = rgb_to_lab(quarters)
        dist_to = lambda i, t: float(pattern_distance(qlab[i], lib.qlab[t]))
    else:
        cand, dist = match_lut(colours, lib, lut)
        lab = rgb_to_lab(colours)
        dist_to = lambda i, t: float(np.sqrt(((lab[i] - lib.lab[t]) ** 2).sum()))
    h, w = grid.shape[:2]
    owner = np.full((h, w), -1, np.int64)
    tiles = np.empty(len(slots), np.int32)
    for i, (x, y, lv) in enumerate(slots.tolist()):
        s = 1 << lv
        r = max(PENALTY_RADIUS, s)
        near = owner[max(0, y - r):y + s + r, max(0, x - r):x + s + r]
        used = set(near[near >= 0].tolist())
        pick, pick_d = cand[i, 0], dist[i, 0]
        for c, d in zip(cand[i], dist[i]):
            if c not in used:
                pick, pick_d = c, d
                break
        old = prev.get((x, y, lv))
        if old is not None and dist_to(i, old) <= pick_d + margin and old not in used:   # not if a neighbour now shows it
            pick = old
        tiles[i] = pick
        owner[y:y + s, x:x + s] = pick
    return slots, tiles, {tuple(k): int(t) for k, t in zip(slots.tolist(), tiles)}
