"""Run:  python -m pytest tests -q"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mosaic import core

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def lib():
    return core.TileLibrary.load()


@pytest.fixture(scope="module")
def grid():
    tdir = ROOT / "data" / "targets"
    first = json.loads((tdir / "targets.json").read_text())[0]["id"]
    return core.to_grid(Image.open(tdir / f"{first}.jpg")).round()


def test_lab_matches_scikit_image():
    from skimage.color import rgb2lab
    rgb = rng.integers(0, 256, (500, 3))
    assert np.abs(core.rgb_to_lab(rgb) - rgb2lab(rgb / 255.0)).max() < 0.02


def test_library(lib):
    assert len(lib) == 2048 and lib.pixels.shape == (2048, 64, 64, 3)
    # stored mean colours agree with the pixels
    assert np.abs(lib.pixels.reshape(2048, -1, 3).mean(1) - lib.rgb).max() < 0.01
    assert len({m["id"] for m in lib.meta}) == 2048


def test_targets_are_held_out(lib):
    targets = json.loads((ROOT / "data" / "targets" / "targets.json").read_text())
    assert len(targets) == 100
    assert not {t["id"] for t in targets} & {m["id"] for m in lib.meta}


def test_exact_match_is_the_nearest(lib):
    cols = rng.uniform(0, 255, (50, 3))
    idx, dist = core.match_exact(cols, lib, "lab")
    brute = np.sqrt(((core.rgb_to_lab(cols)[:, None] - lib.lab[None]) ** 2).sum(-1))
    assert (idx[:, 0] == brute.argmin(1)).all()
    assert (np.diff(dist, axis=1) >= 0).all()


def test_quadtree_covers_every_cell_once(grid):
    for thr in (0.0, 5.0, 9.0, 1000.0):
        slots, cols = core.quadtree(grid, thr)
        cover = np.zeros(grid.shape[:2], int)
        for x, y, lv in slots:
            cover[y:y + (1 << lv), x:x + (1 << lv)] += 1
        assert (cover == 1).all()
        assert len(cols) == len(slots)
    assert len(core.quadtree(grid, 1000.0)[0]) == (core.GRID_W // 4) * (core.GRID_H // 4)
    assert len(core.quadtree(grid, -1.0)[0]) == core.GRID_W * core.GRID_H


def test_quadtree_for_count(grid):
    slots, _, _ = core.quadtree_for_count(grid, 2304)
    assert abs(len(slots) - 2304) <= 0.02 * 2304


def test_penalty_removes_neighbours(lib, grid):
    slots, cols = core.uniform(grid, 1)
    cand, _ = core.match_exact(cols, lib, "lab")
    t = core.choose(slots, cand, grid.shape[:2], True).reshape(36, 64)
    assert (t[:, 1:] == t[:, :-1]).mean() < 0.01 and (t[1:] == t[:-1]).mean() < 0.01


def test_hysteresis_rule(lib):
    cols = lib.rgb[:4].copy()
    prev = np.array([0, 1, 2, 3])
    far = core.match_exact(cols + 60, lib, "lab", 1)[0][:, 0]
    # previous tile is the exact colour, so it is always kept
    assert (core.hysteresis(prev, far, cols, lib) == prev).all()


def test_render_shape_and_content(lib, grid):
    slots, cols = core.quadtree(grid, 9.0)
    cand, _ = core.match_lut(cols, lib, core.build_lut(lib))
    tiles = core.choose(slots, cand, grid.shape[:2])
    img = core.render(slots, tiles, lib, grid.shape[:2], 4)
    assert img.shape == (72 * 4, 128 * 4, 3)
    x, y, lv = slots[0]
    px = 4 << lv
    assert (img[y * 4:y * 4 + px, x * 4:x * 4 + px] == lib.resized(px)[tiles[0]]).all()


def _frames(seed=3):
    """A real target at 2 px per cell, and a second noisy frame of it."""
    tdir = ROOT / "data" / "targets"
    first = json.loads((tdir / "targets.json").read_text())[0]["id"]
    g2, _ = core.to_grids(Image.open(tdir / f"{first}.jpg"))
    f1 = g2.round().astype(np.uint8)
    f2 = np.clip(f1 + np.random.default_rng(seed).normal(0, 2, f1.shape), 0, 255).round().astype(np.uint8)
    return f1, f2


def _run_js(tmp_path, frames, *flags):
    paths = []
    for i, f in enumerate(frames):
        (tmp_path / f"f{i}.json").write_text(json.dumps(f.reshape(-1).tolist()))
        paths.append(str(tmp_path / f"f{i}.json"))
    out = subprocess.run(["node", str(ROOT / "tests" / "engine_check.mjs"), *paths, *flags], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _fine(f2x):
    f = f2x.astype(float)
    return f, f.reshape(72, 2, 128, 2, 3).mean((1, 3))


@pytest.mark.parametrize("pattern", [True, False])
def test_browser_engine_agrees_with_python(lib, tmp_path, pattern):
    """docs/engine.js and mosaic/core.py must pick the same tiles for the same frame, then the same next frame."""
    f1, f2 = _frames()
    js = _run_js(tmp_path, [f1, f2], *([] if pattern else ["--mean"]))
    lut = core.build_lut(lib, k=core.TOP_K_PATTERN if pattern else core.TOP_K)
    g2a, ga = _fine(f1)
    g2b, gb = _fine(f2)
    s1, t1, prev = core.live_step(ga, lib, lut, {}, 9.0, grid2=g2a if pattern else None)
    s2, t2, _ = core.live_step(gb, lib, lut, prev, 9.0, grid2=g2b if pattern else None)
    assert js["count"] == len(s1)
    assert (np.array(js["slots"]).reshape(-1, 3) == s1).all()
    assert (np.array(js["tiles"]) == t1).mean() > 0.999
    assert (np.array(js["slots2"]).reshape(-1, 3) == s2).all()
    assert (np.array(js["tiles2"]) == t2).mean() > 0.999
    assert (t2 == np.array([prev.get(tuple(s), -1) for s in s2.tolist()])).mean() > 0.5      # hysteresis really kept tiles
    if pattern:                                                                                 # same quarter colours
        q = core.rgb_to_lab(core.slot_quarters(g2a, s1[:50])).reshape(-1)
        assert np.abs(np.array(js["quarters"]) - q).max() < 1e-6


def test_pattern_shortcut_close_to_exact(lib):
    f1, _ = _frames()
    g2, g = _fine(f1)
    slots, _ = core.quadtree(g, 9.0)
    q = core.slot_quarters(g2, slots)
    c, d = core.match_pattern(q, lib, core.build_lut(lib, k=core.TOP_K_PATTERN))
    _, de = core.match_pattern_exact(q, lib, 1)
    assert (d[:, 0] >= de[:, 0] - 1e-9).all()             # the shortcut can never beat the exact search
    assert d[:, 0].mean() < 1.05 * de[:, 0].mean()


@pytest.mark.parametrize("n_tiles", [2048, 60])
def test_browser_assignment_is_optimal(lib, tmp_path, n_tiles):
    """docs/assign.js must reach the same total cost as scipy, including when tiles are reused."""
    f1, _ = _frames()
    g2, g = _fine(f1)
    slots, _, _ = core.quadtree_for_count(g, 300 if n_tiles == 2048 else 200)
    sub = lib if n_tiles == len(lib) else lib.subset(np.arange(0, len(lib), len(lib) // n_tiles)[:n_tiles])
    q = core.slot_quarters(g2, slots)
    cost = core.pattern_cost(q, sub)
    ref = core.assign_unique(cost)
    payload = {"n": len(slots), "nTiles": len(sub), "slotQLab": core.rgb_to_lab(q).reshape(-1).tolist(),
               "tileQLab": sub.qlab.reshape(-1).tolist()}
    (tmp_path / "a.json").write_text(json.dumps(payload))
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "assign_check.mjs"), str(tmp_path / "a.json")],
                                   capture_output=True, text=True, check=True).stdout)
    best = cost[np.arange(len(slots)), ref].sum()
    assert abs(js["total"] - best) <= 1e-6 * best
    used = np.bincount(np.array(js["tiles"]), minlength=len(sub))
    assert used.max() <= core.max_uses(len(slots), len(sub))


def test_unique_beats_greedy_and_respects_uses(lib):
    f1, _ = _frames()
    g2, g = _fine(f1)
    slots, _, _ = core.quadtree_for_count(g, 400)
    cost = core.pattern_cost(core.slot_quarters(g2, slots), lib.subset(np.arange(100)))
    opt, gr = core.assign_unique(cost), core.greedy_unique(cost)
    idx = np.arange(len(slots))
    assert cost[idx, opt].sum() <= cost[idx, gr].sum() + 1e-9
    for t in (opt, gr):
        assert np.bincount(t, minlength=100).max() <= core.max_uses(len(slots), 100)


def test_live_step_keeps_tiles_steady(lib, grid):
    lut = core.build_lut(lib)
    slots, tiles, prev = core.live_step(grid, lib, lut, {})
    noisy = np.clip(grid + np.random.default_rng(1).normal(0, 1, grid.shape), 0, 255)
    slots2, steady, _ = core.live_step(noisy, lib, lut, prev)
    _, jumpy, _ = core.live_step(noisy, lib, lut, {})
    first = {tuple(s): t for s, t in zip(slots.tolist(), tiles.tolist())}
    same = lambda arr: np.mean([first.get(tuple(s)) == t for s, t in zip(slots2.tolist(), arr.tolist())])
    assert same(steady) > same(jumpy)


def test_command_line(tmp_path):
    src = sorted((ROOT / "data" / "targets").glob("*.jpg"))[0]
    out = tmp_path / "m.png"
    subprocess.run(["python3", "-m", "mosaic", str(src), "-o", str(out), "--cell", "4"], cwd=ROOT, check=True)
    assert Image.open(out).size == (512, 288)
    mine = tmp_path / "mine"
    mine.mkdir()
    for p in sorted((ROOT / "data" / "targets").glob("*.jpg"))[:30]:
        Image.open(p).save(mine / p.name)
    subprocess.run(["python3", "-m", "mosaic", str(src), "-o", str(out), "--cell", "4", "--tiles", str(mine)], cwd=ROOT, check=True)
    assert Image.open(out).size == (512, 288)
