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


def test_browser_engine_agrees_with_python(lib, grid, tmp_path):
    """docs/engine.js and mosaic/core.py must pick the same tiles for the same frame."""
    frame = grid.astype(np.uint8)
    (tmp_path / "frame.json").write_text(json.dumps(frame.reshape(-1).tolist()))
    out = subprocess.run(["node", str(ROOT / "tests" / "engine_check.mjs"), str(tmp_path / "frame.json")],
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    slots, cols = core.quadtree(frame.astype(float), 9.0)
    cand, _ = core.match_lut(cols, lib, core.build_lut(lib))
    tiles = core.choose(slots, cand, frame.shape[:2])
    assert js["count"] == len(slots)
    assert (np.array(js["slots"]).reshape(-1, 3) == slots).all()
    agree = (np.array(js["tiles"]) == tiles).mean()
    assert agree > 0.999, agree


def test_browser_engine_agrees_with_python_on_video(lib, grid, tmp_path):
    """Two frames: the second one exercises hysteresis, where the order of operations matters."""
    f1 = grid.astype(np.uint8)
    f2 = np.clip(grid + np.random.default_rng(3).normal(0, 2, grid.shape), 0, 255).round().astype(np.uint8)
    for name, f in (("a", f1), ("b", f2)):
        (tmp_path / f"{name}.json").write_text(json.dumps(f.reshape(-1).tolist()))
    out = subprocess.run(["node", str(ROOT / "tests" / "engine_check.mjs"), str(tmp_path / "a.json"), str(tmp_path / "b.json")],
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    lut = core.build_lut(lib)
    _, _, prev = core.live_step(f1.astype(float), lib, lut, {}, 9.0)
    slots, tiles, _ = core.live_step(f2.astype(float), lib, lut, prev, 9.0)
    assert (np.array(js["slots2"]).reshape(-1, 3) == slots).all()
    agree = (np.array(js["tiles2"]) == tiles).mean()
    assert agree > 0.999, agree
    assert (tiles == np.array([prev.get(tuple(s), -1) for s in slots.tolist()])).mean() > 0.5      # hysteresis really kept tiles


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
