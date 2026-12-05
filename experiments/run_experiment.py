"""Run the tests declared in HYPOTHESES.md. Every number in the write-up comes from the file this writes.

Run:  python -m experiments.run_experiment
Writes results/results.json, results/RESULTS.md and results/examples.jpg
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

from mosaic import core
from mosaic.core import TileLibrary

ROOT = Path(__file__).resolve().parent.parent
SEED = 7
N_BASE = (core.GRID_W // 2) * (core.GRID_H // 2)      # 2,304 tiles in the uniform baseline
N_BOOT = 10_000
FRAMES = 30
ERROR_FRAMES = (10, 20, 30)                            # frames on which H5 error is measured
GRID = (core.GRID_H, core.GRID_W)


# ---------------------------------------------------------------- metrics

def small_target(img: Image.Image) -> np.ndarray:
    """The target at 2 pixels per fine cell (256 x 144)."""
    return core.to_grid(img, core.GRID_W * 2, core.GRID_H * 2).round().astype(np.uint8)


def score(slots, tiles, lib, target_small) -> tuple[float, float]:
    """(mean CIEDE2000, SSIM on lightness) between the mosaic and the target at 256 x 144."""
    return score_image(core.render(slots, tiles, lib, GRID, cell_px=2), target_small)


def score_image(m: np.ndarray, target_small: np.ndarray) -> tuple[float, float]:
    la, lb = rgb2lab(m), rgb2lab(target_small)
    err = float(deltaE_ciede2000(la, lb).mean())
    ssim = float(structural_similarity(la[..., 0], lb[..., 0], data_range=100))
    return err, ssim


def dup_rate(tiles: np.ndarray) -> float:
    """Share of side-by-side pairs (left-right and up-down) showing the same artwork. Uniform grid only."""
    t = tiles.reshape(core.GRID_H // 2, core.GRID_W // 2)
    same = (t[:, 1:] == t[:, :-1]).sum() + (t[1:, :] == t[:-1, :]).sum()
    return float(same / (t[:, 1:].size + t[1:, :].size))


def rel_change(variant, base, rng) -> dict:
    """Relative change of the mean, with a paired bootstrap interval over images."""
    v, b = np.asarray(variant, float), np.asarray(base, float)
    out = {"base_mean": float(b.mean()), "variant_mean": float(v.mean()),
           "rel_change": float(v.mean() / b.mean() - 1), "n": int(len(v))}
    if len(v) >= 20:
        idx = rng.integers(0, len(v), (N_BOOT, len(v)))
        boot = v[idx].mean(1) / b[idx].mean(1) - 1
        out["ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    else:
        out["ci95"] = None            # too few images for an interval
    return out


# ---------------------------------------------------------------- one image, all still-image conditions

def still_conditions(img: Image.Image, lib: TileLibrary, lut: np.ndarray, rng) -> dict:
    grid = core.to_grid(img)
    tgt = small_target(img)
    r = {}
    u_slots, u_cols = core.uniform(grid, 1)
    cand_lab, _ = core.match_exact(u_cols, lib, "lab")
    cand_rgb, _ = core.match_exact(u_cols, lib, "rgb")
    r["err_lab"], r["ssim_lab"] = score(u_slots, cand_lab[:, 0], lib, tgt)
    r["err_rgb"], r["ssim_rgb"] = score(u_slots, cand_rgb[:, 0], lib, tgt)
    # H2: quadtree at the same tile count
    q_slots, q_cols, thr = core.quadtree_for_count(grid, N_BASE)
    q_cand, _ = core.match_exact(q_cols, lib, "lab")
    r["err_quad"], r["ssim_quad"] = score(q_slots, q_cand[:, 0], lib, tgt)
    r["n_quad"], r["thr_quad"] = int(len(q_slots)), float(thr)
    # H3: repeat penalty
    pen = core.choose(u_slots, cand_lab, GRID, penalty=True)
    r["err_pen"], r["ssim_pen"] = score(u_slots, pen, lib, tgt)
    r["dup_base"], r["dup_pen"] = dup_rate(cand_lab[:, 0]), dup_rate(pen)
    r["unique_base"], r["unique_pen"] = int(len(np.unique(cand_lab[:, 0]))), int(len(np.unique(pen)))
    # H4: lookup table
    cand_lut, _ = core.match_lut(u_cols, lib, lut)
    r["err_lut"], r["ssim_lut"] = score(u_slots, cand_lut[:, 0], lib, tgt)
    r["lut_same_tile"] = float((cand_lut[:, 0] == cand_lab[:, 0]).mean())
    # ---- added after the review, not pre-registered (description only) ----
    # the shipped pipeline (quadtree + lookup table + repeat penalty) at the baseline's tile budget
    f_cand, _ = core.match_lut(q_cols, lib, lut)
    r["err_full"], _ = score(q_slots, core.choose(q_slots, f_cand, GRID, penalty=True), lib, tgt)
    # scale: flat colour blocks (best a mean-colour tile can do) and random tiles (no matching at all)
    flat = np.repeat(np.repeat(u_cols.reshape(core.GRID_H // 2, core.GRID_W // 2, 3), 4, 0), 4, 1).round().astype(np.uint8)
    r["err_flat"], _ = score_image(flat, tgt)
    r["err_random"], _ = score(u_slots, rng.integers(0, len(lib), len(u_slots)), lib, tgt)
    return r


def video_condition(img: Image.Image, lib: TileLibrary, sigma: float, rng) -> dict:
    """H5 on a simulated video: the still image plus Gaussian noise on every fine cell, every frame."""
    grid = core.to_grid(img)
    tgt = small_target(img)
    prev_raw = prev_hys = None
    flick_raw, flick_hys, err_raw, err_hys = [], [], [], []
    slots, _ = core.uniform(grid, 1)
    for f in range(1, FRAMES + 1):
        noisy = np.clip(grid + rng.normal(0, sigma, grid.shape), 0, 255)
        cols = noisy.reshape(core.GRID_H // 2, 2, core.GRID_W // 2, 2, 3).mean((1, 3)).reshape(-1, 3)   # uniform 2x2 slots
        lab = core.rgb_to_lab(cols)
        raw = ((lab[:, None, :] - lib.lab[None, :, :]) ** 2).sum(-1).argmin(1).astype(np.int32)       # exact nearest tile
        hys = raw if prev_hys is None else core.hysteresis(prev_hys, raw, cols, lib)
        if prev_raw is not None:
            flick_raw.append(float((raw != prev_raw).mean()))
            flick_hys.append(float((hys != prev_hys).mean()))
        if f in ERROR_FRAMES:
            err_raw.append(score(slots, raw, lib, tgt)[0])
            err_hys.append(score(slots, hys, lib, tgt)[0])
        prev_raw, prev_hys = raw, hys
    return {"flicker_raw": float(np.mean(flick_raw)), "flicker_hys": float(np.mean(flick_hys)),
            "err_raw": float(np.mean(err_raw)), "err_hys": float(np.mean(err_hys))}


# ---------------------------------------------------------------- hypotheses

def still_summary(rows: list[dict], rng) -> dict:
    col = lambda k: [r[k] for r in rows]
    return {
        "H1_lab_vs_rgb_error": rel_change(col("err_lab"), col("err_rgb"), rng),
        "H1_lab_vs_rgb_ssim": rel_change(col("ssim_lab"), col("ssim_rgb"), rng),
        "H2_quadtree_vs_uniform_error": rel_change(col("err_quad"), col("err_lab"), rng),
        "H2_quadtree_vs_uniform_ssim": rel_change(col("ssim_quad"), col("ssim_lab"), rng),
        "H2_quadtree_tile_count": {"mean": float(np.mean(col("n_quad"))), "min": int(min(col("n_quad"))),
                                   "max": int(max(col("n_quad"))), "target": N_BASE},
        "H3_penalty_duplicates": rel_change(col("dup_pen"), col("dup_base"), rng),
        "H3_penalty_error": rel_change(col("err_pen"), col("err_lab"), rng),
        "H3_unique_tiles": {"without": float(np.mean(col("unique_base"))), "with": float(np.mean(col("unique_pen")))},
        "H4_lut_vs_exact_error": rel_change(col("err_lut"), col("err_lab"), rng),
        "H4_lut_same_tile_share": float(np.mean(col("lut_same_tile"))),
        "extra_full_pipeline_vs_baseline_error": rel_change(col("err_full"), col("err_lab"), rng),
        "extra_scale": {"flat_colour_blocks": float(np.mean(col("err_flat"))), "baseline": float(np.mean(col("err_lab"))),
                        "random_tiles": float(np.mean(col("err_random")))},
    }


def verdicts(s: dict, v: dict) -> dict:
    h1, h2 = s["H1_lab_vs_rgb_error"], s["H2_quadtree_vs_uniform_error"]
    cnt = s["H2_quadtree_tile_count"]
    count_ok = abs(cnt["min"] - N_BASE) <= 0.02 * N_BASE and abs(cnt["max"] - N_BASE) <= 0.02 * N_BASE
    return {
        "H1": {"pass": bool(h1["rel_change"] <= -0.03 and h1["ci95"][1] < 0),
               "rule": "error drops >= 3% and interval excludes 0"},
        "H2": {"pass": bool(h2["rel_change"] <= -0.05 and h2["ci95"][1] < 0 and count_ok),
               "tile_count_within_2pct": bool(count_ok),
               "rule": "error drops >= 5%, interval excludes 0, tile count within 2%"},
        "H3": {"pass": bool(s["H3_penalty_duplicates"]["rel_change"] <= -0.80 and s["H3_penalty_error"]["rel_change"] <= 0.05),
               "rule": "duplicates drop >= 80% and error rises <= 5%"},
        "H4": {"pass": bool(s["H4_lut_vs_exact_error"]["ci95"][1] <= 0.02),
               "rule": "upper end of the error interval <= 2%"},
        "H5": {"pass": bool(v["flicker"]["rel_change"] <= -0.80 and v["error"]["rel_change"] <= 0.03),
               "rule": "flicker drops >= 80% and error rises <= 3%"},
    }


def video_summary(rows: list[dict], rng) -> dict:
    col = lambda k: [r[k] for r in rows]
    return {"flicker": rel_change(col("flicker_hys"), col("flicker_raw"), rng),
            "error": rel_change(col("err_hys"), col("err_raw"), rng)}


# ---------------------------------------------------------------- extras

def speed(lib: TileLibrary, lut: np.ndarray, rng) -> dict:
    """Matching time for a full fine grid (9,216 slots) in numpy. Descriptive only."""
    cols = rng.uniform(0, 255, (core.GRID_W * core.GRID_H, 3))
    out = {}
    for name, fn in (("exact_ms", lambda: core.match_exact(cols, lib, "lab")), ("lut_ms", lambda: core.match_lut(cols, lib, lut))):
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1000)
        out[name] = float(np.median(t))
    out["slots"] = len(cols)
    out["note"] = "numpy on the machine that ran the experiment; not the browser"
    return out


def load_photos() -> list[Image.Image]:
    from skimage import data
    out = []
    for name in ("astronaut", "chelsea", "coffee", "rocket"):
        try:
            out.append((name, Image.fromarray(getattr(data, name)())))
        except Exception:
            pass
    return out


def examples(targets, lib, lut, path: Path) -> None:
    """Target | uniform baseline | full pipeline at the same tile count, for three targets."""
    rows = []
    for img in targets[:3]:
        grid = core.to_grid(img)
        tgt = np.asarray(Image.fromarray(core.to_grid(img, 1024, 576).round().astype(np.uint8)))
        us, uc = core.uniform(grid, 1)
        base = core.render(us, core.match_exact(uc, lib, "lab", 1)[0][:, 0], lib, GRID, 8)
        qs, qc, _ = core.quadtree_for_count(grid, N_BASE)            # same number of tiles as the middle picture
        full = core.render(qs, core.choose(qs, core.match_lut(qc, lib, lut)[0], GRID), lib, GRID, 8)
        rows.append(np.concatenate([tgt, base, full], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path, quality=88)


def table(res: dict) -> str:
    pct = lambda x: f"{100 * x:+.1f}%"
    ci = lambda d: f"{pct(d['ci95'][0])} to {pct(d['ci95'][1])}" if d["ci95"] else "n too small"
    s, v, verdict = res["main"]["still"], res["main"]["video"], res["verdicts"]
    x = s["extra_scale"]
    mark = lambda h: "PASS" if verdict[h]["pass"] else "FAIL"
    lines = [
        "# Results", "",
        "Generated by `experiments/run_experiment.py`. Do not edit by hand. Source: `results/results.json`.", "",
        f"Tiles: {res['setup']['n_tiles']}. Targets: {res['setup']['n_targets']} held-out artworks. Seed {SEED}.", "",
        "| # | Test | Change | 95% interval | Verdict |", "|---|------|--------|--------------|---------|",
        f"| H1 | CIELAB vs RGB matching, error | {pct(s['H1_lab_vs_rgb_error']['rel_change'])} | {ci(s['H1_lab_vs_rgb_error'])} | {mark('H1')} |",
        f"| H2 | Quadtree vs uniform grid, error (same tile count) | {pct(s['H2_quadtree_vs_uniform_error']['rel_change'])} | {ci(s['H2_quadtree_vs_uniform_error'])} | {mark('H2')} |",
        f"| H3 | Repeat penalty, adjacent duplicates | {pct(s['H3_penalty_duplicates']['rel_change'])} | {ci(s['H3_penalty_duplicates'])} | {mark('H3')} |",
        f"| H3 | Repeat penalty, error | {pct(s['H3_penalty_error']['rel_change'])} | {ci(s['H3_penalty_error'])} | |",
        f"| H4 | Lookup table vs exact search, error | {pct(s['H4_lut_vs_exact_error']['rel_change'])} | {ci(s['H4_lut_vs_exact_error'])} | {mark('H4')} |",
        f"| H5 | Hysteresis, flicker (simulated video) | {pct(v['flicker']['rel_change'])} | {ci(v['flicker'])} | {mark('H5')} |",
        f"| H5 | Hysteresis, error | {pct(v['error']['rel_change'])} | {ci(v['error'])} | |", "",
        "Negative error change = better. Error is mean CIEDE2000 at viewing distance.", "",
        "## How to read these", "",
        f"- Scale of the error: flat colour blocks score {x['flat_colour_blocks']:.2f} (the best a mean-colour match can reach), "
        f"the baseline {x['baseline']:.2f}, random tiles {x['random_tiles']:.2f}.",
        "- H1 is partly circular: the error metric is a CIELAB-family formula, so it leans towards CIELAB matching. SSIM is in results.json as a second view.",
        "- H3's duplicate test cannot fail for side-by-side tiles: the penalty forbids them by design (4 placed neighbours, 8 candidates). The real question is its cost in error.",
        f"  Different artworks per mosaic: {s['H3_unique_tiles']['without']:.0f} without the penalty, {s['H3_unique_tiles']['with']:.0f} with it.",
        "- H5 is a best case: still picture, uniform grid, exact match. It does not measure lag when the subject moves, and the app adds the quadtree, the lookup table and the penalty on top.",
        "- The targets are paintings from the same museum as the tiles. The product is for webcam faces. Only 4 real photographs were checked, with no interval.",
        "- The app's default 10% tint blends in the true colour. The experiment uses no tint.", "",
        "## Added after the code review (not pre-registered, description only)", "",
        f"Full shipped pipeline (quadtree + lookup table + repeat penalty) vs the baseline, same tile count: "
        f"error {pct(s['extra_full_pipeline_vs_baseline_error']['rel_change'])} ({ci(s['extra_full_pipeline_vs_baseline_error'])}).", "",
        "## Robustness", "",
        "| Check | H1 error | H2 error | H3 duplicates | H3 error | H4 error |", "|---|---|---|---|---|---|",
    ]
    for name, r in res["robustness"]["still"].items():
        lines.append(f"| {name} (n={r['H1_lab_vs_rgb_error']['n']}) | {pct(r['H1_lab_vs_rgb_error']['rel_change'])} | "
                     f"{pct(r['H2_quadtree_vs_uniform_error']['rel_change'])} | {pct(r['H3_penalty_duplicates']['rel_change'])} | "
                     f"{pct(r['H3_penalty_error']['rel_change'])} | {pct(r['H4_lut_vs_exact_error']['rel_change'])} |")
    lines += ["", "| Noise (std, 0-255 scale) | Flicker without | Flicker with | Flicker change | Error change |", "|---|---|---|---|---|"]
    for name, r in res["robustness"]["video"].items():
        lines.append(f"| {name} | {100 * r['flicker']['base_mean']:.1f}% | {100 * r['flicker']['variant_mean']:.1f}% | "
                     f"{pct(r['flicker']['rel_change'])} | {pct(r['error']['rel_change'])} |")
    lines += ["", "| Tiles in library | Baseline error (CIEDE2000) |", "|---|---|"]
    for n, e in res["robustness"]["library_size_curve"].items():
        lines.append(f"| {n} | {e:.2f} |")
    sp = res["speed_numpy"]
    lines += ["", "## Speed (description, not a hypothesis)", "",
              f"Matching {sp['slots']:,} slots in numpy: exact search {sp['exact_ms']:.0f} ms, lookup table {sp['lut_ms']:.0f} ms.",
              "Browser speed is in `results/browser_check.json`.", "",
              "## Real vs simulated", "",
              "- Real: all tiles and all targets (museum artworks), the photographs in the robustness check.",
              "- Simulated: the video in H5 (a still image plus Gaussian noise). No real webcam footage was measured.", ""]
    return "\n".join(lines)


def main() -> None:
    t_start = time.time()
    rng = np.random.default_rng([SEED, 0])                       # bootstrap
    subset = lambda n: np.sort(np.random.default_rng([SEED, 2, n]).choice(len(lib), n, replace=False))
    stills = lambda images, l, t: [still_conditions(im, l, t, np.random.default_rng([SEED, 3, i])) for i, im in enumerate(images)]
    lib = TileLibrary.load()
    lut = core.build_lut(lib)
    tdir = ROOT / "data" / "targets"
    tmeta = json.loads((tdir / "targets.json").read_text())
    targets = [Image.open(tdir / f"{m['id']}.jpg").convert("RGB") for m in tmeta]
    tile_ids = {m["id"] for m in lib.meta}
    assert not tile_ids & {m["id"] for m in tmeta}, "targets must be held out from the tiles"
    print(f"{len(lib)} tiles, {len(targets)} targets")

    still = stills(targets, lib, lut)
    print("still conditions done", round(time.time() - t_start), "s")
    video = {s: [video_condition(im, lib, s, np.random.default_rng([SEED, 1, int(s * 10), i])) for i, im in enumerate(targets)]
             for s in (2.0, 1.0, 4.0)}
    print("video conditions done", round(time.time() - t_start), "s")

    main_still, main_video = still_summary(still, rng), video_summary(video[2.0], rng)
    res = {
        "setup": {"seed": SEED, "n_tiles": len(lib), "n_targets": len(targets), "grid": [core.GRID_W, core.GRID_H],
                  "baseline_tiles": N_BASE, "bootstrap_resamples": N_BOOT, "frames": FRAMES,
                  "h5_error_frames": list(ERROR_FRAMES),
                  "seeds": "numpy default_rng([7, step, ...]) for every random step", "python": platform.python_version(),
                  "tile_source": "Art Institute of Chicago open access (CC0)"},
        "main": {"still": main_still, "video": main_video},
        "verdicts": verdicts(main_still, main_video),
        "robustness": {"still": {}, "video": {}, "library_size_curve": {}},
    }

    # Robustness 1: smaller libraries
    for n in (512, 1024):
        sub = lib.subset(subset(n))
        res["robustness"]["still"][f"{n} tiles"] = still_summary(stills(targets, sub, core.build_lut(sub)), rng)
    # Robustness 2: real photographs
    photos = load_photos()
    if photos:
        res["robustness"]["still"]["photographs"] = still_summary(stills([im for _, im in photos], lib, lut), rng)
        res["robustness"]["photo_names"] = [n for n, _ in photos]
    # Robustness 3: other noise levels
    for s in (1.0, 2.0, 4.0):
        res["robustness"]["video"][f"std {s:g}"] = video_summary(video[s], rng)
    # Robustness 4: error versus library size (uniform grid, exact CIELAB match)
    for n in (256, 512, 1024, 2048):
        sub = lib if n == len(lib) else lib.subset(subset(n))
        errs = []
        for im in targets:
            sl, co = core.uniform(core.to_grid(im), 1)
            errs.append(score(sl, core.match_exact(co, sub, "lab", 1)[0][:, 0], sub, small_target(im))[0])
        res["robustness"]["library_size_curve"][str(n)] = float(np.mean(errs))

    res["speed_numpy"] = speed(lib, lut, rng)
    res["per_image_still"] = still
    res["runtime_seconds"] = round(time.time() - t_start)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "RESULTS.md").write_text(table(res))
    examples(targets, lib, lut, out / "examples.jpg")
    print(table(res))


if __name__ == "__main__":
    main()
