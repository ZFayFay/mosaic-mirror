"""Round 2: run the tests declared in HYPOTHESES.md (H6-H12). Every number in the write-up comes from the file this writes.

Run:  python -m experiments.run_round2        (needs: cd tools && npm install, for the CLIP text model)
Writes results/results_round2.json, results/RESULTS_round2.md and results/examples_round2.jpg
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.run_experiment import load_photos, rel_change, score_image
from mosaic import core, words
from mosaic.core import TileLibrary

ROOT = Path(__file__).resolve().parent.parent
SEED = 7
N_SAME = 2304          # tile count for H6 / H8 (the round-1 baseline)
N_UNIQUE = 2000        # slot count for H11 / H12
GRID = (core.GRID_H, core.GRID_W)

PROMPTS = {
    "the sea": "sea ocean coast harbor harbour beach waves marine seascape bay shore",
    "a horse": "horse horses horseman rider riders cavalry equestrian",
    "flowers": "flower flowers bouquet rose roses lily lilies tulip tulips peonies chrysanthemum chrysanthemums floral blossom blossoms",
    "a portrait of a woman": "woman lady madame mrs queen princess",
    "a dog": "dog dogs hound hounds puppy spaniel terrier",
    "a ship": "ship ships boat boats sailboat vessel steamer frigate schooner yacht",
    "mountains": "mountain mountains mount alps peak hills valley",
    "a church": "church cathedral chapel abbey mosque temple",
    "a cat": "cat cats kitten",
    "trees": "tree trees forest woods oak pine grove",
    "birds": "bird birds crane cranes heron owl parrot hawk eagle duck ducks rooster sparrow",
    "a city street": "street city town square boulevard avenue paris london venice",
}


# ---------------------------------------------------------------- helpers

def targets_small(img: Image.Image):
    """The target at 2 px per fine cell (main error) and 4 px per fine cell (fine error)."""
    return (core.to_grid(img, core.GRID_W * 2, core.GRID_H * 2).round().astype(np.uint8),
            core.to_grid(img, core.GRID_W * 4, core.GRID_H * 4).round().astype(np.uint8))


def errors(slots, tiles, lib, tgt2, tgt4) -> tuple[float, float]:
    e2 = score_image(core.render(slots, tiles, lib, GRID, cell_px=2), tgt2)[0]
    e4 = score_image(core.render(slots, tiles, lib, GRID, cell_px=4), tgt4)[0]
    return e2, e4


def mean_pipeline(slots, colours, lib, lut8):
    return core.choose(slots, core.match_lut(colours, lib, lut8)[0], GRID, penalty=True)


def pattern_pipeline(slots, quarters, lib, lut32):
    return core.choose(slots, core.match_pattern(quarters, lib, lut32)[0], GRID, penalty=True)


class Library:
    """A tile library with both lookup tables built once."""
    def __init__(self, lib: TileLibrary):
        self.lib = lib
        self.lut8 = core.build_lut(lib, k=core.TOP_K)
        self.lut32 = core.build_lut(lib, k=core.TOP_K_PATTERN)


# ---------------------------------------------------------------- per image

def matching_conditions(img: Image.Image, L: Library) -> dict:
    """H6, H7, H8 for one image."""
    lib = L.lib
    g2, g = core.to_grids(img)
    tgt2, tgt4 = targets_small(img)
    r = {}
    q_slots, q_cols, _ = core.quadtree_for_count(g, N_SAME)
    q_quarters = core.slot_quarters(g2, q_slots)
    r["n_quad"] = int(len(q_slots))
    r["err_mean"], r["fine_mean"] = errors(q_slots, mean_pipeline(q_slots, q_cols, lib, L.lut8), lib, tgt2, tgt4)
    r["err_pat"], r["fine_pat"] = errors(q_slots, pattern_pipeline(q_slots, q_quarters, lib, L.lut32), lib, tgt2, tgt4)
    u_slots, _ = core.uniform(g, 1)
    u_quarters = core.slot_quarters(g2, u_slots)
    r["err_pat_uniform"], r["fine_pat_uniform"] = errors(u_slots, pattern_pipeline(u_slots, u_quarters, lib, L.lut32), lib, tgt2, tgt4)
    # H7: shortcut vs exact, uniform grid, no penalty
    short = core.match_pattern(u_quarters, lib, L.lut32)[0][:, 0]
    exact = core.match_pattern_exact(u_quarters, lib, 1)[0][:, 0]
    r["err_short"], _ = errors(u_slots, short, lib, tgt2, tgt4)
    r["err_exact"], _ = errors(u_slots, exact, lib, tgt2, tgt4)
    r["short_same_tile"] = float((short == exact).mean())
    return r


def unique_conditions(img: Image.Image, L: Library) -> dict:
    """H11, H12 for one image."""
    lib = L.lib
    g2, g = core.to_grids(img)
    tgt2, tgt4 = targets_small(img)
    slots, _, _ = core.quadtree_for_count(g, N_UNIQUE)
    quarters = core.slot_quarters(g2, slots)
    cost = core.pattern_cost(quarters, lib)
    idx = np.arange(len(slots))
    opt, greedy = core.assign_unique(cost), core.greedy_unique(cost)
    best_first = global_greedy(cost)                     # added after review: a stronger greedy (not pre-registered)
    shipped = pattern_pipeline(slots, quarters, lib, L.lut32)
    r = {"n_slots": int(len(slots)), "max_uses": core.max_uses(len(slots), len(lib)),
         "count_ok": bool(abs(len(slots) - N_UNIQUE) <= 0.02 * N_UNIQUE)}
    for name, t in (("opt", opt), ("greedy", greedy), ("bestfirst", best_first), ("shipped", shipped)):
        r[f"err_{name}"], r[f"fine_{name}"] = errors(slots, t, lib, tgt2, tgt4)
        r[f"cost_{name}"] = float(cost[idx, t].mean())
        r[f"distinct_{name}"] = int(len(np.unique(t)))
    return r


def global_greedy(cost: np.ndarray) -> np.ndarray:
    """Best-first greedy: take the cheapest (slot, tile) pair left, over the whole print, until every slot is filled."""
    n, m = cost.shape
    k = core.max_uses(n, m)
    left, out, done = np.full(m, k), np.full(n, -1, np.int32), 0
    for flat in np.argsort(cost, axis=None, kind="stable"):
        i, t = divmod(int(flat), m)
        if out[i] < 0 and left[t] > 0:
            out[i] = t; left[t] -= 1; done += 1
            if done == n:
                break
    return out


# ---------------------------------------------------------------- words

def keyword_hits(meta: list, keywords: str) -> np.ndarray:
    pat = re.compile(r"\b(" + "|".join(map(re.escape, keywords.split())) + r")\b", re.IGNORECASE)
    return np.array([bool(pat.search(m["t"])) for m in meta])


def lift_table(meta, tile_vec, template: str) -> dict:
    from scipy.stats import hypergeom, rankdata
    tv = words.text_vectors([template.format(p) for p in PROMPTS])
    out = {}
    for (prompt, kw), t in zip(PROMPTS.items(), tv):
        hits = keyword_hits(meta, kw)
        score = tile_vec @ t
        top = np.argsort(-score, kind="stable")[:50]
        base, K, h = hits.mean(), int(hits.sum()), int(hits[top].sum())
        # added after review (not pre-registered): chance of >= h hits in 50 random tiles, and AUC over all tiles
        ranks = rankdata(score)
        auc = float((ranks[hits].sum() - K * (K + 1) / 2) / (K * (len(hits) - K))) if 0 < K < len(hits) else None
        out[prompt] = {"keyword_tiles": K, "base_rate": float(base), "top50_hits": h,
                       "lift": float(hits[top].mean() / base) if base > 0 else None, "kept": bool(K >= 10),
                       "p_value": float(hypergeom.sf(h - 1, len(hits), K, 50)) if K else None, "auc": auc}
    kept = [v["lift"] for v in out.values() if v["kept"]]
    aucs = [v["auc"] for v in out.values() if v["kept"]]
    return {"per_prompt": out, "median_lift": float(np.median(kept)), "n_kept": len(kept), "median_auc": float(np.median(aucs)),
            "left_out": [p for p, v in out.items() if not v["kept"]]}


def words_cost(targets, lib: TileLibrary, tile_vec) -> dict:
    """H10: shipped pipeline (pattern) on the top-512 tiles per prompt vs a random 512 tiles."""
    tv = words.text_vectors([words.TEMPLATE.format(p) for p in PROMPTS])
    subsets = []
    for i, t in enumerate(tv):
        top = Library(lib.subset(np.sort(np.argsort(-(tile_vec @ t), kind="stable")[:512])))
        rnd = Library(lib.subset(np.sort(np.random.default_rng([SEED, 4, i]).choice(len(lib), 512, replace=False))))
        subsets.append((top, rnd))
    per_target_top, per_target_rnd, per_prompt = [], [], {p: [[], []] for p in PROMPTS}
    for img in targets:
        g2, g = core.to_grids(img)
        tgt2, tgt4 = targets_small(img)
        slots, _, _ = core.quadtree_for_count(g, N_SAME)
        quarters = core.slot_quarters(g2, slots)
        e_top, e_rnd = [], []
        for p, (top, rnd) in zip(PROMPTS, subsets):
            a = errors(slots, pattern_pipeline(slots, quarters, top.lib, top.lut32), top.lib, tgt2, tgt4)[0]
            b = errors(slots, pattern_pipeline(slots, quarters, rnd.lib, rnd.lut32), rnd.lib, tgt2, tgt4)[0]
            e_top.append(a); e_rnd.append(b)
            per_prompt[p][0].append(a); per_prompt[p][1].append(b)
        per_target_top.append(np.mean(e_top)); per_target_rnd.append(np.mean(e_rnd))
    return {"top_vs_random": (per_target_top, per_target_rnd),
            "per_prompt": {p: {"top512_error": float(np.mean(v[0])), "random512_error": float(np.mean(v[1])),
                               "rel_change": float(np.mean(v[0]) / np.mean(v[1]) - 1)} for p, v in per_prompt.items()}}


# ---------------------------------------------------------------- summaries

def matching_summary(rows, rng) -> dict:
    c = lambda k: [r[k] for r in rows]
    return {
        "H6_pattern_vs_mean_error": rel_change(c("err_pat"), c("err_mean"), rng),
        "H6_pattern_vs_mean_fine_error": rel_change(c("fine_pat"), c("fine_mean"), rng),
        "H7_shortcut_vs_exact_error": rel_change(c("err_short"), c("err_exact"), rng),
        "H7_shortcut_same_tile_share": float(np.mean(c("short_same_tile"))),
        "H8_quadtree_vs_uniform_error": rel_change(c("err_pat"), c("err_pat_uniform"), rng),
        "H8_quadtree_vs_uniform_fine_error": rel_change(c("fine_pat"), c("fine_pat_uniform"), rng),
        "quadtree_tile_count": {"min": int(min(c("n_quad"))), "max": int(max(c("n_quad"))), "target": N_SAME,
                                "misses": int(sum(abs(x - N_SAME) > 0.02 * N_SAME for x in c("n_quad")))},
    }


def unique_summary(rows, rng) -> dict:
    c = lambda k: [r[k] for r in rows]
    return {
        "H11_optimal_vs_greedy_error": rel_change(c("err_opt"), c("err_greedy"), rng),
        "H11_optimal_vs_greedy_fine_error": rel_change(c("fine_opt"), c("fine_greedy"), rng),
        "H12_optimal_vs_shipped_error": rel_change(c("err_opt"), c("err_shipped"), rng),
        "H12_optimal_vs_shipped_fine_error": rel_change(c("fine_opt"), c("fine_shipped"), rng),
        "mean_pattern_cost": {k: float(np.mean(c(f"cost_{k}"))) for k in ("opt", "greedy", "shipped")},
        "distinct_artworks": {k: float(np.mean(c(f"distinct_{k}"))) for k in ("opt", "greedy", "shipped")},
        "slots": {"min": int(min(c("n_slots"))), "max": int(max(c("n_slots"))), "max_uses": int(max(c("max_uses"))),
                  "count_misses": int(sum(not x for x in c("count_ok")))},
        "extra_optimal_vs_bestfirst_greedy_error": rel_change(c("err_opt"), c("err_bestfirst"), rng),
    }


def verdicts(m, w, u) -> dict:
    h6, h7, h8 = m["H6_pattern_vs_mean_error"], m["H7_shortcut_vs_exact_error"], m["H8_quadtree_vs_uniform_error"]
    h10, h11, h12 = w["H10_top512_vs_random512_error"], u["H11_optimal_vs_greedy_error"], u["H12_optimal_vs_shipped_error"]
    return {
        "H6": {"pass": bool(h6["rel_change"] <= -0.05 and h6["ci95"][1] < 0), "rule": "error drops >= 5% and interval excludes 0"},
        "H7": {"pass": bool(h7["ci95"][1] <= 0.02), "rule": "upper end of the error interval <= +2%"},
        "H8": {"pass": bool(h8["rel_change"] < 0 and h8["ci95"][1] < 0), "rule": "error lower and interval excludes 0"},
        "H9": {"pass": bool(w["H9_lift"]["median_lift"] >= 3), "rule": "median lift >= 3 over the prompts kept"},
        "H10": {"pass": bool(h10["rel_change"] <= 0.15), "rule": "error rises <= 15% vs a random 512 tiles"},
        "H11": {"pass": bool(h11["rel_change"] <= -0.10 and h11["ci95"][1] < 0), "rule": "error drops >= 10% and interval excludes 0"},
        "H12": {"pass": bool(h12["rel_change"] <= 0.20), "rule": "optimal error <= 20% above the shipped pipeline"},
        "note": "H10 and H12 pass rules use the point estimate only (as pre-registered); their interval upper ends are in the table.",
    }


def browser_solver_speed(img: Image.Image, lib: TileLibrary) -> dict:
    """Time docs/assign.js in Node on one real 2,000-slot print, and check it matches scipy."""
    g2, g = core.to_grids(img)
    slots, _, _ = core.quadtree_for_count(g, N_UNIQUE)
    q = core.slot_quarters(g2, slots)
    cost = core.pattern_cost(q, lib)
    t0 = time.perf_counter()
    ref = core.assign_unique(cost)
    scipy_ms = (time.perf_counter() - t0) * 1000
    path = Path("/tmp/mosaic_assign.json")
    path.write_text(json.dumps({"n": len(slots), "nTiles": len(lib), "slotQLab": core.rgb_to_lab(q).reshape(-1).tolist(),
                                "tileQLab": lib.qlab.reshape(-1).tolist()}))
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "assign_check.mjs"), str(path)],
                                   capture_output=True, text=True, check=True).stdout)
    best = float(cost[np.arange(len(slots)), ref].sum())
    return {"slots": int(len(slots)), "tiles": len(lib), "scipy_ms": round(scipy_ms), "js_node_ms": round(js["ms"]),
            "same_total_cost": bool(abs(js["total"] - best) <= 1e-6 * best),
            "note": "Node 22 on the machine that ran the experiment; browsers on a laptop will differ"}


# ---------------------------------------------------------------- report

def table(res: dict) -> str:
    pct = lambda x: f"{100 * x:+.1f}%"
    ci = lambda d: f"{pct(d['ci95'][0])} to {pct(d['ci95'][1])}" if d.get("ci95") else "n too small"
    m, w, u, v = res["main"]["matching"], res["main"]["words"], res["main"]["unique"], res["verdicts"]
    mark = lambda h: "PASS" if v[h]["pass"] else "FAIL"
    lift = w["H9_lift"]
    fmt_p = lambda x: "-" if x is None else (f"{x:.0e}" if x < 0.001 else f"{x:.3f}")
    L = [
        "# Results, round 2", "",
        "Generated by `experiments/run_round2.py`. Do not edit by hand. Source: `results/results_round2.json`.", "",
        f"Tiles: {res['setup']['n_tiles']}. Targets: {res['setup']['n_targets']} held-out artworks. Seed {SEED}. "
        "Rules: `HYPOTHESES.md`, round 2 (committed before this code).", "",
        "| # | Test | Change | 95% interval | Verdict |", "|---|------|--------|--------------|---------|",
        f"| H6 | Pattern vs mean-colour matching, error | {pct(m['H6_pattern_vs_mean_error']['rel_change'])} | {ci(m['H6_pattern_vs_mean_error'])} | {mark('H6')} |",
        f"| H6 | same, fine error | {pct(m['H6_pattern_vs_mean_fine_error']['rel_change'])} | {ci(m['H6_pattern_vs_mean_fine_error'])} | |",
        f"| H7 | Pattern shortcut vs exact pattern search, error | {pct(m['H7_shortcut_vs_exact_error']['rel_change'])} | {ci(m['H7_shortcut_vs_exact_error'])} | {mark('H7')} |",
        f"| H8 | Quadtree vs uniform grid with pattern matching, error | {pct(m['H8_quadtree_vs_uniform_error']['rel_change'])} | {ci(m['H8_quadtree_vs_uniform_error'])} | {mark('H8')} |",
        f"| H8 | same, fine error | {pct(m['H8_quadtree_vs_uniform_fine_error']['rel_change'])} | {ci(m['H8_quadtree_vs_uniform_fine_error'])} | |",
        f"| H9 | Words find matching tiles: median lift over {lift['n_kept']} prompts | {lift['median_lift']:.1f}x | | {mark('H9')} |",
        f"| H10 | Top-512 word tiles vs random 512, error | {pct(w['H10_top512_vs_random512_error']['rel_change'])} | {ci(w['H10_top512_vs_random512_error'])} | {mark('H10')} |",
        f"| H11 | Each artwork once: optimal vs greedy, error | {pct(u['H11_optimal_vs_greedy_error']['rel_change'])} | {ci(u['H11_optimal_vs_greedy_error'])} | {mark('H11')} |",
        f"| H12 | Each artwork once (optimal) vs repeats allowed, error | {pct(u['H12_optimal_vs_shipped_error']['rel_change'])} | {ci(u['H12_optimal_vs_shipped_error'])} | {mark('H12')} |",
        "", "Negative error change = better. Error is mean CIEDE2000 at 2 px per fine cell; fine error at 4 px per fine cell.", "",
        "## How to read these", "",
        "- **The main error favours pattern matching by construction.** At 2 px per cell, a small tile is drawn as exactly its 4 quarter colours, "
        "which is what pattern matching compares. The fine error (4 px per cell) is the fairer view of H6 and H8.",
        "- H10 and H12 pass on the point estimate, as pre-registered. H7 uses the interval. Read the H10 and H12 upper ends too.",
        "- Word labels come from titles, and CLIP may have seen these famous artworks and their titles during training.", "",
        "## Words: lift per prompt", "",
        f"Added after review (not pre-registered): chance of that many hits in 50 random tiles (p), and AUC over all 2,048 tiles. Median AUC {lift['median_auc']:.2f}.", "",
        "| Prompt | Keyword tiles | Hits in top 50 | Lift | p | AUC | Error, top 512 vs random 512 |", "|---|---|---|---|---|---|---|",
    ]
    for p, d in lift["per_prompt"].items():
        e = w["H10_per_prompt"][p]["rel_change"]
        auc = "-" if d["auc"] is None else f"{d['auc']:.2f}"
        L.append(f"| {p} | {d['keyword_tiles']} | {d['top50_hits']} | {d['lift']:.1f}x{'' if d['kept'] else ' (left out)'} | {fmt_p(d['p_value'])} | {auc} | {pct(e)} |")
    ph = res["robustness"]["H9_photo_template"]
    L += ["", f"Robustness, prompt text `a photo of ...`: median lift {ph['median_lift']:.1f}x.", "",
          "## Each artwork once", "",
          f"Slots per print: {u['slots']['min']}-{u['slots']['max']}. Different artworks per print: "
          f"optimal {u['distinct_artworks']['opt']:.0f}, greedy {u['distinct_artworks']['greedy']:.0f}, repeats allowed {u['distinct_artworks']['shipped']:.0f}. "
          f"Prints outside the 2% slot target: {u['slots']['count_misses']}.", "",
          f"Added after review (not pre-registered): optimal vs a best-first greedy (cheapest pair first, over the whole print): "
          f"{pct(u['extra_optimal_vs_bestfirst_greedy_error']['rel_change'])} ({ci(u['extra_optimal_vs_bestfirst_greedy_error'])}).", ""]
    sp = res["browser_solver"]
    L += [f"Browser solver (`docs/assign.js`) on a real {sp['slots']}-slot print: same total cost as scipy: {sp['same_total_cost']}. "
          f"Time in Node: {sp['js_node_ms'] / 1000:.1f} s (scipy {sp['scipy_ms'] / 1000:.1f} s). Description, not a hypothesis.", "",
          "## Robustness", "", "| Check | H6 error | H6 fine | H8 error | H8 fine |", "|---|---|---|---|---|"]
    for name, r in res["robustness"]["matching"].items():
        L.append(f"| {name} (n={r['H6_pattern_vs_mean_error']['n']}) | {pct(r['H6_pattern_vs_mean_error']['rel_change'])} | "
                 f"{pct(r['H6_pattern_vs_mean_fine_error']['rel_change'])} | {pct(r['H8_quadtree_vs_uniform_error']['rel_change'])} | "
                 f"{pct(r['H8_quadtree_vs_uniform_fine_error']['rel_change'])} |")
    r512 = res["robustness"]["unique_512_tiles"]
    L += ["", f"512-tile library, each artwork used at most {r512['slots']['max_uses']} times: optimal vs greedy "
              f"{pct(r512['H11_optimal_vs_greedy_error']['rel_change'])} ({ci(r512['H11_optimal_vs_greedy_error'])}), "
              f"optimal vs repeats allowed {pct(r512['H12_optimal_vs_shipped_error']['rel_change'])} ({ci(r512['H12_optimal_vs_shipped_error'])}).", "",
          "## Real vs simulated", "",
          "- Real: all tiles, targets and photographs.",
          "- Weak labels: the word test counts a tile as correct when its title has a keyword. Titles miss many true matches.",
          "- Nothing in round 2 is simulated.", ""]
    return "\n".join(L)


def examples(targets, L: Library, sea: Library, path: Path) -> None:
    """Target | mean colour | pattern | each artwork once | made of 'the sea', all at 2,000 slots."""
    rows = []
    lib = L.lib
    for img in targets[:3]:
        g2, g = core.to_grids(img)
        slots, cols, _ = core.quadtree_for_count(g, N_UNIQUE)
        q = core.slot_quarters(g2, slots)
        pics = [np.asarray(Image.fromarray(core.to_grid(img, 1024, 576).round().astype(np.uint8)))]
        pics.append(core.render(slots, mean_pipeline(slots, cols, lib, L.lut8), lib, GRID, 8))
        pics.append(core.render(slots, pattern_pipeline(slots, q, lib, L.lut32), lib, GRID, 8))
        pics.append(core.render(slots, core.assign_unique(core.pattern_cost(q, lib)), lib, GRID, 8))
        pics.append(core.render(slots, pattern_pipeline(slots, q, sea.lib, sea.lut32), sea.lib, GRID, 8))
        rows.append(np.concatenate([np.asarray(Image.fromarray(p).resize((512, 288), Image.LANCZOS)) for p in pics], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path, quality=88)


def main() -> None:
    t_start = time.time()
    rng = np.random.default_rng([SEED, 10])                      # bootstrap
    lib = TileLibrary.load()
    L = Library(lib)
    tdir = ROOT / "data" / "targets"
    tmeta = json.loads((tdir / "targets.json").read_text())
    targets = [Image.open(tdir / f"{m['id']}.jpg").convert("RGB") for m in tmeta]
    assert not {m["id"] for m in lib.meta} & {m["id"] for m in tmeta}, "targets must be held out from the tiles"
    tile_vec = words.tile_vectors()
    print(f"{len(lib)} tiles, {len(targets)} targets")

    match_rows = [matching_conditions(im, L) for im in targets]
    print("matching done", round(time.time() - t_start), "s")
    lift = lift_table(lib.meta, tile_vec, words.TEMPLATE)
    wc = words_cost(targets, lib, tile_vec)
    print("words done", round(time.time() - t_start), "s")
    uniq_rows = [unique_conditions(im, L) for im in targets]
    print("unique done", round(time.time() - t_start), "s")

    m = matching_summary(match_rows, rng)
    w = {"H9_lift": lift, "H10_top512_vs_random512_error": rel_change(*wc["top_vs_random"], rng), "H10_per_prompt": wc["per_prompt"]}
    u = unique_summary(uniq_rows, rng)
    res = {
        "setup": {"seed": SEED, "n_tiles": len(lib), "n_targets": len(targets), "grid": [core.GRID_W, core.GRID_H],
                  "same_count_tiles": N_SAME, "unique_slots": N_UNIQUE, "top_k_pattern": core.TOP_K_PATTERN,
                  "clip_model": "Xenova/clip-vit-base-patch32 (q8)", "prompt_template": words.TEMPLATE,
                  "python": platform.python_version()},
        "main": {"matching": m, "words": w, "unique": u},
        "verdicts": verdicts(m, w, u),
        "robustness": {"matching": {}},
    }
    sub = Library(lib.subset(np.sort(np.random.default_rng([SEED, 2, 1024]).choice(len(lib), 1024, replace=False))))
    res["robustness"]["matching"]["1024 tiles"] = matching_summary([matching_conditions(im, sub) for im in targets], rng)
    photos = load_photos()
    res["robustness"]["matching"]["photographs"] = matching_summary([matching_conditions(im, L) for _, im in photos], rng)
    res["robustness"]["photo_names"] = [n for n, _ in photos]
    res["robustness"]["H9_photo_template"] = lift_table(lib.meta, tile_vec, "a photo of {}")
    sub512 = Library(lib.subset(np.sort(np.random.default_rng([SEED, 2, 512]).choice(len(lib), 512, replace=False))))
    res["robustness"]["unique_512_tiles"] = unique_summary([unique_conditions(im, sub512) for im in targets], rng)
    print("robustness done", round(time.time() - t_start), "s")

    res["browser_solver"] = browser_solver_speed(targets[3], lib)
    res["per_image"] = {"matching": match_rows, "unique": uniq_rows}
    res["runtime_seconds"] = round(time.time() - t_start)
    out = ROOT / "results"
    (out / "results_round2.json").write_text(json.dumps(res, indent=1))
    (out / "RESULTS_round2.md").write_text(table(res))
    sea = Library(lib.subset(words.top_tiles("the sea", 512)))
    examples(targets, L, sea, out / "examples_round2.jpg")
    print(table(res))


if __name__ == "__main__":
    main()
