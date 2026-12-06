"""Figures for the write-up. Every number is read from results/results.json and results/results_round2.json.

Run:  python -m experiments.make_figures      Writes figures/tests.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
r1 = json.loads((ROOT / "results" / "results.json").read_text())
r2 = json.loads((ROOT / "results" / "results_round2.json").read_text())
s1, m2, w2, u2 = r1["main"]["still"], r2["main"]["matching"], r2["main"]["words"], r2["main"]["unique"]
v1, v2 = r1["verdicts"], r2["verdicts"]

# (label, result dict, verdict) for every test whose main metric is the colour error
rows = [
    ("H1  CIELAB instead of RGB matching", s1["H1_lab_vs_rgb_error"], v1["H1"]["pass"]),
    ("H2  Variable tile sizes (round 1)", s1["H2_quadtree_vs_uniform_error"], v1["H2"]["pass"]),
    ("H3  Repeat penalty (cost)", s1["H3_penalty_error"], v1["H3"]["pass"]),
    ("H4  Lookup-table shortcut", s1["H4_lut_vs_exact_error"], v1["H4"]["pass"]),
    ("H6  Match four quarters, not the mean", m2["H6_pattern_vs_mean_error"], v2["H6"]["pass"]),
    ("H7  Quarter-matching shortcut", m2["H7_shortcut_vs_exact_error"], v2["H7"]["pass"]),
    ("H8  Variable tile sizes (round 2)", m2["H8_quadtree_vs_uniform_error"], v2["H8"]["pass"]),
    ("H10 512 tiles chosen by words", w2["H10_top512_vs_random512_error"], v2["H10"]["pass"]),
    ("H11 Each artwork once: optimal vs greedy", u2["H11_optimal_vs_greedy_error"], v2["H11"]["pass"]),
    ("H12 Each artwork once vs repeats allowed", u2["H12_optimal_vs_shipped_error"], v2["H12"]["pass"]),
]
INK, DIM, MARK, GRID = "#191919", "#666666", "#257de0", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), dpi=100, gridspec_kw={"width_ratios": [3.2, 1], "wspace": 0.04}, sharey=True)
for axis in (ax, ax2):
    for sp in axis.spines.values():
        sp.set_visible(False)
    axis.axvline(0, color=DIM, lw=1)
    axis.grid(axis="x", color=GRID, lw=1)
    axis.set_axisbelow(True)
    axis.tick_params(colors=DIM, length=0)
ys = list(range(len(rows)))[::-1]
for y, (label, d, ok) in zip(ys, rows):
    x, lo, hi = 100 * d["rel_change"], 100 * d["ci95"][0], 100 * d["ci95"][1]
    target = ax2 if x > 30 else ax
    target.plot([lo, hi], [y, y], color=MARK, lw=2, solid_capstyle="round")
    target.plot(x, y, "o", ms=9, color=MARK, mec="white", mew=2)
    tag = "PASS" if ok else "FAIL"
    ax2.text(1.06, y, tag, transform=ax2.get_yaxis_transform(), va="center", ha="left", fontsize=12,
             fontweight="bold", color=INK if ok else DIM)
    if target is ax:
        target.text(hi + 0.4, y + 0.28, f"{x:+.1f}%", fontsize=11, color=INK, va="bottom")
    else:
        target.text(x, y + 0.28, f"{x:+.1f}%", fontsize=11, color=INK, va="bottom", ha="center")
ax.set_yticks(ys, [r[0] for r in rows], color=INK)
ax.set_xlim(-30, 10)
ax2.set_xlim(95, 155)
ax.set_xlabel("Change in colour error vs the baseline (negative = closer to the picture)", color=DIM, labelpad=10)
ax2.set_xlabel("(scale break)", color=DIM, labelpad=10)
fig.suptitle("Ten pre-registered tests, mean change with 95% bootstrap interval over 100 held-out pictures",
             x=0.01, ha="left", fontsize=15, color=INK, y=0.98)
fig.text(0.01, 0.01, "Not shown: H5 (flicker −99%, PASS) and H9 (word search, lift 9.8x, PASS) use other metrics. "
         "PASS/FAIL = the rule written before the run.", fontsize=11, color=DIM)
plt.subplots_adjust(left=0.27, right=0.93, top=0.9, bottom=0.14)
out = ROOT / "figures" / "tests.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
