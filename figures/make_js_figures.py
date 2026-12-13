"""Figure 5.x: PRISM-JS test-set comparison (same batch of runs).

Numbers are the task-weighted results of results/js/formal_test.jsonl
(114 tasks x 10 runs per condition, one batch) with task-group bootstrap 95%
intervals, as printed by analyze_js_test.py (js_test_analysis.txt).
Run from this folder:  python make_js_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

# name, success %, low, high, mean input tokens, diff pp, ci low, ci high
ROWS = [
    ("Full memory",          67.5, 59.4, 74.9, 2616, None, None, None),
    ("State-aware retrieval", 71.1, 64.0, 77.6, 2050, 3.60, -1.68, 9.15),
    ("PRISM ($\\varepsilon^*$=8)", 69.7, 62.4, 76.7, 1914, 2.28, -3.68, 8.44),
    ("PRISM-JS ($\\lambda^*$=8)", 67.5, 60.2, 74.3, 1159, 0.09, -6.33, 6.43),
    ("Phase switch (hand-designed)", 73.0, 66.0, 79.3, 1424, 5.53, 1.04, 10.35),
]
COL = {"Full memory": "#d94801", "PRISM-JS ($\\lambda^*$=8)": "#08519c",
       "PRISM ($\\varepsilon^*$=8)": "#6baed6", "Phase switch (hand-designed)": "#238b45"}
def colour(n):
    return COL.get(n, "#7f7f7f")

fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.8),
                           gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.75})
off = {"Full memory": (0, -16), "State-aware retrieval": (6, 4),
       "PRISM ($\\varepsilon^*$=8)": (-7, 8), "Phase switch (hand-designed)": (6, 3),
       "PRISM-JS ($\\lambda^*$=8)": (6, -12)}
for n, s, lo, hi, t, *_ in ROWS:
    a.plot([t, t], [lo, hi], color=colour(n), lw=0.8, alpha=0.5)
    a.scatter(t, s, s=28, color=colour(n), zorder=3)
    dx, dy = off[n]
    a.annotate(n, (t, s), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
               ha="center" if dx == 0 else ("left" if dx > 0 else "right"), color=colour(n),
               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
               zorder=4)
a.set_xlabel("Mean input tokens per task")
a.set_ylabel("Success rate (%)")
a.set_xlim(900, 2900); a.set_ylim(56, 82)
a.grid(color="#e5e5e5", lw=0.6); a.set_axisbelow(True)

rows = [r for r in ROWS if r[5] is not None]
for i, (n, s, lo, hi, t, d, dl, dh) in enumerate(rows):
    y = len(rows) - 1 - i
    b.plot([dl, dh], [y, y], color=colour(n), lw=1.6)
    b.scatter(d, y, s=22, color=colour(n), zorder=3)
b.set_yticks(range(len(rows)))
b.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
b.axvline(0, color="#999999", lw=0.8)
b.axvline(-5, color="#d94801", lw=0.8, ls="--")
b.text(-5.3, len(rows) - 1.3, "$-\\delta$", fontsize=7, color="#d94801", ha="right")
b.set_xlabel("Success difference to full memory (pp)")
b.set_xlim(-9, 12)
b.grid(axis="x", color="#e5e5e5", lw=0.6); b.set_axisbelow(True)
fig.savefig("js_test.pdf", bbox_inches="tight")
fig.savefig("js_test.png", dpi=200, bbox_inches="tight")
print("done")
