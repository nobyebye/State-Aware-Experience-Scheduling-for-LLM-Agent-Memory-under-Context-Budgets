"""Figure 5.x: test-set comparison (success-token plane and forest plot).

Numbers are the task-weighted results of results/compare/test.jsonl
(114 tasks x 10 runs per condition) with task-group bootstrap 95% intervals,
as reported in analysis/测试集对比结果_20261107.md. Full-prompt LLMLingua-2
(10.9% success, 1466 tokens) is left out because it lies far outside both axes.
Run from this folder:  python make_test_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})

# name, success %, mean input tokens, diff pp, ci low, ci high
ROWS = [
    ("Full memory",          68.6, 2616, None,  None,   None),
    ("PRISM ($\\varepsilon^*$=8)", 68.8, 1905, 0.18, -4.75, 5.30),
    ("Static ($\\varepsilon$=8)", 68.9, 2423, 0.26, -5.33, 5.81),
    ("Static ($\\varepsilon$=4)", 67.6, 2618, -0.96, -4.70, 2.70),
    ("Random drop",          66.7, 2293, -1.93, -6.20, 2.55),
    ("LLMLingua-2 (exp.)",   67.7, 2434, -0.88, -5.51, 3.74),
    ("No memory",            60.1,  892, -8.51, -15.93, -1.45),
    ("Phase switch (hand-designed)", 73.9, 1405, 5.35, 0.65, 10.26),
]
PRISM, REF, OTHER, PHASE = "#2171b5", "#d94801", "#7f7f7f", "#238b45"

def colour(name):
    if name.startswith("PRISM"):
        return PRISM
    if name.startswith("Full"):
        return REF
    if name.startswith("Phase"):
        return PHASE
    return OTHER

fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.9),
                           gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.8})
offsets = {"Static ($\\varepsilon$=4)": (6, -9), "Full memory": (6, 3),
           "LLMLingua-2 (exp.)": (-6, -3), "Static ($\\varepsilon$=8)": (-6, 5),
           "Random drop": (-6, -10), "PRISM ($\\varepsilon^*$=8)": (-8, -3),
           "Phase switch (hand-designed)": (6, -3)}
for name, s, t, *_ in ROWS:
    a.scatter(t, s, s=28, color=colour(name), zorder=3)
    dx, dy = offsets.get(name, (6, -3))
    a.annotate(name, (t, s), xytext=(dx, dy), textcoords="offset points",
               fontsize=6.5, ha="left" if dx > 0 else "right", color=colour(name))
a.axhline(68.6 - 5, color=REF, lw=0.8, ls="--")
a.text(900, 68.6 - 5 + 0.3, "full $-\\delta$", fontsize=6.5, color=REF)
a.set_xlabel("Mean input tokens per task")
a.set_ylabel("Success rate (%)")
a.set_xlim(700, 2900); a.set_ylim(58, 76)
a.grid(color="#e5e5e5", lw=0.6); a.set_axisbelow(True)

rows = [r for r in ROWS if r[3] is not None]
for i, (name, s, t, d, lo, hi) in enumerate(rows):
    y = len(rows) - 1 - i
    b.plot([lo, hi], [y, y], color=colour(name), lw=1.6)
    b.scatter(d, y, s=22, color=colour(name), zorder=3)
b.set_yticks(range(len(rows)))
b.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
b.axvline(0, color="#999999", lw=0.8)
b.axvline(-5, color=REF, lw=0.8, ls="--")
b.text(-5.3, len(rows) - 0.6, "$-\\delta$", fontsize=7, color=REF, ha="right")
b.set_xlabel("Success difference to full memory (pp)")
b.set_xlim(-17, 12)
b.grid(axis="x", color="#e5e5e5", lw=0.6); b.set_axisbelow(True)
fig.savefig("test_comparison.pdf", bbox_inches="tight")
fig.savefig("test_comparison.png", dpi=200, bbox_inches="tight")
print("done")
