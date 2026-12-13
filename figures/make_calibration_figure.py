"""Figure 5.2: calibration of PRISM on the build set (Table 5.4).
272 tasks, ten runs per task and condition; differences to full memory
injection with task-group bootstrap 95% intervals.
Run from this folder:  python make_calibration_figure.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
REF, PRISM, FAIL = "#d94801", "#2171b5", "#a50f15"
# eps, success %, input tokens, diff pp, ci low, ci high, passed
ROWS = [(1, 71.3, 2115, -0.33, -3.79, 2.99, True),
        (2, 72.6, 2110, 1.03, -2.32, 4.27, True),
        (4, 71.2, 2014, -0.40, -3.71, 2.83, True),
        (8, 70.3, 1907, -1.32, -4.79, 2.20, True),
        (16, 68.5, 1693, -3.09, -6.67, 0.45, False)]
FULL = (71.6, 2576)

fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6),
                           gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.45})
xs = [r[2] for r in ROWS][::-1]; ys = [r[1] for r in ROWS][::-1]
a.plot(xs, ys, color=PRISM, lw=1.0, zorder=2)
off = {1: (8, -3), 2: (-6, 6), 4: (-6, 5), 8: (-6, 5), 16: (6, -9)}
for e, s, t, d, lo, hi, ok in ROWS:
    a.scatter(t, s, s=24, color=PRISM if ok else FAIL, zorder=3)
    dx, dy = off[e]
    a.annotate(f"$\\varepsilon$={e}", (t, s), xytext=(dx, dy), textcoords="offset points",
               fontsize=6.5, ha="left" if dx > 0 else "right",
               color=PRISM if ok else FAIL)
a.scatter(FULL[1], FULL[0], s=28, color=REF, zorder=3)
a.annotate("Full memory", (FULL[1], FULL[0]), xytext=(0, 7), textcoords="offset points",
           fontsize=6.5, ha="center", color=REF)
a.set_xlabel("Mean input tokens per task")
a.set_ylabel("Success rate (%)")
a.set_xlim(1550, 2700); a.set_ylim(66, 75)
a.grid(color="#e5e5e5", lw=0.6); a.set_axisbelow(True)

for i, (e, s, t, d, lo, hi, ok) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    c = PRISM if ok else FAIL
    b.plot([lo, hi], [y, y], color=c, lw=1.6)
    b.scatter(d, y, s=22, color=c, zorder=3)
b.set_yticks(range(len(ROWS)))
b.set_yticklabels([f"PRISM@{r[0]}" + ("" if r[6] else " (fail)") for r in ROWS][::-1], fontsize=7)
b.axvline(0, color="#999999", lw=0.8)
b.axvline(-5, color=REF, lw=0.8, ls="--")
b.text(-5.2, len(ROWS) - 0.7, "$-\\delta$", fontsize=7, color=REF, ha="right")
b.set_xlabel("Success difference to full memory (pp)")
b.set_xlim(-8, 6)
b.set_ylim(-0.5, len(ROWS) - 0.4)
b.grid(axis="x", color="#e5e5e5", lw=0.6); b.set_axisbelow(True)
fig.savefig("calibration_tradeoff.pdf", bbox_inches="tight")
fig.savefig("calibration_tradeoff.png", dpi=200, bbox_inches="tight")
print("done")
