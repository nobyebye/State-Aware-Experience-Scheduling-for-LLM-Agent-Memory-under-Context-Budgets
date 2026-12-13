"""Figure: transfer to Llama-3.3-70B-Instruct (test set, 114 tasks x 5 runs, one batch).

Numbers from results/js70/test.jsonl (test_report.txt and the paired comparison
PRISM-JS minus phase switch, task-group bootstrap B=10000, seed 20261022).
Run from this folder:  python make_transfer_figure.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
JS, REF, RULE = "#08519c", "#d94801", "#7f7f7f"
PTS = [("Full memory", 86.5, 2479, REF), ("Phase switch\n(rules copied)", 83.5, 1275, RULE),
       ("PRISM-JS\n(searched again)", 89.5, 1330, JS)]
ROWS = [("PRISM-JS $-$ phase switch, modification", 8.57, 0.65, 20.00, JS),
        ("PRISM-JS $-$ phase switch, query", 5.12, 0.69, 10.32, JS),
        ("PRISM-JS $-$ phase switch, all tasks", 5.96, 1.95, 10.60, JS),
        ("Phase switch $-$ full memory", -2.98, -8.79, 2.31, RULE),
        ("PRISM-JS $-$ full memory", 2.98, -1.07, 7.14, JS)]

fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7),
                           gridspec_kw={"width_ratios": [0.8, 1.3], "wspace": 0.95})
off = {"Full memory": (-6, 6), "Phase switch\n(rules copied)": (8, -14), "PRISM-JS\n(searched again)": (8, 0)}
for n, s, t, c in PTS:
    a.scatter(t, s, s=30, color=c, zorder=3)
    dx, dy = off[n]
    a.annotate(n, (t, s), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
               ha="left" if dx > 0 else "right", color=c)
a.axhline(86.5 - 5, color=REF, lw=0.8, ls="--")
a.text(1150, 86.5 - 5 + 0.3, "full $-\\delta$", fontsize=6.5, color=REF)
a.set_xlabel("Mean input tokens per task"); a.set_ylabel("Success rate (%)")
a.set_xlim(1000, 2800); a.set_ylim(80, 92)
a.grid(color="#e5e5e5", lw=0.6); a.set_axisbelow(True)

for y, (n, d, lo, hi, c) in enumerate(ROWS):
    b.plot([lo, hi], [y, y], color=c, lw=1.6)
    b.scatter(d, y, s=22, color=c, zorder=3)
b.set_yticks(range(len(ROWS))); b.set_yticklabels([r[0] for r in ROWS], fontsize=6.8)
b.axvline(0, color="#999999", lw=0.8)
b.axvline(-5, color=REF, lw=0.8, ls="--")
b.text(-5.3, 4.3, "$-\\delta$", fontsize=7, color=REF, ha="right")
b.set_xlabel("Success difference (pp), 95% CI")
b.set_xlim(-11, 21)
b.grid(axis="x", color="#e5e5e5", lw=0.6); b.set_axisbelow(True)
fig.savefig("transfer_70b.pdf", bbox_inches="tight")
fig.savefig("transfer_70b.png", dpi=200, bbox_inches="tight")
print("done")
