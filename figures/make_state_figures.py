"""Figures 5.x: omission risk by state, omission frequency at eps*=8,
and mean input tokens per request by state.

Inputs (copied from the experiment results):
  data/risk_table.json                 results/frozen/risk_table.json
  data/omission_stats_calib_v2.json    aggregated from results/calibrate/calib_v2.jsonl
Run from this folder:  python make_state_figures.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})

GROUPS = ["schema", "observe", "one_stmt", "scope", "fn_predicted", "fn_other",
          "answer_query", "modify_answer", "empty_scalar", "rounds",
          "exp_top1", "exp_rest", "insight", "repair"]
COLS = [("initial", "query"), ("initial", "modify"),
        ("after_success", "query"), ("after_success", "modify"),
        ("after_error", "any"), ("any", "query"), ("any", "modify")]
COL_LABELS = ["initial\nquery", "initial\nmodify", "success\nquery",
              "success\nmodify", "error\nboth", "all\nquery", "all\nmodify"]

risk = json.load(open("data/risk_table.json"))["entries"]
st = json.load(open("data/omission_stats_calib_v2.json"))

# ------------------------------------------------------------------ figure A
R = np.full((len(GROUPS), len(COLS)), np.nan)
for i, g in enumerate(GROUPS):
    for j, (s, x) in enumerate(COLS):
        v = risk.get(f"{g}|{s}|{x}")
        if v is not None:
            R[i, j] = v

OCOLS = COLS[:5]
O = np.zeros((len(GROUPS), len(OCOLS)))
for i, g in enumerate(GROUPS):
    for j, (s, x) in enumerate(OCOLS):
        xs = ["query", "modify"] if x == "any" else [x]
        n = sum(st["req"].get(f"prism@8|{s}|{t}", 0) for t in xs)
        k = sum(st["drop"].get(f"prism@8|{s}|{t}|{g}", 0) for t in xs)
        O[i, j] = 100.0 * k / n if n else np.nan

fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.1),
                         gridspec_kw={"width_ratios": [7, 5], "wspace": 0.08})
ax = axes[0]
cmap = plt.get_cmap("OrRd").copy(); cmap.set_bad("white")
im = ax.imshow(np.clip(R, 0, 25), cmap=cmap, vmin=0, vmax=25, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        if np.isnan(R[i, j]):
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       hatch="////", edgecolor="#bbbbbb", lw=0))
        else:
            v = R[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 15 else "#333333")
ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COL_LABELS, fontsize=6.3)
ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels(GROUPS)
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.axvline(4.5, color="white", lw=2)
ax.axhline(9.5, color="white", lw=2)
ax.set_title("(a) Estimated omission risk $\\hat r(g|s,x)$ (pp)", fontsize=8, pad=30)
for s in ax.spines.values(): s.set_visible(False)

ax = axes[1]
cmap2 = plt.get_cmap("Blues").copy()
ax.imshow(O, cmap=cmap2, vmin=0, vmax=100, aspect="auto")
for i in range(O.shape[0]):
    for j in range(O.shape[1]):
        v = O[i, j]
        if j == 4:
            txt = "keep"
        else:
            txt = "" if v < 0.5 else f"{v:.0f}%"
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.3,
                color="white" if v > 60 else ("#999999" if j == 4 else "#333333"))
ax.set_xticks(range(len(OCOLS))); ax.set_xticklabels(COL_LABELS[:5], fontsize=6.3)
ax.set_yticks(range(len(GROUPS))); ax.set_yticklabels([])
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.axhline(9.5, color="white", lw=2)
ax.set_title("(b) Share of requests omitting $g$, PRISM@8", fontsize=8, pad=30)
for s in ax.spines.values(): s.set_visible(False)
fig.savefig("risk_and_omission.pdf", bbox_inches="tight")
fig.savefig("risk_and_omission.png", dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ figure B
conds = ["full", "prism@1", "prism@2", "prism@4", "prism@8", "prism@16"]
labels = ["full", "$\\varepsilon$=1", "$\\varepsilon$=2", "$\\varepsilon$=4",
          "$\\varepsilon$=8", "$\\varepsilon$=16"]
states = ["initial", "after_success", "after_error"]
colors = ["#7f7f7f", "#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#08306b"]
fig, ax = plt.subplots(figsize=(6.0, 2.5))
w = 0.13
for k, c in enumerate(conds):
    vals = [st["tok"][f"{c}|{s}"][0] for s in states]
    xs = np.arange(len(states)) + (k - 2.5) * w
    ax.bar(xs, vals, width=w * 0.92, color=colors[k], label=labels[k])
    if c in ("full", "prism@8"):
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 25, f"{v:.0f}", ha="center", fontsize=6)
ax.set_xticks(range(len(states))); ax.set_xticklabels(states)
ax.set_ylabel("mean input tokens per request")
ax.set_ylim(0, 1450)
ax.legend(ncol=6, fontsize=6.5, frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, 1.16))
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
fig.savefig("tokens_by_state.pdf", bbox_inches="tight")
fig.savefig("tokens_by_state.png", dpi=200, bbox_inches="tight")
print("done")
