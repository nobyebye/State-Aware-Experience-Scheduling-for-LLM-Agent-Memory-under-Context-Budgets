"""Reconstruct the development-set composition chart from archived component means.

The original final plotting script was unavailable. Round only after summing
the five component means, as in the thesis table.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parts = json.loads(Path("data/token_composition.json").read_text(encoding="utf-8"))
    components = [
        ("system", "System instructions", "#4c72b0"),
        ("memory", "Retrieved experience", "#dd8452"),
        ("task", "Task and schema", "#55a868"),
        ("history", "Interaction history", "#8172b3"),
        ("format", "Formatting", "#aaaaaa"),
    ]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 2.2))
    fig.subplots_adjust(left=.18, right=.97, top=.7, bottom=.26)
    left = np.zeros(2)
    for key, label, color in components:
        width = np.array([parts[c][key] for c in ("nomem", "full")])
        ax.barh([0, 1], width, height=.6, left=left, label=label, color=color)
        for i, size in enumerate(width):
            if size >= 140:
                ax.text(left[i] + size / 2, i, f"{size:.0f}", ha="center",
                        va="center", color="black" if key == "memory" else "white", fontsize=7)
        left += width
    for i, total in enumerate(left):
        ax.text(total + 30, i, f"{total:.0f}", va="center")
    ax.set_yticks([0, 1], ["No memory", "Full memory"])
    ax.set_xlim(0, 2800)
    ax.set_xlabel("Mean cumulative input tokens per run")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.5)
    fig.savefig("token_composition.pdf")
    fig.savefig("token_composition.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
