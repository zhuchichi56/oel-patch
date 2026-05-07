"""Replot the OEL Sokoban held-out accuracy curve in the same style as the
ALFWorld Jaccard panel, so the two §5.3 figures form a visually consistent pair.

Style (matches plot_diversity.py):
  - 5 x 5 in square panel
  - title: bold finding-style sentence
  - legend in upper-left
  - colors: ours = Qwen3-8B dark blue (#0c3a8d), base = gray (#888888)
  - top/right spines hidden, font sizes aligned with the CLAUDE.md style guide

Data points are the actual scores.json values from
/mnt/zhuhe/saves/oel/oel-sokoban-q3-4b-{with-compB, ins-v4-selwp-lr1e-6-round1}/
across global_step_{10..60 step 2}. Steps without an eval result are skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Per CLAUDE.md figure style guide
COLOR_OURS = "#0c3a8d"   # Qwen3-8B dark blue, used for our method
COLOR_BASE = "#888888"   # gray, used for baseline / no-capability


SAVES = Path("/mnt/zhuhe/saves/oel")
OURS_EXP = "oel-sokoban-q3-4b-with-compB"
BASE_EXP = "oel-sokoban-q3-4b-ins-v4-selwp-lr1e-6-round1"
STEP_RANGE = range(10, 62, 2)


def load_curve(exp: str):
    xs, ys = [], []
    for step in STEP_RANGE:
        f = SAVES / exp / f"global_step_{step}" / "evaluation" / "scores.json"
        if f.exists():
            xs.append(step)
            ys.append(json.load(open(f))[0])
    return np.array(xs), np.array(ys)


def main():
    out_dir = Path("/root/overleaf/neurips26_codeagent_zhe/figures")
    fig, ax = plt.subplots(figsize=(5.5, 5))

    base_x, base_y = load_curve(BASE_EXP)
    ours_x, ours_y = load_curve(OURS_EXP)

    ax.plot(base_x, base_y, color=COLOR_BASE, marker="o", linewidth=2,
            markersize=6, label="Base", zorder=2)
    ax.plot(ours_x, ours_y, color=COLOR_OURS, marker="s", linewidth=2,
            markersize=6, label="+explore (ours)", zorder=3)

    # Round boundaries: each OEL round = 20 consolidation steps
    for x, lbl in [(20, "Round 2"), (40, "Round 3")]:
        ax.axvline(x=x, color="#444444", linestyle=":", linewidth=1.5, zorder=1)
        ax.text(x, 0.012, lbl, fontsize=13, fontweight="bold",
                color="#444444", ha="center", va="bottom", style="italic")

    ax.set_title("Scope-then-cover collector lifts OEL consolidation",
                 fontsize=15, fontweight="bold")
    ax.set_xlabel("OEL training step", fontsize=14)
    ax.set_ylabel("held-out accuracy on Sokoban", fontsize=14)
    ax.set_ylim(0.0, 0.255)
    ax.set_xlim(9, 61)
    ax.set_xticks(list(range(10, 61, 10)))
    ax.tick_params(axis="both", labelsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=14, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "oel_eval_curve.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / "oel_eval_curve.pdf", bbox_inches="tight")
    print(f"[plot] wrote {out_dir/'oel_eval_curve.png'} and .pdf")


if __name__ == "__main__":
    main()
