#!/usr/bin/env python3
"""Render the decision-model comparison charts from docs/charts/results.json (light + dark PNGs).

1. prf1-by-dataset   — small multiples: precision | recall | F1, one panel each on a shared 0–1 scale,
                       datasets on the y-axis, the two models as paired horizontal bars.
2. operating-points  — precision (y) vs recall (x), one point per model per dataset, a hairline
                       joining the two models on the same dataset, faint iso-F1 guides.

Palette and marks follow the dataviz skill's reference instance (validated: categorical slot 1 blue
for Jev, slot 2 orange for Perplexity; both modes pass every check, all-pairs). No number on every
bar — exact values are in the tables in docs/RESULTS.md (the table view).

Usage: python3 scripts/make_charts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs/charts/results.json"
OUT = ROOT / "docs/charts"

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7",
              "series": {"TypeSafe Jev": "#2a78d6", "Perplexity Decider": "#eb6834", "Cloudflare Clef": "#1baf7a",
                          "Gemini Decision 1": "#7c5cd6", "Liquid D1 Ultra": "#c9a227", "Microsoft Decision 1.1": "#d6456f"}},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835",
             "series": {"TypeSafe Jev": "#3987e5", "Perplexity Decider": "#d95926", "Cloudflare Clef": "#199e70",
                          "Gemini Decision 1": "#9275e6", "Liquid D1 Ultra": "#d9b53a", "Microsoft Decision 1.1": "#e5608a"}},
}
FONT = ["system-ui", "-apple-system", "Helvetica Neue", "Segoe UI", "Arial", "sans-serif"]


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], labelsize=9, length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)  # recessive, solid hairline
    ax.set_axisbelow(True)


def rounded_hbar(ax, y, width, height, color, surface):
    """Horizontal bar anchored at x=0 with a rounded data end and a surface ring (the 2px gap)."""
    if width <= 0:
        return
    r = min(0.012, width / 2)
    ax.add_patch(FancyBboxPatch((0, y - height / 2), width, height,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=color, edgecolor=surface, linewidth=1.2,
                                mutation_aspect=height / 0.03))


def prf1_by_dataset(d, mode):
    t = THEMES[mode]
    models, sets = d["models"], d["datasets"]
    labels = [s["short"] for s in sets][::-1]  # first dataset at the top
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 8.4), sharey=True, facecolor=t["surface"])
    bar_h, gap = 0.125, 0.012
    for ax, (key, title) in zip(axes, metrics):
        style(ax, t)
        for i, s in enumerate(sets[::-1]):
            for j, m in enumerate(models):
                y = i + ((len(models) - 1) / 2 - j) * (bar_h + gap)
                rounded_hbar(ax, y, s[m][key], bar_h, t["series"][m], t["surface"])
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(sets) - 0.4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1.0"])
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=8)
    axes[0].set_yticks(range(len(sets)))
    axes[0].set_yticklabels(labels, color=t["ink2"], fontsize=9.5)
    # legend (always present for >=2 series), top-left, text in ink not series color
    handles = [plt.Rectangle((0, 0), 1, 1, color=t["series"][m]) for m in models]
    fig.legend(handles, models, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=3, frameon=False,
               fontsize=10, labelcolor=t["ink"], handlelength=1.0, handleheight=0.8)
    fig.suptitle("Precision, recall and F1 by dataset — positive class: generated",
                 x=0.99, y=0.985, ha="right", color=t["ink2"], fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT / f"prf1-by-dataset-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def operating_points(d, mode):
    """Small multiples: one panel per dataset, precision (y) vs recall (x), one dot per model,
    shared 0-1 axes and faint iso-F1 guides. No joining lines (six models would tangle)."""
    import numpy as np
    t = THEMES[mode]
    models, sets = d["models"], d["datasets"]
    cols = 4
    rows = -(-(len(sets) + 1) // cols)  # +1 cell for the legend
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.3 * rows), facecolor=t["surface"])
    axes = axes.ravel()
    for ax, s in zip(axes, sets):
        style(ax, t)
        ax.grid(axis="both", color=t["grid"], linewidth=0.8)
        for f in (0.4, 0.6, 0.8):
            r = np.linspace(f / 2 + 1e-4, 1.0, 300)
            p = f * r / (2 * r - f)
            keep = p <= 1.0
            ax.plot(r[keep], p[keep], color=t["grid"], linewidth=1.0, zorder=1)
        for m in models:
            ax.scatter([s[m]["recall"]], [s[m]["precision"]], s=62, color=t["series"][m],
                       edgecolors=t["surface"], linewidths=1.6, zorder=3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.45, 1.03)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", ".5", "1.0"])
        ax.set_yticks([0.5, 0.75, 1.0])
        ax.set_yticklabels([".5", ".75", "1.0"])
        ax.set_title(f"{s['short']}  (n={s['n']:,})", loc="left", color=t["ink"], fontsize=10,
                     fontweight="bold", pad=6)
    for ax in axes[len(sets):]:
        ax.axis("off")
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, color=t["series"][m],
                          markeredgecolor=t["surface"]) for m in models]
    axes[len(sets)].legend(handles, models, loc="center left", frameon=False, fontsize=10,
                           labelcolor=t["ink"], title="x: recall, y: precision\ngrey arcs: F1 0.4 / 0.6 / 0.8",
                           title_fontsize=8.5, alignment="left")
    axes[len(sets)].get_legend().get_title().set_color(t["muted"])
    fig.suptitle("Operating points by dataset: precision (y) vs recall (x), positive class: generated",
                 x=0.01, y=0.995, ha="left", color=t["ink2"], fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / f"operating-points-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = FONT
    d = json.loads(DATA.read_text())
    for mode in THEMES:
        prf1_by_dataset(d, mode)
        operating_points(d, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
