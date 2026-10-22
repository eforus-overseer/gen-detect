#!/usr/bin/env python3
"""Render the Jev vs Perplexity charts from docs/charts/results.json (light + dark PNGs).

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
              "series": {"TypeSafe Jev": "#2a78d6", "Perplexity Decider": "#eb6834", "Cloudflare Clef": "#1baf7a"}},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835",
             "series": {"TypeSafe Jev": "#3987e5", "Perplexity Decider": "#d95926", "Cloudflare Clef": "#199e70"}},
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
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True, facecolor=t["surface"])
    bar_h, gap = 0.34, 0.04
    for ax, (key, title) in zip(axes, metrics):
        style(ax, t)
        for i, s in enumerate(sets[::-1]):
            for j, m in enumerate(models):
                y = i + (0.5 - j) * (bar_h + gap)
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
    fig.legend(handles, models, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=2, frameon=False,
               fontsize=10, labelcolor=t["ink"], handlelength=1.0, handleheight=0.8)
    fig.suptitle("Precision, recall and F1 by dataset — positive class: generated",
                 x=0.99, y=0.985, ha="right", color=t["ink2"], fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"prf1-by-dataset-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def operating_points(d, mode):
    t = THEMES[mode]
    models, sets = d["models"], d["datasets"]
    fig, ax = plt.subplots(figsize=(7.4, 6.2), facecolor=t["surface"])
    style(ax, t)
    ax.grid(axis="both", color=t["grid"], linewidth=0.8)
    # iso-F1 guides, labelled where each curve leaves the plot (bottom or right edge), inside the axes
    import numpy as np
    ylo = 0.5
    for f in (0.4, 0.6, 0.8):
        r = np.linspace(f / 2 + 1e-4, 1.0, 400)
        p = f * r / (2 * r - f)
        keep = (p >= ylo) & (p <= 1.03)
        ax.plot(r[keep], p[keep], color=t["grid"], linewidth=1.0, zorder=1)
        p_right = f / (2 - f)
        if p_right >= ylo + 0.02:
            ax.text(0.995, p_right + 0.006, f"F1 {f:.1f}", color=t["muted"], fontsize=7.5, ha="right", va="bottom")
        else:
            r_bottom = f * ylo / (2 * ylo - f)
            ax.text(r_bottom + 0.01, ylo + 0.008, f"F1 {f:.1f}", color=t["muted"], fontsize=7.5, va="bottom")
    # hairline joining the two models on the same dataset, then the points
    for s in sets:
        a, b = s[models[0]], s[models[1]]
        ax.plot([a["recall"], b["recall"]], [a["precision"], b["precision"]],
                color=t["axis"], linewidth=1.0, zorder=2)
    for m in models:
        xs = [s[m]["recall"] for s in sets]
        ys = [s[m]["precision"] for s in sets]
        ax.scatter(xs, ys, s=70, color=t["series"][m], edgecolors=t["surface"], linewidths=2,
                   zorder=3, label=m)
    # selective direct labels: one per dataset, beside the Jev point
    nudge = {"AI art (OmAlve)": (-8, -6), "Kaggle AI-vs-Human": (-8, 9), "tristanzhang32": (-8, 9),
             "GenImage + CF": (-8, -6)}
    for s in sets:
        a = s[models[0]]
        dx, dy = nudge.get(s["short"], (-8, -4))
        ax.annotate(s["short"], (a["recall"], a["precision"]), xytext=(dx, dy),
                    textcoords="offset points", ha="right", va="center", fontsize=8, color=t["ink2"])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.5, 1.03)  # truncated axis is fine for a scatter (no bar length to misread)
    ax.set_xlabel("Recall — share of AI images caught", color=t["ink2"], fontsize=9.5)
    ax.set_ylabel("Precision — share of 'generated' calls that are right", color=t["ink2"], fontsize=9.5)
    ax.set_title("Operating points: Jev catches more, Perplexity is more often right",
                 loc="left", color=t["ink"], fontsize=11, fontweight="bold", pad=10)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.22), frameon=False, fontsize=9.5, labelcolor=t["ink"])
    for h in leg.legend_handles:
        h.set_sizes([60])
    fig.tight_layout()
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
