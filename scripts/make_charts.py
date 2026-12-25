#!/usr/bin/env python3
"""Render the decision-model comparison charts from docs/charts/results.json (light + dark PNGs).

1. prf1-by-dataset   — small multiples: precision | recall | F1, one panel each on a shared 0–1 scale,
                       datasets on the y-axis, the two models as paired horizontal bars.
2. operating-points  — precision (y) vs recall (x), one point per model per dataset, a hairline
                       joining the two models on the same dataset, faint iso-F1 guides.
3. order-sensitivity — Mode 2 permutation test (docs/charts/results-perm.json): per model, the share
                       of picks that change on a same-order repeat (ring, the noise floor) vs under a
                       shuffled option order (dot). The gap is the effect of option order.
4. order-macro-f1    — Mode 2 macro-F1 per model: fixed order (ring) vs three shuffled orders (dots),
                       with the mean shuffled - fixed change and ✱ when its 95% CI excludes zero.
5. luna-roc          — Mode 1 ROC curves (docs/charts/results-roc-luna.json, built by
                       scripts/export_roc_luna.py): 2x2 panels, one per Hugging Face dataset, with the
                       full GPT-6 Luna ROC curve, a diamond at its default 0.5 verdict, a ring at its
                       best-F1 threshold, and the other six models as dots at their default 0.5
                       operating points (only confusion-matrix totals were saved for them).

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
PERM = ROOT / "docs/charts/results-perm.json"
ROC = ROOT / "docs/charts/results-roc-luna.json"
OUT = ROOT / "docs/charts"

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7",
              "series": {"TypeSafe Jev": "#2a78d6", "Perplexity Decider": "#eb6834", "Cloudflare Clef": "#1baf7a",
                          "Gemini Decision 1": "#7c5cd6", "Liquid D1 Ultra": "#c9a227", "Microsoft Decision 1.1": "#d6456f",
                          "GPT-6 Luna": "#4b4a46"}},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835",
             "series": {"TypeSafe Jev": "#3987e5", "Perplexity Decider": "#d95926", "Cloudflare Clef": "#199e70",
                          "Gemini Decision 1": "#9275e6", "Liquid D1 Ultra": "#bb9620", "Microsoft Decision 1.1": "#e5608a",
                          "GPT-6 Luna": "#b8b6ae"}},
}
# results-perm.json keys models by short name
FULL = {"Jev": "TypeSafe Jev", "Perplexity": "Perplexity Decider", "Clef": "Cloudflare Clef",
        "Gemini": "Gemini Decision 1", "Liquid": "Liquid D1 Ultra", "Microsoft": "Microsoft Decision 1.1"}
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
                if s[m].get("not_run"):
                    continue  # dataset not run for this model (shown as N/A in the tables)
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
            if s[m].get("not_run"):
                continue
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


def _changed(r, run):
    return 1 - r["agreement_with_fixed"][run]


def _shuffled_changed(r):
    ag = r["agreement_with_fixed"]
    return 1 - sum(ag[k] for k in ag if k.startswith("s")) / sum(k.startswith("s") for k in ag)


def order_sensitivity(perm, mode):
    """Dumbbell per model: % picks changed on a same-order repeat (ring) vs a shuffled order (dot)."""
    t = THEMES[mode]
    sets = list(perm)
    models = list(perm[sets[0]])
    # one row order for both panels: most order-sensitive first (mean over datasets)
    models.sort(key=lambda m: -sum(_shuffled_changed(perm[s][m]) for s in sets))
    fig, axes = plt.subplots(1, len(sets), figsize=(11, 4.6), sharey=True, facecolor=t["surface"])
    for ax, sname in zip(axes, sets):
        style(ax, t)
        for i, m in enumerate(models[::-1]):
            r = perm[sname][m]
            a, b = 100 * _changed(r, "retest"), 100 * _shuffled_changed(r)
            color = t["series"][FULL[m]]
            ax.plot([a, b], [i, i], color=t["axis"], linewidth=2, solid_capstyle="round", zorder=1)
            ax.scatter([a], [i], s=90, facecolors=t["surface"], edgecolors=t["ink2"], linewidths=1.8, zorder=2)
            ax.scatter([b], [i], s=80, color=color, edgecolors=t["surface"], linewidths=1.6, zorder=3)
            ax.text(max(a, b) + 0.7, i, f"{b:.0f}%", va="center", ha="left", fontsize=9, color=t["ink2"])
        ax.set_xlim(-0.8, 17)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels(["0%", "5%", "10%", "15%"])
        ax.set_ylim(-0.6, len(models) - 0.4)
        n = max(perm[sname][m]["n"] for m in models)
        ax.set_title(f"{sname}  (n={n:,})", loc="left", color=t["ink"], fontsize=10.5, fontweight="bold", pad=8)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models[::-1], color=t["ink2"], fontsize=10)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, markerfacecolor=t["surface"],
                          markeredgecolor=t["ink2"], markeredgewidth=1.6),
               plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, color=t["muted"],
                          markeredgecolor=t["surface"])]
    fig.legend(handles, ["same order, asked twice (noise floor)", "options shuffled per image (mean of 3 orders)"],
               loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=2, frameon=False, fontsize=9.5,
               labelcolor=t["ink"], handletextpad=0.3)
    fig.suptitle("Mode 2: share of answers that change when the 15-way question is asked again",
                 x=0.01, y=0.995, ha="left", color=t["ink"], fontsize=11.5, fontweight="bold")
    fig.text(0.99, 0.015, "Gap between ring and dot = effect of option order. Exact values: docs/RESULTS.md",
             ha="right", color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.savefig(OUT / f"order-sensitivity-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def order_macro_f1(perm, mode):
    """Dot plot per dataset: macro-F1 with the fixed order (ring) and three shuffled orders (dots)."""
    t = THEMES[mode]
    sets = list(perm)
    fig, axes = plt.subplots(1, len(sets), figsize=(11, 4.6), facecolor=t["surface"])
    for ax, sname in zip(axes, sets):
        style(ax, t)
        res = perm[sname]
        models = sorted(res, key=lambda m: res[m]["macro_f1"]["fixed"])  # best at the top
        lo = min(v for m in models for k, v in res[m]["macro_f1"].items() if k != "retest")
        hi = max(v for m in models for k, v in res[m]["macro_f1"].items() if k != "retest")
        pad = (hi - lo) * 0.08
        for i, m in enumerate(models):
            r, color = res[m], t["series"][FULL[m]]
            f = r["macro_f1"]
            shuf = [f[k] for k in f if k.startswith("s")]
            ax.plot([min(shuf + [f["fixed"]]), max(shuf + [f["fixed"]])], [i, i], color=t["axis"],
                    linewidth=2, solid_capstyle="round", zorder=1)
            ax.scatter(shuf, [i] * len(shuf), s=34, color=color, edgecolors=t["surface"], linewidths=1.0,
                       zorder=3)
            ax.scatter([f["fixed"]], [i], s=120, facecolors="none", edgecolors=color, linewidths=2.0, zorder=2)
            d = r["shuffled_minus_fixed"]
            star = " *" if d["ci95"][0] > 0 or d["ci95"][1] < 0 else ""
            ax.annotate(f"{d['delta']:+.3f}{star}", (1.03, i), xycoords=("axes fraction", "data"),
                        va="center", ha="left", fontsize=9, color=t["ink"] if star else t["muted"],
                        annotation_clip=False)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models, color=t["ink2"], fontsize=10)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_title(f"{sname}  (n={max(res[m]['n'] for m in models):,})", loc="left", color=t["ink"],
                     fontsize=10.5, fontweight="bold", pad=8)
        ax.annotate("shuffled − fixed", (1.03, len(models) - 0.45), xycoords=("axes fraction", "data"),
                    ha="left", va="bottom", fontsize=8.5, color=t["muted"], annotation_clip=False)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=10, markerfacecolor="none",
                          markeredgecolor=t["ink2"], markeredgewidth=1.8),
               plt.Line2D([0], [0], marker="o", linestyle="", markersize=6, color=t["ink2"],
                          markeredgecolor=t["surface"])]
    fig.legend(handles, ["fixed order (modes.toml), as published", "three random orders per image"],
               loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=2, frameon=False, fontsize=9.5,
               labelcolor=t["ink"], handletextpad=0.3)
    fig.suptitle("Mode 2 macro-F1 under shuffled option orders: no model changes rank",
                 x=0.01, y=0.995, ha="left", color=t["ink"], fontsize=11.5, fontweight="bold")
    fig.text(0.99, 0.015, "* = paired bootstrap 95% CI excludes zero. Each panel has its own x-scale.",
             ha="right", color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.90))
    fig.subplots_adjust(wspace=0.55, right=0.90)
    fig.savefig(OUT / f"order-macro-f1-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def luna_roc(roc, mode):
    """2x2 ROC panels: GPT-6 Luna curve + default/best-F1 markers, other models' default points."""
    t = THEMES[mode]
    sets = roc["datasets"]
    luna = t["series"][roc["model"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.4), facecolor=t["surface"])
    for ax, d in zip(axes.ravel(), sets):
        style(ax, t)
        ax.grid(axis="both", color=t["grid"], linewidth=0.8)
        ax.plot([0, 1], [0, 1], color=t["axis"], linewidth=1.0, linestyle=(0, (3, 3)), zorder=1)
        fpr = [p[0] for p in d["curve"]]
        tpr = [p[1] for p in d["curve"]]
        ax.step(fpr, tpr, where="post", color=luna, linewidth=2.2, zorder=3)
        for o in d["other_models"]:
            ax.scatter([o["fpr"]], [o["tpr"]], s=58, color=t["series"][o["model"]],
                       edgecolors=t["surface"], linewidths=1.4, zorder=4)
        dflt, best = d["default_0_5"], d["best_f1"]
        ax.scatter([best["fpr"]], [best["tpr"]], s=150, facecolors="none", edgecolors=luna,
                   linewidths=2.0, zorder=5)
        ax.scatter([dflt["fpr"]], [dflt["tpr"]], s=95, marker="D", color=luna,
                   edgecolors=t["surface"], linewidths=1.4, zorder=6)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1.0"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", ".25", ".50", ".75", "1.0"])
        ax.set_xlabel("false positive rate (real images called generated)", color=t["ink2"], fontsize=9)
        ax.set_ylabel("true positive rate (generated images caught)", color=t["ink2"], fontsize=9)
        ax.set_title(f"{d['short']}  (n={d['n']:,})", loc="left", color=t["ink"], fontsize=10.5,
                     fontweight="bold", pad=8)
        note = (f"GPT-6 Luna AUROC {d['auroc']:.3f}\n"
                f"default 0.5: F1 {dflt['f1']:.3f}\n"
                f"best F1 {best['f1']:.3f} at {best['threshold']:g}")
        ax.text(0.97, 0.05, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                color=t["ink2"], linespacing=1.45,
                bbox=dict(facecolor=t["surface"], edgecolor="none", alpha=0.85, pad=3))
    models = [o["model"] for o in sets[0]["other_models"]]
    handles = [plt.Line2D([0], [0], color=luna, linewidth=2.2),
               plt.Line2D([0], [0], marker="D", linestyle="", markersize=8, color=luna,
                          markeredgecolor=t["surface"]),
               plt.Line2D([0], [0], marker="o", linestyle="", markersize=10, markerfacecolor="none",
                          markeredgecolor=luna, markeredgewidth=1.8)]
    labels = ["GPT-6 Luna ROC curve", "GPT-6 Luna default verdict (0.5)", "GPT-6 Luna best-F1 threshold"]
    handles += [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, color=t["series"][m],
                           markeredgecolor=t["surface"]) for m in models]
    labels += [f"{m} (default 0.5)" for m in models]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False,
               fontsize=9.5, labelcolor=t["ink"], handletextpad=0.4, columnspacing=1.4)
    fig.suptitle("Mode 1 ROC curves: GPT-6 Luna across thresholds vs the other models at their default 0.5",
                 x=0.01, y=0.995, ha="left", color=t["ink"], fontsize=11.5, fontweight="bold")
    fig.text(0.99, 0.012, "Dashed diagonal: chance. Other models: one point each, from saved confusion-matrix totals.",
             ha="right", color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.025, 1, 0.905))
    fig.savefig(OUT / f"luna-roc-{mode}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = FONT
    d = json.loads(DATA.read_text())
    perm = json.loads(PERM.read_text()) if PERM.exists() else None
    roc = json.loads(ROC.read_text()) if ROC.exists() else None
    for mode in THEMES:
        prf1_by_dataset(d, mode)
        operating_points(d, mode)
        if perm:
            order_sensitivity(perm, mode)
            order_macro_f1(perm, mode)
        if roc:
            luna_roc(roc, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
