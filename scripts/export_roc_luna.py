#!/usr/bin/env python3
"""Export GPT-6 Luna Mode 1 ROC data to docs/charts/results-roc-luna.json.

Reads the saved per-image gpt-6-luna results (runs/*-luna/results.jsonl, never committed) and
writes a compact file: the ROC curve of P(generated) for each of the four Hugging Face datasets,
the AUROC, the default operating point (the verdict the detector returned) and the threshold with
the best F1. The other six models are added as single (FPR, TPR) points at their default 0.5
operating point, taken from the confusion-matrix totals in docs/charts/results.json (their
per-image probabilities were not saved). scripts/make_charts.py draws luna-roc-{light,dark}.png
from the output, so the charts can be redrawn without the raw runs.

Threshold rule: an image is called generated when P(generated) >= t. The detector's default
verdict is generated only when P(generated) > 0.5 (a 0.5 / 0.5 tie is authentic), so the default
point is reported from the saved verdicts, not re-derived from a threshold.

Usage: python3 scripts/export_roc_luna.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/charts/results-roc-luna.json"
RESULTS = ROOT / "docs/charts/results.json"

RUNS = [
    ("GenImage + CommunityForensics", "GenImage + CF", "runs/binary-luna/results.jsonl"),
    ("AI art vs real art (OmAlve)", "AI art (OmAlve)", "runs/cmp-real-vs-ai-art-luna/results.jsonl"),
    ("Face-swap deepfakes (Hemg)", "Face swaps (Hemg)", "runs/cmp-deepfake-faces-luna/results.jsonl"),
    ("Defactify (MS COCO real + 5 generators)", "Defactify", "runs/defactify-luna/results.jsonl"),
]
LUNA = "GPT-6 Luna"


def auroc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUROC with tie correction (average ranks)."""
    scores = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1][0] == scores[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, (_, y) in zip(ranks, scores) if y == 1)
    npos, nneg = len(pos), len(neg)
    return (rank_sum - npos * (npos + 1) / 2) / (npos * nneg)


def metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
        "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "tpr": round(r, 4),
    }


def at_threshold(pos: list[float], neg: list[float], t: float) -> dict:
    tp = sum(s >= t for s in pos)
    fp = sum(s >= t for s in neg)
    return metrics(tp, fp, len(pos) - tp, len(neg) - fp)


def roc_points(pos: list[float], neg: list[float]) -> list[list[float]]:
    """(fpr, tpr, threshold) each time the threshold drops to the next distinct score."""
    pts = [[0.0, 0.0, None]]
    for t in sorted(set(pos) | set(neg), reverse=True):
        m = at_threshold(pos, neg, t)
        pts.append([m["fpr"], m["tpr"], t])
    if pts[-1][:2] != [1.0, 1.0]:
        pts.append([1.0, 1.0, 0.0])
    return pts


def main() -> None:
    published = json.loads(RESULTS.read_text())
    by_name = {d["name"]: d for d in published["datasets"]}
    others = [m for m in published["models"] if m != LUNA]
    out = {
        "_note": (
            "Mode 1 ROC data for GPT-6 Luna (gpt-6-luna, OpenAI direct Decisions API) on the four "
            "Hugging Face datasets, positive class = generated, score = P(generated). Curve points are "
            "[fpr, tpr, threshold] with generated = P(generated) >= threshold. default_0_5 is the "
            "saved verdict (generated only when P(generated) > 0.5). best_f1 is the threshold >= rule "
            "with the highest F1. other_models are default-0.5 operating points from the "
            "confusion-matrix totals in docs/charts/results.json. Built by scripts/export_roc_luna.py."
        ),
        "model": LUNA,
        "datasets": [],
    }
    for name, short, run in RUNS:
        rows = [json.loads(line) for line in (ROOT / run).read_text().splitlines() if line.strip()]
        rows = [r for r in rows if r.get("predicted") in ("generated", "authentic")]
        assert all(r["model"] == "gpt-6-luna" for r in rows), run
        pos = [r["probabilities"]["generated"] for r in rows if r["truth"] == "generated"]
        neg = [r["probabilities"]["generated"] for r in rows if r["truth"] == "authentic"]
        pub = by_name[name]
        default = metrics(
            sum(r["predicted"] == "generated" for r in rows if r["truth"] == "generated"),
            sum(r["predicted"] == "generated" for r in rows if r["truth"] == "authentic"),
            sum(r["predicted"] == "authentic" for r in rows if r["truth"] == "generated"),
            sum(r["predicted"] == "authentic" for r in rows if r["truth"] == "authentic"),
        )
        for k in ("tp", "fp", "fn", "tn"):
            assert default[k] == pub[LUNA][k], (name, k, default[k], pub[LUNA][k])
        candidates = []
        for t in sorted(set(pos) | set(neg)):
            if t <= 0:
                continue  # t = 0 calls every image generated; not a useful threshold
            candidates.append((at_threshold(pos, neg, t)["f1"], t))
        best_f1 = max(c[0] for c in candidates)
        # highest threshold among ties (the most conservative threshold reaching the best F1)
        best_t = max(t for f, t in candidates if f == best_f1)
        other_pts = []
        for m in others:
            v = pub[m]
            if v.get("not_run"):
                continue
            mm = metrics(v["tp"], v["fp"], v["fn"], v["tn"])
            other_pts.append({"model": m, "n": v["tp"] + v["fp"] + v["fn"] + v["tn"], **mm})
        out["datasets"].append({
            "name": name,
            "short": short,
            "n": len(rows),
            "n_generated": len(pos),
            "n_authentic": len(neg),
            "source": run,
            "auroc": round(auroc(pos, neg), 4),
            "default_0_5": default,
            "best_f1": {"threshold": best_t, "rule": ">=", **at_threshold(pos, neg, best_t)},
            "curve": roc_points(pos, neg),
            "other_models": other_pts,
        })
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for d in out["datasets"]:
        print(d["short"], "n", d["n"], "auroc", d["auroc"], "default f1", d["default_0_5"]["f1"],
              "best", d["best_f1"]["threshold"], d["best_f1"]["f1"], "points", len(d["curve"]))
    print("wrote", OUT.relative_to(ROOT), OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
