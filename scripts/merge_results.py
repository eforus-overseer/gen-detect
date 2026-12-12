#!/usr/bin/env python3
"""Merge new-model Mode 1 results into docs/charts/results.json, recomputed from raw result CSVs.

Reads runs/<run>/results*.csv (valid verdicts only; errored rows are excluded and counted),
computes precision/recall/F1 + confusion counts for the positive class `generated`, and adds one
entry per model to every dataset in results.json. Re-runnable: replaces its own models' entries.
"""
from __future__ import annotations
import csv, json, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs/charts/results.json"
POS, NEG = "generated", "authentic"

# model display name -> run-name tag
MODELS = {"Gemini Decision 1": "gemini", "Liquid D1 Ultra": "liquid", "Microsoft Decision 1.1": "msft"}
# results.json dataset "short" -> run directory template
RUNS = {
    "GenImage + CF": "binary-{t}", "Kaggle AI-vs-Human": "kaggle-{t}", "tristanzhang32": "cmp-kg-tristan-{t}",
    "AI art (OmAlve)": "cmp-real-vs-ai-art-{t}", "Face swaps (Hemg)": "cmp-deepfake-faces-{t}",
    "CIFAKE 32x32": "cmp-kg-cifake-{t}", "Defactify": "defactify-{t}",
}

def metrics(run: str):
    files = sorted(glob.glob(str(ROOT / "runs" / run / "results*.csv")))
    # De-duplicate by image: a retry appends a valid row after an earlier error row, so the last
    # valid verdict wins and only images that never got one count as errors.
    rows: dict[str, tuple[str, str]] = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            img = r["image"]
            if r["predicted"] in (POS, NEG) or img not in rows:
                rows[img] = (r["truth"], r["predicted"])
    tp = fp = fn = tn = err = 0
    for t, p in rows.values():
        if p == POS: tp, fp = tp + (t == POS), fp + (t == NEG)
        elif p == NEG: fn, tn = fn + (t == POS), tn + (t == NEG)
        else: err += 1
    n = tp + fp + fn + tn
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"precision": round(P, 3), "recall": round(R, 3), "f1": round(F, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}, n, err

d = json.loads(DATA.read_text())
d["models"] = [m for m in d["models"] if m not in MODELS] + list(MODELS)
for s in d["datasets"]:
    for name, tag in MODELS.items():
        m, n, err = metrics(RUNS[s["short"]].format(t=tag))
        if err or n != s["n"]:
            m["_note"] = f"n={n} scored of {s['n']} ({err} unscored errors)"
        s[name] = m
        print(f"{s['short']:22} {name:24} n={n:5} err={err:3}  P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}")
d["_note"] = ("Mode 1 (generated vs authentic), positive class = generated. Identical images across models "
              "(same seed/targets); new models (Gemini, Liquid, Microsoft) recomputed from raw runs/ CSVs by "
              "scripts/merge_results.py. Source of truth for docs/RESULTS.md tables and the charts here.")
DATA.write_text(json.dumps(d, indent=1) + "\n")
