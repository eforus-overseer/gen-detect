#!/usr/bin/env python3
"""Mode 2 (which generator) metrics, open vs closed answer set, from raw runs/*/results.jsonl.

Three conditions per model x dataset:
  open        all 15 families from config/modes.toml offered (runs/m2-<ds>-<tag>, Defactify
              baselines runs/defactify-m2-<tag>/*)
  open_rest   the same open-set answers, argmax re-taken over only the dataset's classes
              (post hoc, from the stored per-option probabilities; no new API calls)
  closed      only the dataset's classes offered (runs/m2c-<ds>-<tag>, eval --options)
open -> open_rest isolates mass leaking onto impossible options at pick time; open_rest -> closed
isolates how the extra options change the model's scoring of the real ones.

Truth comes from the current data/<ds>/manifest.jsonl (see scripts/relabel_manifest.py), not the copy
frozen into each result line. status == ok rows only. Per-class precision/recall/F1; macro-F1 = mean
F1 over classes with ground-truth support. No accuracy is reported.
Writes docs/charts/results-mode2.json and the `mode2-*` marker blocks in docs/RESULTS.md / README.md.
"""
from __future__ import annotations

import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
MODELS = {"TypeSafe Jev": "jev", "Perplexity Decider": "pplx", "Cloudflare Clef": "clef",
          "Gemini Decision 1": "gemini", "Liquid D1 Ultra": "liquid", "Microsoft Decision 1.1": "msft"}
SHORT = {"TypeSafe Jev": "Jev", "Perplexity Decider": "Perplexity", "Cloudflare Clef": "Clef",
         "Gemini Decision 1": "Gemini", "Liquid D1 Ultra": "Liquid", "Microsoft Decision 1.1": "Microsoft"}
DATASETS = {"Tiny-GenImage": "tiny-genimage", "Community-Forensics": "community-forensics", "Defactify": "defactify",
            "OpenFake+ (14 of 15)": "all15"}
COND_LABEL = {"open": "open (15 options)", "open_rest": "open, re-picked among dataset classes",
              "closed": "closed (dataset classes only)"}


def manifest_truth(key: str) -> dict[str, str]:
    return {r["id"]: r["mode2"] for r in map(json.loads, open(ROOT / "data" / key / "manifest.jsonl"))}


def run_paths(cond: str, key: str, tag: str) -> list[str]:
    if cond == "closed":
        return glob.glob(str(RUNS / f"m2c-{key}-{tag}" / "results.jsonl"))
    own = glob.glob(str(RUNS / f"m2-{key}-{tag}" / "results.jsonl"))
    if own:
        return own
    if key == "defactify":  # earlier baselines: -s0..-s3 are repeated passes over the same images
        return sorted(glob.glob(str(RUNS / f"defactify-m2-{tag}" / "*" / "results.jsonl")))
    return []


def load(paths: list[str], truth: dict[str, str]):
    rows: dict[str, dict] = {}
    seen: set[str] = set()
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            seen.add(r["id"])
            if r["status"] == "ok" and r["id"] in truth:
                rows[r["id"]] = r
    return rows, len(seen) - len(rows)


def score(pairs: list[tuple[str, str]]) -> dict:
    truth, pred, tp = Counter(), Counter(), Counter()
    conf: dict[str, Counter] = defaultdict(Counter)
    for t, p in pairs:
        truth[t] += 1
        pred[p] += 1
        conf[t][p] += 1
        tp[t] += t == p
    per = {}
    for c in sorted(set(truth) | set(pred)):
        P = tp[c] / pred[c] if pred[c] else 0.0
        R = tp[c] / truth[c] if truth[c] else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        per[c] = {"precision": round(P, 3), "recall": round(R, 3), "f1": round(F, 3),
                  "support": truth[c], "predicted": pred[c]}
    sup = [c for c in per if per[c]["support"]]
    out_of_set = sum(v for c, v in pred.items() if not truth[c]) / max(len(pairs), 1)
    return {"n": len(pairs), "macro_f1": round(sum(per[c]["f1"] for c in sup) / len(sup), 3),
            "out_of_set_picks": round(out_of_set, 3), "per_class": per,
            "confusion": {t: dict(v) for t, v in conf.items()}}


def macro_f1_np(t: np.ndarray, p: np.ndarray, k: int, sup_mask: np.ndarray) -> float:
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp, pred, true = np.diag(cm), cm.sum(0), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(pred + true > 0, 2 * tp / (pred + true), 0.0)
    return float(f1[sup_mask].mean())


def paired_delta_ci(t: list[str], a: list[str], b: list[str], n_boot: int = 1000, seed: int = 0):
    """95% percentile CI for macro-F1(b) - macro-F1(a), resampling images (pairs kept together)."""
    labels = sorted(set(t) | set(a) | set(b))
    ix = {c: i for i, c in enumerate(labels)}
    T, A, B = (np.array([ix[x] for x in v]) for v in (t, a, b))
    k, rng, d = len(labels), np.random.default_rng(seed), []
    for _ in range(n_boot):
        s = rng.integers(0, len(T), len(T))
        sup = np.bincount(T[s], minlength=k) > 0
        d.append(macro_f1_np(T[s], B[s], k, sup) - macro_f1_np(T[s], A[s], k, sup))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


out: dict = {}
for dname, key in DATASETS.items():
    truth = manifest_truth(key)
    classes = sorted(set(truth.values()))
    out[dname] = {"classes": classes, "models": {}}
    for model, tag in MODELS.items():
        o_rows, o_uns = load(run_paths("open", key, tag), truth)
        c_rows, c_uns = load(run_paths("closed", key, tag), truth)
        # Paired comparison: when both conditions exist, score every condition on the images that
        # have a verdict in both, so the closed - open change is measured on identical inputs.
        common = sorted(o_rows.keys() & c_rows.keys()) if o_rows and c_rows else None
        res = {}
        if o_rows:
            ids = common if common is not None else sorted(o_rows)
            res["open"] = {**score([(truth[i], o_rows[i]["predicted"]) for i in ids]), "unscored": o_uns,
                           "dropped_unpaired": len(o_rows) - len(ids)}
            rest = []
            for i in ids:
                probs = {k: v for k, v in (o_rows[i].get("probabilities") or {}).items() if k in classes}
                rest.append((truth[i], max(probs, key=probs.get) if probs else o_rows[i]["predicted"]))
            res["open_rest"] = score(rest)
        if c_rows:
            ids = common if common is not None else sorted(c_rows)
            res["closed"] = {**score([(truth[i], c_rows[i]["predicted"]) for i in ids]), "unscored": c_uns,
                             "dropped_unpaired": len(c_rows) - len(ids)}
        if common:
            t = [truth[i] for i in common]
            res["closed_minus_open"] = {
                "delta": round(res["closed"]["macro_f1"] - res["open"]["macro_f1"], 3),
                "ci95": paired_delta_ci(t, [o_rows[i]["predicted"] for i in common],
                                        [c_rows[i]["predicted"] for i in common])}
        if res:
            out[dname]["models"][model] = res
(ROOT / "docs/charts/results-mode2.json").write_text(json.dumps(out, indent=1) + "\n")


def fmt(x: float | None, best: float | None = None) -> str:
    if x is None:
        return "n/a"
    return f"**{x:.3f}**" if best is not None and x == best else f"{x:.3f}"


def summary_table() -> str:
    """Macro-F1 per dataset x model, one row per condition, plus the closed - open change."""
    models = list(MODELS)
    lines = ["| dataset | condition | " + " | ".join(SHORT[m] for m in models) + " |",
             "|---|---|" + "---|" * len(models)]
    for d, res in out.items():
        get = lambda m, c: res["models"].get(m, {}).get(c, {}).get("macro_f1")
        for c in ("open", "open_rest", "closed"):
            vals = [get(m, c) for m in models]
            if all(v is None for v in vals):
                continue
            best = max((v for v in vals if v is not None), default=None)
            label = {"open": "open (15)", "open_rest": "open, re-picked", "closed": f"closed ({len(res['classes'])})"}[c]
            lines.append(f"| {d if c == 'open' else ''} | {label} | " + " | ".join(fmt(v, best) for v in vals) + " |")
        if all(get(m, "closed") is None for m in models):
            continue
        deltas = []
        for m in models:
            dd = res["models"].get(m, {}).get("closed_minus_open")
            if not dd:
                deltas.append("n/a")
                continue
            lo, hi = dd["ci95"]
            mark = "" if lo <= 0 <= hi else " ✱"
            deltas.append(f"*{dd['delta']:+.3f}*{mark}<br><sub>[{lo:+.3f}, {hi:+.3f}]</sub>")
        lines.append("| | closed − open<br><sub>95% CI</sub> | " + " | ".join(deltas) + " |")
    return "\n".join(lines)


def leak_table() -> str:
    models = list(MODELS)
    lines = ["| dataset | " + " | ".join(SHORT[m] for m in models) + " |", "|---|" + "---|" * len(models)]
    for d, res in out.items():
        cells = []
        for m in models:
            o = res["models"].get(m, {}).get("open")
            cells.append("n/a" if not o else f"{o['out_of_set_picks']:.1%}")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def class_tables(cond: str) -> str:
    parts = []
    for d, res in out.items():
        models = [m for m in MODELS if cond in res["models"].get(m, {})]
        if not models:
            continue
        parts += [f"#### {d}: {COND_LABEL[cond]}\n", "Each cell is precision / recall / F1.\n",
                  "| class | support | " + " | ".join(SHORT[m] for m in models) + " |",
                  "|---|---|" + "---|" * len(models)]
        for c in res["classes"]:
            sup = res["models"][models[0]][cond]["per_class"].get(c, {}).get("support", 0)
            cells = []
            for m in models:
                v = res["models"][m][cond]["per_class"].get(c)
                cells.append(f"{v['precision']:.2f} / {v['recall']:.2f} / {v['f1']:.2f}" if v else "0 / 0 / 0")
            parts.append(f"| {c} | {sup:,} | " + " | ".join(cells) + " |")
        parts.append("| **macro-F1** | | " + " | ".join(f"**{res['models'][m][cond]['macro_f1']:.3f}**" for m in models) + " |")
        unsc = [f"{SHORT[m]} {res['models'][m][cond]['unscored']}" for m in models
                if res["models"][m][cond].get("unscored")]
        if unsc:
            parts.append("\nImages with no verdict (excluded): " + ", ".join(unsc) + ".")
        parts.append("")
    return "\n".join(parts)


def confusion_blocks() -> str:
    parts = []
    for d, res in out.items():
        for m in MODELS:
            for cond in ("open", "closed"):
                r = res["models"].get(m, {}).get(cond)
                if not r:
                    continue
                conf = r["confusion"]
                cols = sorted({p for t in conf for p in conf[t]}, key=lambda c: -sum(conf[t].get(c, 0) for t in conf))
                parts += [f"<details><summary>{d}, {m}, {COND_LABEL[cond]}: rows = truth, columns = predicted</summary>\n",
                          "| truth \\ pred | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
                for t in sorted(conf, key=lambda c: -sum(conf[c].values())):
                    parts.append(f"| {t} | " + " | ".join(str(conf[t].get(c, 0)) for c in cols) + " |")
                parts.append("\n</details>\n")
    return "\n".join(parts)


def replace(path: Path, key: str, body: str) -> None:
    t = path.read_text()
    pat = re.compile(rf"(<!-- BEGIN {key} -->\n).*?(\n<!-- END {key} -->)", re.S)
    if not pat.search(t):
        raise SystemExit(f"{key} markers missing in {path}")
    path.write_text(pat.sub(lambda mt: mt.group(1) + body + mt.group(2), t))


if __name__ == "__main__":
    doc = ROOT / "docs/RESULTS.md"
    replace(doc, "mode2-macro", summary_table())
    replace(doc, "mode2-leak", leak_table())
    replace(doc, "mode2-classes", class_tables("closed") + "\n" + class_tables("open"))
    replace(doc, "mode2-confusion", confusion_blocks())
    replace(ROOT / "README.md", "mode2-macro", summary_table())
    print(summary_table())
    print()
    print(leak_table())
