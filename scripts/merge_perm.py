#!/usr/bin/env python3
"""Option-order permutation test for the open 15-way Mode 2 question, from raw runs/*/results.jsonl.

Per model x dataset (Tiny-GenImage, OpenFake+):
  fixed     runs/m2-<ds>-<tag>       options in modes.toml order (the published open-set run)
  retest    runs/m2r-<ds>-<tag>      the same fixed order asked again: run-to-run noise floor
  s1..s3    runs/m2p<s>-<ds>-<tag>   a random option order per image (eval --shuffle-options <s>)

Reported:
  macro-F1 per order, and mean(shuffled) - fixed with a paired bootstrap 95% CI over images;
  pick agreement: fixed vs retest (noise floor) and fixed vs each shuffled order;
  position bias: with a random order per image, an order-blind model picks each of the 15 slots
  equally often, so the pick-position histogram is tested against uniform (chi-square).
All scores use the images with an ok verdict in every run being compared. Truth comes from the
current manifest. P/R/F1 only; no accuracy. Writes docs/charts/results-perm.json and the `perm-*`
marker blocks in docs/RESULTS.md.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
MODELS = {"Jev": "jev", "Perplexity": "pplx", "Clef": "clef", "Gemini": "gemini", "Liquid": "liquid",
          "Microsoft": "msft"}
DATASETS = {"Tiny-GenImage": "tiny-genimage", "OpenFake+": "all15"}
SEEDS = (1, 2, 3)
N_BOOT = 1000


def truth_of(key: str) -> dict[str, str]:
    return {r["id"]: r["mode2"] for r in map(json.loads, open(ROOT / "data" / key / "manifest.jsonl"))}


def load(run: str) -> dict[str, dict] | None:
    p = RUNS / run / "results.jsonl"
    if not p.exists():
        return None
    rows = {}
    for line in open(p):
        r = json.loads(line)
        if r["status"] == "ok":
            rows[r["id"]] = r  # latest line per id wins, as in eval
    return rows


def macro_f1(t: np.ndarray, p: np.ndarray, k: int, sup: np.ndarray) -> float:
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp, pred, true = np.diag(cm), cm.sum(0), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(pred + true > 0, 2 * tp / (pred + true), 0.0)
    return float(f1[sup].mean())


def analyse(truth: dict[str, str], runs: dict[str, dict[str, dict]]) -> dict:
    ids = sorted(set(truth).intersection(*[set(r) for r in runs.values()]))
    labels = sorted(set(truth.values()) | {r[i]["predicted"] for r in runs.values() for i in ids})
    ix = {c: n for n, c in enumerate(labels)}
    k = len(labels)
    T = np.array([ix[truth[i]] for i in ids])
    P = {name: np.array([ix[r[i]["predicted"]] for i in ids]) for name, r in runs.items()}
    sup = np.bincount(T, minlength=k) > 0
    f1 = {name: round(macro_f1(T, p, k, sup), 3) for name, p in P.items()}
    shuf = [f"s{s}" for s in SEEDS if f"s{s}" in P]

    # paired bootstrap: mean over shuffled orders of macro-F1(order) - macro-F1(fixed)
    rng, d = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        s = rng.integers(0, len(T), len(T))
        sp = np.bincount(T[s], minlength=k) > 0
        base = macro_f1(T[s], P["fixed"][s], k, sp)
        d.append(np.mean([macro_f1(T[s], P[o][s], k, sp) for o in shuf]) - base)
    lo, hi = np.percentile(d, [2.5, 97.5])
    shuf_f1 = [f1[o] for o in shuf]

    agree = {o: round(float((P[o] == P["fixed"]).mean()), 3) for o in P if o != "fixed"}
    # Song et al. (arXiv:2610.35826) metric: share of the fixed order's correct answers that a
    # re-ask gets wrong. Repetition (retest) is the floor; reordering (shuffled) adds order sensitivity.
    corr = P["fixed"] == T
    lost = {o: round(float((P[o][corr] != T[corr]).mean()), 3) for o in P if o != "fixed"}
    all_shuf_agree = float(np.mean(np.all([P[o] == P[shuf[0]] for o in shuf], axis=0)))

    # position of the picked option in the order actually offered (shuffled runs only)
    pos = Counter()
    n_opts = None
    for o in shuf:
        for i in ids:
            order = runs[o][i]["option_order"]
            n_opts = len(order)
            pos[order.index(runs[o][i]["predicted"]) + 1] += 1
    hist = [pos[j] for j in range(1, n_opts + 1)]
    chi = chisquare(hist)
    tot = sum(hist)
    third = n_opts // 3
    return {
        "n": len(ids),
        "macro_f1": f1,
        "shuffled_mean": round(float(np.mean(shuf_f1)), 3),
        "shuffled_range": round(max(shuf_f1) - min(shuf_f1), 3),
        "shuffled_minus_fixed": {"delta": round(float(np.mean(shuf_f1)) - f1["fixed"], 3),
                                 "ci95": [round(float(lo), 3), round(float(hi), 3)]},
        "agreement_with_fixed": agree,
        "correct_lost": lost,
        "shuffled_orders_all_agree": round(all_shuf_agree, 3),
        "position_hist": hist,
        "position_first_share": round(hist[0] / tot, 3),
        "position_first_third_share": round(sum(hist[:third]) / tot, 3),
        "position_last_third_share": round(sum(hist[-third:]) / tot, 3),
        "position_chi2": round(float(chi.statistic), 1),
        "position_p": float(chi.pvalue),
        "n_options": n_opts,
    }


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def pfmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tables(out: dict) -> tuple[str, str]:
    head = ("| dataset | model | n | fixed | retest | shuffled ×3 | shuffled − fixed<br><sub>95% CI</sub> "
            "| pick changed vs fixed<br><sub>retest / shuffled</sub> | correct answers lost<br><sub>retest / shuffled</sub> |\n"
            "|---|---|---|---|---|---|---|---|---|")
    rows = [head]
    for dname, models in out.items():
        for m, r in models.items():
            if r is None:
                continue
            f1, dd = r["macro_f1"], r["shuffled_minus_fixed"]
            lo, hi = dd["ci95"]
            mark = " ✱" if lo > 0 or hi < 0 else ""
            sh = " / ".join(f"{f1[f's{s}']:.3f}" for s in SEEDS if f"s{s}" in f1)
            ag = r["agreement_with_fixed"]
            shuf_ag = np.mean([ag[f"s{s}"] for s in SEEDS if f"s{s}" in ag])
            rt = f"{f1['retest']:.3f}" if "retest" in f1 else "–"
            rt_ag = pct(1 - ag["retest"]) if "retest" in ag else "–"
            lo_ = r["correct_lost"]
            lost_sh = np.mean([lo_[f"s{s}"] for s in SEEDS if f"s{s}" in lo_])
            lost_rt = pct(lo_["retest"]) if "retest" in lo_ else "–"
            rows.append(f"| {dname} | {m} | {r['n']:,} | {f1['fixed']:.3f} | {rt} | {sh} | "
                        f"*{dd['delta']:+.3f}*{mark}<br><sub>[{lo:+.3f}, {hi:+.3f}]</sub> | "
                        f"{rt_ag} / {pct(1 - shuf_ag)} | {lost_rt} / {pct(lost_sh)} |")
    pos = ["| dataset | model | slot 1 | slots 1–5 | slots 11–15 | χ² p |", "|---|---|---|---|---|---|"]
    for dname, models in out.items():
        for m, r in models.items():
            if r is None:
                continue
            pos.append(f"| {dname} | {m} | {pct(r['position_first_share'])} | "
                       f"{pct(r['position_first_third_share'])} | {pct(r['position_last_third_share'])} | "
                       f"{pfmt(r['position_p'])} |")
    return "\n".join(rows), "\n".join(pos)


def replace(path: Path, key: str, body: str) -> None:
    s = path.read_text()
    pat = re.compile(rf"(<!-- BEGIN {key} -->\n).*?(<!-- END {key} -->)", re.S)
    if not pat.search(s):
        print(f"  (no {key} markers in {path.name}; skipped)")
        return
    path.write_text(pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), s))


if __name__ == "__main__":
    out: dict = {}
    for dname, key in DATASETS.items():
        truth = truth_of(key)
        out[dname] = {}
        for m, tag in MODELS.items():
            runs = {"fixed": load(f"m2-{key}-{tag}"), "retest": load(f"m2r-{key}-{tag}"),
                    **{f"s{s}": load(f"m2p{s}-{key}-{tag}") for s in SEEDS}}
            runs = {n: r for n, r in runs.items() if r}
            if "fixed" not in runs or not any(n.startswith("s") for n in runs):
                out[dname][m] = None
                continue
            out[dname][m] = analyse(truth, runs)
    (ROOT / "docs/charts/results-perm.json").write_text(json.dumps(out, indent=1) + "\n")
    summary, position = tables(out)
    print(summary, "\n\n" + position)
    replace(ROOT / "docs/RESULTS.md", "perm-summary", summary)
    replace(ROOT / "docs/RESULTS.md", "perm-position", position)
