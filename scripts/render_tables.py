#!/usr/bin/env python3
"""Render the Mode 1 markdown tables from docs/charts/results.json into docs/RESULTS.md and README.md
between <!-- BEGIN mode1-... --> / <!-- END mode1-... --> markers. Idempotent."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "docs/charts/results.json").read_text())
models, sets = d["models"], d["datasets"]
SHORT = {"TypeSafe Jev": "Jev", "Perplexity Decider": "Perplexity", "Cloudflare Clef": "Clef",
         "Gemini Decision 1": "Gemini", "Liquid D1 Ultra": "Liquid", "Microsoft Decision 1.1": "Microsoft",
         "GPT-6 Luna": "GPT-6 Luna"}

def ran(s, m):
    return not s[m].get("not_run")

def f1_matrix() -> str:
    head = "| dataset | n | " + " | ".join(f"{SHORT[m]} F1" for m in models) + " |"
    out = [head, "|---|---|" + "---|" * len(models)]
    for s in sets:
        best = max(s[m]["f1"] for m in models if ran(s, m))
        cells = ["N/A" if not ran(s, m) else
                 (f"**{s[m]['f1']:.3f}**" if s[m]["f1"] == best else f"{s[m]['f1']:.3f}") for m in models]
        out.append(f"| {s['name']} | {s['n']:,} | " + " | ".join(cells) + " |")
    return "\n".join(out)

def full_table() -> str:
    out = ["| dataset | model | precision | recall | F1 | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|---|"]
    for s in sets:
        for i, m in enumerate(models):
            x = s[m]
            note = " †" if x.get("_note") and "unscored" in x["_note"] else ""
            if x.get("not_run"):
                out.append(f"| {s['short'] if i == 0 else ''} | {m} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            out.append(f"| {s['short'] if i == 0 else ''} | {m}{note} | {x['precision']:.3f} | {x['recall']:.3f} | "
                       f"{x['f1']:.3f} | {x['tp']:,} | {x['fp']:,} | {x['fn']:,} | {x['tn']:,} |")
    return "\n".join(out)

def replace(path: Path, key: str, body: str) -> None:
    t = path.read_text()
    pat = re.compile(rf"(<!-- BEGIN {key} -->\n).*?(\n<!-- END {key} -->)", re.S)
    assert pat.search(t), f"{key} markers missing in {path}"
    path.write_text(pat.sub(lambda m: m.group(1) + body + m.group(2), t))

replace(ROOT / "docs/RESULTS.md", "mode1-f1", f1_matrix())
replace(ROOT / "docs/RESULTS.md", "mode1-full", full_table())
replace(ROOT / "README.md", "mode1-f1", f1_matrix())
print("rendered")
