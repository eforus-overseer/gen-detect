#!/usr/bin/env python3
"""Re-apply the current config/datasets.toml mode1/mode2 rules to an already-fetched manifest.

Labels are frozen into data/<key>/manifest.jsonl at fetch time, so a later change to the rules (e.g.
Mode 2 growing to 15 families) leaves stale truth behind. This recomputes them from each row's stored
fields without re-downloading. Writes a timestamped backup first; prints what changed.
Usage: python3 scripts/relabel_manifest.py community-forensics [--dry-run]
"""
import argparse, json, re, shutil, tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
cfg = tomllib.load(open("config/datasets.toml", "rb"))["datasets"][a.dataset]

def label(rules, fields):
    for r in rules:  # first match wins; a rule without `field` always matches (as in the Rust adapter)
        if "field" not in r or re.search(r["pattern"], fields.get(r["field"], "")):
            return r["class"]
    return None

path = Path("data") / a.dataset / "manifest.jsonl"
rows = [json.loads(l) for l in path.open()]
changes = Counter()
for r in rows:
    for mode in ("mode1", "mode2"):
        if mode in cfg:
            new = label(cfg[mode], r["fields"])
            if new != r.get(mode):
                changes[(mode, r.get(mode), new)] += 1
                r[mode] = new
for (mode, old, new), n in changes.most_common():
    print(f"  {mode}: {old} -> {new}  x{n}")
print(f"{sum(changes.values())} label(s) changed in {len(rows)} rows")
if changes and not a.dry_run:
    bak = path.with_suffix(f".{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl.bak")
    shutil.copy2(path, bak)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    print(f"wrote {path} (backup {bak.name})")
