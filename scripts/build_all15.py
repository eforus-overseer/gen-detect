#!/usr/bin/env python3
"""Combine OpenFake with the families it lacks into one Mode 2 set: data/all15/manifest.jsonl.

OpenFake (scripts/openfake_fetch.py) covers 12 of the 15 Mode 2 families. Firefly and GAN images
come from datasets we already have with verified generator metadata:
  firefly  Community-Forensics Firefly_Image2 / Firefly_Image3 (every one we have, 63)
  gan      Tiny-GenImage BigGAN + Community-Forensics DF-GAN (up to --per-class, split evenly)
Hunyuan has no image-generator source (OpenFake only has hunyuan-video frames), so it stays absent:
the question still offers it, as the one option that can never be right.

Rows point at the source images via relative paths (nothing is copied). Ids get a source prefix.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def rows(key: str):
    return [json.loads(l) for l in open(DATA / key / "manifest.jsonl")]


def rebase(r: dict, key: str, prefix: str, mode2: str, gen: str) -> dict:
    return {**r, "id": f"{prefix}-{r['id']}", "path": f"../{key}/{r['path']}", "stratum": mode2,
            "mode1": "generated", "mode2": mode2,
            "fields": {"source": key, "model": gen, **{k: str(v) for k, v in r.get("fields", {}).items()}}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=150)
    args = ap.parse_args()
    rng = random.Random(7)
    out = []
    for r in rows("openfake"):
        out.append({**r, "id": f"of-{r['id']}", "path": f"../openfake/{r['path']}",
                    "fields": {"source": "openfake", **r["fields"]}})
    cf = rows("community-forensics")
    ff = [r for r in cf if r["fields"].get("label") == "1" and "Firefly" in r["fields"].get("model_name", "")]
    out += [rebase(r, "community-forensics", "cf", "firefly", r["fields"]["model_name"]) for r in ff]
    dfgan = [r for r in cf if r["fields"].get("label") == "1" and r["fields"].get("model_name") == "DFGAN"]
    big = [r for r in rows("tiny-genimage") if r["fields"].get("generator") == "BigGAN"]
    n_df = min(len(dfgan), args.per_class // 2)
    n_big = min(len(big), args.per_class - n_df)
    out += [rebase(r, "community-forensics", "cf", "gan", "DFGAN") for r in rng.sample(dfgan, n_df)]
    out += [rebase(r, "tiny-genimage", "tg", "gan", "BigGAN") for r in rng.sample(big, n_big)]
    dst = DATA / "all15"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "manifest.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"{len(out)} rows -> {dst / 'manifest.jsonl'}")
    for k, v in sorted(Counter(r["mode2"] for r in out).items()):
        print(f"  {k:17s} {v}")


if __name__ == "__main__":
    main()
