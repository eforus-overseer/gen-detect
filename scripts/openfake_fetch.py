#!/usr/bin/env python3
"""Build a Mode 2 manifest from ComplexDataLab/OpenFake (v2.1) covering the 15 generator families.

OpenFake parquet row groups hold ~78 images (~90 MB) each, and an image can only be read with its
whole row-group column chunk. So this works in three resumable steps:

  index     read only the small metadata columns (model, label, type, row_id) of every row group in
            core/validation and core/test -> data/openfake/index.jsonl  (a few MB of traffic)
  sample    map OpenFake `model` strings to our families, pick row groups greedily so each family
            reaches --per-class images with as few row-group downloads as possible
            -> data/openfake/plan.json
  download  fetch the image column of the planned row groups only, keep the planned rows, write
            data/openfake/images/* and data/openfake/manifest.jsonl (same format as `fetch`)

Run with: uv run -q --with huggingface_hub --with pyarrow --with pillow python scripts/openfake_fetch.py <step>
HF_TOKEN is read from the environment (or .env).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "openfake"
REPO = "datasets/ComplexDataLab/OpenFake@v2.1"
SPLITS = ("validation", "test")
META_COLS = ["model", "label", "type", "row_id"]

# OpenFake `model` string -> our Mode 2 family (config/modes.toml). First match wins; order matters
# (e.g. "flux" fine-tunes before the SD catch-all). Real photos: label == "real".
FAMILY_RULES = [
    (r"(?i)(gpt-image|dall|^sora)", "openai"),
    (r"(?i)(imagen|nano-banana|gemini)", "google"),
    (r"(?i)midjourney", "midjourney"),
    (r"(?i)ideogram", "ideogram"),
    (r"(?i)grok", "grok"),
    (r"(?i)(qwen|z-image)", "qwen"),          # modes.toml: "Qwen-Image and related Alibaba / Tongyi"
    (r"(?i)seedream", "seedream"),
    (r"(?i)hunyuan", "hunyuan"),
    (r"(?i)(kling|kolors)", "kling"),         # modes.toml: "Kling image generation and Kolors models"
    (r"(?i)firefly", "firefly"),
    (r"(?i)(flux|^chroma)", "flux"),          # Chroma is a FLUX.1-schnell derivative
    (r"(?i)(^sd|sdxl|stable-diffusion|realistic.vision|juggernaut|dreamshaper|epicdream|pony|illustrious|"
     r"animagine|novaanime|-xl-|xl-v|_sdxl|-sdxl)", "stable_diffusion"),  # SD bases + community fine-tunes
    (r"(?i)(gan$|biggan|stylegan)", "gan"),
]
# Rows we leave out rather than guess: a random-weights test model, and codenamed / unclear-origin
# entries whose maker or base model we can't verify. Video frames are excluded too (the options
# describe image generators); that is also why Hunyuan (only `hunyuan-video` in OpenFake) is absent.
EXCLUDE_MODELS = re.compile(r"(?i)^(tiny-random|aurora-|lumina-|frames-|halfmoon-|mystic$|anima-preview)")


def hf_fs():
    from huggingface_hub import HfFileSystem
    tok = os.environ.get("HF_TOKEN")
    if not tok and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip('"')
    return HfFileSystem(token=tok)


def family(model: str, label: str, typ: str) -> str | None:
    if label == "real":
        return "real"
    if typ.lower() == "video" or EXCLUDE_MODELS.search(model):
        return None
    for pat, fam in FAMILY_RULES:
        if re.search(pat, model):
            return fam
    return "other_diffusion"


def files(fs) -> list[str]:
    out = []
    for s in SPLITS:
        out += sorted(fs.glob(f"{REPO}/core/{s}-*.parquet"))
    return out


def index_file(fs, path: str) -> list[dict]:
    import pyarrow.parquet as pq
    rows = []
    with fs.open(path, "rb", block_size=1 << 20) as f:
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=META_COLS).to_pylist()
            for i, r in enumerate(t):
                rows.append({"file": path.split("/core/")[1], "rg": g, "i": i, **r})
    return rows


def cmd_index(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fs = hf_fs()
    done_path = OUT / "index.jsonl"
    done = set()
    if done_path.exists():
        done = {json.loads(l)["file"] for l in open(done_path)}
    todo = [p for p in files(fs) if p.split("/core/")[1] not in done]
    print(f"{len(todo)} files to index ({len(done)} done)")
    with ThreadPoolExecutor(args.workers) as ex, open(done_path, "a") as out:
        for rows in ex.map(lambda p: index_file(hf_fs(), p), todo):
            for r in rows:
                out.write(json.dumps(r) + "\n")
            out.flush()
            print("indexed", rows[0]["file"] if rows else "?", len(rows))


def cmd_sample(args) -> None:
    rows = [json.loads(l) for l in open(OUT / "index.jsonl")]
    for r in rows:
        r["fam"] = family(r["model"] or "", r["label"] or "", r["type"] or "")
    rows = [r for r in rows if r["fam"]]
    fam_models = defaultdict(Counter)
    for r in rows:
        fam_models[r["fam"]][r["model"]] += 1
    print("available per family (top models):")
    for f, c in sorted(fam_models.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {f:17s} {sum(c.values()):7d}  {dict(c.most_common(6))}")
    if args.dry_run:
        return
    rng = random.Random(7)
    by_rg = defaultdict(list)
    for r in rows:
        by_rg[(r["file"], r["rg"])].append(r)
    need = {f: args.per_class for f in fam_models}
    # Per family, cap each model's share so one sub-model can't fill the family (spread generators).
    per_model_cap = {f: max(1, -(-args.per_class // max(1, len(c)))) for f, c in fam_models.items()}
    taken_model = Counter()
    chosen: dict[tuple, list] = {}
    keys = list(by_rg)
    rng.shuffle(keys)

    taken_ids: set[str] = set()

    def take(r, mult, g=None):
        if r["row_id"] in taken_ids:
            return False
        f, key = r["fam"], (r["fam"], r["model"])
        extra = g[f] if g is not None else 0
        extra_m = g[key] if g is not None else 0
        return need[f] - extra > 0 and taken_model[key] + extra_m < per_model_cap[f] * mult

    def gain(k, mult):
        g = Counter()
        for r in by_rg[k]:
            if take(r, mult, g):
                g[r["fam"]] += 1
                g[(r["fam"], r["model"])] += 1
        # weight scarce families higher so rare ones drive the choice
        return sum(v / max(1, sum(fam_models[f].values())) ** 0.5 for f, v in g.items() if isinstance(f, str))

    # Pass 1 aims for an even split of generators inside each family; pass 2 relaxes the cap to fill.
    for mult in (1, 3):
        while any(v > 0 for v in need.values()) and len(chosen) < args.max_groups:
            best = max(keys, key=lambda k: gain(k, mult))
            if gain(best, mult) == 0:
                break
            pick = chosen.setdefault(best, [])
            for r in by_rg[best]:
                if take(r, mult):
                    pick.append(r)
                    taken_ids.add(r["row_id"])
                    need[r["fam"]] -= 1
                    taken_model[(r["fam"], r["model"])] += 1
    plan = [{"file": k[0], "rg": k[1], "rows": [{"i": r["i"], "row_id": r["row_id"], "model": r["model"],
             "type": r["type"], "fam": r["fam"]} for r in v]} for k, v in chosen.items()]
    (OUT / "plan.json").write_text(json.dumps(plan, indent=1))
    got = Counter(r["fam"] for g in plan for r in g["rows"])
    print(f"\nplan: {len(plan)} row groups (~{len(plan) * 90 / 1024:.1f} GB download), {sum(got.values())} images")
    for f in sorted(fam_models):
        print(f"  {f:17s} {got[f]:4d}/{args.per_class}")


def cmd_download(args) -> None:
    import pyarrow.parquet as pq
    from PIL import Image
    plan = json.loads((OUT / "plan.json").read_text())
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.jsonl"
    have = set()
    if man_path.exists():
        have = {json.loads(l)["id"] for l in open(man_path)}

    def one(g):
        want = [r for r in g["rows"] if r["row_id"] not in have]
        if not want:
            return []
        fs = hf_fs()
        with fs.open(f"{REPO}/core/{g['file']}", "rb", block_size=8 << 20) as f:
            t = pq.ParquetFile(f).read_row_group(g["rg"], columns=["image", "row_id"]).to_pylist()
        by_id = {r["row_id"]: r for r in t}
        out = []
        for w in want:
            r = by_id.get(w["row_id"])
            if not r:
                continue
            b = r["image"]["bytes"]
            im = Image.open(io.BytesIO(b))
            ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(im.format, "png")
            rid = re.sub(r"[^A-Za-z0-9_-]", "_", w["row_id"])[:80]
            rel = f"images/{rid}.{ext}"
            (OUT / rel).write_bytes(b)  # original bytes, never re-encoded
            out.append({"id": rid, "path": rel, "width": im.width, "height": im.height, "stratum": w["fam"],
                        "fields": {"model": w["model"], "type": w["type"], "split": g["file"].split("-")[0],
                                   "row_id": w["row_id"]},
                        "mode1": "authentic" if w["fam"] == "real" else "generated", "mode2": w["fam"],
                        "box_truth": None})
        return out

    n = 0
    with ThreadPoolExecutor(args.workers) as ex, open(man_path, "a") as man:
        for rows in ex.map(one, plan):
            for r in rows:
                man.write(json.dumps(r) + "\n")
            man.flush()
            n += 1
            print(f"row groups {n}/{len(plan)}  +{len(rows)} images", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["index", "sample", "download"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--max-groups", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true", help="sample: only print what's available")
    args = ap.parse_args()
    {"index": cmd_index, "sample": cmd_sample, "download": cmd_download}[args.step](args)


if __name__ == "__main__":
    main()
