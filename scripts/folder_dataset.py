#!/usr/bin/env python3
"""Turn a folder-structured image dataset (one folder per class) into a scoring manifest.

Many Kaggle datasets ship as `<split>/<CLASS>/<file>.jpg` instead of parquet, so the Rust `fetch`
adapter can't read them. This samples N images per class with a fixed seed and writes
`data/<key>/manifest.jsonl` in the same format `fetch` produces, so `binary_eval.py --datasets <key>`
scores it like any other dataset.

Two sources:
  --local DIR      the dataset is already downloaded/unzipped under DIR (e.g. `kaggle datasets
                   download <slug> --unzip`)
  --kaggle SLUG    too big to download whole; list files via the Kaggle API and download only the
                   sampled images one by one (gentle concurrency; Kaggle rate-limits per account)

Usage:
  python3 scripts/folder_dataset.py --key kg-cifake --local data/kg-cifake/raw \\
      --gen test/FAKE --real test/REAL --per-class 500
  python3 scripts/folder_dataset.py --key kg-tristan --kaggle tristanzhang32/ai-generated-images-vs-real-images \\
      --gen test/fake --real test/real --per-class 500
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_eval import download_one, kaggle_key

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def list_local(root: Path, sub: str) -> list[str]:
    d = root / sub
    return sorted(p.relative_to(root).as_posix() for p in d.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTS)


def list_kaggle(slug: str) -> list[str]:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    names, tok = [], None
    while True:
        r = api.dataset_list_files(slug, page_token=tok, page_size=200)
        names += [f.name for f in r.files]
        tok = r.next_page_token
        if not tok:
            return sorted(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="dataset key -> data/<key>/")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--local", type=Path, help="already-downloaded dataset root")
    src.add_argument("--kaggle", help="Kaggle slug; download only the sampled files")
    ap.add_argument("--gen", required=True, help="sub-folder holding AI-generated images")
    ap.add_argument("--real", required=True, help="sub-folder holding real images")
    ap.add_argument("--per-class", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dl-concurrency", type=int, default=3)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()

    out = args.data_dir / args.key
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.local:
        names = list_local(args.local, args.gen) + list_local(args.local, args.real)
    else:
        names = list_kaggle(args.kaggle)
    pools = {
        "generated": sorted(n for n in names if n.startswith(args.gen.rstrip("/") + "/")),
        "authentic": sorted(n for n in names if n.startswith(args.real.rstrip("/") + "/")),
    }
    sample = []
    for cls, pool in pools.items():
        rng.shuffle(pool)
        sample += [(cls, n) for n in pool[:args.per_class]]
        print(f"  {cls}: {len(pool)} available, taking {min(args.per_class, len(pool))}", flush=True)

    env = {**os.environ}
    if args.kaggle:
        env["KAGGLE_KEY"] = kaggle_key(Path(".env"))
    tmp = out / "_dl"
    tmp.mkdir(exist_ok=True)

    def get(item):
        cls, name = item
        safe = name.replace("/", "__")
        dest = img_dir / safe
        if dest.exists() and dest.stat().st_size > 0:
            return cls, name, dest
        if args.local:
            shutil.copyfile(args.local / name, dest)
            return cls, name, dest
        p = download_one(name, tmp, env, dataset=args.kaggle)
        if p is None:
            return cls, name, None
        shutil.move(str(p), dest)
        return cls, name, dest

    workers = 8 if args.local else args.dl_concurrency
    with ThreadPoolExecutor(max_workers=workers) as pool:
        got = list(pool.map(get, sample))
    shutil.rmtree(tmp, ignore_errors=True)

    rows, failed = [], 0
    for cls, name, dest in got:
        if dest is None:
            failed += 1
            continue
        try:
            w, h = Image.open(dest).size
        except OSError:
            failed += 1
            continue
        rows.append({"id": dest.stem, "path": f"images/{dest.name}", "width": w, "height": h,
                     "stratum": cls, "fields": {"source_path": name},
                     "mode1": cls, "mode2": None, "box_truth": None})
    with (out / "manifest.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{args.key}: wrote {len(rows)} rows to {out / 'manifest.jsonl'} ({failed} failed)")


if __name__ == "__main__":
    main()
