#!/usr/bin/env python3
"""Precision/recall on the Kaggle AI-vs-Human dataset, scored through the Jev detector.

Dataset: alessandrasala79/ai-vs-human-generated-dataset. Only the train split is labeled
(columns: file_name, label); test.csv is unlabeled, so we test on train. A balanced subset
is sampled, each image is downloaded individually via the Kaggle CLI (the full set is tens of
GB), and scored through the Rust `detect` binary in Mode 1 -- reusing binary_eval's scorer so
image prep, retries, and redaction match the real detector.

Auth: reads KAGGLE_TOKEN from .env and exports it as KAGGLE_KEY (the newer token auth needs no
username). Needs the `kaggle` CLI on PATH and a release `detect` binary (cargo build --release).

Label convention: label 1 = AI-generated, 0 = human (override with --ai-label). A smoke run
(--limit 20) will reveal a flipped mapping instantly (accuracy near 0 instead of ~0.8).

Usage:
  python3 scripts/kaggle_eval.py --limit 20          # cheap smoke test + mapping check
  python3 scripts/kaggle_eval.py --target 1000       # balanced run (~$0.05 of Jev)
"""
from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binary_eval import COST_PER_IMAGE, NEGATIVE, POSITIVE, Record, report, score

DATASET = "alessandrasala79/ai-vs-human-generated-dataset"


def kaggle_key(env_path: Path) -> str:
    for line in env_path.read_text().splitlines():
        if line.startswith("KAGGLE_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("KAGGLE_TOKEN not found in .env")


def download_one(file_name: str, out_dir: Path, env: dict) -> Path | None:
    """Download a single dataset file; return the local path, or None on failure."""
    dest = out_dir / Path(file_name).name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    out = subprocess.run(
        ["kaggle", "datasets", "download", DATASET, "-f", file_name, "-p", str(out_dir), "--force"],
        capture_output=True, text=True, env=env,
    )
    if out.returncode != 0:
        return None
    # The CLI saves the raw file, or a <name>.zip for larger files; normalize to `dest`.
    if dest.exists():
        return dest
    zip_path = out_dir / (Path(file_name).name + ".zip")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out_dir)
        zip_path.unlink(missing_ok=True)
        return dest if dest.exists() else None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=1000, help="total images (balanced 50/50)")
    ap.add_argument("--limit", type=int, help="cap scored images for a cheap smoke test")
    ap.add_argument("--ai-label", type=int, default=1, choices=[0, 1],
                    help="which CSV label means AI-generated (default 1)")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel detect calls")
    ap.add_argument("--dl-concurrency", type=int, default=6, help="parallel Kaggle downloads")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bin", default="target/release/jev-gen-detect")
    ap.add_argument("--data-dir", default=Path("data/kaggle-ai-human"), type=Path)
    ap.add_argument("--out", default=Path("runs/kaggle-ai-human"), type=Path)
    ap.add_argument("--overwrite", action="store_true", help="re-score from scratch")
    args = ap.parse_args()

    binary = str(Path(args.bin).resolve())
    if not Path(binary).exists():
        sys.exit(f"detect binary not found at {binary} (run `cargo build --release`)")
    train_csv = args.data_dir / "_meta" / "train.csv"
    if not train_csv.exists():
        sys.exit(f"{train_csv} not found; download train.csv from the dataset first")

    import os
    env = {**os.environ, "KAGGLE_KEY": kaggle_key(Path(".env"))}

    # Balance a sample: half AI-generated, half human, deterministically.
    rows = [r for r in csv.DictReader(train_csv.open()) if r.get("label") in ("0", "1")]
    rng = random.Random(args.seed)
    pos = [r for r in rows if int(r["label"]) == args.ai_label]      # -> generated
    neg = [r for r in rows if int(r["label"]) != args.ai_label]      # -> authentic
    rng.shuffle(pos)
    rng.shuffle(neg)
    per_class = min(args.target // 2, len(pos), len(neg))
    if args.limit:
        per_class = min(per_class, max(1, args.limit // 2))
    sample = pos[:per_class] + neg[:per_class]
    rng.shuffle(sample)
    print(f"sampled {len(sample)} ({per_class} generated, {per_class} authentic) of "
          f"{len(pos)}+{len(neg)} labeled; est. Jev cost ${len(sample) * COST_PER_IMAGE:.4f}",
          flush=True)

    # Download the sampled images (resumable: existing files are reused).
    images_dir = args.data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading up to {len(sample)} images to {images_dir} ...", flush=True)
    done = {"n": 0, "fail": 0}

    def fetch(r):
        p = download_one(r["file_name"], images_dir, env)
        done["n"] += 1
        if p is None:
            done["fail"] += 1
        if done["n"] % 50 == 0 or done["n"] == len(sample):
            print(f"  downloaded [{done['n']}/{len(sample)}], {done['fail']} failed", flush=True)
        return (r, p)

    with ThreadPoolExecutor(max_workers=args.dl_concurrency) as pool:
        fetched = list(pool.map(fetch, sample))

    records = [
        Record(
            image=str(p.resolve()),
            truth=POSITIVE if int(r["label"]) == args.ai_label else NEGATIVE,
            source="kaggle-ai-human",
            stratum=f"label{r['label']}",
        )
        for r, p in fetched if p is not None
    ]
    if not records:
        sys.exit("no images downloaded; check Kaggle auth and connectivity")
    print(f"scoring {len(records)} downloaded images ...", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results_csv = args.out / "results.csv"
    score(binary, records, results_csv, args.concurrency, args.overwrite)
    report(results_csv)


if __name__ == "__main__":
    main()
