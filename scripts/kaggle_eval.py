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
import os
import random
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binary_eval import (
    COST_PER_IMAGE, NEGATIVE, POSITIVE, Record, add_shard_args, detect, report,
    require_openrouter_key, running_pr, score, shard, shard_results_path,
)

DATASET = "alessandrasala79/ai-vs-human-generated-dataset"


def truth_of(row: dict, ai_label: int) -> str:
    return POSITIVE if int(row["label"]) == ai_label else NEGATIVE


def kaggle_key(env_path: Path) -> str:
    for line in env_path.read_text().splitlines():
        if line.startswith("KAGGLE_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("KAGGLE_TOKEN not found in .env")


def download_one(file_name: str, out_dir: Path, env: dict, retries: int = 3,
                 dataset: str = DATASET) -> Path | None:
    """Download a single dataset file; return the local path, or None on failure.

    Retries with backoff because Kaggle throttles rapid single-file requests.
    """
    dest = out_dir / Path(file_name).name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for attempt in range(retries):
        try:
            # DEVNULL (not a pipe) + start_new_session so a TimeoutExpired can't deadlock on a
            # child that inherits and holds the stdout pipe (the kaggle CLI does this) — that
            # deadlock is what hung the whole batch past the timeout.
            out = subprocess.run(
                ["kaggle", "datasets", "download", dataset, "-f", file_name, "-p", str(out_dir), "--force"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
                timeout=90, start_new_session=True,
            )
        except (subprocess.TimeoutExpired, OSError):
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
            continue  # a hung Kaggle download must not block the whole batch
        if out.returncode == 0:
            # The CLI saves the raw file, or a <name>.zip for larger files; normalize to `dest`.
            if dest.exists():
                return dest
            zip_path = out_dir / (Path(file_name).name + ".zip")
            if zip_path.exists():
                with zipfile.ZipFile(zip_path) as z:
                    z.extractall(out_dir)
                zip_path.unlink(missing_ok=True)
                if dest.exists():
                    return dest
        if attempt < retries - 1:
            time.sleep(1.5 * (attempt + 1))  # back off on throttling
    return None


def run_all_batched(binary, rows, args, env, images_dir, results_csv) -> None:
    """Score every labeled row, downloading/scoring/deleting in batches so disk never holds
    more than one batch of images. Resumable: rows already scored (by filename) are skipped."""
    rows = shard(rows, args.shards, args.shard_index)  # disjoint slice for this worker
    done: set[str] = set()
    if results_csv.exists() and not args.overwrite:
        for r in csv.DictReader(results_csv.open()):
            if r["predicted"] in (POSITIVE, NEGATIVE):
                done.add(Path(r["image"]).name)
    todo = [r for r in rows if Path(r["file_name"]).name not in done]
    if args.limit:
        todo = todo[:args.limit]
    tag = f"shard {args.shard_index}/{args.shards}: " if args.shards > 1 else ""
    print(f"{tag}all mode: {len(rows)} in this worker, {len(done)} already scored, {len(todo)} to go; "
          f"est. remaining Jev cost ${len(todo) * COST_PER_IMAGE:.2f}", flush=True)
    if not todo:
        report(args.out if args.shards > 1 else results_csv)
        return

    new_file = args.overwrite or not results_csv.exists()
    lock = threading.Lock()
    counter = {"n": 0, "dl_fail": 0, "ok": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "err": 0}
    total = len(todo)
    f = results_csv.open("w" if new_file else "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["image", "truth", "source", "stratum", "predicted", "error"])

    def fetch(r):
        return (r, download_one(r["file_name"], images_dir, env))

    def work(rp):
        r, p = rp
        truth = truth_of(r, args.ai_label)
        verdict, err = detect(binary, str(p))
        with lock:
            writer.writerow([str(p), truth, "kaggle-ai-human",
                             f"label{r['label']}", verdict or "", err or ""])
            f.flush()
            counter["n"] += 1
            if verdict == POSITIVE:
                counter["tp" if truth == POSITIVE else "fp"] += 1
                counter["ok"] += 1
            elif verdict == NEGATIVE:
                counter["fn" if truth == POSITIVE else "tn"] += 1
                counter["ok"] += 1
            else:
                counter["err"] += 1
            # Verbose: running precision/recall every 50 scored (and a loud warning if errors pile up).
            if counter["n"] % 50 == 0 or counter["n"] == total:
                print(f"  [{counter['n']}/{total}] ok {counter['ok']} err {counter['err']} "
                      f"dl-fail {counter['dl_fail']}  "
                      f"{running_pr(counter['tp'], counter['fp'], counter['fn'], counter['tn'])}",
                      flush=True)
            if counter["err"] == 25:
                print("  WARNING: 25+ scoring errors — check OPENROUTER_API_KEY / rate limits "
                      "(tail the log)", flush=True)

    for start in range(0, total, args.batch):
        batch = todo[start:start + args.batch]
        with ThreadPoolExecutor(max_workers=args.dl_concurrency) as pool:
            fetched = list(pool.map(fetch, batch))
        got = [(r, p) for r, p in fetched if p is not None]
        with lock:
            counter["dl_fail"] += len(batch) - len(got)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, got))
        # free disk: this batch's images are scored and persisted in results.csv
        for _, p in got:
            try:
                Path(p).unlink()
            except OSError:
                pass
    f.close()
    print(f"done: {counter['ok']} scored OK, {counter['dl_fail']} downloads failed", flush=True)
    report(args.out if args.shards > 1 else results_csv)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=1000, help="total images (balanced 50/50)")
    ap.add_argument("--all", action="store_true",
                    help="score every labeled row (batched download/score/delete)")
    ap.add_argument("--batch", type=int, default=400,
                    help="images held on disk at once in --all mode")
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
    add_shard_args(ap)
    args = ap.parse_args()

    binary = str(Path(args.bin).resolve())
    if not Path(binary).exists():
        sys.exit(f"detect binary not found at {binary} (run `cargo build --release`)")
    require_openrouter_key()  # fail fast + inject the Jev key into child detect processes
    train_csv = args.data_dir / "_meta" / "train.csv"
    if not train_csv.exists():
        sys.exit(f"{train_csv} not found; download train.csv from the dataset first")

    env = {**os.environ, "KAGGLE_KEY": kaggle_key(Path(".env"))}
    rows = [r for r in csv.DictReader(train_csv.open()) if r.get("label") in ("0", "1")]
    images_dir = args.data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results_csv = shard_results_path(args.out, args.shards, args.shard_index)

    if args.all:
        rng = random.Random(args.seed)
        rng.shuffle(rows)  # mix labels so progress stays balanced (same seed across shards)
        run_all_batched(binary, rows, args, env, images_dir, results_csv)
        return

    # Sampled mode: balance a subset, download all, then score.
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
    sample = shard(sample, args.shards, args.shard_index)  # disjoint slice for this worker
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

    score(binary, records, results_csv, args.concurrency, args.overwrite)
    report(args.out if args.shards > 1 else results_csv)


if __name__ == "__main__":
    main()
