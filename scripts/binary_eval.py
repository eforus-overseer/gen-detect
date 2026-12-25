#!/usr/bin/env python3
"""Binary (generated vs authentic) precision/recall for the Jev detector, at scale.

Pools several Hugging Face datasets into one balanced generated/authentic test set and
scores each image through the Rust `detect` binary (Mode 1), so image prep, retries, and
key redaction stay identical to the real detector. Reports precision, recall, F1, and a
per-source breakdown for the positive class `generated`.

Design (matches the repo's conventions):
  - Reuses the Rust `fetch` subcommand to download + sample; no Python HF deps.
  - Idempotent & resumable: already-scored images are skipped; pass --overwrite to redo.
  - Cost-guarded: --limit N scores only the first N for a cheap smoke test.
  - Raw per-image verdicts are written once to a CSV, never overwritten.

Usage:
  python3 scripts/binary_eval.py --limit 10          # cheap smoke test first
  python3 scripts/binary_eval.py --target 5000       # full run (~$0.25)
  python3 scripts/binary_eval.py --skip-fetch        # reuse already-downloaded samples
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


def load_dotenv_keys(keys=("OPENROUTER_API_KEY", "JEV_MODEL", "OPENAI_API_KEY"), path=Path(".env")) -> None:
    """Load selected keys from .env into os.environ so child `detect` processes inherit them,
    regardless of their cwd (the Rust binary's dotenvy is cwd-dependent; this is not)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in keys and v and not os.environ.get(k):
            os.environ[k] = v


def require_openrouter_key() -> None:
    """Fail fast with a clear message rather than erroring on every image."""
    load_dotenv_keys()
    if not os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Neither OPENROUTER_API_KEY nor OPENAI_API_KEY is set in .env or the environment — add one before "
                 "running (every scored image calls the Jev API). Nothing else will succeed.")


def shard(items: list, shards: int, index: int) -> list:
    """Stride partition: worker `index` takes every `shards`-th item. Disjoint across workers,
    union is the whole list. Callers must pass a deterministically-ordered list (fixed seed)."""
    if shards <= 1:
        return items
    return items[index::shards]


def shard_results_path(out: Path, shards: int, index: int) -> Path:
    """Per-shard output file so parallel workers never write the same CSV."""
    return out / (f"results.s{index}of{shards}.csv" if shards > 1 else "results.csv")


def add_shard_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--shards", type=int, default=1,
                    help="split work across N parallel workers (run one process per shard)")
    ap.add_argument("--shard-index", type=int, default=0, help="this worker's shard (0-based)")


def running_pr(tp: int, fp: int, fn: int, tn: int) -> str:
    """One-line running precision/recall for `generated`, for verbose progress logs."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return f"P {p:.3f} R {r:.3f} F1 {f1:.3f} acc {acc:.3f}  [TP {tp} FP {fp} FN {fn} TN {tn}]"

# Datasets to pool. per_class/max_shards are passed to the Rust `fetch`; both contribute
# real (-> authentic) and generated rows via each dataset's mode1 label rules.
DATASETS = [
    {"key": "tiny-genimage", "per_class": 400, "max_shards": 4},
    {"key": "community-forensics", "per_class": 60, "max_shards": 50},
]
POSITIVE = "generated"  # the class we report precision/recall for
NEGATIVE = "authentic"
COST_PER_IMAGE = 0.05 / 1000  # ~$0.05 per 1k images, from live runs


@dataclass
class Record:
    image: str  # absolute path
    truth: str  # "generated" | "authentic"
    source: str  # dataset key
    stratum: str


def run_fetch(binary: str, data_dir: Path, ds: dict) -> None:
    cmd = [
        binary, "--data-dir", str(data_dir), "fetch",
        "--dataset", ds["key"],
        "--per-class", str(ds["per_class"]),
        "--max-shards", str(ds["max_shards"]),
    ]
    print(f"  fetch {ds['key']} (per-class {ds['per_class']}, max-shards {ds['max_shards']}) ...",
          flush=True)
    # Try idempotently first; if an older sample used different params, rebuild. `fetch`
    # caches the downloaded parquet shards, so --overwrite only re-samples (no re-download).
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0 and "--overwrite" in out.stderr:
        print("    existing sample used different params; rebuilding with --overwrite", flush=True)
        subprocess.run(cmd + ["--overwrite"], check=True)
    elif out.returncode != 0:
        sys.exit(f"fetch {ds['key']} failed:\n{out.stderr}")


def load_records(data_dir: Path) -> list[Record]:
    records: list[Record] = []
    for ds in DATASETS:
        key = ds["key"]
        manifest = data_dir / key / "manifest.jsonl"
        if not manifest.exists():
            print(f"  warning: no manifest for {key} (did fetch run?)", file=sys.stderr)
            continue
        with manifest.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                truth = row.get("mode1")
                if truth not in (POSITIVE, NEGATIVE):
                    continue  # no binary label for this row
                records.append(Record(
                    image=str((data_dir / key / row["path"]).resolve()),
                    truth=truth,
                    source=key,
                    stratum=row.get("stratum", "?"),
                ))
    return records


def balance(records: list[Record], target: int, seed: int) -> list[Record]:
    """Take up to target/2 of each class, deterministically; cap by availability."""
    rng = random.Random(seed)
    pos = [r for r in records if r.truth == POSITIVE]
    neg = [r for r in records if r.truth == NEGATIVE]
    rng.shuffle(pos)
    rng.shuffle(neg)
    per_class = min(target // 2, len(pos), len(neg))
    chosen = pos[:per_class] + neg[:per_class]
    rng.shuffle(chosen)
    print(f"  pool: {len(pos)} generated, {len(neg)} authentic available; "
          f"using {per_class} of each ({len(chosen)} total)", flush=True)
    return chosen


# Set by the CLI to compare other models (e.g. perplexity/pplx-decider-v1.2, which needs --no-box).
DETECT_MODEL: str | None = None
DETECT_NO_BOX: bool = False


def detect(binary: str, image: str) -> tuple[str | None, str | None]:
    """Return (verdict, error). verdict is the Mode 1 choice, or None on failure."""
    cmd = [binary, "detect", image, "--mode", "1"]
    if DETECT_MODEL:
        cmd += ["--model", DETECT_MODEL]
    if DETECT_NO_BOX:
        cmd.append("--no-box")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if out.returncode != 0:
        return None, (out.stderr.strip() or f"exit {out.returncode}")[:200]
    try:
        return json.loads(out.stdout)["verdict"], None
    except (json.JSONDecodeError, KeyError) as e:
        return None, f"parse: {e}"


def score(binary: str, records: list[Record], results_csv: Path,
          concurrency: int, overwrite: bool) -> None:
    done: set[str] = set()
    if results_csv.exists() and not overwrite:
        with results_csv.open() as f:
            # Only a valid verdict counts as done; errored rows are retried on the next run.
            done = {row["image"] for row in csv.DictReader(f)
                    if row["predicted"] in (POSITIVE, NEGATIVE)}
    todo = [r for r in records if r.image not in done]
    mode = "w" if overwrite or not results_csv.exists() else "a"
    print(f"  scoring {len(todo)} images ({len(done)} already done), "
          f"est. cost ${len(todo) * COST_PER_IMAGE:.4f}", flush=True)

    lock = threading.Lock()
    c = {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "err": 0}
    with results_csv.open(mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(["image", "truth", "source", "stratum", "predicted", "error"])

        def work(rec: Record):
            verdict, err = detect(binary, rec.image)
            with lock:
                writer.writerow([rec.image, rec.truth, rec.source, rec.stratum,
                                 verdict or "", err or ""])
                f.flush()
                c["n"] += 1
                if verdict == POSITIVE:
                    c["tp" if rec.truth == POSITIVE else "fp"] += 1
                elif verdict == NEGATIVE:
                    c["fn" if rec.truth == POSITIVE else "tn"] += 1
                else:
                    c["err"] += 1
                if c["n"] % 50 == 0 or c["n"] == len(todo):
                    print(f"    [{c['n']}/{len(todo)}] {c['err']} err  "
                          f"{running_pr(c['tp'], c['fp'], c['fn'], c['tn'])}", flush=True)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, todo))


def report(results: Path) -> None:
    # Accept a single CSV or a directory of shard files (results*.csv) to combine.
    files = sorted(results.glob("results*.csv")) if results.is_dir() else [results]
    # A retried image (or the same image across shards) may appear twice; keep the last row.
    by_image: dict[str, dict] = {}
    for fp_csv in files:
        for row in csv.DictReader(fp_csv.open()):
            by_image[row["image"]] = row
    rows = list(by_image.values())
    scored = [r for r in rows if r["predicted"] in (POSITIVE, NEGATIVE)]
    errors = [r for r in rows if r["predicted"] not in (POSITIVE, NEGATIVE)]

    tp = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == POSITIVE)
    fp = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == POSITIVE)
    fn = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == NEGATIVE)
    tn = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == NEGATIVE)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(scored) if scored else 0.0

    print("\n=== Binary generated-vs-authentic ===")
    print(f"scored {len(scored)} images ({len(errors)} errors/skipped)")
    print(f"positive class = {POSITIVE}")
    print(f"  precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}  accuracy {accuracy:.3f}")
    print(f"  confusion: TP {tp}  FP {fp}  FN {fn}  TN {tn}")

    print("\nper source:")
    for src in sorted({r["source"] for r in scored}):
        s = [r for r in scored if r["source"] == src]
        correct = sum(1 for r in s if r["truth"] == r["predicted"])
        print(f"  {src:22} n={len(s):<5} accuracy {correct / len(s):.3f}")

    summary = {
        "scored": len(scored), "errors": len(errors),
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
    out_dir = results if results.is_dir() else results.parent
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir / 'summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=5000, help="total images (balanced)")
    ap.add_argument("--limit", type=int, help="cap scored images for a cheap smoke test")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bin", default="target/release/gen-detect")
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out", default=Path("runs/binary-eval"), type=Path)
    ap.add_argument("--skip-fetch", action="store_true", help="reuse existing samples")
    ap.add_argument("--overwrite", action="store_true", help="re-score from scratch")
    ap.add_argument("--datasets", help="comma-separated dataset keys to use instead of the default "
                    "pool (they must already be fetched; implies --skip-fetch)")
    ap.add_argument("--model", help="override the model id (e.g. perplexity/pplx-decider-v1.2)")
    ap.add_argument("--no-box", action="store_true", help="omit the Box question (non-Jev models)")
    add_shard_args(ap)
    args = ap.parse_args()

    global DETECT_MODEL, DETECT_NO_BOX, DATASETS
    DETECT_MODEL, DETECT_NO_BOX = args.model, args.no_box
    if args.datasets:
        DATASETS = [{"key": k.strip()} for k in args.datasets.split(",") if k.strip()]
        args.skip_fetch = True

    binary = str(Path(args.bin).resolve())
    if not Path(binary).exists():
        sys.exit(f"detect binary not found at {binary} (run `cargo build --release`)")
    require_openrouter_key()  # fail fast + inject the key into child detect processes

    if not args.skip_fetch:
        print("fetching datasets ...", flush=True)
        for ds in DATASETS:
            run_fetch(binary, args.data_dir, ds)

    print("building test set ...", flush=True)
    records = balance(load_records(args.data_dir), args.target, args.seed)
    if args.limit:
        records = records[:args.limit]
        print(f"  --limit {args.limit}: scoring {len(records)}", flush=True)
    records = shard(records, args.shards, args.shard_index)
    if args.shards > 1:
        print(f"  shard {args.shard_index}/{args.shards}: this worker scores {len(records)}", flush=True)
    if not records:
        sys.exit("no labeled images found; run without --skip-fetch first")

    args.out.mkdir(parents=True, exist_ok=True)
    results_csv = shard_results_path(args.out, args.shards, args.shard_index)
    print("scoring ...", flush=True)
    score(binary, records, results_csv, args.concurrency, args.overwrite)
    # Combined report across all shard files in the out dir (one worker printing the whole picture).
    report(args.out if args.shards > 1 else results_csv)


if __name__ == "__main__":
    main()
