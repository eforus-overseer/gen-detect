#!/usr/bin/env python3
"""Head-to-head on the Kaggle set: score a model (default perplexity/pplx-decider-v1.2) on the
*same* images Jev already scored, and diff precision/recall.

Jev's Kaggle images were deleted after its run (batched delete), so this re-downloads a balanced
subset of exactly the images Jev scored (read from its results.csv), scores them with the given
model via the Rust detect binary, and compares against Jev's stored verdicts on those same images.
Downloads are batched + deleted to bound disk, with gentle concurrency to avoid Kaggle throttling.

Usage: python3 scripts/kaggle_compare.py --n 4000
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_eval as be
from kaggle_eval import DATASET, download_one, kaggle_key

POS, NEG = "generated", "authentic"


def pr(pairs: list[tuple[str, str]]) -> dict:
    tp = sum(1 for t, p in pairs if t == POS and p == POS)
    fp = sum(1 for t, p in pairs if t == NEG and p == POS)
    fn = sum(1 for t, p in pairs if t == POS and p == NEG)
    tn = sum(1 for t, p in pairs if t == NEG and p == NEG)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(pairs) if pairs else 0.0
    return {"n": len(pairs), "precision": prec, "recall": rec, "f1": f1, "accuracy": acc,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def show(name: str, m: dict) -> None:
    print(f"  {name:26} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  "
          f"acc {m['accuracy']:.3f}   [TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000, help="balanced total images (half each class)")
    ap.add_argument("--model", default="perplexity/pplx-decider-v1.2")
    ap.add_argument("--jev-results", default=Path("runs/kaggle-ai-human/results.csv"), type=Path)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=8, help="parallel detect calls")
    ap.add_argument("--dl-concurrency", type=int, default=3, help="parallel Kaggle downloads (gentle)")
    ap.add_argument("--batch", type=int, default=300, help="images held on disk at once")
    ap.add_argument("--keep", action="store_true",
                    help="keep downloaded images so later models reuse them (no re-download)")
    ap.add_argument("--bin", default="target/release/gen-detect")
    ap.add_argument("--data-dir", default=Path("data/kaggle-ai-human"), type=Path)
    ap.add_argument("--out", default=Path("runs/kaggle-pplx"), type=Path)
    args = ap.parse_args()

    binary = str(Path(args.bin).resolve())
    if not Path(binary).exists():
        sys.exit(f"detect binary not found at {binary}")
    be.require_openrouter_key()
    be.DETECT_MODEL, be.DETECT_NO_BOX = args.model, True  # non-Jev model: choice only

    # Jev's verdicts on its Kaggle images: basename -> (truth, jev_verdict).
    if not args.jev_results.exists():
        sys.exit(f"{args.jev_results} not found — run the Jev Kaggle eval first")
    jev: dict[str, tuple[str, str]] = {}
    for r in csv.DictReader(args.jev_results.open()):
        if r.get("predicted") in (POS, NEG) and r.get("image"):
            jev[Path(r["image"]).name] = (r["truth"], r["predicted"])
    gen = [b for b, (t, _) in jev.items() if t == POS]
    neg = [b for b, (t, _) in jev.items() if t == NEG]
    rng = random.Random(args.seed)
    rng.shuffle(gen)
    rng.shuffle(neg)
    k = min(args.n // 2, len(gen), len(neg))
    sample = gen[:k] + neg[:k]
    rng.shuffle(sample)
    print(f"comparing {args.model} vs Jev on {len(sample)} identical Kaggle images "
          f"({k} generated / {k} real); est. Jev-cost ${len(sample) * be.COST_PER_IMAGE:.3f}",
          flush=True)

    env = {**__import__("os").environ, "KAGGLE_KEY": kaggle_key(Path(".env"))}
    images_dir = args.data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.csv"

    done = set()
    if results.exists():
        done = {Path(r["image"]).name for r in csv.DictReader(results.open())
                if r.get("predicted") in (POS, NEG)}
    todo = [b for b in sample if b not in done]
    print(f"  {len(done)} already scored, {len(todo)} to go", flush=True)

    import threading
    lock = threading.Lock()
    c = {"n": 0, "dlfail": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "err": 0}
    f = results.open("a" if results.exists() else "w", newline="")
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(["image", "truth", "source", "stratum", "predicted", "error"])

    def work(rp):
        basename, path = rp
        truth = jev[basename][0]
        verdict, err = be.detect(binary, str(path))
        with lock:
            w.writerow([str(path), truth, "kaggle-ai-human", "", verdict or "", err or ""])
            f.flush()
            c["n"] += 1
            if verdict == POS:
                c["tp" if truth == POS else "fp"] += 1
            elif verdict == NEG:
                c["fn" if truth == POS else "tn"] += 1
            else:
                c["err"] += 1
            if c["n"] % 100 == 0 or c["n"] == len(todo):
                print(f"  [{c['n']}/{len(todo)}] err {c['err']} dlfail {c['dlfail']}  "
                      f"{be.running_pr(c['tp'], c['fp'], c['fn'], c['tn'])}", flush=True)

    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        with ThreadPoolExecutor(max_workers=args.dl_concurrency) as pool:
            fetched = list(pool.map(lambda b: (b, download_one(f"train_data/{b}", images_dir, env)), batch))
        got = [(b, p) for b, p in fetched if p is not None]
        with lock:
            c["dlfail"] += len(batch) - len(got)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, got))
        for _, p in ([] if args.keep else got):
            try:
                Path(p).unlink()
            except OSError:
                pass
    f.close()

    # Compare both models on exactly the images we just scored.
    scored = [r for r in csv.DictReader(results.open()) if r.get("predicted") in (POS, NEG)]
    basenames = {Path(r["image"]).name for r in scored}
    pplx_pairs = [(r["truth"], r["predicted"]) for r in scored]
    jev_pairs = [(jev[b][0], jev[b][1]) for b in basenames]
    print(f"\n=== Kaggle head-to-head on {len(basenames)} identical images ===")
    show("TypeSafe Jev 1.14", pr(jev_pairs))
    show(args.model, pr(pplx_pairs))


if __name__ == "__main__":
    main()
