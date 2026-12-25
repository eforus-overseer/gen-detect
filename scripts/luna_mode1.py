#!/usr/bin/env python3
"""Mode 1 (generated vs authentic) for gpt-6-luna on OpenAI's direct Decisions API.

Scores exactly the images scripts/binary_eval.py selects (same manifests, same balance() with
seed 7 and the same targets), so the rows line up with the published runs. Unlike binary_eval,
each row keeps the full detect JSON (probabilities, latency, cost, served model).

Resumable: images with a valid verdict in the output are skipped; error rows are retried.
Usage: python3 scripts/luna_mode1.py --datasets defactify --target 7522 --out runs/defactify-luna
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_eval as be  # noqa: E402


def detect(binary: str, image: str, model: str) -> dict:
    cmd = [binary, "detect", image, "--mode", "1", "--model", model, "--no-box"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    if out.returncode != 0:
        return {"error": (out.stderr.strip() or f"exit {out.returncode}")[:300]}
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError as e:
        return {"error": f"parse: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--bin", default="target/release/gen-detect")
    ap.add_argument("--data-dir", default=Path("data"), type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    be.DATASETS = [{"key": k.strip()} for k in args.datasets.split(",") if k.strip()]
    records = be.balance(be.load_records(args.data_dir), args.target, args.seed)
    if args.limit is not None:
        records = records[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.jsonl"
    done: set[str] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("predicted") in (be.POSITIVE, be.NEGATIVE):
                done.add(r["image"])
    todo = [r for r in records if r.image not in done]
    print(f"scoring {len(todo)} images ({len(done)} already done)", flush=True)
    lock = threading.Lock()
    n = {"done": 0, "err": 0}
    with path.open("a") as f:
        def work(rec):
            d = detect(args.bin, rec.image, args.model)
            row = {"image": rec.image, "truth": rec.truth, "source": rec.source, "stratum": rec.stratum,
                   "predicted": d.get("verdict") if "error" not in d else None, **d}
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
                n["done"] += 1
                n["err"] += "error" in d
                if n["done"] % 100 == 0 or n["done"] == len(todo):
                    print(f"  [{n['done']}/{len(todo)}] {n['err']} err", flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))


if __name__ == "__main__":
    main()
