#!/usr/bin/env python3
"""Combined precision/recall from one or more (possibly in-progress) results CSVs.

Works on the append-only results CSVs written by binary_eval.py / kaggle_eval.py while runs are
still going, including sharded parallel runs (results.s0of4.csv, results.s1of4.csv, ...). Pass
files and/or directories; directories are globbed for results*.csv. All rows are pooled and
deduped by image (last verdict wins), so sharded workers report as one. Tolerant to a partial
final line. Positive class = `generated`.

Usage:
  python3 scripts/partial_metrics.py runs/kaggle-ai-human            # a dir: all shards combined
  python3 scripts/partial_metrics.py runs/a/results.csv runs/b/results.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

POSITIVE, NEGATIVE = "generated", "authentic"


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files += sorted(path.glob("results*.csv"))
        elif path.exists():
            files.append(path)
    return files


def metrics(paths: list[str]) -> None:
    files = collect(paths)
    if not files:
        sys.exit(f"no results CSVs found in {paths}")

    by_image: dict[str, dict] = {}
    for f in files:
        try:
            with f.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("image"):  # skip a truncated final line (missing fields)
                        by_image[row["image"]] = row
        except (OSError, csv.Error) as e:
            print(f"  warn: skipping {f}: {e}", file=sys.stderr)

    rows = list(by_image.values())
    scored = [r for r in rows if r.get("predicted") in (POSITIVE, NEGATIVE)]
    errors = [r for r in rows if r.get("predicted") not in (POSITIVE, NEGATIVE)]
    src_label = f"{len(files)} file(s)" if len(files) > 1 else str(files[0])
    if not scored:
        print(f"{src_label}: {len(rows)} rows, none scored yet")
        return

    tp = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == POSITIVE)
    fp = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == POSITIVE)
    fn = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == NEGATIVE)
    tn = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == NEGATIVE)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(scored)

    print(f"{src_label}  (combined, {len(scored)} scored, {len(errors)} errors)")
    print(f"  precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}  accuracy {accuracy:.3f}")
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}   (gen {tp + fn} / auth {fp + tn})")


if __name__ == "__main__":
    metrics(sys.argv[1:] or ["runs/kaggle-ai-human"])
