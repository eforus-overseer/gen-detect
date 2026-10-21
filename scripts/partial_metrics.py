#!/usr/bin/env python3
"""Running precision/recall from a (possibly in-progress) results.csv.

Works on the append-only results.csv written by binary_eval.py / kaggle_eval.py while a run
is still going. Tolerant to a partial final line (a row being written mid-read). Dedups by
image (last verdict wins). Positive class = `generated`.

Usage: python3 scripts/partial_metrics.py runs/kaggle-ai-human/results.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

POSITIVE, NEGATIVE = "generated", "authentic"


def metrics(path: Path) -> None:
    by_image: dict[str, dict] = {}
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("image"):  # skip a truncated final line (missing fields)
                    by_image[row["image"]] = row
    except (OSError, csv.Error) as e:
        sys.exit(f"could not read {path}: {e}")

    rows = list(by_image.values())
    scored = [r for r in rows if r.get("predicted") in (POSITIVE, NEGATIVE)]
    errors = [r for r in rows if r.get("predicted") not in (POSITIVE, NEGATIVE)]
    if not scored:
        print(f"{path}: {len(rows)} rows, none scored yet")
        return

    tp = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == POSITIVE)
    fp = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == POSITIVE)
    fn = sum(1 for r in scored if r["truth"] == POSITIVE and r["predicted"] == NEGATIVE)
    tn = sum(1 for r in scored if r["truth"] == NEGATIVE and r["predicted"] == NEGATIVE)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(scored)

    print(f"{path}  (running, {len(scored)} scored, {len(errors)} errors)")
    print(f"  precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}  accuracy {accuracy:.3f}")
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}   (gen {tp + fn} / auth {fp + tn})")


if __name__ == "__main__":
    paths = sys.argv[1:] or ["runs/kaggle-ai-human/results.csv"]
    for p in paths:
        metrics(Path(p))
