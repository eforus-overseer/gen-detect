#!/usr/bin/env bash
# Mode 2 (which generator) for one model on every dataset with generator ground truth.
# Resumable: eval --run-id continues an existing run. Usage: run_m2.sh <model> <tag>
set -u
MODEL="$1"; TAG="$2"
for ds in tiny-genimage community-forensics defactify; do
  ./target/release/gen-detect eval --dataset "$ds" --mode 2 --concurrency 6 \
    --run-id "m2-$ds-$TAG" --model "$MODEL" --no-box > "runs/m2-$ds-$TAG.log" 2>&1
done
echo done > "runs/.m2done-$TAG"
