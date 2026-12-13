#!/usr/bin/env bash
# Option-order permutation test for one model: the open 15-way Mode 2 question, re-asked with a
# different random option order per image (eval --shuffle-options <seed>). The fixed-order open run
# (runs/m2-<ds>-<tag>) is order #0. Resumable (eval --run-id); two passes retry transient errors.
# Usage: run_perm.sh <model> <tag> [--box]   (--box only for Jev, to match its baseline runs)
set -u
cd "$(dirname "$0")/.."
MODEL="$1"; TAG="$2"; BOX="${3:-}"
BOXFLAG=(--no-box); [ "$BOX" = "--box" ] && BOXFLAG=()
for seed in 1 2 3; do
  for ds in tiny-genimage all15; do
    for pass in 1 2; do
      ./target/release/gen-detect eval --dataset "$ds" --mode 2 --concurrency 4 --model "$MODEL" \
        ${BOXFLAG[@]+"${BOXFLAG[@]}"} --shuffle-options "$seed" --run-id "m2p$seed-$ds-$TAG" \
        >> "runs/m2p$seed-$ds-$TAG.log" 2>&1
    done
  done
done
touch "runs/.perm-done-$TAG"
