#!/usr/bin/env bash
# Test-retest noise floor for the permutation test: the open 15-way Mode 2 question asked again in
# the same fixed (modes.toml) order. Disagreement with runs/m2-<ds>-<tag> is the model's own
# run-to-run variation. Resumable. Usage: run_retest.sh <model> <tag> [--box]
set -u
cd "$(dirname "$0")/.."
MODEL="$1"; TAG="$2"; BOX="${3:-}"
BOXFLAG=(--no-box); [ "$BOX" = "--box" ] && BOXFLAG=()
for ds in tiny-genimage all15; do
  for pass in 1 2; do
    ./target/release/gen-detect eval --dataset "$ds" --mode 2 --concurrency 2 --model "$MODEL" \
      ${BOXFLAG[@]+"${BOXFLAG[@]}"} --run-id "m2r-$ds-$TAG" >> "runs/m2r-$ds-$TAG.log" 2>&1
  done
done
touch "runs/.retest-done-$TAG"
