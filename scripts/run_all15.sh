#!/usr/bin/env bash
# Mode 2 on data/all15 (OpenFake + Firefly/GAN supplements; 14 of 15 families present) for one model.
# Every family offered is in the data except hunyuan, so open ~= closed here and no closed run is needed.
# Resumable (eval --run-id); run twice so the second pass retries errors.
# Usage: scripts/run_all15.sh <model> <tag> [--box]      (--box only for Jev)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1; TAG=$2; shift 2
BOXFLAG=("--no-box"); [ "${1:-}" = "--box" ] && BOXFLAG=()
for pass in 1 2; do
  ./target/release/gen-detect eval --dataset all15 --mode 2 --concurrency 4 --model "$MODEL" \
    ${BOXFLAG[@]+"${BOXFLAG[@]}"} --run-id "m2-all15-$TAG" || true
done
touch "runs/.all15-done-$TAG"
