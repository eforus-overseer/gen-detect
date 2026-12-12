#!/usr/bin/env bash
# Mode 2 open-set vs closed-set matrix for one model.
#   open   = all 15 families from modes.toml (what we ran before)
#   closed = only the classes each dataset actually contains (--options)
# Resumable (eval --run-id). Usage: run_m2_matrix.sh <model> <tag> [--box]   (--box only for Jev)
set -u
MODEL="$1"; TAG="$2"; BOX="${3:-}"
BOXFLAG=(--no-box); [ "$BOX" = "--box" ] && BOXFLAG=()
closed() {  # the classes each dataset actually contains (bash 3.2-safe: no associative arrays)
  case "$1" in
    defactify) echo "real,midjourney,stable_diffusion,openai" ;;
    tiny-genimage) echo "real,midjourney,stable_diffusion,gan,other_diffusion" ;;
    community-forensics) echo "real,openai,google,flux,midjourney,stable_diffusion,gan,firefly,ideogram,other_diffusion" ;;
  esac
}
ev() { ./target/release/gen-detect eval --mode 2 --concurrency 4 --model "$MODEL" ${BOXFLAG[@]+"${BOXFLAG[@]}"} "$@"; }
for ds in tiny-genimage community-forensics defactify; do
  # open set: skip if this model already has a run for the dataset (new models + old Defactify baselines)
  if [ ! -d "runs/m2-$ds-$TAG" ] && ! { [ "$ds" = defactify ] && [ -d "runs/defactify-m2-$TAG" ]; }; then
    ev --dataset "$ds" --run-id "m2-$ds-$TAG" > "runs/m2-$ds-$TAG.log" 2>&1
  fi
  ev --dataset "$ds" --run-id "m2c-$ds-$TAG" --options "$(closed "$ds")" > "runs/m2c-$ds-$TAG.log" 2>&1
  ev --dataset "$ds" --run-id "m2c-$ds-$TAG" --options "$(closed "$ds")" >> "runs/m2c-$ds-$TAG.log" 2>&1  # retry pass
done
echo done > "runs/.m2c-done-$TAG"
