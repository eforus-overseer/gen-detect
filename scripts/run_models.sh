#!/usr/bin/env bash
# Score one decision model on the benchmark sets with the same seed/targets as earlier runs,
# 4 shards per set. Resumable (binary_eval skips scored rows). Usage: run_models.sh <model> <tag>
set -u
MODEL="$1"; TAG="$2"
# set-key : target : run-name  (pooled default = tiny-genimage + community-forensics)
SETS=(
  "tiny-genimage,community-forensics:5000:binary-$TAG"
  "defactify:7522:defactify-$TAG"
  "kg-tristan:1000:cmp-kg-tristan-$TAG"
  "kg-cifake:1000:cmp-kg-cifake-$TAG"
  "deepfake-faces:1000:cmp-deepfake-faces-$TAG"
  "real-vs-ai-art:1000:cmp-real-vs-ai-art-$TAG"
)
for spec in "${SETS[@]}"; do
  IFS=: read -r ds target run <<<"$spec"
  for i in 0 1 2 3; do
    python3 scripts/binary_eval.py --datasets "$ds" --target "$target" --model "$MODEL" --no-box \
      --skip-fetch --concurrency 4 --shards 4 --shard-index $i --out "runs/$run" \
      >"runs/$run.s$i.log" 2>&1 &
  done
  wait
  python3 scripts/partial_metrics.py "runs/$run/" > "runs/$run.summary.txt" 2>&1
done
echo done > "runs/.done-$TAG"
