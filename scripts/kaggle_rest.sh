#!/usr/bin/env bash
# After the first model has cached the Kaggle images (--keep), score the remaining models on them.
cd "$(dirname "$0")/.."
until grep -q head-to-head runs/kaggle-gemini.log; do sleep 15; done
python3 scripts/kaggle_compare.py --n 4000 --model liquid/d1-ultra --keep --out runs/kaggle-liquid > runs/kaggle-liquid.log 2>&1 &
python3 scripts/kaggle_compare.py --n 4000 --model microsoft/microsoft-decision-1.1 --keep --out runs/kaggle-msft > runs/kaggle-msft.log 2>&1 &
wait; echo done > runs/.kaggle-done
