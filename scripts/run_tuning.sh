#!/bin/sh
# M1 + M2: equal-budget tuning of B2 LightGCN, the proposed content scorer and B1 BPR-MF.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
for k in lightgcn content bpr; do
  .venv/Scripts/python -W ignore scripts/tune_scorer.py $k >> outputs/logs/tuning_$k.txt 2>&1 || exit 1
done
