#!/bin/sh
# Untuned first run of B2 LightGCN and B1 BPR-MF (default config, seed 0), validation only.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
.venv/Scripts/python -W ignore scripts/train_scorer.py B2_LightGCN_default --kind lightgcn > outputs/logs/B2_LightGCN_default.txt 2>&1
.venv/Scripts/python -W ignore scripts/train_scorer.py B1_BPR_default --kind bpr > outputs/logs/B1_BPR_default.txt 2>&1
tail -n 2 outputs/logs/B2_LightGCN_default.txt outputs/logs/B1_BPR_default.txt
