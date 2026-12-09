"""Train the chosen configuration of a scorer with seeds 0-4 (proposal section 9).

Reads outputs/tuning/<kind>_results.json (written by tune_scorer.py) and trains
SEED_<kind>_s<k> for k = 0..4 with the same training rule as the tuning runs.
Usage: python scripts/run_seeds.py {bpr,lightgcn,content} [--seeds 0,1,2,3,4]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"bpr": ["dim", "lr", "l2"], "lightgcn": ["dim", "lr", "l2", "layers"],
        "content": ["dim", "lr", "l2", "layers", "dropout"]}

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=list(KEYS))
ap.add_argument("--seeds", default="0,1,2,3,4")
a = ap.parse_args()

best = json.loads((ROOT / "outputs" / "tuning" / f"{a.kind}_results.json").read_text())["best"]
max_min = json.loads((ROOT / "outputs" / "tuning" / f"{a.kind}_configs.json").read_text())["max_minutes"]
for s in a.seeds.split(","):
    name = f"SEED_{a.kind}_s{s}"
    if (ROOT / "outputs" / "models" / f"{name}.npz").exists():
        continue
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "train_scorer.py"), name,
           "--kind", a.kind, "--max-minutes", str(max_min), "--seed", s]
    for k in KEYS[a.kind]:
        cmd += [f"--{k}", str(best[k])]
    print(" ".join(cmd[3:]), flush=True)
    with open(ROOT / "outputs" / "logs" / f"{name}.txt", "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
