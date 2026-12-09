"""Equal-budget scorer tuning (proposal section 9; milestones M1 and M2).

Every scorer gets the same budget: up to 30 configurations drawn at random (fixed seed)
from the space below, each trained with the same rule (up to 300 epochs, validation
every 5 epochs, early stopping after 10 evaluations without gain, and the same time cap
per configuration). The configuration with the best validation NDCG@10 is chosen.
BPR-MF has only 3 x 3 x 3 = 27 distinct configurations, so it gets all 27.

The drawn list is written to outputs/tuning/<kind>_configs.json BEFORE any run, so the
search cannot be changed after results are seen. Finished configurations are skipped,
so the script can be restarted.

Usage: python scripts/tune_scorer.py {bpr,lightgcn,content} [--max-minutes 25]
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPACE = {"dim": [32, 64, 128], "lr": [1e-4, 5e-4, 1e-3], "l2": [1e-6, 1e-5, 1e-4],
         "layers": [1, 2, 3], "dropout": [0.3, 0.5, 0.7]}
KEYS = {"bpr": ["dim", "lr", "l2"], "lightgcn": ["dim", "lr", "l2", "layers"],
        "content": ["dim", "lr", "l2", "layers", "dropout"]}
BUDGET, SEED = 30, 2026

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=list(KEYS))
ap.add_argument("--max-minutes", type=float, default=25.0)
a = ap.parse_args()

out = ROOT / "outputs" / "tuning"
out.mkdir(parents=True, exist_ok=True)
cfg_file = out / f"{a.kind}_configs.json"
if cfg_file.exists():
    configs = json.loads(cfg_file.read_text())
else:
    grid = [dict(zip(KEYS[a.kind], v)) for v in itertools.product(*(SPACE[k] for k in KEYS[a.kind]))]
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(grid), size=min(BUDGET, len(grid)), replace=False)) \
        if len(grid) > BUDGET else range(len(grid))
    configs = [{"id": f"{a.kind}_c{j:02d}", **grid[i]} for j, i in enumerate(pick)]
    cfg_file.write_text(json.dumps({"seed": SEED, "max_minutes": a.max_minutes,
                                    "configs": configs}, indent=2))
    configs = json.loads(cfg_file.read_text())
max_min = configs["max_minutes"]

for c in configs["configs"]:
    name = f"TUNE_{c['id']}"
    if (ROOT / "outputs" / "logs" / f"{name}.json").exists():
        continue
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "train_scorer.py"), name,
           "--kind", a.kind, "--max-minutes", str(max_min), "--seed", "0"]
    for k in KEYS[a.kind]:
        cmd += [f"--{k}", str(c[k])]
    print(" ".join(cmd[3:]), flush=True)
    with open(ROOT / "outputs" / "logs" / f"{name}.txt", "w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT)

rows = []
for c in configs["configs"]:
    log = json.loads((ROOT / "outputs" / "logs" / f"TUNE_{c['id']}.json").read_text())
    rows.append({**c, "best_epoch": log["best_epoch"], "val_ndcg10": log["best_val_ndcg10"],
                 "minutes": log["curve"][-1]["minutes"]})
rows.sort(key=lambda r: -r["val_ndcg10"])
(out / f"{a.kind}_results.json").write_text(json.dumps({"best": rows[0], "all": rows}, indent=2))
print("best:", rows[0])
