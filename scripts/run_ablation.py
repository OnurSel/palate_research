"""E2 content ablation: chosen content configuration with text only / metadata only, seeds 0-4.

Skips finished models, so it can be restarted. Usage: python scripts/run_ablation.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tuning"
best = json.loads((T / "content_results.json").read_text())["best"]
max_min = json.loads((T / "content_configs.json").read_text())["max_minutes"]
for s in range(5):
    for tag, flag in (("textonly", "--no-meta"), ("metaonly", "--no-text")):
        name = f"SEED_{tag}_s{s}"
        if (ROOT / "outputs" / "models" / f"{name}.npz").exists():
            continue
        cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "train_scorer.py"), name,
               "--kind", "content", "--max-minutes", str(max_min), "--seed", str(s), flag]
        for k in ("dim", "lr", "l2", "layers", "dropout"):
            cmd += [f"--{k}", str(best[k])]
        print(" ".join(cmd[3:]), flush=True)
        with open(ROOT / "outputs" / "logs" / f"{name}.txt", "w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
print("ablation done", flush=True)
