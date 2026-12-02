"""Results table with 95% bootstrap CIs and paired tests against a reference method.

Usage: python scripts/results_table.py PHASE REF METHOD [METHOD ...]
Example: python scripts/results_table.py val B5_MostPop B5_PalateHeuristic
Writes outputs/tables/<phase>_<ref>.md
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone import stats as S  # noqa: E402

METRICS = ["Recall@10", "NDCG@10", "NewCuisineHR@10", "NewCuisineHR_noUS@10",
           "Coverage@10", "Novelty@10"]

phase, ref, *methods = sys.argv[1:]
runs = ROOT / "outputs" / "runs" / phase
data = {m: np.load(runs / f"{m}.npz") for m in [ref, *methods]}

lines = [f"Phase: {phase}. Mean [95% bootstrap CI over users, 10,000 resamples].", "",
         "| Method | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
for m in [ref, *methods]:
    cells = []
    for k in METRICS:
        mean, lo, hi = S.bootstrap_ci(data[m][k])
        cells.append(f"{mean:.4f} [{lo:.4f}, {hi:.4f}]")
    lines.append(f"| {m} | " + " | ".join(cells) + " |")

lines += ["", f"Paired difference vs {ref}: mean [95% CI], Wilcoxon p (Holm-adjusted per metric "
          "over the methods compared).", "",
          "| Method | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
adj = {}
for k in METRICS:
    adj[k] = S.holm({m: S.wilcoxon_p(data[m][k], data[ref][k]) for m in methods})
for m in methods:
    cells = []
    for k in METRICS:
        d, lo, hi = S.paired_diff_ci(data[m][k], data[ref][k])
        cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] p={adj[k][m]:.3g}")
    lines.append(f"| {m} | " + " | ".join(cells) + " |")

out = ROOT / "outputs" / "tables"
out.mkdir(parents=True, exist_ok=True)
(out / f"{phase}_{ref}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
