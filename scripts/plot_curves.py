"""Figure: validation NDCG@10 during training (default configs) vs most-popular.
Output: outputs/figures/training_curves.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
logs = ROOT / "outputs" / "logs"
pop = json.loads((ROOT / "outputs" / "runs" / "val" / "B5_MostPop.json").read_text())["NDCG@10"]
heur = json.loads((ROOT / "outputs" / "runs" / "val" / "B5_PalateHeuristic.json").read_text())["NDCG@10"]

fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=200)
for name, label, color in [("B2_LightGCN_default", "LightGCN (B2)", "#2a6f97"),
                           ("B1_BPR_default", "BPR-MF (B1)", "#c8553d")]:
    c = json.loads((logs / f"{name}.json").read_text())["curve"]
    ax.plot([p["epoch"] for p in c], [p["val_ndcg10"] for p in c], marker="o", ms=2.5,
            lw=1.4, color=color, label=label)
ax.axhline(pop, color="#555", ls="--", lw=1, label="Most-popular (B5)")
ax.axhline(heur, color="#999", ls=":", lw=1, label="Palate heuristic (B5)")
ax.set_xlabel("epoch")
ax.set_ylabel("validation NDCG@10")
ax.set_title("Untuned default configuration, seed 0", fontsize=9)
ax.grid(alpha=0.25)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
out = ROOT / "outputs" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "training_curves.png")
print(out / "training_curves.png")
