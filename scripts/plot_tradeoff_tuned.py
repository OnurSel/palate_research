"""Figure (E3 on validation): Recall@10 vs New-Cuisine HR@10 for all 21 configurations of each
re-ranker, on the tuned scorers (seed 0), with LightGCN and LightGCN + cap (no bonus) as
references (feedback item 8).

Usage: python scripts/plot_tradeoff_tuned.py B2_SCORER PROPOSED_SCORER REF_RECALL
Output: outputs/figures/tradeoff_tuned_val.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tuning"
b2, prop, ref = sys.argv[1], sys.argv[2], float(sys.argv[3])
rd = lambda m, s: pd.read_csv(T / f"rerank_{m}_{s}.csv")  # noqa: E731
b4, b6, ss, cap = rd("B4", b2), rd("B6", b2), rd("SS", prop), rd("CAP", b2)
ref_runs = ROOT / "outputs" / "runs" / "val"

fig, ax = plt.subplots(figsize=(7.8, 3.8), dpi=200)
ax.plot(b4["Recall@10"], b4["NewCuisineHR@10"], "^", ms=4, color="#7a7a7a", label="B4 MMR (21)")
ax.plot(b6["Recall@10"], b6["NewCuisineHR@10"], "s", ms=4, color="#c8553d", label="B6 flat bonus (21)")
for form, c, mk, lab in [("none", "#88a2c4", "o", "Stepping-stone, β = 0"),
                         ("affine", "#2a6f97", "o", "Stepping-stone, bridge (1+cos)/2"),
                         ("minmax", "#2a9d8f", "D", "Stepping-stone, bridge min-max")]:
    d = ss[ss["form"] == form]
    ax.plot(d["Recall@10"], d["NewCuisineHR@10"], mk, ms=4, color=c, label=f"{lab} ({len(d)})")
ax.plot(cap["Recall@10"], cap["NewCuisineHR@10"], "P", ms=7, color="black", mfc="white",
        label="LightGCN + cap m = 2, no bonus")
import json  # noqa: E402
for name, lab, mk in [(f"TUNE_{b2}", "LightGCN (tuned)", "*"), (f"TUNE_{prop}", "Proposed scorer only", "X")]:
    p = ref_runs / f"{name}.json"
    if p.exists():
        r = json.loads(p.read_text())
        ax.plot(r["Recall@10"], r["NewCuisineHR@10"], mk, ms=8, color="black", label=lab)
ax.axvline(0.95 * ref, color="black", ls=":", lw=0.8)
ax.text(0.95 * ref, ax.get_ylim()[0], "0.95 × best\nbaseline Recall ", fontsize=6, va="bottom", ha="right")
ax.set_xlabel("validation Recall@10 (accuracy)")
ax.set_ylabel("validation New-Cuisine Hit Rate@10")
ax.set_title("Tuned scorers (seed 0), cap m = 2; each point is one configuration", fontsize=8)
ax.grid(alpha=0.25)
ax.legend(fontsize=6.3, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
out = ROOT / "outputs" / "figures" / "tradeoff_tuned_val.png"
fig.savefig(out)
print(out)
