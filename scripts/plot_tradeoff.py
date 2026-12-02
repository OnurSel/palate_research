"""Figure (preliminary E3): validation Recall@10 vs New-Cuisine Hit Rate@10 for the
re-rankers on the default LightGCN scorer. Output: outputs/figures/tradeoff_val.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
a = pd.read_csv(T / "rerank_sweep_B2_LightGCN_default.csv")
b = pd.read_csv(T / "rerank_bridge_minmax_B2_LightGCN_default.csv")
df = pd.concat([a, b], ignore_index=True)
df["family"] = df["method"]
df.loc[df["config"].str.contains("beta=0.0"), "family"] = "SS β=0"
df.loc[(df["method"] == "SS") & ~df["config"].str.contains("beta=0.0"), "family"] = "SS affine bridge"
run = lambda n: json.loads((ROOT / "outputs" / "runs" / "val" / f"{n}.json").read_text())  # noqa: E731

style = {"B6": ("#c8553d", "s", "B6 flat bonus"), "B4": ("#7a7a7a", "^", "B4 MMR"),
         "SS β=0": ("#88a2c4", "o", "Stepping-stone, β = 0 (novelty only)"),
         "SS affine bridge": ("#2a6f97", "o", "Stepping-stone, bridge (1+cos)/2 (proposal)"),
         "SS-minmax": ("#2a9d8f", "D", "Stepping-stone, bridge min-max (exploratory)")}
fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
for fam, (c, mk, lab) in style.items():
    d = df[df["family"] == fam].sort_values("Recall@10")
    ls = "-" if fam in ("B6", "SS β=0") else "none"
    ax.plot(d["Recall@10"], d["NewCuisineHR@10"], marker=mk, ms=4, ls=ls, lw=1, color=c, label=lab)
for name, lab, mk in [("B2_LightGCN_default", "LightGCN (no re-ranking)", "*"),
                      ("B5_MostPop", "Most-popular", "x"),
                      ("B5_PalateHeuristic", "Palate heuristic", "+")]:
    r = run(name)
    ax.plot(r["Recall@10"], r["NewCuisineHR@10"], marker=mk, ms=8, ls="none", color="black",
            label=lab)
thr = 0.95 * run("B2_LightGCN_default")["Recall@10"]
ax.axvline(thr, color="black", ls=":", lw=0.8)
ax.text(thr, 0.0255, "0.95 × best\nbaseline Recall ", fontsize=6, va="bottom", ha="right")
ax.set_xlabel("validation Recall@10 (accuracy)")
ax.set_ylabel("validation New-Cuisine Hit Rate@10")
ax.set_title("Preliminary, untuned LightGCN scorer, pool 100, m = 2 (2,442 new-cuisine users)",
             fontsize=8)
ax.grid(alpha=0.25)
ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
out = ROOT / "outputs" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "tradeoff_val.png")
print(out / "tradeoff_val.png")
