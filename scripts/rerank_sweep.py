"""Preliminary re-ranking sweep on the validation split (first look at E3).

All re-rankers sit on the same trained scorer (default LightGCN, untuned) and the
same pool (100) and cap (m = 2). This is a SMALL preliminary grid, not the equal-budget
search of section 9. Item vectors for the bridge term and MMR are raw SBERT text
vectors (the fused 64-d content vector of section 6 is not built yet).

Usage: python scripts/rerank_sweep.py SCORER_NAME
Writes outputs/runs/val/RR_*.json/.npz and outputs/tables/rerank_sweep_<scorer>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.evaluate import load_split, evaluate, topk_from_scores  # noqa: E402
from stepstone.rerank import SteppingStone, FlatBonus, MMR  # noqa: E402

scorer_name = sys.argv[1] if len(sys.argv) > 1 else "B2_LightGCN_default"
POOL, M_CAP = 100, 2


class EmbScorer:
    def __init__(self, path):
        z = np.load(path)
        self.U, self.I = z["user"], z["item"]

    def scores(self, users):
        return self.U[users] @ self.I.T

    def recommend(self, users, k, split):
        return topk_from_scores(self.scores(users), split.history[users], k)


split = load_split("val")
scorer = EmbScorer(ROOT / "outputs" / "models" / f"{scorer_name}.npz")
vec = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")

configs = [("scorer", None, scorer)]
configs.append(("capped m=2", None, SteppingStone(scorer, lam=0, beta=0, pool=POOL, m=M_CAP)))
for lp in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
    configs.append((f"B6 lam'={lp}", ("B6", lp, 0), FlatBonus(scorer, lam=lp, pool=POOL, m=M_CAP)))
for w in (0.1, 0.3, 0.5):
    configs.append((f"B4 w={w}", ("B4", w, 0), MMR(scorer, w=w, pool=POOL, m=M_CAP, item_vec=vec)))
for lam in (0.1, 0.3, 0.5, 1.0):
    for beta in (0.0, 0.5, 1.0):
        configs.append((f"SS lam={lam} beta={beta}", ("SS", lam, beta),
                        SteppingStone(scorer, lam=lam, beta=beta, pool=POOL, m=M_CAP,
                                      item_vec=vec if beta > 0 else None)))

rows = []
for label, key, model in configs:
    name = "RR_" + label.replace(" ", "_").replace("=", "").replace("'", "p")
    res = evaluate(model, split, f"{scorer_name}__{name}", item_vec=vec)
    row = {"config": label, "method": key[0] if key else label,
           "relaxed_lists": getattr(model, "relaxed", 0),
           **{k: res[k] for k in ("Recall@10", "NDCG@10", "NewCuisineHR@10",
                                  "NewCuisineHR_noUS@10", "Coverage@10", "ILD@10",
                                  "Novelty@10", "Gini@10")}}
    rows.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

df = pd.DataFrame(rows)
out = ROOT / "outputs" / "tables"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"rerank_sweep_{scorer_name}.csv", index=False)
