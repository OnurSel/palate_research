"""Exploratory variant (validation only): bridge term min-max scaled per user.
Added 2026-12-02 after the proposal's (1+cos)/2 bridge turned out nearly constant
(within-user sd 0.033 vs 0.20 for r-hat), which made it act like the flat bonus B6.
Usage: python scripts/rerank_bridge_minmax.py SCORER_NAME
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.argv += [] if len(sys.argv) > 1 else ["B2_LightGCN_default"]
from stepstone.evaluate import load_split, evaluate  # noqa: E402
from stepstone.rerank import SteppingStone  # noqa: E402

scorer_name = sys.argv[1]
z = np.load(ROOT / "outputs" / "models" / f"{scorer_name}.npz")


class EmbScorer:
    U, I = z["user"], z["item"]

    def scores(self, users):
        return self.U[users] @ self.I.T


split = load_split("val")
vec = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")
rows = []
for lam in (0.1, 0.3, 0.5):
    for beta in (0.1, 0.25, 0.5, 1.0):
        m = SteppingStone(EmbScorer(), lam=lam, beta=beta, pool=100, m=2, item_vec=vec,
                          bridge_scale="minmax")
        name = f"{scorer_name}__RR_SSmm_lam{lam}_beta{beta}"
        res = evaluate(m, split, name, item_vec=vec)
        row = {"config": f"SS-minmax lam={lam} beta={beta}", "method": "SS-minmax",
               "relaxed_lists": m.relaxed, **{k: res[k] for k in (
                   "Recall@10", "NDCG@10", "NewCuisineHR@10", "NewCuisineHR_noUS@10",
                   "Coverage@10", "ILD@10", "Novelty@10", "Gini@10")}}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
pd.DataFrame(rows).to_csv(ROOT / "outputs" / "tables" / f"rerank_bridge_minmax_{scorer_name}.csv",
                          index=False)
