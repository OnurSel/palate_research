"""How much does the bridge term vary inside one user's candidate pool? (feedback item 7)

For each user: the candidates from untried cuisines in the scorer's top-`pool`; the affine
bridge (1 + cos)/2 against the user's mean liked vector, and the scaled relevance r̂ over the
whole pool. Reports the range of the bridge values and the mean within-user standard deviation
of both. Round 1 (raw SBERT, untuned LightGCN): bridge 0.73–0.88, sd 0.033 vs 0.20 for r̂.

Usage: python scripts/bridge_spread.py SCORER [--vec sbert|content] [--pool 100]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.evaluate import load_split  # noqa: E402
from stepstone.rerank import SteppingStone  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("scorer")
ap.add_argument("--vec", choices=["sbert", "content"], default="sbert")
ap.add_argument("--pool", type=int, default=100)
a = ap.parse_args()

z = np.load(ROOT / "outputs" / "models" / f"{a.scorer}.npz")


class S:
    def scores(self, users):
        return z["user"][users] @ z["item"].T


if a.vec == "sbert":
    vec = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")
else:
    vec = z["content"] / np.linalg.norm(z["content"], axis=1, keepdims=True)
split = load_split("val")
ss = SteppingStone(S(), lam=0, beta=1, pool=a.pool, m=2, item_vec=vec)
vals, sd_b, sd_r = [], [], []
for s in range(0, split.n_users, 1024):
    users = np.arange(s, min(s + 1024, split.n_users))
    _, r, _, untried, bridge = ss.terms(users, split)
    for b in range(len(users)):
        u = untried[b]
        if u.sum() >= 2:
            vals.append(bridge[b, u])
            sd_b.append(bridge[b, u].std())
            sd_r.append(r[b].std())
allv = np.concatenate(vals)
res = {"scorer": a.scorer, "vec": a.vec, "pool": a.pool, "users": len(sd_b),
       "bridge_p5": float(np.percentile(allv, 5)), "bridge_p95": float(np.percentile(allv, 95)),
       "bridge_min": float(allv.min()), "bridge_max": float(allv.max()),
       "within_user_sd_bridge": float(np.mean(sd_b)), "within_user_sd_rhat": float(np.mean(sd_r))}
out = ROOT / "outputs" / "tables" / f"bridge_spread_{a.scorer}_{a.vec}.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
