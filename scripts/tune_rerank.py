"""Equal-budget re-ranking search on the validation split (proposal section 9; milestone M3).

Each re-ranker gets exactly 21 validation evaluations (grid fixed in docs/ROUND2_PROTOCOL.md,
written before this search was run):
  B4 MMR        w  in {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}      x pool {50, 100, 200}  (full grid)
  B6 flat bonus λ' in {0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3}  x pool {50, 100, 200}  (full grid)
  Stepping-stone: the same λ values and pools as B6, β in {0.05, 0.1, 0.25, 0.5},
                  bridge form in {affine (1+cos)/2, min-max}; 21 configurations drawn with a
                  fixed seed, stratified: 3 with β = 0, 9 affine, 9 min-max.
Cap m = 2 for selection. Selection rule (same for all three): highest validation
New-Cuisine HR@10 among configurations with Recall@10 >= 0.95 x the best baseline's;
if none passes, the highest Recall@10.

Usage: python scripts/tune_rerank.py SCORER [--methods B4,B6,SS] [--bridge-vec sbert|content]
                                     [--ref-recall R] [--tag NAME]
  SCORER       name of outputs/models/<SCORER>.npz
  --bridge-vec item vectors for the bridge term: raw Sentence-BERT, or the scorer's own
               fused 64-d content vectors (key "content" in the npz; proposed scorer only)
  --ref-recall validation Recall@10 of the best baseline (threshold = 0.95 x this)
Item vectors for B4's similarity and for the ILD metric are always raw Sentence-BERT.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.evaluate import load_split, evaluate, topk_from_scores  # noqa: E402
from stepstone.rerank import SteppingStone, FlatBonus, AdaptiveBonus, MMR  # noqa: E402

POOLS = (50, 100, 200)
B4_W = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
B6_L = (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)
SS_L = B6_L
SS_B = (0.05, 0.1, 0.25, 0.5)
SEED = 2026
METRICS = ("Recall@10", "NDCG@10", "NewCuisineHR@10", "NewCuisineHR_noUS@10", "Coverage@10",
           "ILD@10", "Novelty@10", "Gini@10")


def ss_grid():
    """The 21 stepping-stone configurations (fixed seed, stratified 3 / 9 / 9)."""
    rng = np.random.default_rng(SEED)
    zero = [(l, 0.0, "none", p) for l, p in itertools.product(SS_L, POOLS)]
    aff = [(l, b, "affine", p) for l, b, p in itertools.product(SS_L, SS_B, POOLS)]
    mm = [(l, b, "minmax", p) for l, b, p in itertools.product(SS_L, SS_B, POOLS)]
    pick = lambda g, n: [g[i] for i in sorted(rng.choice(len(g), n, replace=False))]  # noqa: E731
    return pick(zero, 3) + pick(aff, 9) + pick(mm, 9)


def grid(method):
    if method == "B4":
        return [dict(method="B4", w=w, pool=p) for w, p in itertools.product(B4_W, POOLS)]
    if method in ("B6", "A1"):   # A1 (protocol section 7.2) gets exactly B6's grid
        return [dict(method=method, lam=l, pool=p) for l, p in itertools.product(B6_L, POOLS)]
    if method == "CAP":   # B2 + cap m = 2, no bonus (reference, not part of any budget)
        return [dict(method="CAP", pool=p) for p in POOLS]
    return [dict(method="SS", lam=l, beta=b, form=f, pool=p) for l, b, f, p in ss_grid()]


def label(c):
    if c["method"] == "B4":
        return f"B4_w{c['w']}_p{c['pool']}_m{c.get('m', 2)}"
    if c["method"] in ("B6", "A1"):
        return f"{c['method']}_lam{c['lam']}_p{c['pool']}_m{c.get('m', 2)}"
    if c["method"] == "CAP":
        return f"CAP_p{c['pool']}_m{c.get('m', 2)}"
    return f"SS_lam{c['lam']}_beta{c['beta']}_{c['form']}_p{c['pool']}_m{c.get('m', 2)}"


class EmbScorer:
    def __init__(self, path):
        z = np.load(path)
        self.U, self.I = z["user"], z["item"]
        self.content = z["content"] if "content" in z.files else None

    def scores(self, users):
        return self.U[users] @ self.I.T

    def recommend(self, users, k, split):
        return topk_from_scores(self.scores(users), split.history[users], k)


def build(c, scorer, sbert, bridge_vec):
    m = c.get("m", 2)
    if c["method"] == "B4":
        return MMR(scorer, w=c["w"], pool=c["pool"], m=m, item_vec=sbert)
    if c["method"] == "B6":
        return FlatBonus(scorer, lam=c["lam"], pool=c["pool"], m=m)
    if c["method"] == "A1":
        return AdaptiveBonus(scorer, lam=c["lam"], pool=c["pool"], m=m)
    if c["method"] == "CAP":
        return SteppingStone(scorer, lam=0, beta=0, pool=c["pool"], m=m)
    return SteppingStone(scorer, lam=c["lam"], beta=c["beta"], pool=c["pool"], m=m,
                         item_vec=bridge_vec if c["beta"] > 0 else None,
                         bridge_scale=c["form"] if c["beta"] > 0 else "affine")


def run(configs, scorer_name, split, scorer, sbert, bridge_vec, tag):
    rows = []
    for c in configs:
        model = build(c, scorer, sbert, bridge_vec)
        res = evaluate(model, split, f"{scorer_name}__{tag}{label(c)}", item_vec=sbert)
        row = {**c, "config": label(c), "relaxed_lists": getattr(model, "relaxed", 0),
               **{k: res[k] for k in METRICS}}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
    return rows


def select(df, ref_recall):
    ok = df[df["Recall@10"] >= 0.95 * ref_recall]
    if len(ok):
        return ok.sort_values(["NewCuisineHR@10", "Recall@10"], ascending=False).iloc[0]
    return df.sort_values("Recall@10", ascending=False).iloc[0]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scorer")
    ap.add_argument("--methods", default="B4,B6,SS")
    ap.add_argument("--bridge-vec", choices=["sbert", "content"], default="sbert")
    ap.add_argument("--ref-recall", type=float, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--m-sens", action="store_true",
                    help="rerun the selected configuration of each method with m = 1, 2, 3 "
                         "(validation sensitivity check; reads rerank_<tag>selected_<scorer>.json)")
    a = ap.parse_args()

    split = load_split("val")
    scorer = EmbScorer(ROOT / "outputs" / "models" / f"{a.scorer}.npz")
    sbert = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")
    bridge_vec = sbert if a.bridge_vec == "sbert" else unit(scorer.content)
    out = ROOT / "outputs" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    if a.m_sens:
        sel = json.loads((out / f"rerank_{a.tag}selected_{a.scorer}.json").read_text())["selected"]
        keys = ("method", "w", "lam", "beta", "form", "pool")
        configs = []
        for meth in a.methods.split(","):
            base = {k: v for k, v in sel[meth].items() if k in keys and v == v}  # drop NaN
            base["pool"] = int(base["pool"])
            configs += [{**base, "m": m} for m in (1, 2, 3)]
        df = pd.DataFrame(run(configs, a.scorer, split, scorer, sbert, bridge_vec, a.tag))
        df.to_csv(out / f"rerank_{a.tag}msens_{a.scorer}.csv", index=False)
        raise SystemExit(0)
    summary = {}
    for meth in a.methods.split(","):
        rows = run(grid(meth), a.scorer, split, scorer, sbert, bridge_vec, a.tag)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"rerank_{a.tag}{meth}_{a.scorer}.csv", index=False)
        best = select(df, a.ref_recall)
        if meth == "CAP":
            summary[meth] = df.to_dict("records")
            continue
        summary[meth] = best.to_dict()
        if meth == "SS":   # the best of each bridge form, both reported (feedback item 7)
            for f in ("affine", "minmax", "none"):
                d = df[df["form"] == f]
                if len(d):
                    summary[f"SS_{f}"] = select(d, a.ref_recall).to_dict()
    (out / f"rerank_{a.tag}selected_{a.scorer}.json").write_text(
        json.dumps({"ref_recall": a.ref_recall, "threshold": 0.95 * a.ref_recall,
                    "selected": summary}, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
