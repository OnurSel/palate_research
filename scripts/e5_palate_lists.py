"""E5, second part: stepping-stone lists on the Palate catalog for sample profiles.

Palate has too few interactions to train a scorer, so (proposal section 6) r̂ falls back to
content similarity: the cosine between a dish and the mean liked vector, min-max scaled over
the candidate pool (top 100 by r̂). Vectors are the label-free text + image vectors of part 1.
Three top-10 lists per profile, all with the cap m = 2:
  similarity only (λ = β = 0), B6 flat bonus (λ′), stepping-stone (λ, β, min-max bridge).
Each recommended dish is explained by its nearest liked dish ("because you liked X").
The six profiles were written before any list was produced.

Usage: python scripts/e5_palate_lists.py [--lam 0.1 --beta 0.25 --flat 0.1]
Output: outputs/tables/e5_lists.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "palate"
PROFILES = {
    "P1 Turkish kebab and street food": [1, 6, 74, 245, 4, 78],
    "P2 Italian pasta and French desserts": [14, 266, 586, 15, 37, 40],
    "P3 Japanese noodles and sushi": [7, 582, 792, 1066, 8, 584],
    "P4 Mexican street food": [18, 607, 1155, 19, 1156, 605],
    "P5 North Indian curries": [22, 187, 598, 708, 23, 805],
    "P6 Desserts from five cuisines": [78, 15, 40, 11, 712, 27],
}
POOL, K, M = 100, 10, 2

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--beta", type=float, default=0.25)
ap.add_argument("--flat", type=float, default=0.1)
a = ap.parse_args()

cat = pd.read_parquet(D / "catalog.parquet").sort_values("id").reset_index(drop=True)
t, im = np.load(D / "vec_text.npy"), np.load(D / "vec_image.npy")
v = np.hstack([t, im])
v /= np.linalg.norm(v, axis=1, keepdims=True)
pos = {d: i for i, d in enumerate(cat["id"])}
cuis = cat["cuisine_name_en"].values
name = cat["name"].values


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def capped(order, k=K, m=M):
    used, out = {}, []
    for i in order:
        if used.get(cuis[i], 0) < m:
            used[cuis[i]] = used.get(cuis[i], 0) + 1
            out.append(i)
            if len(out) == k:
                break
    return out


lines = [f"E5 part 2: top-{K} lists on the Palate catalog ({len(cat)} dishes), pool {POOL}, "
         f"cap m = {M}. Stepping-stone: λ = {a.lam}, β = {a.beta} (min-max bridge); "
         f"B6: λ′ = {a.flat}. r̂ = content similarity to the liked dishes "
         "(label-free text + image vectors). Bold = dish from an untried cuisine.", ""]
summary = []
for pname, ids in PROFILES.items():
    liked = np.array([pos[i] for i in ids])
    prof = v[liked].mean(0)
    prof /= np.linalg.norm(prof)
    sim = v @ prof
    sim[liked] = -np.inf
    cand = np.argsort(-sim)[:POOL]
    r = minmax(sim[cand])
    tried = set(cuis[liked])
    untried = np.array([cuis[i] not in tried for i in cand])
    br = np.where(untried, minmax(np.where(untried, sim[cand], sim[cand][untried].min()))
                  if untried.any() else 0, 0.0)
    N = np.where(untried, 1.0, 1.0 / (1 + np.array([sum(cuis[liked] == cuis[i]) for i in cand])))
    lists = {
        "similarity only": capped(cand[np.argsort(-r, kind="stable")]),
        "B6 flat bonus": capped(cand[np.argsort(-(r + a.flat * untried), kind="stable")]),
        "stepping-stone": capped(cand[np.argsort(-(r + a.lam * N + a.beta * br), kind="stable")]),
    }
    lines += [f"### {pname}", "", "Liked: " + ", ".join(f"{name[i]} ({cuis[i]})" for i in liked), ""]
    lines += ["| # | " + " | ".join(lists) + " |", "|---|" + "---|" * len(lists)]
    for j in range(K):
        cells = []
        for meth, lst in lists.items():
            i = lst[j]
            because = name[liked[np.argmax(v[liked] @ v[i])]]
            txt = f"{name[i]} ({cuis[i]}) ← {because}"
            cells.append(f"**{txt}**" if cuis[i] not in tried else txt)
        lines.append(f"| {j + 1} | " + " | ".join(cells) + " |")
    row = {"profile": pname}
    for meth, lst in lists.items():
        new = [i for i in lst if cuis[i] not in tried]
        row[f"{meth}: untried-cuisine dishes"] = len(new)
        row[f"{meth}: cuisines"] = len(set(cuis[lst]))
    summary.append(row)
    lines.append("")

s = pd.DataFrame(summary)
lines += ["### Summary (dishes from untried cuisines / distinct cuisines in the top 10)", "",
          "| " + " | ".join(s.columns) + " |", "|---" * len(s.columns) + "|"]
lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in s.itertuples(index=False)]
(ROOT / "outputs" / "tables" / "e5_lists.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
