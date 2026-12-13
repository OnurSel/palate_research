"""Why does the bridge term add little? Validation diagnostics (ROUND2_PROTOCOL section 7.1).

Users: those whose validation item has a cuisine they have not tried (the New-Cuisine group).
D1 AUC of the true item against untried-cuisine items (all; popularity within x0.8-1.25).
D2 conditional logit on choice sets: likelihood-ratio test for adding the bridge to the scorer.
D3 share of true items inside the scorer's top 50/100/200.
D4 proposed minus B6 / beta = 0 by subgroup (descriptive).
D5 smallest detectable difference (80% power, two-sided alpha = 0.05, normal approximation).
AUCs are computed per seed and averaged over seeds 0-4 per user. Writes outputs/tables/diagnose_bridge.{md,json}.
Usage: python scripts/diagnose_bridge.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from stepstone import stats as S  # noqa: E402
from stepstone.evaluate import load_split  # noqa: E402
from tune_rerank import EmbScorer, unit  # noqa: E402

SEEDS = range(5)
split = load_split("val")
sbert = unit(np.load(ROOT / "data" / "processed" / "item_text_sbert.npy").astype(np.float32))
lab, pop = split.label_id, split.item_pop.astype(float)
H = split.history.tocsr()
users = np.nonzero(split.new_cuisine)[0]
sc = {k: [EmbScorer(ROOT / "outputs" / "models" / f"SEED_{k}_s{s}.npz") for s in SEEDS]
      for k in ("lightgcn", "content")}
cvec = [unit(m.content) for m in sc["content"]]
rng = np.random.default_rng(2026)


def mean_prof(vec, h):
    p = vec[h].mean(0)
    return vec @ (p / max(np.linalg.norm(p), 1e-12))


def auc(x, i, neg):
    return float((x[neg] < x[i]).mean() + 0.5 * (x[neg] == x[i]).mean())


names = ["bridge: mean profile, SBERT", "bridge: mean profile, fused", "closest liked dish, SBERT",
         "LightGCN score", "content scorer score", "popularity"]
A = {n: np.full((2, len(users)), np.nan) for n in names}
pools = {k: np.zeros((len(users), 3)) for k in sc}
sets = {s: [] for s in SEEDS}      # choice sets inside the content scorer's top 200
for r, u in enumerate(users):
    h, i = H[u].indices, split.targets[u]
    tried = np.unique(lab[h][lab[h] >= 0])
    cand = np.nonzero((lab >= 0) & ~np.isin(lab, tried))[0]
    neg = cand[cand != i]
    m = neg[(pop[neg] >= 0.8 * pop[i]) & (pop[neg] <= 1.25 * pop[i])]
    one = {names[0]: [mean_prof(sbert, h)], names[1]: [mean_prof(v, h) for v in cvec],
           names[2]: [(sbert @ sbert[h].T).max(1)],
           names[3]: [x.I @ x.U[u] for x in sc["lightgcn"]],
           names[4]: [x.I @ x.U[u] for x in sc["content"]], names[5]: [pop]}
    for n, xs in one.items():
        A[n][0, r] = np.mean([auc(x, i, neg) for x in xs])
        if len(m) >= 10:
            A[n][1, r] = np.mean([auc(x, i, m) for x in xs])
    for k, nm in (("lightgcn", names[3]), ("content", names[4])):
        for s in SEEDS:
            x = one[nm][s].astype(float).copy()
            x[h] = -np.inf
            rank = int((x > x[i]).sum())
            pools[k][r] += np.array([rank < p for p in (50, 100, 200)]) / len(SEEDS)
            if k == "content" and rank < 200:
                top = np.argpartition(-x, 200)[:200]
                top = np.union1d(top[(lab[top] >= 0) & ~np.isin(lab[top], tried)], [i])
                if len(top) > 1:
                    z = np.c_[x[top], one[names[1]][s][top], one[names[0]][0][top]]
                    sets[s].append((z, int(np.nonzero(top == i)[0][0])))


def clogit(data, cols):
    sd = np.concatenate([z[:, cols] - z[:, cols].mean(0) for z, _ in data]).std(0)

    def nll(b):
        f, g = 0.0, np.zeros(len(cols))
        for z, y in data:
            x = (z[:, cols] - z[:, cols].mean(0)) / sd
            e = x @ b
            lz = logsumexp(e)
            f += lz - e[y]
            g += np.exp(e - lz) @ x - x[y]
        return f, g
    o = minimize(nll, np.zeros(len(cols)), jac=True, method="L-BFGS-B")
    return o.x, o.fun


L = ["# Why does the bridge term add little?", "",
     f"Validation, {len(users)} users whose held-out item is in an untried cuisine. Seeds 0-4. "
     "Protocol section 7.1.", "", "## D1 Signal: AUC of the true item (0.5 = no information)", "",
     "| Signal | vs all untried-cuisine items | vs items of similar popularity |", "|---|---|---|"]
J = {"n": len(users), "auc": {}}
for n in names:
    c = [S.bootstrap_ci(A[n][j]) for j in (0, 1)]
    J["auc"][n] = c
    L.append(f"| {n} | " + " | ".join(f"{a:.3f} [{b:.3f}, {d:.3f}]" for a, b, d in c) + " |")
L += ["", f"Similar popularity: {int((~np.isnan(A[names[0]][1])).sum())} users with at least 10 such items.",
      "", "## D2 Does the bridge add to the scorer? (conditional logit, content scorer's top 200)", "",
      "| Seed | Choice sets | coef. scorer | coef. bridge (fused) | LR test p | coef. bridge (SBERT) | LR test p |",
      "|---|---|---|---|---|---|---|"]
J["logit"] = []
for s in SEEDS:
    _, f0 = clogit(sets[s], [0])
    b1, f1 = clogit(sets[s], [0, 1])
    b2, f2 = clogit(sets[s], [0, 2])
    p1, p2 = st.chi2.sf(2 * (f0 - f1), 1), st.chi2.sf(2 * (f0 - f2), 1)
    J["logit"].append([s, len(sets[s]), *b1, p1, *b2, p2])
    L.append(f"| {s} | {len(sets[s])} | {b1[0]:.3f} | {b1[1]:+.3f} | {p1:.3g} | {b2[1]:+.3f} | {p2:.3g} |")
L += ["", "Coefficients are per standard deviation within a choice set.", "",
      "## D3 Ceiling: true item inside the scorer's pool", "",
      "| Scorer | top 50 | top 100 | top 200 |", "|---|---|---|---|"]
J["pool"] = {k: v.mean(0).tolist() for k, v in pools.items()}
for k, v in pools.items():
    L.append(f"| {k} | " + " | ".join(f"{100 * x:.1f}%" for x in v.mean(0)) + " |")

val = ROOT / "outputs" / "runs" / "val"
g = {k: np.load(val / f"FINAL_{n}.npz")["NewCuisineHR@10"][users] for k, n in
     (("P", "Proposed"), ("B6", "B6_flat_bonus"), ("b0", "E2_β_=_0_(novelty_only)"))}
nh = np.asarray(H[users].sum(1)).ravel()
nc = np.array([len(np.unique(lab[H[u].indices][lab[H[u].indices] >= 0])) for u in users])
L += ["", "## D4 Subgroups (descriptive)", "",
      "| Group | Users | Proposed | minus B6 [95% CI] | minus β = 0 [95% CI] |", "|---|---|---|---|---|"]
J["groups"] = []
for title, x in (("history length", nh), ("cuisines tried", nc)):
    q = np.unique(np.quantile(x, [0, 1 / 3, 2 / 3, 1]))
    for j in range(len(q) - 1):
        k = (x >= q[j]) & ((x < q[j + 1]) if j < len(q) - 2 else (x <= q[j + 1]))
        hi = int(q[j + 1]) if j == len(q) - 2 else int(np.ceil(q[j + 1])) - 1
        a, b = S.paired_diff_ci(g["P"][k], g["B6"][k]), S.paired_diff_ci(g["P"][k], g["b0"][k])
        nm = f"{title} {int(np.ceil(q[j]))}-{hi}"
        J["groups"].append([nm, int(k.sum()), g["P"][k].mean(), a, b])
        L.append(f"| {nm} | {int(k.sum())} | {g['P'][k].mean():.4f} | {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}]"
                 f" | {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] |")
L += ["", "## D5 Power", "", "| Comparison | Observed | Smallest detectable difference | Relative to B6 |",
      "|---|---|---|---|"]
J["power"] = {}
for nm, k in (("Proposed − B6", "B6"), ("Proposed − (β = 0)", "b0")):
    d = g["P"] - g[k]
    mde = (st.norm.ppf(0.975) + st.norm.ppf(0.8)) * d.std(ddof=1) / np.sqrt(len(d))
    J["power"][nm] = [d.mean(), mde]
    L.append(f"| {nm} | {d.mean():+.4f} | ±{mde:.4f} | {100 * mde / g['B6'].mean():.0f}% |")
out = ROOT / "outputs" / "tables"
(out / "diagnose_bridge.md").write_text("\n".join(L) + "\n", encoding="utf-8")
(out / "diagnose_bridge.json").write_text(json.dumps(J, indent=1, default=float))
print("\n".join(L))
