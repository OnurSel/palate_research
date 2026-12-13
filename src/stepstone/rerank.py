"""Re-rankers on top of a trained scorer (proposal sections 4 and 6).

Common protocol: the scorer ranks the full catalog (seen items excluded); the
re-ranker reorders only its top `pool` (50/100/200). r̂ is min–max scaled to [0, 1]
per user over that pool. Unlabeled dishes get no novelty/bridge term, are not
counted in n and are not limited by the per-cuisine cap m.

  Stepping-stone (proposed):  s = r̂ + λ·N + β·1[n=0]·(1 + cos(e_i, ē_u)) / 2,
                              N = 1 / (1 + n_{u,c(i)}), cap m per cuisine
  B6 flat bonus:              s = r̂ + λ'·1[n=0], cap m
  B4 MMR (cuisines as topics):  greedy argmax (1-w)·r̂ − w·max_j sim(i, j),
                              sim = 1 in the same cuisine, else (1 + cos)/2; cap m
If the cap leaves fewer than K dishes in the pool, the list is filled with the
remaining pool dishes in score order (cap relaxed); this is counted and reported.
"""
from __future__ import annotations

import numpy as np

from .evaluate import Split, topk_from_scores


def _pool_and_scaled(scorer, users, split, pool):
    s = scorer.scores(users)
    cand = topk_from_scores(s, split.history[users], pool)          # (B, P) best first
    r = np.take_along_axis(s, cand, axis=1).astype(np.float64)
    lo, hi = r.min(1, keepdims=True), r.max(1, keepdims=True)
    r = (r - lo) / np.where(hi > lo, hi - lo, 1.0)
    return cand, r


def _cuisine_counts(users, split):
    """(B, n_labels) number of history dishes per cuisine."""
    n_lab = split.label_id.max() + 1
    H = split.history[users].tocoo()
    lab = split.label_id[H.col]
    ok = lab >= 0
    out = np.zeros((len(users), n_lab))
    np.add.at(out, (H.row[ok], lab[ok]), 1)
    return out


def _capped(cand, score, lab, k, m):
    out = np.empty((len(cand), k), dtype=np.int64)
    relaxed = 0
    for r in range(len(cand)):
        order = np.argsort(-score[r], kind="stable")
        used, picked, skipped = {}, [], []
        for j in order:
            i = cand[r, j]
            c = lab[i]
            if c >= 0 and used.get(c, 0) >= m:
                skipped.append(i)
                continue
            if c >= 0:
                used[c] = used.get(c, 0) + 1
            picked.append(i)
            if len(picked) == k:
                break
        if len(picked) < k:
            relaxed += 1
            picked += skipped[:k - len(picked)]
        out[r] = picked
    return out, relaxed


class SteppingStone:
    def __init__(self, scorer, lam=0.3, beta=0.0, pool=100, m=2, item_vec=None,
                 bridge_scale="affine"):
        self.scorer, self.lam, self.beta, self.pool, self.m = scorer, lam, beta, pool, m
        # "affine": (1 + cos) / 2 as in the proposal; "minmax": cos min-max scaled to [0, 1]
        # per user over the untried-cuisine candidates in the pool (exploratory variant,
        # added 2026-12-02 after the affine bridge was found to be nearly constant)
        self.bridge_scale = bridge_scale
        self.vec = item_vec            # (I, d) L2-normalized, needed when beta > 0
        self.relaxed = 0
        if beta > 0 and item_vec is None:
            raise ValueError("bridge term needs item vectors")

    def terms(self, users, split):
        cand, r = _pool_and_scaled(self.scorer, users, split, self.pool)
        lab = split.label_id[cand]                                   # (B, P)
        n = np.take_along_axis(_cuisine_counts(users, split), np.maximum(lab, 0), axis=1)
        labeled = lab >= 0
        N = np.where(labeled, 1.0 / (1.0 + n), 0.0)
        untried = labeled & (n == 0)
        bridge = np.zeros_like(r)
        if self.vec is not None:
            H = split.history[users]
            prof = np.asarray(H @ self.vec) / np.maximum(H.sum(1), 1)   # mean liked vector
            prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
            cos = np.einsum("bpd,bd->bp", self.vec[cand], prof)
            if self.bridge_scale == "minmax":
                c = np.where(untried, cos, np.nan)
                lo, hi = np.nanmin(np.where(untried.any(1, keepdims=True), c, 0), 1, keepdims=True),                     np.nanmax(np.where(untried.any(1, keepdims=True), c, 0), 1, keepdims=True)
                sc = (cos - lo) / np.where(hi > lo, hi - lo, 1.0)
                bridge = np.where(untried, sc, 0.0)
            else:
                bridge = np.where(untried, (1 + cos) / 2, 0.0)
        return cand, r, N, untried, bridge

    def recommend(self, users, k, split):
        cand, r, N, _, bridge = self.terms(users, split)
        s = r + self.lam * N + self.beta * bridge
        out, rel = _capped(cand, s, split.label_id, k, self.m)
        self.relaxed += rel
        return out


class FlatBonus(SteppingStone):
    """B6: r̂ + λ'·1[no dish tried from the cuisine], cap m."""

    def recommend(self, users, k, split):
        cand, r, _, untried, _ = self.terms(users, split)
        out, rel = _capped(cand, r + self.lam * untried, split.label_id, k, self.m)
        self.relaxed += rel
        return out


def openness(split, weight: float = 5.0) -> np.ndarray:
    """(U,) how often a user recently moved to cuisines they had not tried before.

    Labeled dishes of the history are ordered by date (item index breaks ties); the value is
    the share of the later half whose cuisine is absent from the earlier half, shrunk to the
    mean over users with `weight` pseudo-dishes. Users with < 2 labeled dishes get the mean.
    Uses the history only, never the held-out item.
    """
    d = split.inter.sort_values(["user_idx", "date", "item_idx"])
    lab = split.label_id[d["item_idx"].values]
    u, lab = d["user_idx"].values[lab >= 0], lab[lab >= 0]
    x, n = np.zeros(split.n_users), np.zeros(split.n_users)
    start = np.searchsorted(u, np.arange(split.n_users + 1))
    for k in range(split.n_users):
        c = lab[start[k]:start[k + 1]]
        if len(c) >= 2:
            h = len(c) // 2
            x[k], n[k] = (~np.isin(c[h:], c[:h])).sum(), len(c) - h
    ok = n > 0
    mean = (x[ok] / n[ok]).mean() if ok.any() else 0.0
    return (x + weight * mean) / (n + weight)


class AdaptiveBonus(SteppingStone):
    """A1 (added 13 Dec 2026, post hoc): B6 whose bonus is scaled by the user's openness,
    s = r̂ + λ'·g_u·1[cuisine untried], g_u = o_u / mean(o). With g_u = 1 this is B6."""

    def recommend(self, users, k, split):
        if getattr(self, "_g_for", None) is not split:
            o = openness(split)
            self.g, self._g_for = o / o.mean(), split
        cand, r, _, untried, _ = self.terms(users, split)
        out, rel = _capped(cand, r + self.lam * self.g[users][:, None] * untried,
                           split.label_id, k, self.m)
        self.relaxed += rel
        return out


class MMR:
    """B4: Carbonell & Goldstein (1998) with cuisines as topics, cap m."""

    def __init__(self, scorer, w=0.3, pool=100, m=2, item_vec=None):
        self.scorer, self.w, self.pool, self.m, self.vec = scorer, w, pool, m, item_vec
        self.relaxed = 0

    def recommend(self, users, k, split):
        cand, r = _pool_and_scaled(self.scorer, users, split, self.pool)
        lab_all = split.label_id
        out = np.empty((len(users), k), dtype=np.int64)
        for b in range(len(users)):
            c, rel, lab = cand[b], r[b], lab_all[cand[b]]
            v = self.vec[c] if self.vec is not None else None
            chosen = []
            used = np.zeros(split.label_id.max() + 2)        # last slot = unlabeled, never capped
            lab_i = np.where(lab >= 0, lab, len(used) - 1)
            maxsim = np.zeros(len(c))
            avail = np.ones(len(c), dtype=bool)
            while len(chosen) < k:
                ok = avail & ((lab < 0) | (used[lab_i] < self.m))
                if not ok.any():
                    ok = avail                          # cap relaxed
                    self.relaxed += 1
                score = (1 - self.w) * rel - self.w * maxsim
                score[~ok] = -np.inf
                j = int(np.argmax(score))
                chosen.append(j)
                avail[j] = False
                used[lab_i[j]] += 1
                # column j of the similarity matrix, computed only for chosen items
                col = (1 + v @ v[j]) / 2 if v is not None else np.zeros(len(c))
                if lab[j] >= 0:
                    col = np.where(lab == lab[j], 1.0, col)
                maxsim = np.maximum(maxsim, col)
            out[b] = c[chosen]
        return out
