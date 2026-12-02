"""B2 evaluation (proposal section 8).

Every method produces, per user, a ranked top-K list of item indices
(full ranking over the catalog; items the user saw in training are excluded).
Each user has exactly ONE held-out item (validation or test), so

  Recall@K = HR@K = 1[target in top-K]
  NDCG@K   = 1 / log2(rank + 1) if target is at 1-based rank <= K, else 0
             (the ideal DCG with one relevant item is 1)

Beyond accuracy (per user, then averaged):
  New-Cuisine Hit Rate@K  Recall@K restricted to the new-cuisine group
  cuisine coverage@K      number of distinct cuisine labels in the top-K list
                          (unlabeled dishes do not count, section 6)
  ILD@K                   mean pairwise (1 - cosine) of item vectors in the list
  novelty@K               mean self-information -log2(pop_i / n_users) of listed items
Catalog level:
  Gini@K                  Gini index of how often each catalog item is recommended
  global coverage@K       distinct labels over all lists
"""
from __future__ import annotations

import numpy as np

KS = (5, 10, 20)


def ranks_of_targets(topk: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """1-based rank of each user's target in its list, 0 if absent. topk: (U, K)."""
    hit = topk == targets[:, None]
    found = hit.any(axis=1)
    return np.where(found, hit.argmax(axis=1) + 1, 0)


def recall_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    return ((ranks > 0) & (ranks <= k)).astype(float)


def ndcg_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(len(ranks))
    ok = (ranks > 0) & (ranks <= k)
    out[ok] = 1.0 / np.log2(ranks[ok] + 1)
    return out


def cuisine_coverage(topk: np.ndarray, item_label: np.ndarray) -> np.ndarray:
    """item_label: int array, -1 = unlabeled."""
    labs = item_label[topk]
    return np.array([len(set(row[row >= 0].tolist())) for row in labs], dtype=float)


def ild(topk: np.ndarray, item_vec: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine distance inside each list (item_vec rows L2-normalized)."""
    v = item_vec[topk]                                 # (U, K, d)
    sim = np.einsum("ukd,ujd->ukj", v, v)
    k = topk.shape[1]
    off = sim.sum(axis=(1, 2)) - np.trace(sim, axis1=1, axis2=2)
    return 1.0 - off / (k * (k - 1))


def novelty(topk: np.ndarray, item_pop: np.ndarray, n_users: int) -> np.ndarray:
    p = np.clip(item_pop, 1, None) / n_users
    return (-np.log2(p))[topk].mean(axis=1)


def gini(counts: np.ndarray) -> float:
    """Gini index of exposure over the whole catalog (0 = equal, 1 = one item only)."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * x).sum() / (n * x.sum()))


def per_user_metrics(topk, targets, item_label, item_pop, n_users, new_cuisine_mask,
                     item_vec=None, ks=KS) -> dict[str, np.ndarray]:
    """All per-user metrics. new_cuisine metrics are NaN for users outside the group."""
    ranks = ranks_of_targets(topk, targets)
    out = {}
    for k in ks:
        tk = topk[:, :k]
        r = recall_at_k(ranks, k)
        out[f"Recall@{k}"] = r
        out[f"NDCG@{k}"] = ndcg_at_k(ranks, k)
        out[f"NewCuisineHR@{k}"] = np.where(new_cuisine_mask, r, np.nan)
        out[f"Coverage@{k}"] = cuisine_coverage(tk, item_label)
        out[f"Novelty@{k}"] = novelty(tk, item_pop, n_users)
        if item_vec is not None:
            out[f"ILD@{k}"] = ild(tk, item_vec)
    return out


def catalog_metrics(topk, item_label, n_items, ks=KS) -> dict[str, float]:
    out = {}
    for k in ks:
        tk = topk[:, :k]
        out[f"Gini@{k}"] = gini(np.bincount(tk.ravel(), minlength=n_items))
        labs = item_label[tk]
        out[f"GlobalCoverage@{k}"] = float(len(np.unique(labs[labs >= 0])))
    return out


def summarize(per_user: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.nanmean(v)) for k, v in per_user.items()}
