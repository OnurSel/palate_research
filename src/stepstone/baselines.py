"""Non-learned baselines (B5): most-popular and Palate's current in-app heuristic."""
from __future__ import annotations

import numpy as np

from .evaluate import Split, topk_from_scores


class MostPopular:
    """Rank by number of training users (ties: lower item index)."""

    def fit(self, split: Split):
        self.score = split.item_pop.astype(np.float64)
        return self

    def recommend(self, users, k, split):
        s = np.broadcast_to(self.score, (len(users), split.n_items))
        return topk_from_scores(s, split.history[users], k)


# Food.com tag -> Palate DishCategory (the app's 7 meal types). Order = priority when a
# recipe carries several of them. Street food has no Food.com tag.
CATEGORY_TAGS = [
    ("icecek", {"beverages"}),
    ("tatli", {"desserts"}),
    ("corba", {"soups-stews"}),
    ("kahvalti", {"breakfast"}),
    ("meze", {"appetizers"}),
    ("ana", {"main-dish"}),
]


def palate_category(tags) -> int:
    for i, (_, ts) in enumerate(CATEGORY_TAGS):
        if ts.intersection(tags):
            return i
    return -1


class PalateHeuristic:
    """Port of lib/core/recommender.dart (Palate app, Nov 2026).

    score = 8 ln(1 + #tried in cuisine) + 4 ln(1 + #tried in category)
            + avgRating * ln(1 + ratingCount) * 0.6 + ln(1 + triedCount)
    then at most `same_cuisine_limit` dishes per cuisine (app default 3).
    Not portable to Food.com: wishlist (+60), favorite cuisines (+30), image bonus (+2).
    Community signals use TRAINING interactions only. Unlabeled recipes have no
    cuisine term and are not capped (section 6). No random jitter (deterministic).
    """

    def __init__(self, same_cuisine_limit: int = 3):
        self.limit = same_cuisine_limit

    def fit(self, split: Split):
        items = split.items
        self.cat = np.array([palate_category(set(t)) for t in items["tags"]])
        inter = split.inter
        cnt = np.bincount(inter["item_idx"], minlength=split.n_items)
        sums = np.bincount(inter["item_idx"], weights=inter["rating"], minlength=split.n_items)
        avg = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
        self.community = avg * np.log(cnt + 1) * 0.6 + np.log(cnt + 1)
        n_lab = max(split.label_id.max() + 1, 1)
        self.n_lab, self.n_cat = n_lab, len(CATEGORY_TAGS)
        return self

    def _scores(self, users, split):
        H = split.history[users]
        lab, cat = split.label_id, self.cat
        # per-user counts of tried dishes per cuisine / category (unlabeled ignored)
        L = np.zeros((self.n_lab, split.n_items)); m = lab >= 0
        L[lab[m], np.where(m)[0]] = 1
        C = np.zeros((self.n_cat, split.n_items)); m2 = cat >= 0
        C[cat[m2], np.where(m2)[0]] = 1
        cu = np.asarray(H @ L.T)                       # (B, n_lab)
        ca = np.asarray(H @ C.T)                       # (B, n_cat)
        s = np.tile(self.community, (len(users), 1))
        s[:, m] += 8 * np.log1p(cu[:, lab[m]])
        s[:, m2] += 4 * np.log1p(ca[:, cat[m2]])
        return s

    def recommend(self, users, k, split):
        s = self._scores(users, split)
        # like the app: walk the WHOLE ranked catalog until k dishes pass the cap
        r_, c_ = split.history[users].nonzero()
        s[r_, c_] = -np.inf
        cand = np.argsort(-s, axis=1, kind="stable")
        out = np.empty((len(users), k), dtype=np.int64)
        lab = split.label_id
        for r, row in enumerate(cand):
            used, picked = {}, []
            for i in row:
                c = lab[i]
                if c >= 0:
                    if used.get(c, 0) >= self.limit:
                        continue
                    used[c] = used.get(c, 0) + 1
                picked.append(i)
                if len(picked) == k:
                    break
            out[r] = picked
        return out
