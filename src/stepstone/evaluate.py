"""Evaluation harness shared by every method (proposal section 9: same splits, same code).

Phase "val": history = train, target = validation item.
Phase "test": history = train + validation, target = test item. Guarded: the test
split is evaluated once, at the very end, with frozen configurations.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import metrics as M

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RUNS = ROOT / "outputs" / "runs"


@dataclass
class Split:
    phase: str
    n_users: int
    n_items: int
    history: sp.csr_matrix      # (U, I) binary, items the model may learn from / must exclude
    targets: np.ndarray         # (U,) held-out item per user
    new_cuisine: np.ndarray     # (U,) bool
    new_cuisine_no_us: np.ndarray
    label_id: np.ndarray        # (I,) int, -1 = unlabeled
    label_names: list[str]
    item_pop: np.ndarray        # (I,) training popularity (number of users)
    items: pd.DataFrame
    inter: pd.DataFrame         # history interactions (user_idx, item_idx, date, rating)


def load_split(phase: str = "val", allow_test: bool = False) -> Split:
    if phase == "test" and not allow_test:
        raise RuntimeError("test split is opened once, at the end (proposal section 9)")
    inter = pd.read_parquet(PROCESSED / "interactions.parquet")
    items = pd.read_parquet(PROCESSED / "items.parquet")
    users = pd.read_parquet(PROCESSED / "users.parquet")
    U, I = len(users), len(items)
    hist_splits = ["train"] if phase == "val" else ["train", "val"]
    h = inter[inter["split"].isin(hist_splits)]
    t = inter[inter["split"] == phase].sort_values("user_idx")
    assert len(t) == U and (t["user_idx"].values == np.arange(U)).all()
    history = sp.csr_matrix((np.ones(len(h), dtype=np.float32),
                             (h["user_idx"].values, h["item_idx"].values)), shape=(U, I))
    names = sorted(items["label"].dropna().unique())
    lid = {n: i for i, n in enumerate(names)}
    label_id = np.array([lid.get(l, -1) if isinstance(l, str) else -1 for l in items["label"]])
    return Split(phase, U, I, history, t["item_idx"].values,
                 users[f"{phase}_new_cuisine"].values,
                 users[f"{phase}_new_cuisine_no_american"].values,
                 label_id, names, np.asarray(history.sum(axis=0)).ravel(), items,
                 h[["user_idx", "item_idx", "date", "rating"]])


def same_day_users(phase: str) -> np.ndarray:
    """(U,) bool: users whose held-out item has the same date as the item before it.

    Dates are day-level, so for these users the order of the two items is not a true time
    order (sensitivity check of feedback item 9). Validation: the validation item shares its
    date with the latest training item (2,241 users). Test: the test item shares its date
    with the validation item (1,665 users).
    """
    d = pd.read_parquet(PROCESSED / "interactions.parquet")
    v = d[d["split"] == "val"].set_index("user_idx")["date"].sort_index()
    if phase == "test":
        t = d[d["split"] == "test"].set_index("user_idx")["date"].sort_index()
        return (t == v).values
    last = d[d["split"] == "train"].groupby("user_idx")["date"].max().sort_index()
    return (v == last).values


def topk_from_scores(scores: np.ndarray, exclude: sp.csr_matrix, k: int) -> np.ndarray:
    """Full ranking: exclude seen items, return the k best item indices per row."""
    scores = scores.astype(np.float64, copy=True)
    r, c = exclude.nonzero()
    scores[r, c] = -np.inf
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def recommend_all(model, split: Split, k: int, batch: int = 512) -> np.ndarray:
    out = np.empty((split.n_users, k), dtype=np.int64)
    for s in range(0, split.n_users, batch):
        users = np.arange(s, min(s + batch, split.n_users))
        out[users] = model.recommend(users, k, split)
    return out


def evaluate(model, split: Split, name: str, k_max: int = 20, item_vec=None,
             save: bool = True) -> dict:
    t0 = time.time()
    topk = recommend_all(model, split, k_max)
    assert topk.shape == (split.n_users, k_max)
    # no seen item may be recommended
    rows = np.repeat(np.arange(split.n_users), k_max)
    seen = np.asarray(split.history[rows, topk.ravel()]).ravel()
    assert not seen.any(), "a training item was recommended"
    assert all(len(set(r)) == k_max for r in topk), "duplicate item in a list"
    pu = M.per_user_metrics(topk, split.targets, split.label_id, split.item_pop,
                            split.n_users, split.new_cuisine, item_vec)
    for k in M.KS:
        pu[f"NewCuisineHR_noUS@{k}"] = np.where(split.new_cuisine_no_us,
                                                pu[f"Recall@{k}"], np.nan)
    res = {"method": name, "phase": split.phase, **M.summarize(pu),
           **M.catalog_metrics(topk, split.label_id, split.n_items),
           "seconds": round(time.time() - t0, 1)}
    if save:
        d = RUNS / split.phase
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{name}.npz", topk=topk, **{k: v for k, v in pu.items()})
        (d / f"{name}.json").write_text(json.dumps(res, indent=2))
    return res
