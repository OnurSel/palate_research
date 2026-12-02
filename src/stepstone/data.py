"""B1 data pipeline for Food.com (proposal sections 7, 7.1 and 9).

Steps
  1. positives = rating >= 4
  2. 5-core filter, repeated until nothing more is removed
  3. per user, ordered by (date, recipe_id): last positive = test,
     the one before = validation, the rest = train
     (dates are day-level; ties are broken by recipe_id so the split is reproducible)
  4. one country-level cuisine label per recipe (single-label rule); labels with
     < 50 TRAIN recipes are merged into four regional groups
  5. new-cuisine flags: the held-out recipe has a label that is absent from the
     user's earlier history (validation: train; test: train + validation)
  6. item cold-start split: 10% of recipes are drawn with a fixed seed (used by E4)
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import labels as L

POSITIVE_MIN_RATING = 4
CORE = 5
COLD_ITEM_SHARE = 0.10
SEED = 2026


@dataclass
class Dataset:
    interactions: pd.DataFrame   # user_idx, item_idx, date, rating, split
    items: pd.DataFrame          # item_idx, recipe_id, text fields, labels, cold_item
    users: pd.DataFrame          # user_idx, user_id, n_train, new-cuisine flags
    small_labels: list[str]


def k_core(inter: pd.DataFrame, k: int = CORE) -> pd.DataFrame:
    """Drop users and items with < k interactions until the set is stable."""
    while True:
        before = len(inter)
        inter = inter[inter.groupby("user_id")["recipe_id"].transform("size") >= k]
        inter = inter[inter.groupby("recipe_id")["user_id"].transform("size") >= k]
        if len(inter) == before:
            return inter


def time_split(inter: pd.DataFrame) -> pd.DataFrame:
    """Per user: last = test, second to last = val, rest = train (tie-break: recipe_id)."""
    inter = inter.sort_values(["user_id", "date", "recipe_id"], kind="stable").copy()
    pos_from_end = inter.groupby("user_id").cumcount(ascending=False)
    inter["split"] = np.select([pos_from_end == 0, pos_from_end == 1], ["test", "val"], "train")
    return inter


def _new_cuisine(hist_labels: set, target_label) -> bool:
    return target_label is not None and target_label not in hist_labels


def build(recipes_path: str, inter_path: str) -> Dataset:
    raw = pd.read_csv(inter_path, usecols=["user_id", "recipe_id", "date", "rating"])
    inter = raw[raw["rating"] >= POSITIVE_MIN_RATING]
    inter = k_core(inter)
    inter = time_split(inter)

    rec = pd.read_csv(recipes_path)
    rec = rec[rec["id"].isin(inter["recipe_id"].unique())].copy()
    rec["tags"] = rec["tags"].map(ast.literal_eval)
    rec["country_label"] = rec["tags"].map(L.country_label)
    rec["n_country_tags"] = rec["tags"].map(lambda t: sum(x in L.COUNTRY for x in t))
    rec["region_tag"] = rec["tags"].map(L.has_region_tag)

    # merging decided on TRAIN recipes only
    country = dict(zip(rec["id"], rec["country_label"]))
    train_recipes = inter.loc[inter["split"] == "train", "recipe_id"].unique()
    small = L.small_labels(None if pd.isna(country[r]) else country[r] for r in train_recipes)
    rec["label"] = [L.merge_label(None if pd.isna(c) else c, small) for c in rec["country_label"]]

    # integer ids (sorted, so they are reproducible)
    rec = rec.sort_values("id").reset_index(drop=True)
    rec["item_idx"] = np.arange(len(rec))
    user_ids = np.sort(inter["user_id"].unique())
    uidx = pd.Series(np.arange(len(user_ids)), index=user_ids)
    iidx = pd.Series(rec["item_idx"].values, index=rec["id"].values)
    inter["user_idx"] = uidx.loc[inter["user_id"]].values
    inter["item_idx"] = iidx.loc[inter["recipe_id"]].values

    # item cold-start split (E4): fixed 10% of recipes
    rng = np.random.default_rng(SEED)
    n_cold = int(round(COLD_ITEM_SHARE * len(rec)))
    cold = np.zeros(len(rec), dtype=bool)
    cold[rng.choice(len(rec), size=n_cold, replace=False)] = True
    rec["cold_item"] = cold

    # new-cuisine flags per user
    # pandas stores missing labels as NaN; use real None so `is None` checks work
    label_of = [None if pd.isna(l) else l for l in rec["label"]]
    users = []
    for u, g in inter.groupby("user_idx", sort=True):
        items, splits = g["item_idx"].values, g["split"].values
        train = items[splits == "train"]
        v, t = items[splits == "val"][0], items[splits == "test"][0]
        hist_v = {label_of[i] for i in train}
        hist_t = hist_v | {label_of[v]}
        lv, lt = label_of[v], label_of[t]
        users.append((u, len(train), lv is not None, lt is not None,
                      _new_cuisine(hist_v, lv), _new_cuisine(hist_t, lt),
                      _new_cuisine(hist_v, lv) and lv != "american",
                      _new_cuisine(hist_t, lt) and lt != "american"))
    users = pd.DataFrame(users, columns=[
        "user_idx", "n_train", "val_labeled", "test_labeled",
        "val_new_cuisine", "test_new_cuisine",
        "val_new_cuisine_no_american", "test_new_cuisine_no_american"])
    users.insert(1, "user_id", user_ids[users["user_idx"].values])

    for col in ("ingredients", "steps"):
        rec[col] = rec[col].map(ast.literal_eval)
    items = rec[["item_idx", "id", "name", "description", "ingredients", "steps", "tags",
                 "minutes", "n_ingredients", "country_label", "n_country_tags",
                 "region_tag", "label", "cold_item"]].rename(columns={"id": "recipe_id"})
    inter = inter[["user_idx", "item_idx", "user_id", "recipe_id", "date", "rating", "split"]]
    return Dataset(inter.reset_index(drop=True), items, users, sorted(small))


def summary(ds: Dataset) -> dict:
    """Counts reported in the progress report (proposal table 7.1)."""
    it, us, ix = ds.items, ds.users, ds.interactions
    n = len(it)
    labeled = it["label"].notna()
    train_items = set(ix.loc[ix["split"] == "train", "item_idx"])
    tr_lab = it.loc[it["item_idx"].isin(train_items), "label"].dropna()
    return {
        "recipes": n,
        "users": len(us),
        "interactions": len(ix),
        "train": int((ix["split"] == "train").sum()),
        "val": int((ix["split"] == "val").sum()),
        "test": int((ix["split"] == "test").sum()),
        "density": len(ix) / (n * len(us)),
        "A_country_labels_found": len({t for ts in it["tags"] for t in ts if t in L.COUNTRY}),
        "B_no_tag": int(((it["n_country_tags"] == 0) & ~it["region_tag"]).sum()),
        "B_region_only": int(((it["n_country_tags"] == 0) & it["region_tag"]).sum()),
        "C_multi_country": int((it["n_country_tags"] > 1).sum()),
        "usable_label": int(labeled.sum()),
        "usable_label_share": float(labeled.mean()),
        "american_share_of_labeled": float((it["country_label"] == "american").sum() / labeled.sum()),
        "E_small_labels": len(ds.small_labels),
        "E_labels_after_merge": int(tr_lab.nunique()),
        "D_val_new_cuisine": int(us["val_new_cuisine"].sum()),
        "D_test_new_cuisine": int(us["test_new_cuisine"].sum()),
        "D_val_new_cuisine_no_american": int(us["val_new_cuisine_no_american"].sum()),
        "D_test_new_cuisine_no_american": int(us["test_new_cuisine_no_american"].sum()),
        "label_level": "country" if us["val_new_cuisine"].sum() >= L.GROUP_FLOOR else "region",
        "users_test_labeled": int(us["test_labeled"].sum()),
        "cold_items": int(it["cold_item"].sum()),
        "min_train_per_user": int(us["n_train"].min()),
    }
