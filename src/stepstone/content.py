"""Item content features for the proposed scorer (proposal section 6, "Encode").

x_i = [Sentence-BERT text vector (L2-normalized) | one-hot cuisine label | multi-hot course tags].
Unlabeled recipes get an all-zero cuisine part. Food.com has no category column, so the
"category" of the proposal is taken from Food.com's course tags (fixed list below).
"""
from __future__ import annotations

import numpy as np

from .evaluate import PROCESSED, Split

# Food.com course tags used as the dish category (fixed before any model was trained)
COURSE_TAGS = ("main-dish", "side-dishes", "desserts", "appetizers", "salads", "soups-stews",
               "breads", "beverages", "breakfast", "lunch", "snacks", "condiments-etc",
               "sandwiches", "cookies-and-brownies", "cakes")


def course_multi_hot(tags_per_item) -> np.ndarray:
    idx = {t: j for j, t in enumerate(COURSE_TAGS)}
    out = np.zeros((len(tags_per_item), len(COURSE_TAGS)), dtype=np.float32)
    for i, tags in enumerate(tags_per_item):
        for t in tags:
            j = idx.get(t)
            if j is not None:
                out[i, j] = 1.0
    return out


def cuisine_one_hot(label_id: np.ndarray, n_labels: int) -> np.ndarray:
    out = np.zeros((len(label_id), n_labels), dtype=np.float32)
    ok = label_id >= 0
    out[np.nonzero(ok)[0], label_id[ok]] = 1.0
    return out


def item_content(split: Split, use_text=True, use_meta=True) -> np.ndarray:
    """(I, d) content matrix in item_idx order. The flags serve the E2 ablation."""
    parts = []
    if use_text:
        parts.append(np.load(PROCESSED / "item_text_sbert.npy").astype(np.float32))
    if use_meta:
        items = split.items.sort_values("item_idx")
        parts.append(cuisine_one_hot(split.label_id, len(split.label_names)))
        parts.append(course_multi_hot(items["tags"]))
    if not parts:
        raise ValueError("no content part selected")
    return np.hstack(parts)
