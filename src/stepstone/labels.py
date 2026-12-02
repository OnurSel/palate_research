"""Cuisine labels for Food.com recipes (proposal section 7.1).

The tag sets and the merge map are copied unchanged from count_cuisines.py, the
script whose counts appear in the revised proposal. They are fixed before any
model is trained and must not be edited after results are seen.
"""
from __future__ import annotations

import collections
from typing import Iterable

COUNTRY = frozenset({  # country-level cuisine tags (specific)
    "italian", "mexican", "greek", "thai", "indian", "chinese", "french",
    "spanish", "japanese", "korean", "turkish", "moroccan", "german", "irish",
    "english", "scottish", "swedish", "polish", "russian", "vietnamese",
    "lebanese", "egyptian", "cuban", "brazilian", "argentine", "peruvian",
    "portuguese", "hungarian", "czech", "danish", "norwegian", "finnish",
    "dutch", "belgian", "swiss", "austrian", "indonesian", "malaysian",
    "filipino", "pakistani", "iranian", "israeli", "ethiopian", "nigerian",
    "south-african", "australian", "new-zealand", "hawaiian", "canadian",
    "puerto-rican", "chilean", "colombian", "american", "iranian-persian",
    "saudi-arabian", "welsh", "polynesian",
})
REGION = frozenset({  # region-level tags (less specific)
    "asian", "european", "north-american", "south-american", "middle-eastern",
    "african", "scandinavian", "caribbean", "mediterranean", "southwestern-united-states",
    "south-west-pacific", "central-american", "eastern-european", "oceanian",
})
MIN_TRAIN_RECIPES = 50   # labels with fewer training recipes are merged
GROUP_FLOOR = 1000       # below this new-cuisine validation group size -> region level

_GROUPS = {
    "latin-america-other": ["argentine", "brazilian", "chilean", "colombian", "cuban",
                            "peruvian", "puerto-rican"],
    "europe-other": ["austrian", "belgian", "czech", "danish", "dutch", "finnish",
                     "hungarian", "norwegian", "portuguese", "russian", "swiss", "welsh"],
    "middle-east-africa-other": ["egyptian", "ethiopian", "iranian-persian", "lebanese",
                                 "nigerian", "saudi-arabian", "south-african", "turkish",
                                 "iranian", "israeli", "moroccan"],
    "asia-pacific-other": ["filipino", "hawaiian", "indonesian", "malaysian", "pakistani",
                           "polynesian", "vietnamese", "new-zealand"],
}
MERGE = {m: g for g, ms in _GROUPS.items() for m in ms}


def country_label(tags: Iterable[str]) -> str | None:
    """Single-label rule: exactly one country-level tag -> that tag, else None."""
    found = [t for t in tags if t in COUNTRY]
    return found[0] if len(found) == 1 else None


def has_region_tag(tags: Iterable[str]) -> bool:
    return any(t in REGION for t in tags)


def small_labels(train_labels: Iterable[str | None]) -> set[str]:
    """Labels with fewer than MIN_TRAIN_RECIPES distinct training recipes."""
    size = collections.Counter(l for l in train_labels if l)
    return {k for k, v in size.items() if v < MIN_TRAIN_RECIPES}


def merge_label(label: str | None, small: set[str]) -> str | None:
    """Merge ONLY small labels into their regional group; others stay as they are."""
    if label is None:
        return None
    if label in small:
        if label not in MERGE:
            raise KeyError(f"small label {label!r} has no regional group in MERGE")
        return MERGE[label]
    return label
