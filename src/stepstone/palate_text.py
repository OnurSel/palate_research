"""Dish text for the Palate case study (E5) with label words removed.

Proposal section 9 (E5): cuisine and category names are removed from the dish text
before embedding, so that neighbours sharing a cuisine are not decided in advance.
We are stricter than that: the dish's own origin country and city are removed too,
because they name the cuisine just as directly. The history text is not used (it
describes where the dish comes from). Words are removed with any suffix, so
"Türk" also removes "Türkiye", "Türk mutfağının" -> " mutfağının".
"""
from __future__ import annotations

import re

CATEGORY_WORDS = [
    "kahvaltı", "breakfast", "çorba", "soup", "meze", "mezze", "sokak", "street food",
    "street", "ana yemek", "main course", "main dish", "tatlı", "dessert", "içecek", "drink",
    "beverage",
]


def _pattern(terms):
    terms = sorted({t.strip() for t in terms if isinstance(t, str) and len(t.strip()) >= 3},
                   key=len, reverse=True)
    if not terms:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")\w*",
                      re.IGNORECASE)


def clean(text: str, label_terms) -> tuple[str, int]:
    """Remove label words; return (clean text, number of removals)."""
    if not isinstance(text, str):
        return "", 0
    pat = _pattern(list(label_terms) + CATEGORY_WORDS)
    out, n = pat.subn("", text)
    return re.sub(r"\s{2,}", " ", out).strip(), n


def dish_text(row) -> tuple[str, int]:
    terms = [row.get("cuisine"), row.get("cuisine_name_en"), row.get("origin_country"),
             row.get("origin_city")]
    parts, removed = [], 0
    for field in ("name", "name_tr", "description_en", "description"):
        t, n = clean(row.get(field), terms)
        if t and t not in parts:
            parts.append(t)
        removed += n
    return ". ".join(parts), removed
