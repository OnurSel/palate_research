import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone.palate_text import clean, dish_text  # noqa: E402


def test_removes_cuisine_with_suffixes_and_categories():
    t, n = clean("Türk mutfağının en sevilen tatlısı, Türkiye'de kahvaltıda yenir.", ["Türk"])
    assert "Türk" not in t and "tatlı" not in t.lower() and "kahvaltı" not in t.lower()
    assert n == 4


def test_case_insensitive_and_multiword():
    t, _ = clean("A classic of SAUDI ARABIA, popular in Riyadh street food stalls.",
                 ["Saudi Arabia", "Riyadh"])
    assert t == "A classic of , popular in stalls."


def test_does_not_cut_inside_other_words():
    # 'Peru' must not touch 'superb'; the term only matches at a word start
    t, n = clean("A superb dish.", ["Peru"])
    assert t == "A superb dish." and n == 0


def test_dish_text_joins_fields_and_skips_duplicates():
    row = {"name": "Kabsa", "name_tr": "Kabsa", "description_en": "Saudi rice with lamb.",
           "description": "Kuzu etli Suudi pilavı.", "cuisine": "Suudi",
           "cuisine_name_en": "Saudi", "origin_country": "Suudi Arabistan", "origin_city": "Riyad"}
    text, removed = dish_text(row)
    assert text == "Kabsa. rice with lamb.. Kuzu etli pilavı."
    assert removed == 2
