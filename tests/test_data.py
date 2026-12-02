"""Unit tests for the B1 data pipeline on tiny hand-made inputs."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone import data as D, labels as L  # noqa: E402


def test_k_core_repeats_until_stable():
    # user 3 has 5 items, but item 'x' only reaches 5 users if user 9 stays;
    # user 9 has only 1 interaction -> removed -> 'x' drops to 4 -> removed -> user 3 drops to 4
    rows = [(u, r) for u in (1, 2, 4, 5, 6) for r in "abcde"]
    rows += [(3, r) for r in "abcdx"] + [(u, "x") for u in (1, 2, 4)] + [(9, "x")]
    df = pd.DataFrame(rows, columns=["user_id", "recipe_id"])
    out = D.k_core(df, k=5)
    assert set(out["user_id"]) == {1, 2, 4, 5, 6}
    assert set(out["recipe_id"]) == set("abcde")


def test_time_split_and_tie_break():
    df = pd.DataFrame({
        "user_id": [1] * 5,
        "recipe_id": [50, 10, 40, 30, 20],
        "date": ["2010-01-01", "2010-01-02", "2010-01-03", "2010-01-03", "2009-12-31"],
    })
    out = D.time_split(df).set_index("recipe_id")["split"]
    # last date 2010-01-03 holds 30 and 40 -> recipe_id breaks the tie: 40 = test, 30 = val
    assert out[40] == "test" and out[30] == "val"
    assert (out[[50, 10, 20]] == "train").all()
    # order of input rows does not matter
    out2 = D.time_split(df.iloc[::-1]).set_index("recipe_id")["split"]
    assert out.sort_index().equals(out2.sort_index())


def test_single_label_rule():
    assert L.country_label(["italian", "easy"]) == "italian"
    assert L.country_label(["italian", "french"]) is None      # several -> no label
    assert L.country_label(["european", "easy"]) is None       # region only -> no label
    assert L.has_region_tag(["european"]) and not L.has_region_tag(["easy"])


def test_merge_only_small_labels():
    small = L.small_labels(["italian"] * 60 + ["turkish"] * 3 + [None])
    assert small == {"turkish"}
    assert L.merge_label("turkish", small) == "middle-east-africa-other"
    assert L.merge_label("italian", small) == "italian"
    assert L.merge_label(None, small) is None
    with pytest.raises(KeyError):
        L.merge_label("american", {"american"})   # a small label must have a group


def test_new_cuisine_flag():
    assert D._new_cuisine({"italian"}, "thai")
    assert not D._new_cuisine({"italian"}, "italian")
    assert not D._new_cuisine({"italian"}, None)   # unlabeled target never counts
