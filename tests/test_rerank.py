"""Re-rankers on a tiny hand-made catalog."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone.rerank import SteppingStone, FlatBonus, AdaptiveBonus, MMR, openness  # noqa: E402


class Stub:
    def __init__(self, s):
        self.s = np.asarray(s, float)

    def scores(self, users):
        return self.s[users]


class TinySplit:
    # items: 0 (seen, cuisine A), 1-3 cuisine A, 4 cuisine B, 5 unlabeled, 6 cuisine C
    label_id = np.array([0, 0, 0, 0, 1, -1, 2])
    n_items = 7
    history = sp.csr_matrix(np.array([[1, 0, 0, 0, 0, 0, 0]]))


SCORES = [[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 0.0]]


def test_scaling_novelty_and_cap():
    sp_ = SteppingStone(Stub(SCORES), lam=0.0, pool=6, m=2)
    cand, r, N, untried, _ = sp_.terms(np.array([0]), TinySplit)
    assert cand[0].tolist() == [1, 2, 3, 4, 5, 6]                  # seen item 0 excluded
    assert np.allclose(r[0], [1.0, 0.875, 0.75, 0.625, 0.5, 0.0])   # (s-0)/(8-0)
    # cuisine A tried once -> N = 1/2 ; B and C untried -> 1 ; unlabeled -> 0
    assert np.allclose(N[0], [0.5, 0.5, 0.5, 1, 0, 1])
    assert untried[0].tolist() == [False, False, False, True, False, True]
    # lam = 0: pure r̂ order with cap m=2 on cuisine A -> item 3 is skipped
    assert sp_.recommend(np.array([0]), 4, TinySplit)[0].tolist() == [1, 2, 4, 5]


def test_novelty_moves_untried_cuisine_up():
    out = SteppingStone(Stub(SCORES), lam=1.0, pool=6, m=2).recommend(np.array([0]), 3, TinySplit)
    # s: 1:1.5 2:1.375 3:1.25 4:1.625 5:0.5 6:1.0 -> 4, 1, 2 (3 is capped)
    assert out[0].tolist() == [4, 1, 2]


def test_flat_bonus():
    out = FlatBonus(Stub(SCORES), lam=0.6, pool=6, m=2).recommend(np.array([0]), 3, TinySplit)
    # s: 1:1 2:.875 3:.75 4:1.225 5:.5 6:.6 -> 4, 1, 2
    assert out[0].tolist() == [4, 1, 2]


def test_bridge_prefers_untried_dish_close_to_profile():
    vec = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [1, 0], [1, 0]], float)
    ss = SteppingStone(Stub(SCORES), lam=0.0, beta=1.0, pool=6, m=2, item_vec=vec)
    _, _, _, _, bridge = ss.terms(np.array([0]), TinySplit)
    # profile = item 0 = [1,0]; item 4 orthogonal -> (1+0)/2 ; item 6 identical -> 1
    assert np.allclose(bridge[0], [0, 0, 0, 0.5, 0, 1.0])


def test_mmr_penalizes_same_cuisine():
    out = MMR(Stub(SCORES), w=0.5, pool=6, m=2).recommend(np.array([0]), 3, TinySplit)
    # pick 1 (best); then same-cuisine items get -0.5 -> item 4 (0.3125) beats 2 (-0.0625)
    assert out[0].tolist()[:2] == [1, 4]


def test_bridge_minmax_spreads_values_over_untried():
    vec = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [1, 0], [0.6, 0.8]], float)
    ss = SteppingStone(Stub(SCORES), lam=0.0, beta=1.0, pool=6, m=2, item_vec=vec,
                       bridge_scale="minmax")
    _, _, _, _, bridge = ss.terms(np.array([0]), TinySplit)
    # untried: item 4 (cos 0) and item 6 (cos 0.6) -> scaled to 0 and 1; others 0
    assert np.allclose(bridge[0], [0, 0, 0, 0.0, 0, 1.0])


class TwoUsers:
    # user 0: A, A, A, A (never moves on); user 1: A, B, C, unlabeled; user 2: one labeled dish
    label_id = np.array([0, 0, 0, 0, 1, 2, -1])
    n_users, n_items = 3, 7
    history = sp.csr_matrix(np.array([[1, 1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 1, 1, 1],
                                      [1, 0, 0, 0, 0, 0, 0]]))
    inter = pd.DataFrame({"user_idx": [0, 0, 0, 0, 1, 1, 1, 1, 2],
                          "item_idx": [0, 1, 2, 3, 0, 4, 5, 6, 0],
                          "date": pd.to_datetime(["2010-01-01", "2010-01-02", "2010-01-03",
                                                  "2010-01-04"] * 2 + ["2010-01-01"])})


def test_openness_is_shrunk_share_of_new_cuisines_in_later_half():
    # user 0: 0 of 2 new; user 1: earlier [A], later [B, C] -> 2 of 2; mean share = 0.5
    o = openness(TwoUsers, weight=5)
    assert np.allclose(o, [2.5 / 7, 4.5 / 7, 0.5])


def test_adaptive_bonus_with_equal_openness_is_flat_bonus():
    class M(AdaptiveBonus):
        pass
    m = M(Stub(SCORES), lam=0.6, pool=6, m=2)
    m.g, m._g_for = np.array([1.0]), TinySplit
    b6 = FlatBonus(Stub(SCORES), lam=0.6, pool=6, m=2)
    assert (m.recommend(np.array([0]), 3, TinySplit)
            == b6.recommend(np.array([0]), 3, TinySplit)).all()
