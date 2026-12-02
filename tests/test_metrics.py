"""B2: metrics and statistics checked against values computed by hand."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone import metrics as M, stats as S  # noqa: E402

# 3 users, lists of length 4; targets at rank 1, rank 3, absent
TOPK = np.array([[7, 1, 2, 3],
                 [4, 5, 9, 6],
                 [0, 1, 2, 3]])
TARGETS = np.array([7, 9, 8])


def test_ranks_recall_ndcg():
    r = M.ranks_of_targets(TOPK, TARGETS)
    assert r.tolist() == [1, 3, 0]
    assert M.recall_at_k(r, 2).tolist() == [1, 0, 0]
    assert M.recall_at_k(r, 4).tolist() == [1, 1, 0]
    n = M.ndcg_at_k(r, 4)
    assert n[0] == pytest.approx(1.0)
    assert n[1] == pytest.approx(1 / np.log2(4))   # rank 3 -> 0.5
    assert n[2] == 0.0
    assert M.ndcg_at_k(r, 2)[1] == 0.0              # rank 3 is outside K=2


def test_coverage_ignores_unlabeled():
    lab = np.array([0, 0, 1, -1, 2, 2, 3, 1, -1, 5])   # item -> cuisine id, -1 none
    cov = M.cuisine_coverage(TOPK, lab)
    # user0 items 7,1,2,3 -> {1,0,1,-1} -> {0,1} = 2 ; user1 4,5,9,6 -> {2,2,5,3} = 3
    assert cov.tolist() == [2, 3, 2]


def test_ild_two_orthogonal_and_identical():
    v = np.array([[1.0, 0], [0, 1.0], [1.0, 0]])
    assert M.ild(np.array([[0, 1]]), v)[0] == pytest.approx(1.0)   # orthogonal
    assert M.ild(np.array([[0, 2]]), v)[0] == pytest.approx(0.0)   # identical
    # three items: pairs (0,1)=1, (0,2)=0, (1,2)=1 -> mean distance 2/3
    assert M.ild(np.array([[0, 1, 2]]), v)[0] == pytest.approx(2 / 3)


def test_novelty():
    pop = np.array([8, 4, 2, 1])
    # n_users = 8: -log2(8/8)=0, -log2(4/8)=1, -log2(2/8)=2, -log2(1/8)=3
    assert M.novelty(np.array([[0, 3], [1, 2]]), pop, 8).tolist() == [1.5, 1.5]


def test_gini():
    assert M.gini(np.array([5, 5, 5, 5])) == pytest.approx(0.0)
    # all exposure on one of n items -> (n-1)/n
    assert M.gini(np.array([0, 0, 0, 12])) == pytest.approx(0.75)
    # [1,2,3,4]: sum (2i-n-1)x = -3*1-1*2+1*3+3*4 = 10 ; / (4*10) = 0.25
    assert M.gini(np.array([3, 1, 4, 2])) == pytest.approx(0.25)


def test_new_cuisine_hr_only_in_group():
    lab = np.zeros(10, dtype=int)
    pu = M.per_user_metrics(TOPK, TARGETS, lab, np.ones(10), 3,
                            new_cuisine_mask=np.array([False, True, True]), ks=(4,))
    s = M.summarize(pu)
    assert s["Recall@4"] == pytest.approx(2 / 3)
    assert s["NewCuisineHR@4"] == pytest.approx(0.5)   # users 1 (hit) and 2 (miss)


def test_bootstrap_ci_contains_mean_and_shrinks():
    rng = np.random.default_rng(1)
    x = rng.binomial(1, 0.1, size=10_000).astype(float)
    m, lo, hi = S.bootstrap_ci(x, n_boot=2000)
    assert lo < m < hi
    # analytic 95% half-width for a proportion: 1.96*sqrt(p(1-p)/n)
    half = 1.96 * np.sqrt(m * (1 - m) / len(x))
    assert (hi - lo) / 2 == pytest.approx(half, rel=0.1)
    # NaN users are ignored
    m2, _, _ = S.bootstrap_ci(np.r_[x, np.nan], n_boot=200)
    assert m2 == pytest.approx(m)


def test_wilcoxon_matches_scipy_and_identical_is_one():
    a = np.array([0.1, 0.4, 0.3, 0.9, 0.5, 0.2, 0.8])
    b = np.array([0.0, 0.1, 0.35, 0.5, 0.1, 0.25, 0.3])
    assert S.wilcoxon_p(a, b) == pytest.approx(sps.wilcoxon(a - b).pvalue)
    assert S.wilcoxon_p(a, a) == 1.0


def test_holm():
    # sorted p: 0.01 (x3 = 0.03), 0.02 (x2 = 0.04), 0.04 (x1 = 0.04)
    adj = S.holm({"a": 0.04, "b": 0.01, "c": 0.02})
    assert adj == pytest.approx({"b": 0.03, "c": 0.04, "a": 0.04})
    # monotone: a later smaller product is lifted to the running max
    adj = S.holm({"a": 0.02, "b": 0.021})
    assert adj["b"] >= adj["a"]


def test_topk_excludes_seen_and_orders():
    import scipy.sparse as sp
    from stepstone.evaluate import topk_from_scores
    s = np.array([[0.9, 0.8, 0.1, 0.5], [0.1, 0.2, 0.3, 0.4]])
    seen = sp.csr_matrix(np.array([[1, 0, 0, 0], [0, 0, 0, 1]]))
    assert topk_from_scores(s, seen, 2).tolist() == [[1, 3], [2, 1]]
