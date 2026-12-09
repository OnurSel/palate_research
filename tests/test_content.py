import importlib.util
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stepstone.content import course_multi_hot, cuisine_one_hot  # noqa: E402
from stepstone.models import ContentLightGCN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_one_hot_and_multi_hot():
    oh = cuisine_one_hot(np.array([1, -1, 0]), 3)
    assert oh.tolist() == [[0, 1, 0], [0, 0, 0], [1, 0, 0]]
    mh = course_multi_hot([["desserts", "easy"], [], ["main-dish", "lunch"]])
    assert mh.sum(1).tolist() == [1, 0, 2]


def _model(p):
    torch.manual_seed(0)
    hist = sp.csr_matrix(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32))
    x = np.eye(3, dtype=np.float32)
    return ContentLightGCN(2, 3, 4, 1, hist, x, dropout=p, hidden=8)


def test_content_scorer_shapes_and_eval_is_deterministic():
    m = _model(0.5)
    m.eval()
    u1, i1 = m.final()
    u2, i2 = m.final()
    assert u1.shape == (2, 4) and i1.shape == (3, 4)
    assert torch.equal(i1, i2)          # no dropout at evaluation time


def test_full_content_dropout_removes_id_embeddings():
    m = _model(1.0)
    m.train()
    _, i_drop = m.final()
    m.item.weight.data.zero_()          # same as dropping every ID embedding
    m.eval()
    _, i_zero = m.final()
    assert torch.allclose(i_drop, i_zero)


def test_rerank_grid_is_stratified_and_equal_budget():
    spec = importlib.util.spec_from_file_location("t", ROOT / "scripts" / "tune_rerank.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    for meth in ("B4", "B6", "SS"):
        assert len(t.grid(meth)) == 21
    forms = [c["form"] for c in t.grid("SS")]
    assert forms.count("none") == 3 and forms.count("affine") == 9 and forms.count("minmax") == 9
    assert all(c["beta"] == 0 for c in t.grid("SS") if c["form"] == "none")
    assert t.grid("SS") == t.grid("SS")  # fixed seed
