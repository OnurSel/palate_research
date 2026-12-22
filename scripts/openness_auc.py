"""How well does openness (A1, protocol section 7.2) predict a move to a new cuisine?

Validation split. Users whose held-out dish has a cuisine label; outcome: that cuisine is absent
from the user's history (new-cuisine group). AUC of openness o_u with a 95% user bootstrap CI.
Writes outputs/tables/openness_auc.md (source of the AUC quoted in report section 7.5).
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.evaluate import load_split  # noqa: E402
from stepstone.rerank import openness  # noqa: E402

split = load_split("val")
o = openness(split)
labeled = split.label_id[split.targets] >= 0
y, s = split.new_cuisine[labeled].astype(int), o[labeled]
auc = roc_auc_score(y, s)
rng = np.random.default_rng(2026)
boots = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if 0 < y[i].sum() < len(i):
        boots.append(roc_auc_score(y[i], s[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
text = (f"Openness as a predictor of a move to a new cuisine (validation).\n\n"
        f"Users with a labeled held-out dish: {len(y)}; of them new-cuisine: {y.sum()}.\n\n"
        f"AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] (95% user bootstrap, 2,000 resamples).\n")
(ROOT / "outputs" / "tables" / "openness_auc.md").write_text(text, encoding="utf-8")
print(text)
