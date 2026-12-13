"""Five-seed validation tables for the additions of 13 Dec 2026 (ROUND2_PROTOCOL 7.2, 7.3).

A1 (user-adaptive flat bonus) against B6 on the same LightGCN scorer, and the E2 content
ablation (text only / cuisine and course tags only) with and without the proposed re-ranker.
These comparisons are separate from the E1/E2 families of final_eval.py; Holm correction is
per table and metric. The ablation is skipped until all its seeds exist.
Usage: python scripts/added_eval.py   (validation only)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from stepstone import stats as S  # noqa: E402
from stepstone.evaluate import load_split, evaluate  # noqa: E402
from tune_rerank import EmbScorer, build, unit  # noqa: E402

METRICS = ["Recall@10", "NDCG@10", "NewCuisineHR@10", "NewCuisineHR_noUS@10", "Coverage@10",
           "ILD@10"]
T = ROOT / "outputs" / "tuning"
cfg = T / "FROZEN.json"
F = json.loads((cfg if cfg.exists() else T / "PROVISIONAL.json").read_text())["rerank"]
sel = json.loads((T / "rerank_A1_selected_TUNE_lightgcn_c28.json").read_text())["selected"]["A1"]
A1 = {"method": "A1", "lam": sel["lam"], "pool": int(sel["pool"]), "m": 2}
split = load_split("val")
sbert = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")
runs = ROOT / "outputs" / "runs" / "val"
final = {n: dict(np.load(runs / f"FINAL_{f}.npz")) for n, f in (
    ("B6 flat bonus", "B6_flat_bonus"), ("Proposed", "Proposed"),
    ("Text + tags, scorer only", "E2_proposed_scorer_only"), ("LightGCN (no content)", "B2_LightGCN"))}


def model(kind, s):
    return ROOT / "outputs" / "models" / f"SEED_{kind}_s{s}.npz"


def five_seeds(name, kind, c):
    if (runs / f"FINAL_{name}.npz").exists():
        return dict(np.load(runs / f"FINAL_{name}.npz"))
    zs = []
    for s in range(5):
        sc = EmbScorer(model(kind, s))
        m = sc if c is None else build(c, sc, sbert, unit(sc.content) if sc.content is not None
                                       else sbert)
        evaluate(m, split, f"S{s}__{name}", item_vec=sbert)
        zs.append(np.load(runs / f"S{s}__{name}.npz"))
    d = {k: np.mean([z[k] for z in zs], axis=0) for k in zs[0].files if k != "topk"}
    np.savez_compressed(runs / f"FINAL_{name}.npz", **d)
    return d


def table(title, ref, others):
    out = [f"## {title}", "", "| Method | " + " | ".join(METRICS) + " |",
           "|---|" + "---|" * len(METRICS)]
    for m in [ref, *others]:
        out.append(f"| {m} | " + " | ".join(
            "{:.4f} [{:.4f}, {:.4f}]".format(*S.bootstrap_ci(final[m][k])) for k in METRICS) + " |")
    out += ["", f"{ref} minus method: mean [95% CI], Holm-adjusted Wilcoxon p.", "",
            "| Method | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    p = {k: S.holm({m: S.wilcoxon_p(final[ref][k], final[m][k]) for m in others}) for k in METRICS}
    for m in others:
        out.append(f"| {m} | " + " | ".join("{:+.4f} [{:+.4f}, {:+.4f}] p={:.3g}".format(
            *S.paired_diff_ci(final[ref][k], final[m][k]), p[k][m]) for k in METRICS) + " |")
    return out + [""]


L = ["# Additions of 13 December 2026 (validation, seeds 0-4)", "",
     f"A1 configuration: λ′ = {A1['lam']}, pool {A1['pool']}, m = 2.", ""]
final["A1 adaptive bonus"] = five_seeds("A1", "lightgcn", A1)
L += table("A1: does personalizing the bonus help?", "A1 adaptive bonus", ["B6 flat bonus", "Proposed"])
if all(model(k, s).exists() for k in ("textonly", "metaonly") for s in range(5)):
    for k, n in (("textonly", "Text only"), ("metaonly", "Tags only")):
        final[f"{n}, scorer only"] = five_seeds(f"E2_{k}_scorer", k, None)
        final[f"{n}, re-ranked"] = five_seeds(f"E2_{k}_SS", k, F["SS"])
    L += table("E2 content ablation, scorer only", "Text + tags, scorer only",
               ["Text only, scorer only", "Tags only, scorer only", "LightGCN (no content)"])
    L += table("E2 content ablation, with the proposed re-ranker", "Proposed",
               ["Text only, re-ranked", "Tags only, re-ranked"])
else:
    L += ["E2 content ablation: training not finished yet.", ""]
(ROOT / "outputs" / "tables" / "added_val.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
