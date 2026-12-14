"""E1 / E2 with frozen configurations and five seeds (proposal sections 8-9).

Reads outputs/tuning/FROZEN.json (written once, at the end of M3). For every seed, the
seed's scorers are evaluated with every frozen re-ranker; per-user metrics are then averaged
over the seeds (B5 baselines are deterministic) and saved as runs/<phase>/FINAL_<method>.npz.
Tables: mean [95% user-bootstrap CI]; paired difference of the proposed method against each
other method with a 95% CI and Wilcoxon p-values, Holm-adjusted per metric over the family.
The same tables are written again without the users whose held-out item has the same date as
the item before it (feedback item 9).

Usage: python scripts/final_eval.py val            (validation; any time after M3)
       python scripts/final_eval.py test --i-am-sure   (once, at the end: M4)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from stepstone import stats as S  # noqa: E402
from stepstone.baselines import MostPopular, PalateHeuristic  # noqa: E402
from stepstone.evaluate import load_split, evaluate, same_day_users  # noqa: E402
from tune_rerank import EmbScorer, build, unit  # noqa: E402

phase = sys.argv[1]
if phase == "test" and "--i-am-sure" not in sys.argv:
    raise SystemExit("the test split is opened once, at the end (add --i-am-sure)")
SEEDS = range(5)
METRICS = ["Recall@10", "NDCG@10", "NewCuisineHR@10", "NewCuisineHR_noUS@10", "Coverage@10",
           "ILD@10", "Novelty@10"]
cfg_file = ROOT / "outputs" / "tuning" / "FROZEN.json"
if phase == "val" and not cfg_file.exists():      # before the freeze: validation only
    cfg_file = cfg_file.with_name("PROVISIONAL.json")
F = json.loads(cfg_file.read_text())
split = load_split(phase, allow_test=(phase == "test"))
sbert = np.load(ROOT / "data" / "processed" / "item_text_sbert.npy")
runs = ROOT / "outputs" / "runs" / phase
prop_kind = F["proposed_scorer"]          # "content" (or "lightgcn" after the fallback)
rr = F["rerank"]                           # frozen re-ranker configurations
cap = {"method": "CAP", "pool": rr["SS"]["pool"], "m": 2}

# method name -> (scorer kind, re-ranker config or None)
METHODS = {
    "B1 BPR-MF": ("bpr", None),
    "B2 LightGCN": ("lightgcn", None),
    "B2 + cap m=2": ("lightgcn", {**cap, "pool": rr["B6"]["pool"]}),
    "B4 MMR": ("lightgcn", rr["B4"]),
    "B6 flat bonus": ("lightgcn", rr["B6"]),
    "Proposed": (prop_kind, rr["SS"]),
    # E2 ablation (validation and test): what each part adds
    "E2 proposed scorer only": (prop_kind, None),
    "E2 proposed scorer + cap": (prop_kind, cap),
    "E2 proposed scorer + B6": (prop_kind, rr["B6"]),
    "E2 β = 0 (novelty only)": (prop_kind, {**rr["SS"], "beta": 0.0, "form": "none"}),
    "E2 bridge on LightGCN (SBERT)": ("lightgcn", rr["SS"]),
}
for form in ("affine", "minmax"):
    if f"SS_{form}" in rr and rr[f"SS_{form}"]["form"] != rr["SS"]["form"]:
        METHODS[f"E2 other bridge form ({form})"] = (prop_kind, rr[f"SS_{form}"])
if "added" in F:      # A1, added 13 Dec 2026 (protocol section 7.2); its own table and Holm family
    METHODS["A1 adaptive bonus"] = ("lightgcn", F["added"]["A1"])


def model_path(kind, seed):
    return ROOT / "outputs" / "models" / f"SEED_{kind}_s{seed}.npz"


def per_seed(name, kind, cfg, seed):
    tag = f"S{seed}__{name.replace(' ', '_').replace('=', '').replace('+', 'plus')}"
    sc = EmbScorer(model_path(kind, seed))
    if cfg is None:
        model = sc
    else:
        bridge = unit(sc.content) if (sc.content is not None and F["bridge_vec"] == "content"
                                      and kind == prop_kind) else sbert
        model = build(cfg, sc, sbert, bridge)
    evaluate(model, split, tag, item_vec=sbert)
    return np.load(runs / f"{tag}.npz"), json.loads((runs / f"{tag}.json").read_text())


final = {}
for name, (kind, cfg) in METHODS.items():
    zs, js = zip(*(per_seed(name, kind, cfg, s) for s in SEEDS))
    final[name] = {k: np.mean([z[k] for z in zs], axis=0) for k in zs[0].files if k != "topk"}
    final[name]["Gini@10"] = np.mean([j["Gini@10"] for j in js])
    print(name, {k: round(float(np.nanmean(final[name][k])), 4) for k in METRICS}, flush=True)
for name, model in [("B5 Most-popular", MostPopular()), ("B5 Palate heuristic", PalateHeuristic())]:
    evaluate(model.fit(split), split, f"FINAL_{name.replace(' ', '_')}", item_vec=sbert)
    z = np.load(runs / f"FINAL_{name.replace(' ', '_')}.npz")
    final[name] = {k: z[k] for k in z.files if k != "topk"}
    final[name]["Gini@10"] = json.loads((runs / f"FINAL_{name.replace(' ', '_')}.json").read_text())["Gini@10"]
for name, d in final.items():
    np.savez_compressed(runs / f"FINAL_{name.replace(' ', '_')}.npz", **d)

E1 = ["B5 Most-popular", "B5 Palate heuristic", "B1 BPR-MF", "B2 LightGCN", "B2 + cap m=2",
      "B4 MMR", "B6 flat bonus"]
E2 = [m for m in METHODS if m.startswith("E2")]


def table(title, others, mask=None, ref="Proposed"):
    sel = (lambda x: x) if mask is None else (lambda x: np.where(mask, x, np.nan))
    out = [f"#### {title}", "", "| Method | " + " | ".join(METRICS) + " | Gini@10 |",
           "|---|" + "---|" * (len(METRICS) + 1)]
    for m in [ref, *others]:
        cells = []
        for k in METRICS:
            mean, lo, hi = S.bootstrap_ci(sel(final[m][k]))
            cells.append(f"{mean:.4f} [{lo:.4f}, {hi:.4f}]")
        out.append(f"| {m} | " + " | ".join(cells) + f" | {float(final[m]['Gini@10']):.4f} |")
    out += ["", f"{ref} minus method: mean [95% CI], Holm-adjusted Wilcoxon p.", "",
            "| Method | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    adj = {k: S.holm({m: S.wilcoxon_p(sel(final[ref][k]), sel(final[m][k]))
                      for m in others}) for k in METRICS}
    for m in others:
        cells = []
        for k in METRICS:
            d, lo, hi = S.paired_diff_ci(sel(final[ref][k]), sel(final[m][k]))
            cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] p={adj[k][m]:.3g}")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    return out + [""]


same = same_day_users(phase)
lines = [f"Phase: {phase}. Seeds: {len(SEEDS)} (per-user metrics averaged over seeds). "
         f"Mean [95% bootstrap CI over users, 10,000 resamples]. Configurations: "
         f"outputs/tuning/{cfg_file.name}.", ""]
lines += table("E1 main comparison (all users)", E1)
lines += table(f"E1 without the {int(same.sum())} same-day users", E1, ~same)
lines += table("E2 ablation (all users)", E2)
if "A1 adaptive bonus" in METHODS:
    lines += table("Added method A1 (all users)", ["B6 flat bonus", "Proposed"], ref="A1 adaptive bonus")
out = ROOT / "outputs" / "tables" / f"final_{phase}.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
