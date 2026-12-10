"""Round 2 pipeline after scorer tuning (docs/ROUND2_PROTOCOL.md, M1-M3).

Runs each step once and skips steps whose output exists, so it can be restarted at any time.
It waits for the tuning results written by run_tuning.sh:
  1. lightgcn tuned  -> re-ranking search for CAP (reference), B4, B6 on the best LightGCN
  2. content tuned   -> stepping-stone search (21) on the best content scorer, bridge = content
                        vectors; bridge spread of those vectors; fallback variant (SS on the best
                        LightGCN with SBERT bridge, tag FB_, used only if the fallback is taken)
  3. bpr tuned       -> reference Recall@10 = max(best B1, best B2); selections redone if it
                        changed (the CSVs hold every configuration, so only selection changes)
  4. seeds 0-4 of the three chosen scorers (GPU)
  5. m in {1, 2, 3} sensitivity of the selected configurations
FROZEN.json is NOT written here: freezing (and the fallback decision) is done by hand.
Usage: python scripts/run_pipeline.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUN = ROOT / "outputs" / "tuning"
PY = [sys.executable, "-W", "ignore"]
# one BLAS thread: many threads fight the GPU training process and make re-ranking ~100x slower
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def log(*a):
    print(time.strftime("%m-%d %H:%M"), *a, flush=True)


def wait_for(kind):
    f = TUN / f"{kind}_results.json"
    while not f.exists():
        time.sleep(120)
    return json.loads(f.read_text())["best"]["id"]


def recall(run_id):
    return json.loads((ROOT / "outputs" / "runs" / "val" / f"TUNE_{run_id}.json").read_text())["Recall@10"]


def ref_recall():
    ids = [json.loads((TUN / f"{k}_results.json").read_text())["best"]["id"]
           for k in ("bpr", "lightgcn") if (TUN / f"{k}_results.json").exists()]
    return max(recall(i) for i in ids)


def sh(args, logname, env=ENV):
    log("run", " ".join(map(str, args)))
    with open(ROOT / "outputs" / "logs" / f"{logname}.txt", "a", encoding="utf-8") as f:
        subprocess.run(PY + [str(a) for a in args], stdout=f, stderr=subprocess.STDOUT,
                       check=True, cwd=ROOT, env=env)


def rerank(scorer, methods, ref, tag="", vec="sbert", force=False):
    sel = TUN / f"rerank_{tag}selected_{scorer}.json"
    if sel.exists() and not force:
        old = json.loads(sel.read_text())
        if abs(old["ref_recall"] - ref) < 1e-12 and all(m in old["selected"] for m in methods):
            return
    sh(["scripts/tune_rerank.py", scorer, "--methods", ",".join(methods), "--ref-recall", ref,
        "--bridge-vec", vec, "--tag", tag], f"rerank_{tag}{scorer}")


L = "TUNE_" + wait_for("lightgcn")
log("best LightGCN", L)
rerank(L, ["CAP", "B4", "B6"], ref_recall())

C = "TUNE_" + wait_for("content")
log("best content scorer", C)
rerank(C, ["SS"], ref_recall(), vec="content")
if not (TUN / f"spread_{C}.txt").exists():
    out = subprocess.run(PY + ["scripts/bridge_spread.py", C, "--vec", "content"], cwd=ROOT,
                         capture_output=True, text=True, check=True, env=ENV).stdout
    (TUN / f"spread_{C}.txt").write_text(out)
rerank(L, ["SS"], ref_recall(), tag="FB_")

wait_for("bpr")
ref = ref_recall()
log("reference Recall@10", ref)
rerank(L, ["CAP", "B4", "B6"], ref)
rerank(C, ["SS"], ref, vec="content")
rerank(L, ["SS"], ref, tag="FB_")

for kind in ("lightgcn", "content", "bpr"):
    sh(["scripts/run_seeds.py", kind], f"seeds_{kind}", env=os.environ)   # GPU: no thread limit

if not (TUN / f"rerank_msens_{L}.csv").exists():
    sh(["scripts/tune_rerank.py", L, "--methods", "B4,B6", "--ref-recall", ref, "--m-sens"],
       f"msens_{L}")
if not (TUN / f"rerank_msens_{C}.csv").exists():
    sh(["scripts/tune_rerank.py", C, "--methods", "SS", "--ref-recall", ref, "--bridge-vec",
        "content", "--m-sens"], f"msens_{C}")
log("pipeline done")
