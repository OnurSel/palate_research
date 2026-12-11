"""Train one scorer configuration on the training split and evaluate it on validation.

Usage: python scripts/train_scorer.py NAME --kind {bpr,lightgcn,content} [--dim 64 --lr 1e-3 ...]
Writes outputs/runs/val/NAME.{json,npz}, outputs/logs/NAME.json (training curve)
and outputs/models/NAME.npz (final user/item embeddings; for the content scorer also the
fused content vectors f(x_i), key "content").
"""
import argparse
import json
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.evaluate import load_split, evaluate  # noqa: E402
from stepstone.models import Trainer  # noqa: E402

if sys.platform == "win32":   # keep the computer awake while this process trains (no setting changed)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED
from stepstone.content import item_content  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--kind", choices=["bpr", "lightgcn", "content"], required=True)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--l2", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--eval-every", type=int, default=5)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-minutes", type=float, default=None)
ap.add_argument("--dropout", type=float, default=0.5, help="content dropout (content scorer)")
ap.add_argument("--no-text", action="store_true", help="E2 ablation: no text vector")
ap.add_argument("--no-meta", action="store_true", help="E2 ablation: no cuisine/course tags")
a = ap.parse_args()

split = load_split("val")
logs = ROOT / "outputs" / "logs"
logs.mkdir(parents=True, exist_ok=True)
tr = Trainer(kind=a.kind, dim=a.dim, layers=a.layers, lr=a.lr, l2=a.l2, epochs=a.epochs,
             eval_every=a.eval_every, patience=a.patience, seed=a.seed,
             max_minutes=a.max_minutes, log=lambda m: print(m, flush=True), dropout=a.dropout,
             content=item_content(split, not a.no_text, not a.no_meta)
             if a.kind == "content" else None)
tr.fit(split, split.targets)
res = evaluate(tr, split, a.name)
models = ROOT / "outputs" / "models"
models.mkdir(parents=True, exist_ok=True)
extra = {"content": tr.content_emb} if a.kind == "content" else {}
np.savez_compressed(models / f"{a.name}.npz", user=tr.U_emb, item=tr.I_emb, **extra)
(logs / f"{a.name}.json").write_text(json.dumps(
    {"config": tr.cfg, "best_epoch": tr.best_epoch, "best_val_ndcg10": tr.best_val_ndcg10,
     "curve": tr.history_log}, indent=2))
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
