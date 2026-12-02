"""B1: build the Food.com splits and write them to data/processed/.

Usage:  python scripts/prepare_foodcom.py [RAW_DIR]
RAW_DIR holds RAW_recipes.csv and RAW_interactions.csv from Kaggle
("Food.com Recipes and Interactions", Majumder et al., 2019).
Default: env FOODCOM_RAW_DIR, else ../capstone_proposals/_veri/kaggle.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stepstone.data import build, summary  # noqa: E402

raw = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "FOODCOM_RAW_DIR", ROOT.parent / "capstone_proposals" / "_veri" / "kaggle"))
out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
ds = build(str(raw / "RAW_recipes.csv"), str(raw / "RAW_interactions.csv"))
ds.interactions.to_parquet(out / "interactions.parquet", index=False)
ds.items.to_parquet(out / "items.parquet", index=False)
ds.users.to_parquet(out / "users.parquet", index=False)

s = summary(ds)
s["small_labels"] = ds.small_labels
s["seconds"] = round(time.time() - t0, 1)
s["split_sha256"] = hashlib.sha256(
    ds.interactions[["user_idx", "item_idx", "split"]].to_csv(index=False).encode()).hexdigest()
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "data_summary.json").write_text(json.dumps(s, indent=2))
for k, v in s.items():
    print(f"{k:34s} {v}")
