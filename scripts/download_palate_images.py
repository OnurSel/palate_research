"""Download the Palate dish images (one per dish) for the CLIP vectors of E5.
Output: data/palate/images/<dish id>.jpg  (skips files that already exist)
"""
import concurrent.futures as cf
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data" / "palate" / "images"
out.mkdir(parents=True, exist_ok=True)
cat = pd.read_parquet(ROOT / "data" / "palate" / "catalog.parquet")


def fetch(row):
    p = out / f"{row.id}.jpg"
    if p.exists() and p.stat().st_size > 0:
        return "skip"
    try:
        req = urllib.request.Request(row.image_url, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=60) as r:
            p.write_bytes(r.read())
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"fail {row.id}: {e}"


with cf.ThreadPoolExecutor(8) as ex:
    res = list(ex.map(fetch, cat.itertuples()))
fails = [r for r in res if r.startswith("fail")]
print(f"ok {res.count('ok')}, skipped {res.count('skip')}, failed {len(fails)}")
for f in fails[:10]:
    print(f, file=sys.stderr)
