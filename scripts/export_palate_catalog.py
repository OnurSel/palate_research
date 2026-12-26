"""Export the live Palate catalog (approved dishes + cuisines) for E5 (plan item C4).

Reads the public (anon) endpoint and key from the app's lib/core/env.dart; the catalog
is readable by guests, so no private data is involved. Seed SQL files are NOT used
because later correction migrations (duzeltme_*) changed the catalog.
Output: data/palate/catalog.parquet and data/palate/catalog_meta.json

The export of 2 Dec 2026 is the frozen E5 catalog (docs/ROUND2_PROTOCOL.md section 9), so an
existing export is never replaced unless --overwrite is given.

Usage: python scripts/export_palate_catalog.py [PATH_TO_PALATE_REPO] [--overwrite]
"""
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
args = [a for a in sys.argv[1:] if a != "--overwrite"]
APP = Path(args[0]) if args else ROOT.parent / "palate"
if (ROOT / "data" / "palate" / "catalog.parquet").exists() and "--overwrite" not in sys.argv:
    sys.exit("data/palate/catalog.parquet exists and is the frozen E5 catalog; "
             "not replaced (use --overwrite only for a new study).")
env = (APP / "lib" / "core" / "env.dart").read_text(encoding="utf-8")
URL = re.search(r"supabaseUrl = '([^']+)'", env).group(1)
KEY = re.search(r"supabaseKey = '([^']+)'", env).group(1)


def get_all(table, select, extra=""):
    rows, step = [], 1000
    while True:
        req = urllib.request.Request(
            f"{URL}/rest/v1/{table}?select={select}{extra}&order=id",
            headers={"apikey": KEY, "Range-Unit": "items",
                     "Range": f"{len(rows)}-{len(rows) + step - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            page = json.loads(r.read())
        rows += page
        if len(page) < step:
            return rows


cuisines = pd.DataFrame(get_all("cuisines", "*"))
dishes = pd.DataFrame(get_all(
    "dishes", "id,name,name_tr,cuisine_id,category,description,description_en,"
              "history,history_en,origin_city,origin_country,image_url,status", "&status=eq.approved"))
cname = cuisines.set_index("id")
dishes["cuisine"] = dishes["cuisine_id"].map(cname["name"])
for col in ("name_en", "name_tr"):
    if col in cname:
        dishes[f"cuisine_{col}"] = dishes["cuisine_id"].map(cname[col])

out = ROOT / "data" / "palate"
out.mkdir(parents=True, exist_ok=True)
dishes.to_parquet(out / "catalog.parquet", index=False)
meta = {"exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dishes": len(dishes), "cuisines_used": int(dishes["cuisine_id"].nunique()),
        "cuisines_table": len(cuisines),
        "categories": dishes["category"].value_counts().to_dict(),
        "with_image": int(dishes["image_url"].notna().sum()),
        "with_description_en": int(dishes["description_en"].fillna("").str.strip().ne("").sum()),
        "with_description_tr": int(dishes["description"].fillna("").str.strip().ne("").sum()),
        "cuisine_columns": list(cuisines.columns)}
(out / "catalog_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
print(json.dumps(meta, indent=2, ensure_ascii=False))
