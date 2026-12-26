"""Check that data/palate is the frozen E5 snapshot of 2 Dec 2026 (SHA-256 of every file).

Usage: python scripts/check_palate_snapshot.py          compare with docs/palate_snapshot.json
       python scripts/check_palate_snapshot.py --write  record the hashes (done once)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "palate"
REF = ROOT / "docs" / "palate_snapshot.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


now = {f: sha(D / f) for f in ("catalog.parquet", "catalog_meta.json", "vec_text.npy", "vec_image.npy")}
ims = sorted((D / "images").glob("*.jpg"), key=lambda p: int(p.stem))
now["images"] = {"files": len(ims),
                 "sha256": hashlib.sha256("".join(f"{p.name}:{sha(p)}\n" for p in ims).encode()).hexdigest()}
if "--write" in sys.argv:
    if REF.exists():
        sys.exit(f"{REF.name} exists; the frozen hashes are not replaced")
    REF.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
bad = [k for k, v in json.loads(REF.read_text(encoding="utf-8")).items() if now[k] != v]
print("snapshot OK" if not bad else f"CHANGED: {bad}")
sys.exit(1 if bad else 0)
