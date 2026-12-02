"""E5 (Palate case study), first part: do label-free content vectors group dishes
by cuisine and category? (proposal section 9, E5)

Vectors (no cuisine/category labels, not the fused MLP vector):
  text   multilingual Sentence-BERT on cleaned dish text (palate_text.dish_text)
  image  CLIP ViT-B/32 on the dish image
  concat L2(text) ++ L2(image), L2-normalized
For every dish: share of its 10 nearest neighbours (cosine, self excluded) that share
its cuisine / category. Mean with a 95% bootstrap CI over dishes (10,000 resamples).
Chance rate: expected share if the 10 neighbours were drawn at random from the
other dishes, (n_label(i) - 1) / (N - 1), averaged over dishes.
Output: outputs/tables/e5_neighbours.md, data/palate/vec_*.npy
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stepstone.palate_text import dish_text  # noqa: E402
from stepstone.stats import bootstrap_ci  # noqa: E402

K = 10
D = ROOT / "data" / "palate"
cat = pd.read_parquet(D / "catalog.parquet").sort_values("id").reset_index(drop=True)


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def get(name, build):
    p = D / f"vec_{name}.npy"
    if p.exists():
        return np.load(p)
    v = l2(build().astype(np.float32))
    np.save(p, v)
    return v


texts, removed = zip(*(dish_text(r) for r in cat.to_dict("records")))
text_vec = get("text", lambda: SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cuda").encode(
    list(texts), batch_size=64, convert_to_numpy=True))


def images():
    m = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cuda")
    out = []
    for s in range(0, len(cat), 64):
        ims = [Image.open(D / "images" / f"{i}.jpg").convert("RGB") for i in cat["id"][s:s + 64]]
        out.append(m.encode(ims, batch_size=64, convert_to_numpy=True))
    return np.vstack(out)


img_vec = get("image", images)
vectors = {"text (SBERT)": text_vec, "image (CLIP)": img_vec,
           "text + image": l2(np.hstack([text_vec, img_vec]))}

N = len(cat)
lines = [f"Palate catalog: {N} dishes, {cat['cuisine_id'].nunique()} cuisines, "
         f"{cat['category'].nunique()} categories. Label words removed from text: "
         f"{sum(removed)} (in {sum(r > 0 for r in removed)} dishes).", "",
         f"Share of the {K} nearest neighbours with the same label: mean [95% bootstrap CI over dishes].",
         "", "| Vectors | Same cuisine | Same category |", "|---|---|---|"]
chance = {}
for lab in ("cuisine_id", "category"):
    size = cat[lab].map(cat[lab].value_counts())
    chance[lab] = float(((size - 1) / (N - 1)).mean())
results = {}
for name, v in vectors.items():
    sim = v @ v.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argpartition(-sim, K, axis=1)[:, :K]
    cells = []
    for lab in ("cuisine_id", "category"):
        y = pd.factorize(cat[lab])[0]          # integer codes (pandas 3 arrow strings)
        share = (y[nn] == y[:, None]).mean(axis=1)
        m, lo, hi = bootstrap_ci(share)
        results[(name, lab)] = share
        cells.append(f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
lines.append(f"| chance (random neighbours) | {chance['cuisine_id']:.3f} | {chance['category']:.3f} |")

out = ROOT / "outputs" / "tables"
out.mkdir(parents=True, exist_ok=True)
(out / "e5_neighbours.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
