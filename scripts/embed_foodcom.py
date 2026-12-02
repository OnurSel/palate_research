"""Sentence-BERT text vectors for Food.com recipes (proposal section 6, step 1, text path).

Text = name + ingredients + tags + description (English), in this order. Multilingual model so the
same encoder later embeds Palate's Turkish/English dish text (E5).
Output: data/processed/item_text_sbert.npy, (I, d) float32, L2-normalized, rows in item_idx order.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

items = pd.read_parquet(ROOT / "data" / "processed" / "items.parquet").sort_values("item_idx")


def text(r):
    desc = r["description"] if isinstance(r["description"], str) else ""
    # the encoder reads only the first 128 tokens: put the short, informative fields first
    return (f"{r['name']}. Ingredients: {', '.join(r['ingredients'])}. "
            f"Tags: {', '.join(r['tags'])}. {desc}")


texts = [text(r) for _, r in items.iterrows()]
t0 = time.time()
model = SentenceTransformer(MODEL, device="cuda")
vec = model.encode(texts, batch_size=128, show_progress_bar=False,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
np.save(ROOT / "data" / "processed" / "item_text_sbert.npy", vec)
print(f"{MODEL}: {vec.shape}, max_seq_length {model.max_seq_length}, "
      f"{time.time() - t0:.0f} s", file=sys.stderr)
print("example:", texts[0][:300])
