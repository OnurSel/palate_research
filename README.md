# Stepping-Stone Recommendation for Palate — research code

Capstone project (Onur Sel). Code for the experiments in the revised proposal
*"Palate: A Dish-Level Food Social Network for Exploring World Cuisines, with
Stepping-Stone Recommendation Beyond the Familiar Plate"*.

## Data
Food.com Recipes and Interactions (Majumder et al., 2019), from Kaggle:
`RAW_recipes.csv`, `RAW_interactions.csv`. The data are **not** in this repository
(Kaggle terms); download them and pass their folder to the scripts.

## Steps
| Step | Script | Output |
|---|---|---|
| B1 data pipeline (positives, 5-core, time split, cuisine labels, cold-item split) | `python scripts/prepare_foodcom.py RAW_DIR` | `data/processed/*.parquet`, `outputs/data_summary.json` |
| B2 evaluation (full ranking, accuracy + exploration metrics, bootstrap CI, Wilcoxon, Holm) | `src/stepstone/metrics.py`, `stats.py`, `evaluate.py` | per-user metrics in `outputs/runs/<phase>/` |
| B5 most-popular + Palate's in-app heuristic (port of `recommender.dart`) | `python scripts/run_baselines.py` | `outputs/runs/val/B5_*.json` |
| Item text vectors (multilingual Sentence-BERT) | `python scripts/embed_foodcom.py` | `data/processed/item_text_sbert.npy` |
| B1 BPR-MF and B2 LightGCN scorers (own PyTorch code, GPU optional) | `sh scripts/run_default_scorers.sh` | `outputs/logs/`, `outputs/runs/val/B1_*`, `B2_*` |
| Re-rankers on the LightGCN scorer: B4 MMR, B6 flat bonus, stepping-stone (β = 0 ablation included) | `python scripts/rerank_sweep.py`, `scripts/rerank_bridge_minmax.py` | `outputs/tables/rerank_*.csv`, `outputs/figures/tradeoff_val.png` |
| E5 Palate case study: label-free text (SBERT) and image (CLIP) vectors, 10-NN label agreement | `python scripts/export_palate_catalog.py`, `download_palate_images.py`, `e5_palate_neighbours.py` | `outputs/tables/e5_neighbours.md` |
| Results tables with CIs and paired tests | `python scripts/results_table.py` | `outputs/tables/` |

Tests: `python -m pytest -q tests` (25 tests)

## Status (Round 1, December 2026)
All numbers in `outputs/` are **preliminary and on the validation split only**. Scorers use
their default configuration (seed 0); the tuning runs (30 scorer / 21 re-ranking
configurations, 5 seeds) are still to come. The test split has not been opened.

The Palate application itself (Flutter + Supabase) is in a separate, private repository;
access is available on request. The catalog export reads only data that guests can see.

## Protocol notes
* Ratings 4–5 are positives; 5-core filter repeated until stable.
* Per user, ordered by (date, recipe_id): last = test, second to last = validation.
  Dates are day-level, so ties are broken by recipe_id (reproducible split).
* All choices are made on validation data; the test split is evaluated once, at the end.
