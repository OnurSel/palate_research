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

Tests: `python -m pytest -q tests`

## Protocol notes
* Ratings 4–5 are positives; 5-core filter repeated until stable.
* Per user, ordered by (date, recipe_id): last = test, second to last = validation.
  Dates are day-level, so ties are broken by recipe_id (reproducible split).
* All choices are made on validation data; the test split is evaluated once, at the end.
