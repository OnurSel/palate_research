# Round 2 protocol: final grids, dates and decision rules

Written on 9 December 2026. Everything here was fixed **before** the tuned scorers were
evaluated and before the equal-budget re-ranking search, and it answers items 5–9 of the Round 1
feedback. The test split stays locked until all configurations below are frozen.

## 1. Scorers (milestones M1, M2)

| Scorer | Search space | Budget |
|---|---|---|
| B1 BPR-MF | dim {32, 64, 128} × lr {1e-4, 5e-4, 1e-3} × L2 {1e-6, 1e-5, 1e-4} | all 27 (the space has only 27 points) |
| B2 LightGCN | the same × layers {1, 2, 3} | 30 drawn at random (seed 2026) |
| Proposed: LightGCN + content | the same × layers × content dropout {0.3, 0.5, 0.7} | 30 drawn at random (seed 2026) |

The same training rule applies to every configuration: BPR loss, batch 2048, up to 300 epochs,
validation NDCG@10 every 5 epochs, early stopping after 10 evaluations without gain, and a
25-minute time limit per configuration. The configuration with the best validation NDCG@10 is
chosen. The drawn lists are saved in `outputs/tuning/<kind>_configs.json` before the first run.
Script: `scripts/tune_scorer.py`.

**Proposed scorer (minimal version, built 9 Dec).** Content x_i = [Sentence-BERT text vector
(384) | one-hot cuisine (25) | multi-hot course tags (15)]. Food.com has no category column, so
its course tags (main dish, dessert, …) play the role of the category. A 2-layer MLP (hidden 256)
fuses x_i into a d-dim vector f(x_i). LightGCN's layer-0 item embedding is ID + f(x_i). The ID
part is set to zero with probability p at each training step (content dropout, after DropoutNet).
f(x_i), L2-normalized, is the item vector of the bridge term. A first 10-epoch run trained without
problems (validation NDCG@10 0.0132 after 10 epochs).

**Fallback decision date: 13 December 2026.** If the content scorer's tuning has not finished
by then, or its training is unstable (loss does not fall, NaN), the proposed method uses the
tuned plain LightGCN scorer, with raw Sentence-BERT vectors for the bridge (the variant that
already works). The decision and its reason are written in the report.

## 2. Re-ranking (milestone M3)

Each re-ranker gets exactly **21 validation evaluations**, all at cap m = 2.

| Method | Grid |
|---|---|
| B4 MMR | w ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9} × pool {50, 100, 200} (full) |
| B6 flat bonus | λ′ ∈ {0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3} × pool {50, 100, 200} (full) |
| Stepping-stone | λ from B6's values × pool from B6's values × β ∈ {0.05, 0.1, 0.25, 0.5} × bridge form ∈ {(1 + cos)/2, min-max}; 21 drawn with seed 2026, stratified: 3 with β = 0, 9 affine, 9 min-max |

**Why the grid changed from the proposal.** The proposal's grid (λ ∈ {0, …, 1.0},
β ∈ {0, 0.25, 0.5, 1.0}) was written before the scale of the terms was known. On validation
data, every configuration with λ or λ′ ≥ 0.3 fell below the Recall limit, so most random draws from
the old grid would be wasted. The new grids use the same λ values for B6 and the stepping-stone
re-ranker, so the two are compared on equal terms. β = 0.1 (the best exploratory point of Round 1)
is now part of the declared grid, and both bridge forms share the same 21-configuration budget.
The drawn configurations are listed in `scripts/tune_rerank.py` (function `ss_grid`).

**Selection rule (unchanged, the same for all three).** Highest validation New-Cuisine HR@10
among configurations with Recall@10 ≥ 0.95 × the best baseline's validation Recall@10. If none
passes, the highest Recall@10. The best baseline is the higher of the tuned B1 and B2 scorers
(their best tuning run, validation Recall@10); B4 and B6 are themselves chosen by this rule. The bridge form is chosen by the same rule inside the 21. The best
configuration of **each** form is reported as well (feedback item 7).

**Re-checks.** The bridge spread (within-user standard deviation over untried-cuisine candidates)
is measured again with the 64-d fused vectors (`scripts/bridge_spread.py`). LightGCN with the cap
m = 2 and no bonus (“B2 + cap”) is reported for New-Cuisine HR@10 and coverage next to every
re-ranker (feedback item 8). m ∈ {1, 2, 3} is a validation sensitivity check for the three chosen
configurations.

## 3. Seeds and sensitivity (feedback item 9)

The chosen scorer configurations are trained with seeds 0–4. The re-rankers run on each seed's
scorer, and per-user metrics are averaged over seeds before the user bootstrap. The same tables
are repeated without the 1,665 users whose validation and test items have the same date.

**Automation.** `scripts/run_pipeline.py` runs steps M1–M3 in this order once tuning ends
(re-ranking searches, bridge spread, seeds, m-sensitivity). Freezing and the fallback decision
are done by hand.

## 4. Dates

| # | Dates | Milestone |
|---|---|---|
| M1 | 9–11 Dec | B1, B2 tuning (GPU, running) |
| M2 | 10–13 Dec | Proposed scorer tuning; **13 Dec: fallback decision** |
| M2′ | 13–15 Dec | 5 seeds of the three chosen scorers |
| M3 | 14–17 Dec | Re-ranking search (21 each), m-sensitivity, bridge spread; **17 Dec: all configurations frozen** |
| — | 15–19 Dec | E2 ablation on validation; same-day sensitivity; E5 part 2 (Palate lists checked by hand) |
| — | 16–22 Dec | Round 2 report draft; **submitted by 22 Dec, 23:59** |
| M4 | after the Round 2 review meeting (planned early January) | Test split opened once: E1, E2, E3 with CIs and Holm tests |
| M5 | final deadline (to be announced) | Final report; optional in-app demo |

The test split is opened after the review meeting, so that any comment on the protocol can still
be applied before the one test run.

**What is shortened first if tuning runs late.** The extended scope (B3, E4, E6) is already
optional. Inside the core plan, the first to shrink are the E2 content-ablation variants
(text-only and metadata-only scorers): they would be dropped before anything else. Next, the
m-sensitivity check would cover only the stepping-stone re-ranker. The equal budgets (30 / 21),
the five seeds and the single test run are not shortened.

## 5. Log of deviations

- **11 Dec 2026: two content-scorer runs repeated.** The time limit was measured in wall-clock
  time, and the laptop went to sleep during `content_c00` (a 2.5-hour jump after epoch 10) and
  `content_c03` (a 12-hour jump after epoch 115). Both stopped early because of the clock, not
  the 25 minutes of training the rule allows. They were moved to `outputs/logs/invalid_sleep/`
  and run again with the same configuration and seed. Since then the limit counts training
  time only (a gap of more than 3 minutes between epochs is not counted), and the training
  process keeps the computer awake. All 30 LightGCN runs were checked: none had such a jump.

## 6. Fallback decision (13 December 2026)

**The fallback is not taken; the proposed method keeps the content scorer.** Both conditions set
in section 1 are met: all 30 content-scorer configurations finished by 13 December, and training
was stable (no NaN; the training loss fell steadily in all 30 runs). The decision uses only these
two conditions, not the re-ranking results.

| Scorer (best of 30, seed 0, validation) | Config | NDCG@10 | Recall@10 |
|---|---|---|---|
| B2 LightGCN | c28 | 0.0139 | 0.0276 |
| Proposed: LightGCN + content | c16 | 0.0146 | 0.0290 |

These are single-seed validation numbers. The five-seed runs decide how stable the gap is. The
re-ranking selections stay provisional until B1 tuning ends, because B1 can change the reference
Recall@10. The fallback variant's search (files with the tag `FB_`) is kept for transparency.

## 7. Additions written on 13 December 2026, before running them

Context: the five-seed validation comparison (`outputs/tables/final_val.md`) was already known
when this section was written. The proposed method was level with the flat bonus B6, and the
bridge term added little. Everything below is therefore a **post-hoc addition made after seeing
validation results**. The test split was still locked. The proposed method itself is not changed.

**7.1 Why does the bridge add little? (validation diagnostics, `scripts/diagnose_bridge.py`)**
- D1 Signal: for users whose validation item is in an untried cuisine, the AUC of the true item
  against other untried-cuisine items, for the bridge similarity (mean profile, SBERT and fused
  vectors), the similarity to the closest liked dish, the scorer and popularity. Negatives: all
  such items, and items with matched popularity.
- D2 Added value: a conditional logit on the same choice sets; does the bridge help once the
  scorer is known?
- D3 Ceiling: how often the true item is in the scorer's top 50/100/200, which is the most a
  re-ranker can reach.
- D4 Subgroups: proposed − B6 and proposed − (β = 0) by history length and number of tried
  cuisines. Descriptive, no tests.
- D5 Power: the smallest difference the new-cuisine group can detect (80% power, α = 0.05).

**7.2 One extra re-ranker: A1, user-adaptive flat bonus.** s = r̂ + λ′ · g_u · 1[cuisine untried],
cap m = 2, on the same LightGCN scorer as B6. g_u = o_u / mean(o). Openness o_u is the share of
labeled dishes in the later half of the user's training history (by date) whose cuisine is absent
from the earlier half, shrunk to the mean over users with weight 5. With g_u = 1 this is exactly
B6, so A1 − B6 isolates the effect of personalizing the bonus. The budget is the same as B6's
(the same 21 configurations), with the same selection rule and five seeds. A1 is reported as an
added method whatever the result. No further method will be added.

**7.3 E2 content ablation (planned in section 4).** The chosen content configuration (c16) is
trained with text only and with cuisine/course tags only, seeds 0–4, with no new tuning.

## 8. Freeze (14 December 2026)

All configurations are frozen in `outputs/tuning/FROZEN.json`, three days before the planned date:
nothing that was still running could change them. They are the selections of section 2, plus A1
(section 7.2), which is reported in its own table. The content ablation (7.3) is validation only.
Test run: the seed models trained on the training split are used as they are (no retraining).
"History = training + validation" applies to the excluded items, the cuisine counts n and the
user profile of the bridge term.

## 9. E5 catalog snapshot (note of 26 December 2026)

E5 was run on the catalog exported on 2 December 2026 (2,203 dishes, 186 cuisines). That export is
the frozen E5 catalog. The live app catalog will keep growing (new dishes and recipes are being
added), and none of those additions enter E5. If E5 has to be rerun, it uses this snapshot;
`scripts/check_palate_snapshot.py` verifies it against `docs/palate_snapshot.json`, and
`export_palate_catalog.py` no longer replaces an existing export unless told to. This decision was
made after the E5 results were known; it changes no reported number.
