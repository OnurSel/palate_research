# Why does the bridge term add little?

Validation, 2442 users whose held-out item is in an untried cuisine. Seeds 0-4. Protocol section 7.1.

## D1 Signal: AUC of the true item (0.5 = no information)

| Signal | vs all untried-cuisine items | vs items of similar popularity |
|---|---|---|
| bridge: mean profile, SBERT | 0.581 [0.570, 0.592] | 0.566 [0.555, 0.579] |
| bridge: mean profile, fused | 0.620 [0.609, 0.630] | 0.611 [0.600, 0.623] |
| closest liked dish, SBERT | 0.591 [0.580, 0.603] | 0.573 [0.561, 0.585] |
| LightGCN score | 0.790 [0.780, 0.800] | 0.650 [0.641, 0.660] |
| content scorer score | 0.809 [0.799, 0.818] | 0.686 [0.676, 0.697] |
| popularity | 0.748 [0.736, 0.761] | 0.535 [0.529, 0.541] |

Similar popularity: 2236 users with at least 10 such items.

## D2 Does the bridge add to the scorer? (conditional logit, content scorer's top 200)

| Seed | Choice sets | coef. scorer | coef. bridge (fused) | LR test p | coef. bridge (SBERT) | LR test p |
|---|---|---|---|---|---|---|
| 0 | 381 | 0.363 | -0.074 | 0.169 | +0.029 | 0.582 |
| 1 | 404 | 0.367 | -0.057 | 0.269 | +0.057 | 0.278 |
| 2 | 389 | 0.366 | -0.102 | 0.0513 | -0.006 | 0.905 |
| 3 | 395 | 0.387 | -0.038 | 0.462 | +0.073 | 0.165 |
| 4 | 403 | 0.371 | -0.111 | 0.0287 | +0.021 | 0.688 |

Coefficients are per standard deviation within a choice set.

## D3 Ceiling: true item inside the scorer's pool

| Scorer | top 50 | top 100 | top 200 |
|---|---|---|---|
| lightgcn | 7.9% | 11.7% | 16.3% |
| content | 8.0% | 11.6% | 16.2% |

## D4 Subgroups (descriptive)

| Group | Users | Proposed | minus B6 [95% CI] | minus β = 0 [95% CI] |
|---|---|---|---|---|
| history length 3-3 | 534 | 0.0506 | +0.0019 [-0.0052, +0.0097] | +0.0004 [-0.0011, +0.0022] |
| history length 4-7 | 991 | 0.0377 | +0.0002 [-0.0057, +0.0061] | +0.0008 [-0.0002, +0.0020] |
| history length 8-679 | 917 | 0.0292 | +0.0009 [-0.0044, +0.0061] | +0.0015 [+0.0002, +0.0033] |
| cuisines tried 0-0 | 425 | 0.0273 | +0.0038 [-0.0047, +0.0132] | +0.0014 [+0.0000, +0.0038] |
| cuisines tried 1-1 | 814 | 0.0418 | -0.0037 [-0.0101, +0.0022] | +0.0000 [-0.0012, +0.0012] |
| cuisines tried 2-21 | 1203 | 0.0379 | +0.0028 [-0.0020, +0.0076] | +0.0015 [+0.0003, +0.0028] |

## D5 Power

| Comparison | Observed | Smallest detectable difference | Relative to B6 |
|---|---|---|---|
| Proposed − B6 | +0.0008 | ±0.0050 | 14% |
| Proposed − (β = 0) | +0.0010 | ±0.0012 | 3% |
