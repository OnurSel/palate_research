Phase: val. Mean [95% bootstrap CI over users, 10,000 resamples].

| Method | Recall@10 | NDCG@10 | NewCuisineHR@10 | NewCuisineHR_noUS@10 | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|
| B5_MostPop | 0.0232 [0.0209, 0.0256] | 0.0112 [0.0100, 0.0125] | 0.0295 [0.0229, 0.0364] | 0.0216 [0.0152, 0.0287] | 2.9463 [2.9424, 2.9503] | 4.7261 [4.7255, 4.7267] |
| B5_PalateHeuristic | 0.0224 [0.0201, 0.0248] | 0.0111 [0.0098, 0.0124] | 0.0258 [0.0197, 0.0324] | 0.0206 [0.0146, 0.0271] | 3.2693 [3.2538, 3.2845] | 5.1925 [5.1871, 5.1980] |

Paired difference vs B5_MostPop: mean [95% CI], Wilcoxon p (Holm-adjusted per metric over the methods compared).

| Method | Recall@10 | NDCG@10 | NewCuisineHR@10 | NewCuisineHR_noUS@10 | Coverage@10 | Novelty@10 |
|---|---|---|---|---|---|---|
| B5_PalateHeuristic | -0.0007 [-0.0027, +0.0011] p=0.429 | -0.0002 [-0.0010, +0.0008] p=0.509 | -0.0037 [-0.0082, +0.0008] p=0.106 | -0.0011 [-0.0065, +0.0043] p=0.683 | +0.3230 [+0.3070, +0.3387] p=1.81e-275 | +0.4664 [+0.4611, +0.4717] p=0 |
