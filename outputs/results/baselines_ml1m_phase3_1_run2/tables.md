# Baseline results: baselines_ml1m (run `baselines_ml1m_phase3_1_run2`, config 9c8a9ce611e4)

Dataset ml-1m, archive sha256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. K=10, positive = rating >= 4.0. Git: commit None, branch claude/happy-curie-9qiug9, working tree clean: False; source tree sha256 `5e1e75c59f5db527`. ± = std over seeds (only for seeded models); CI = 95% percentile bootstrap over users (first seed).

## Protocol: per_user_chronological_warm_start

Split sizes: {'train': 799023, 'valid': 100640, 'test': 100546}; tied (user,timestamp)/timestamp groups shared across partitions: 0.

Realised ratios [0.7989, 0.1006, 0.1005] (target [0.8, 0.1, 0.1]).
Tie-safe deviations: users split 6039; train-only (< 3 distinct timestamps) 1; users with any part off by > 5 pp: 557; mean per-user |deviation| {'train': 0.0146, 'valid': 0.0156, 'test': 0.0118}; max {'train': 0.5619, 'valid': 0.3762, 'test': 0.3286}.

**Selected on validation only** (`{'item_cf': 'ndcg@10', 'biased_mf_rmse': 'min validation RMSE (warm pairs)', 'biased_mf_ndcg': 'max validation headline nDCG@10', 'data': 'validation split only'}`): `{'item_cf': {'k_neighbors': 400, 'shrink': 0, 'threshold': 4.0}, 'biased_mf_rmse': {'n_factors': 8, 'reg': 0.05, 'n_iters': 80, 'seed': 42, 'init_std': 0.1, 'patience': 3, 'min_delta': 0.0001, 'best_sweep': 25, 'hit_max_sweeps': False}, 'biased_mf_ndcg': {'n_factors': 128, 'reg': 0.05, 'n_iters': 80, 'seed': 42, 'init_std': 0.1, 'patience': 3, 'min_delta': 0.0001, 'best_sweep': 7, 'hit_max_sweeps': False}}`. Selected at grid edge: `{'item_cf': {'k_neighbors': True, 'shrink': False}, 'biased_mf_rmse': {'n_factors': False}, 'biased_mf_ndcg': {'n_factors': True}}`.

### Test ranking, headline (warm users, warm relevant items; 5766 evaluated users)

| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random (sanity floor) | 0.0028 ± 0.0001 | 0.0031 ± 0.0003 | [0.0026, 0.0038] | -0.0837 [-0.0879, -0.0796] |
| Global Item Popularity | 0.0515 | 0.0595 | [0.0564, 0.0628] | -0.0273 [-0.0309, -0.0238] |
| Item-CF (tuned) | 0.0819 | 0.0869 | [0.0829, 0.0911] | - |
| Biased MF (RMSE-tuned) | 0.0076 ± 0.0004 | 0.0065 ± 0.0003 | [0.0059, 0.0076] | -0.0801 [-0.0842, -0.0763] |
| Biased MF (nDCG-tuned) | 0.0274 ± 0.0002 | 0.0305 ± 0.0005 | [0.0289, 0.0333] | -0.0558 [-0.0597, -0.0520] |

### Paired bootstrap: Item-CF minus Popularity (5766 evaluated users)

Method: percentile bootstrap over users: users are resampled with replacement, the metric is the macro mean of per-user values; the paired version resamples the same users for both models and bootstraps the mean of the per-user differences. Resamples: 10000; seed 0; confidence 95%.

| Metric | Item-CF − Popularity [95% CI] | CI excludes 0 |
|---|---|---|
| Recall@10 | +0.0305 [+0.0264, +0.0346] | True |
| nDCG@10 | +0.0273 [+0.0238, +0.0309] | True |

### Test ranking, all relevant items (cold users get popularity fallback; cold items unreachable)

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| Random (sanity floor) | 0.0028 ± 0.0001 | 0.0031 ± 0.0003 |
| Global Item Popularity | 0.0514 | 0.0595 |
| Item-CF (tuned) | 0.0819 | 0.0869 |
| Biased MF (RMSE-tuned) | 0.0076 ± 0.0004 | 0.0065 ± 0.0003 |
| Biased MF (nDCG-tuned) | 0.0274 ± 0.0002 | 0.0305 ± 0.0005 |

### Cold-start coverage of the test set (relative to the fit data)

- Test rows: 100546; rows with a cold user: 0; rows with a cold item: 27.
- Users with >=1 relevant test item: 5767; evaluated warm: 5766; cold users served by fallback: 0.
- Relevant pairs: 51747; dropped from headline for cold user: 0, for cold item: 7.

### Test rating prediction (RMSE/MAE; ratings 1-5; predictions clipped to [1,5])

| Model | RMSE warm | MAE warm | RMSE all rows | MAE all rows |
|---|---|---|---|---|
| Global mean (reference) | - | - | 1.1615 | 0.9587 |
| Biased MF (RMSE-tuned) | 0.8720 ± 0.0003 | 0.6820 ± 0.0002 | 0.8721 ± 0.0003 | 0.6821 ± 0.0002 |
| Biased MF (nDCG-tuned) | 0.8752 ± 0.0004 | 0.6863 ± 0.0003 | 0.8753 ± 0.0004 | 0.6863 ± 0.0003 |

Popularity, Item-CF and Random do not predict ratings (RMSE/MAE not applicable).

### Biased MF convergence of the selected configurations (validation stage, seed 42)

| Selection | factors | reg | sweeps run | best sweep | stopped early | hit max sweeps | train RMSE @best | valid RMSE @best |
|---|---|---|---|---|---|---|---|---|
| RMSE-tuned | 8 | 0.05 | 25 | 25 | True | False | 0.7727 | 0.8667 |
| nDCG-tuned | 128 | 0.05 | 9 | 7 | True | False | 0.5429 | 0.8701 |

Validation nDCG@10 vs sweep for the selected configurations (diagnostic, validation data only): 
- biased_mf_rmse: s1=0.0001, s2=0.0010, s4=0.0039, s6=0.0047, s8=0.0055, s10=0.0055, s12=0.0055, s14=0.0055, s16=0.0057, s18=0.0061, s20=0.0061, s22=0.0063, s24=0.0063
- biased_mf_ndcg: s1=0.0035, s2=0.0232, s4=0.0291, s6=0.0297, s8=0.0294

### Runtime and memory (single process, CPU, test stage)

| Model | fit s (mean) | eval s (mean, incl. scoring) | cumulative peak RSS MiB (whole process so far) |
|---|---|---|---|
| Random (sanity floor) | 0.3 | 2.2 | 2307 |
| Global Item Popularity | 0.4 | 2.0 | 2108 |
| Item-CF (tuned) | 1.5 | 3.3 | 2108 |
| Biased MF (RMSE-tuned) | 12.1 | 2.3 | 2108 |
| Biased MF (nDCG-tuned) | 38.0 | 2.4 | 2307 |

### Validation grids (headline nDCG; MF rows use early stopping on validation RMSE)

| Model | params | val Recall | val nDCG | val RMSE (warm) | best sweep / run |
|---|---|---|---|---|---|
| Item-CF | k=20, shrink=0 | 0.0873 | 0.0826 | - | - |
| Item-CF | k=20, shrink=10 | 0.0867 | 0.0820 | - | - |
| Item-CF | k=20, shrink=50 | 0.0867 | 0.0834 | - | - |
| Item-CF | k=20, shrink=100 | 0.0861 | 0.0833 | - | - |
| Item-CF | k=20, shrink=200 | 0.0873 | 0.0841 | - | - |
| Item-CF | k=50, shrink=0 | 0.0932 | 0.0891 | - | - |
| Item-CF | k=50, shrink=10 | 0.0937 | 0.0892 | - | - |
| Item-CF | k=50, shrink=50 | 0.0926 | 0.0895 | - | - |
| Item-CF | k=50, shrink=100 | 0.0901 | 0.0889 | - | - |
| Item-CF | k=50, shrink=200 | 0.0882 | 0.0880 | - | - |
| Item-CF | k=100, shrink=0 | 0.0934 | 0.0901 | - | - |
| Item-CF | k=100, shrink=10 | 0.0932 | 0.0903 | - | - |
| Item-CF | k=100, shrink=50 | 0.0909 | 0.0889 | - | - |
| Item-CF | k=100, shrink=100 | 0.0905 | 0.0891 | - | - |
| Item-CF | k=100, shrink=200 | 0.0899 | 0.0881 | - | - |
| Item-CF | k=200, shrink=0 | 0.0937 | 0.0912 | - | - |
| Item-CF | k=200, shrink=10 | 0.0934 | 0.0911 | - | - |
| Item-CF | k=200, shrink=50 | 0.0905 | 0.0905 | - | - |
| Item-CF | k=200, shrink=100 | 0.0887 | 0.0887 | - | - |
| Item-CF | k=200, shrink=200 | 0.0852 | 0.0870 | - | - |
| Item-CF | k=400, shrink=0 | 0.0887 | 0.0914 | - | - |
| Item-CF | k=400, shrink=10 | 0.0877 | 0.0910 | - | - |
| Item-CF | k=400, shrink=50 | 0.0860 | 0.0901 | - | - |
| Item-CF | k=400, shrink=100 | 0.0835 | 0.0886 | - | - |
| Item-CF | k=400, shrink=200 | 0.0813 | 0.0860 | - | - |
| Biased MF | f=0, reg=0.02 | 0.0000 | 0.0000 | 0.9139 | 6 / 6 |
| Biased MF | f=0, reg=0.05 | 0.0000 | 0.0000 | 0.9141 | 6 / 6 |
| Biased MF | f=0, reg=0.1 | 0.0000 | 0.0000 | 0.9153 | 7 / 7 |
| Biased MF | f=0, reg=0.2 | 0.0000 | 0.0000 | 0.9198 | 7 / 7 |
| Biased MF | f=8, reg=0.02 | 0.0013 | 0.0013 | 0.8834 | 27 / 27 |
| Biased MF | f=8, reg=0.05 | 0.0069 | 0.0062 | 0.8667 | 25 / 25 |
| Biased MF | f=8, reg=0.1 | 0.0060 | 0.0049 | 0.8711 | 19 / 19 |
| Biased MF | f=8, reg=0.2 | 0.0001 | 0.0001 | 0.9104 | 16 / 16 |
| Biased MF | f=16, reg=0.02 | 0.0032 | 0.0038 | 0.9087 | 29 / 29 |
| Biased MF | f=16, reg=0.05 | 0.0091 | 0.0097 | 0.8708 | 26 / 26 |
| Biased MF | f=16, reg=0.1 | 0.0099 | 0.0083 | 0.8693 | 18 / 18 |
| Biased MF | f=16, reg=0.2 | 0.0001 | 0.0001 | 0.9104 | 16 / 16 |
| Biased MF | f=32, reg=0.02 | 0.0066 | 0.0084 | 0.9417 | 12 / 12 |
| Biased MF | f=32, reg=0.05 | 0.0148 | 0.0161 | 0.8770 | 14 / 14 |
| Biased MF | f=32, reg=0.1 | 0.0124 | 0.0108 | 0.8688 | 15 / 15 |
| Biased MF | f=32, reg=0.2 | 0.0001 | 0.0001 | 0.9103 | 15 / 15 |
| Biased MF | f=64, reg=0.02 | 0.0122 | 0.0143 | 0.9563 | 5 / 8 |
| Biased MF | f=64, reg=0.05 | 0.0202 | 0.0232 | 0.8761 | 6 / 9 |
| Biased MF | f=64, reg=0.1 | 0.0146 | 0.0124 | 0.8684 | 12 / 12 |
| Biased MF | f=64, reg=0.2 | 0.0001 | 0.0001 | 0.9103 | 14 / 14 |
| Biased MF | f=128, reg=0.02 | 0.0216 | 0.0251 | 0.9389 | 7 / 10 |
| Biased MF | f=128, reg=0.05 | 0.0261 | 0.0296 | 0.8701 | 7 / 9 |
| Biased MF | f=128, reg=0.1 | 0.0151 | 0.0128 | 0.8683 | 12 / 12 |
| Biased MF | f=128, reg=0.2 | 0.0001 | 0.0001 | 0.9103 | 13 / 13 |

## Protocol: global_chronological_robustness

Split sizes: {'train': 800164, 'valid': 100024, 'test': 100021}; tied (user,timestamp)/timestamp groups shared across partitions: 0.

Realised ratios [0.8, 0.1, 0.1] (target [0.8, 0.1, 0.1]).

**Selected on validation only** (`{'item_cf': 'ndcg@10', 'biased_mf_rmse': 'min validation RMSE (warm pairs)', 'biased_mf_ndcg': 'max validation headline nDCG@10', 'data': 'validation split only'}`): `{'item_cf': {'k_neighbors': 400, 'shrink': 200, 'threshold': 4.0}, 'biased_mf_rmse': {'n_factors': 128, 'reg': 0.1, 'n_iters': 80, 'seed': 42, 'init_std': 0.1, 'patience': 3, 'min_delta': 0.0001, 'best_sweep': 11, 'hit_max_sweeps': False}, 'biased_mf_ndcg': {'n_factors': 128, 'reg': 0.05, 'n_iters': 80, 'seed': 42, 'init_std': 0.1, 'patience': 3, 'min_delta': 0.0001, 'best_sweep': 5, 'hit_max_sweeps': False}}`. Selected at grid edge: `{'item_cf': {'k_neighbors': True, 'shrink': True}, 'biased_mf_rmse': {'n_factors': True}, 'biased_mf_ndcg': {'n_factors': True}}`.

### Test ranking, headline (warm users, warm relevant items; 1158 evaluated users)

| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random (sanity floor) | 0.0027 ± 0.0005 | 0.0138 ± 0.0006 | [0.0114, 0.0172] | -0.2316 [-0.2465, -0.2169] |
| Global Item Popularity | 0.0568 | 0.2123 | [0.1977, 0.2268] | -0.0335 [-0.0419, -0.0249] |
| Item-CF (tuned) | 0.0666 | 0.2458 | [0.2305, 0.2612] | - |
| Biased MF (RMSE-tuned) | 0.0179 ± 0.0001 | 0.0454 ± 0.0002 | [0.0403, 0.0506] | -0.2006 [-0.2140, -0.1871] |
| Biased MF (nDCG-tuned) | 0.0327 ± 0.0011 | 0.1088 ± 0.0012 | [0.0996, 0.1183] | -0.1369 [-0.1492, -0.1246] |

### Paired bootstrap: Item-CF minus Popularity (1158 evaluated users)

Method: percentile bootstrap over users: users are resampled with replacement, the metric is the macro mean of per-user values; the paired version resamples the same users for both models and bootstraps the mean of the per-user differences. Resamples: 10000; seed 0; confidence 95%.

| Metric | Item-CF − Popularity [95% CI] | CI excludes 0 |
|---|---|---|
| Recall@10 | +0.0098 [+0.0049, +0.0148] | True |
| nDCG@10 | +0.0335 [+0.0249, +0.0419] | True |

### Test ranking, all relevant items (cold users get popularity fallback; cold items unreachable)

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| Random (sanity floor) | 0.0046 ± 0.0005 | 0.0248 ± 0.0006 |
| Global Item Popularity | 0.0573 | 0.2183 |
| Item-CF (tuned) | 0.0668 | 0.2509 |
| Biased MF (RMSE-tuned) | 0.0194 ± 0.0001 | 0.0557 ± 0.0001 |
| Biased MF (nDCG-tuned) | 0.0338 ± 0.0011 | 0.1174 ± 0.0012 |

### Cold-start coverage of the test set (relative to the fit data)

- Test rows: 100021; rows with a cold user: 4209; rows with a cold item: 90.
- Users with >=1 relevant test item: 1188; evaluated warm: 1158; cold users served by fallback: 29.
- Relevant pairs: 54452; dropped from headline for cold user: 2345, for cold item: 44.

### Test rating prediction (RMSE/MAE; ratings 1-5; predictions clipped to [1,5])

| Model | RMSE warm | MAE warm | RMSE all rows | MAE all rows |
|---|---|---|---|---|
| Global mean (reference) | - | - | 1.0893 | 0.9025 |
| Biased MF (RMSE-tuned) | 0.8909 ± 0.0000 | 0.6975 ± 0.0000 | 0.8950 ± 0.0000 | 0.7014 ± 0.0000 |
| Biased MF (nDCG-tuned) | 0.8971 ± 0.0007 | 0.7017 ± 0.0004 | 0.9011 ± 0.0007 | 0.7057 ± 0.0004 |

Popularity, Item-CF and Random do not predict ratings (RMSE/MAE not applicable).

### Biased MF convergence of the selected configurations (validation stage, seed 42)

| Selection | factors | reg | sweeps run | best sweep | stopped early | hit max sweeps | train RMSE @best | valid RMSE @best |
|---|---|---|---|---|---|---|---|---|
| RMSE-tuned | 128 | 0.1 | 11 | 11 | True | False | 0.7852 | 0.8595 |
| nDCG-tuned | 128 | 0.05 | 8 | 5 | True | False | 0.5626 | 0.8612 |

Validation nDCG@10 vs sweep for the selected configurations (diagnostic, validation data only): 
- biased_mf_rmse: s1=0.0004, s2=0.0057, s4=0.0171, s6=0.0197, s8=0.0215, s10=0.0221
- biased_mf_ndcg: s1=0.0046, s2=0.0524, s4=0.0667, s6=0.0683, s8=0.0674

### Runtime and memory (single process, CPU, test stage)

| Model | fit s (mean) | eval s (mean, incl. scoring) | cumulative peak RSS MiB (whole process so far) |
|---|---|---|---|
| Random (sanity floor) | 0.3 | 0.8 | 2307 |
| Global Item Popularity | 0.3 | 0.8 | 2307 |
| Item-CF (tuned) | 1.5 | 1.2 | 2307 |
| Biased MF (RMSE-tuned) | 58.2 | 0.9 | 2307 |
| Biased MF (nDCG-tuned) | 26.4 | 0.9 | 2307 |

### Validation grids (headline nDCG; MF rows use early stopping on validation RMSE)

| Model | params | val Recall | val nDCG | val RMSE (warm) | best sweep / run |
|---|---|---|---|---|---|
| Item-CF | k=20, shrink=0 | 0.0601 | 0.1187 | - | - |
| Item-CF | k=20, shrink=10 | 0.0612 | 0.1203 | - | - |
| Item-CF | k=20, shrink=50 | 0.0603 | 0.1201 | - | - |
| Item-CF | k=20, shrink=100 | 0.0608 | 0.1197 | - | - |
| Item-CF | k=20, shrink=200 | 0.0582 | 0.1227 | - | - |
| Item-CF | k=50, shrink=0 | 0.0600 | 0.1190 | - | - |
| Item-CF | k=50, shrink=10 | 0.0640 | 0.1223 | - | - |
| Item-CF | k=50, shrink=50 | 0.0643 | 0.1248 | - | - |
| Item-CF | k=50, shrink=100 | 0.0620 | 0.1261 | - | - |
| Item-CF | k=50, shrink=200 | 0.0582 | 0.1287 | - | - |
| Item-CF | k=100, shrink=0 | 0.0563 | 0.1238 | - | - |
| Item-CF | k=100, shrink=10 | 0.0580 | 0.1263 | - | - |
| Item-CF | k=100, shrink=50 | 0.0614 | 0.1301 | - | - |
| Item-CF | k=100, shrink=100 | 0.0597 | 0.1320 | - | - |
| Item-CF | k=100, shrink=200 | 0.0599 | 0.1385 | - | - |
| Item-CF | k=200, shrink=0 | 0.0576 | 0.1277 | - | - |
| Item-CF | k=200, shrink=10 | 0.0597 | 0.1302 | - | - |
| Item-CF | k=200, shrink=50 | 0.0609 | 0.1338 | - | - |
| Item-CF | k=200, shrink=100 | 0.0613 | 0.1359 | - | - |
| Item-CF | k=200, shrink=200 | 0.0630 | 0.1399 | - | - |
| Item-CF | k=400, shrink=0 | 0.0608 | 0.1405 | - | - |
| Item-CF | k=400, shrink=10 | 0.0610 | 0.1411 | - | - |
| Item-CF | k=400, shrink=50 | 0.0600 | 0.1427 | - | - |
| Item-CF | k=400, shrink=100 | 0.0615 | 0.1452 | - | - |
| Item-CF | k=400, shrink=200 | 0.0610 | 0.1469 | - | - |
| Biased MF | f=0, reg=0.02 | 0.0000 | 0.0001 | 0.9116 | 3 / 6 |
| Biased MF | f=0, reg=0.05 | 0.0000 | 0.0001 | 0.9113 | 3 / 6 |
| Biased MF | f=0, reg=0.1 | 0.0000 | 0.0001 | 0.9117 | 6 / 6 |
| Biased MF | f=0, reg=0.2 | 0.0000 | 0.0001 | 0.9147 | 6 / 6 |
| Biased MF | f=8, reg=0.02 | 0.0056 | 0.0048 | 0.8934 | 27 / 27 |
| Biased MF | f=8, reg=0.05 | 0.0095 | 0.0117 | 0.8636 | 17 / 19 |
| Biased MF | f=8, reg=0.1 | 0.0032 | 0.0066 | 0.8611 | 20 / 20 |
| Biased MF | f=8, reg=0.2 | 0.0000 | 0.0001 | 0.9008 | 16 / 16 |
| Biased MF | f=16, reg=0.02 | 0.0053 | 0.0092 | 0.9071 | 54 / 54 |
| Biased MF | f=16, reg=0.05 | 0.0083 | 0.0195 | 0.8656 | 18 / 18 |
| Biased MF | f=16, reg=0.1 | 0.0064 | 0.0113 | 0.8607 | 14 / 14 |
| Biased MF | f=16, reg=0.2 | 0.0000 | 0.0001 | 0.9007 | 17 / 17 |
| Biased MF | f=32, reg=0.02 | 0.0147 | 0.0203 | 0.9400 | 5 / 8 |
| Biased MF | f=32, reg=0.05 | 0.0238 | 0.0413 | 0.8695 | 19 / 19 |
| Biased MF | f=32, reg=0.1 | 0.0121 | 0.0177 | 0.8598 | 14 / 14 |
| Biased MF | f=32, reg=0.2 | 0.0000 | 0.0001 | 0.9007 | 15 / 15 |
| Biased MF | f=64, reg=0.02 | 0.0183 | 0.0383 | 0.9440 | 4 / 7 |
| Biased MF | f=64, reg=0.05 | 0.0376 | 0.0599 | 0.8681 | 7 / 9 |
| Biased MF | f=64, reg=0.1 | 0.0100 | 0.0205 | 0.8597 | 13 / 13 |
| Biased MF | f=64, reg=0.2 | 0.0000 | 0.0001 | 0.9007 | 14 / 14 |
| Biased MF | f=128, reg=0.02 | 0.0268 | 0.0547 | 0.9219 | 8 / 11 |
| Biased MF | f=128, reg=0.05 | 0.0361 | 0.0674 | 0.8612 | 5 / 8 |
| Biased MF | f=128, reg=0.1 | 0.0117 | 0.0224 | 0.8595 | 11 / 11 |
| Biased MF | f=128, reg=0.2 | 0.0000 | 0.0001 | 0.9006 | 14 / 14 |
