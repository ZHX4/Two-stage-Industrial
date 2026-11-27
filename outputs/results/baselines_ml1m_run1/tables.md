# Baseline results: baselines_ml1m (config 423a85b6b14b)

Dataset ml-1m, archive sha256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. K=10, positive = rating >= 4.0. ± = std over seeds (only for seeded models); CI = 95% bootstrap over users (first seed).

## Protocol: per_user_chronological_warm_start

Split sizes: {'train': 800309, 'valid': 99950, 'test': 99950}. Selected on validation: `{'item_cf': {'k_neighbors': 200, 'shrink': 0, 'threshold': 4.0}, 'biased_mf_rmse': {'n_factors': 8, 'reg': 0.05, 'n_iters': 15, 'seed': 42, 'init_std': 0.1}, 'biased_mf_ndcg': {'n_factors': 64, 'reg': 0.05, 'n_iters': 15, 'seed': 42, 'init_std': 0.1}}`.

### Test ranking, headline (warm users, warm relevant items; 5777 users)

| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random (sanity floor) | 0.0025 ± 0.0002 | 0.0028 ± 0.0003 | [0.0026, 0.0038] | -0.0854 [-0.0892, -0.0816] |
| Global Item Popularity | 0.0502 | 0.0578 | [0.0545, 0.0611] | -0.0307 [-0.0346, -0.0269] |
| Item-CF (tuned) | 0.0870 | 0.0885 | [0.0847, 0.0927] | - |
| Biased MF (RMSE-tuned) | 0.0076 ± 0.0003 | 0.0065 ± 0.0003 | [0.0055, 0.0071] | -0.0822 [-0.0863, -0.0786] |
| Biased MF (nDCG-tuned) | 0.0213 ± 0.0004 | 0.0234 ± 0.0003 | [0.0219, 0.0258] | -0.0648 [-0.0688, -0.0611] |

### Test ranking, all relevant items (cold users get popularity fallback; cold items unreachable)

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| Random (sanity floor) | 0.0025 ± 0.0002 | 0.0028 ± 0.0003 |
| Global Item Popularity | 0.0502 | 0.0578 |
| Item-CF (tuned) | 0.0870 | 0.0885 |
| Biased MF (RMSE-tuned) | 0.0076 ± 0.0003 | 0.0065 ± 0.0003 |
| Biased MF (nDCG-tuned) | 0.0213 ± 0.0004 | 0.0234 ± 0.0003 |

### Cold-start coverage of the test set (relative to the fit data)

- Test rows: 99950; rows with a cold user: 0; rows with a cold item: 27.
- Users with >=1 relevant test item: 5778; evaluated warm: 5777; cold users served by fallback: 0.
- Relevant pairs: 51336; dropped from headline for cold user: 0, for cold item: 7.

### Test rating prediction (RMSE/MAE; ratings 1-5; predictions clipped to [1,5])

| Model | RMSE warm | MAE warm | RMSE all rows | MAE all rows |
|---|---|---|---|---|
| Global mean (reference) | - | - | 1.1623 | 0.9590 |
| Biased MF (RMSE-tuned) | 0.8728 ± 0.0009 | 0.6822 ± 0.0004 | 0.8728 ± 0.0009 | 0.6823 ± 0.0004 |
| Biased MF (nDCG-tuned) | 0.8811 ± 0.0004 | 0.6894 ± 0.0004 | 0.8811 ± 0.0004 | 0.6895 ± 0.0004 |

Popularity, Item-CF and Random do not predict ratings (RMSE/MAE not applicable).

### Runtime and memory (single process, CPU, test stage)

| Model | fit s (mean) | eval s (mean, incl. scoring) | peak RSS MiB (process so far) |
|---|---|---|---|
| Random (sanity floor) | 0.4 | 2.5 | 1335 |
| Global Item Popularity | 0.4 | 2.0 | 1219 |
| Item-CF (tuned) | 3.1 | 3.9 | 1219 |
| Biased MF (RMSE-tuned) | 8.3 | 2.5 | 1219 |
| Biased MF (nDCG-tuned) | 41.2 | 2.6 | 1335 |

### Validation grids (headline nDCG, seed-fixed)

| Model | params | val Recall | val nDCG | val RMSE (warm) |
|---|---|---|---|---|
| Item-CF | k=20, shrink=0 | 0.0906 | 0.0831 | - |
| Item-CF | k=20, shrink=10 | 0.0897 | 0.0828 | - |
| Item-CF | k=20, shrink=50 | 0.0882 | 0.0832 | - |
| Item-CF | k=20, shrink=100 | 0.0875 | 0.0834 | - |
| Item-CF | k=50, shrink=0 | 0.0950 | 0.0889 | - |
| Item-CF | k=50, shrink=10 | 0.0955 | 0.0898 | - |
| Item-CF | k=50, shrink=50 | 0.0939 | 0.0899 | - |
| Item-CF | k=50, shrink=100 | 0.0932 | 0.0900 | - |
| Item-CF | k=100, shrink=0 | 0.0968 | 0.0910 | - |
| Item-CF | k=100, shrink=10 | 0.0959 | 0.0905 | - |
| Item-CF | k=100, shrink=50 | 0.0937 | 0.0897 | - |
| Item-CF | k=100, shrink=100 | 0.0926 | 0.0886 | - |
| Item-CF | k=200, shrink=0 | 0.0953 | 0.0911 | - |
| Item-CF | k=200, shrink=10 | 0.0950 | 0.0910 | - |
| Item-CF | k=200, shrink=50 | 0.0912 | 0.0898 | - |
| Item-CF | k=200, shrink=100 | 0.0893 | 0.0884 | - |
| Biased MF | f=0, reg=0.02 | 0.0000 | 0.0000 | 0.9116 |
| Biased MF | f=0, reg=0.05 | 0.0000 | 0.0000 | 0.9118 |
| Biased MF | f=0, reg=0.1 | 0.0000 | 0.0000 | 0.9130 |
| Biased MF | f=0, reg=0.2 | 0.0000 | 0.0000 | 0.9174 |
| Biased MF | f=8, reg=0.02 | 0.0009 | 0.0009 | 0.8830 |
| Biased MF | f=8, reg=0.05 | 0.0065 | 0.0058 | 0.8652 |
| Biased MF | f=8, reg=0.1 | 0.0066 | 0.0052 | 0.8688 |
| Biased MF | f=8, reg=0.2 | 0.0001 | 0.0001 | 0.9082 |
| Biased MF | f=16, reg=0.02 | 0.0028 | 0.0034 | 0.9073 |
| Biased MF | f=16, reg=0.05 | 0.0079 | 0.0091 | 0.8693 |
| Biased MF | f=16, reg=0.1 | 0.0094 | 0.0082 | 0.8670 |
| Biased MF | f=16, reg=0.2 | 0.0001 | 0.0001 | 0.9081 |
| Biased MF | f=32, reg=0.02 | 0.0061 | 0.0076 | 0.9394 |
| Biased MF | f=32, reg=0.05 | 0.0140 | 0.0155 | 0.8749 |
| Biased MF | f=32, reg=0.1 | 0.0126 | 0.0110 | 0.8666 |
| Biased MF | f=32, reg=0.2 | 0.0001 | 0.0001 | 0.9081 |
| Biased MF | f=64, reg=0.02 | 0.0134 | 0.0161 | 0.9597 |
| Biased MF | f=64, reg=0.05 | 0.0195 | 0.0229 | 0.8754 |
| Biased MF | f=64, reg=0.1 | 0.0144 | 0.0126 | 0.8661 |
| Biased MF | f=64, reg=0.2 | 0.0001 | 0.0001 | 0.9080 |

## Protocol: global_chronological_robustness

Split sizes: {'train': 800164, 'valid': 100024, 'test': 100021}. Selected on validation: `{'item_cf': {'k_neighbors': 200, 'shrink': 100, 'threshold': 4.0}, 'biased_mf_rmse': {'n_factors': 64, 'reg': 0.1, 'n_iters': 15, 'seed': 42, 'init_std': 0.1}, 'biased_mf_ndcg': {'n_factors': 64, 'reg': 0.05, 'n_iters': 15, 'seed': 42, 'init_std': 0.1}}`.

### Test ranking, headline (warm users, warm relevant items; 1158 users)

| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random (sanity floor) | 0.0027 ± 0.0005 | 0.0138 ± 0.0006 | [0.0115, 0.0170] | -0.2288 [-0.2429, -0.2133] |
| Global Item Popularity | 0.0568 | 0.2123 | [0.1974, 0.2253] | -0.0306 [-0.0398, -0.0208] |
| Item-CF (tuned) | 0.0690 | 0.2429 | [0.2274, 0.2571] | - |
| Biased MF (RMSE-tuned) | 0.0169 ± 0.0002 | 0.0437 ± 0.0003 | [0.0393, 0.0493] | -0.1988 [-0.2120, -0.1849] |
| Biased MF (nDCG-tuned) | 0.0261 ± 0.0021 | 0.0897 ± 0.0024 | [0.0790, 0.0958] | -0.1554 [-0.1679, -0.1420] |

### Test ranking, all relevant items (cold users get popularity fallback; cold items unreachable)

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| Random (sanity floor) | 0.0046 ± 0.0005 | 0.0248 ± 0.0006 |
| Global Item Popularity | 0.0573 | 0.2183 |
| Item-CF (tuned) | 0.0692 | 0.2481 |
| Biased MF (RMSE-tuned) | 0.0184 ± 0.0002 | 0.0540 ± 0.0003 |
| Biased MF (nDCG-tuned) | 0.0274 ± 0.0020 | 0.0988 ± 0.0023 |

### Cold-start coverage of the test set (relative to the fit data)

- Test rows: 100021; rows with a cold user: 4209; rows with a cold item: 90.
- Users with >=1 relevant test item: 1188; evaluated warm: 1158; cold users served by fallback: 29.
- Relevant pairs: 54452; dropped from headline for cold user: 2345, for cold item: 44.

### Test rating prediction (RMSE/MAE; ratings 1-5; predictions clipped to [1,5])

| Model | RMSE warm | MAE warm | RMSE all rows | MAE all rows |
|---|---|---|---|---|
| Global mean (reference) | - | - | 1.0893 | 0.9025 |
| Biased MF (RMSE-tuned) | 0.8911 ± 0.0000 | 0.6976 ± 0.0000 | 0.8952 ± 0.0000 | 0.7015 ± 0.0000 |
| Biased MF (nDCG-tuned) | 0.9054 ± 0.0008 | 0.7069 ± 0.0007 | 0.9088 ± 0.0007 | 0.7105 ± 0.0006 |

Popularity, Item-CF and Random do not predict ratings (RMSE/MAE not applicable).

### Runtime and memory (single process, CPU, test stage)

| Model | fit s (mean) | eval s (mean, incl. scoring) | peak RSS MiB (process so far) |
|---|---|---|---|
| Random (sanity floor) | 0.4 | 1.0 | 1360 |
| Global Item Popularity | 0.4 | 0.9 | 1335 |
| Item-CF (tuned) | 2.7 | 1.2 | 1335 |
| Biased MF (RMSE-tuned) | 38.9 | 1.1 | 1360 |
| Biased MF (nDCG-tuned) | 39.3 | 1.1 | 1360 |

### Validation grids (headline nDCG, seed-fixed)

| Model | params | val Recall | val nDCG | val RMSE (warm) |
|---|---|---|---|---|
| Item-CF | k=20, shrink=0 | 0.0601 | 0.1187 | - |
| Item-CF | k=20, shrink=10 | 0.0612 | 0.1203 | - |
| Item-CF | k=20, shrink=50 | 0.0603 | 0.1201 | - |
| Item-CF | k=20, shrink=100 | 0.0608 | 0.1197 | - |
| Item-CF | k=50, shrink=0 | 0.0600 | 0.1190 | - |
| Item-CF | k=50, shrink=10 | 0.0640 | 0.1223 | - |
| Item-CF | k=50, shrink=50 | 0.0643 | 0.1248 | - |
| Item-CF | k=50, shrink=100 | 0.0620 | 0.1261 | - |
| Item-CF | k=100, shrink=0 | 0.0563 | 0.1238 | - |
| Item-CF | k=100, shrink=10 | 0.0580 | 0.1263 | - |
| Item-CF | k=100, shrink=50 | 0.0614 | 0.1301 | - |
| Item-CF | k=100, shrink=100 | 0.0597 | 0.1320 | - |
| Item-CF | k=200, shrink=0 | 0.0576 | 0.1277 | - |
| Item-CF | k=200, shrink=10 | 0.0597 | 0.1302 | - |
| Item-CF | k=200, shrink=50 | 0.0609 | 0.1338 | - |
| Item-CF | k=200, shrink=100 | 0.0613 | 0.1359 | - |
| Biased MF | f=0, reg=0.02 | 0.0000 | 0.0001 | 0.9118 |
| Biased MF | f=0, reg=0.05 | 0.0000 | 0.0001 | 0.9114 |
| Biased MF | f=0, reg=0.1 | 0.0000 | 0.0001 | 0.9117 |
| Biased MF | f=0, reg=0.2 | 0.0000 | 0.0001 | 0.9147 |
| Biased MF | f=8, reg=0.02 | 0.0011 | 0.0027 | 0.8949 |
| Biased MF | f=8, reg=0.05 | 0.0081 | 0.0109 | 0.8638 |
| Biased MF | f=8, reg=0.1 | 0.0036 | 0.0062 | 0.8615 |
| Biased MF | f=8, reg=0.2 | 0.0000 | 0.0001 | 0.9009 |
| Biased MF | f=16, reg=0.02 | 0.0045 | 0.0090 | 0.9138 |
| Biased MF | f=16, reg=0.05 | 0.0086 | 0.0187 | 0.8657 |
| Biased MF | f=16, reg=0.1 | 0.0066 | 0.0116 | 0.8607 |
| Biased MF | f=16, reg=0.2 | 0.0000 | 0.0001 | 0.9008 |
| Biased MF | f=32, reg=0.02 | 0.0177 | 0.0248 | 0.9401 |
| Biased MF | f=32, reg=0.05 | 0.0229 | 0.0395 | 0.8697 |
| Biased MF | f=32, reg=0.1 | 0.0137 | 0.0187 | 0.8598 |
| Biased MF | f=32, reg=0.2 | 0.0000 | 0.0001 | 0.9007 |
| Biased MF | f=64, reg=0.02 | 0.0233 | 0.0435 | 0.9490 |
| Biased MF | f=64, reg=0.05 | 0.0309 | 0.0528 | 0.8702 |
| Biased MF | f=64, reg=0.1 | 0.0110 | 0.0209 | 0.8597 |
| Biased MF | f=64, reg=0.2 | 0.0000 | 0.0001 | 0.9007 |
