# Candidate recall: two_tower_ml1m (run `two_tower_ml1m_run1`, config ea1d6b62d06b)

Dataset ml-1m, archive sha256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. Positive = rating >= 4.0. Git commit 6909808171bbec8b8b7a2d6dd183b9dfcb22854f, clean tree: False; source tree sha256 `d15b3e4a3ce63ba5`. Macro recall over users; ± = std over seeds (Two-Tower only); CI = 95% percentile bootstrap over users (first seed).

## Protocol: per_user_chronological_warm_start

Split sizes {'train': 799023, 'valid': 100640, 'test': 100546}.
Selected on validation (max validation macro candidate recall@100 (headline)): `{'item_cf': {'k_neighbors': 100, 'shrink': 10, 'threshold': 4.0}, 'two_tower': {'dim': 256, 'temperature': 0.1, 'lr': 0.003, 'weight_decay': 1e-05, 'batch_size': 2048, 'dropout': 0.1, 'history': 50, 'max_epochs': 50, 'patience': 5, 'min_delta': 0.0001, 'seed': 42, 'threshold': 4.0, 'selection_budget': 100, 'budgets': [100, 200, 500], 'deterministic': True}, 'two_tower_best_epoch': 10}`.
Grid edges: `{'item_cf': {}, 'two_tower': {'dim': {'side': 'high', 'rising': True, 'extended_to': 256, 'final_best_at_extension': True}, 'lr': {'side': 'high', 'rising': True, 'extended_to': 0.01, 'final_best_at_extension': False}}}`.
Determinism repeat: `{'same_epoch_count': True, 'identical_curves': True, 'identical_item_embeddings': True, 'max_abs_item_embedding_diff': 0.0, 'max_abs_curve_diff': 0.0, 'deterministic_flag': True, 'device': 'cuda'}`.

### Test candidate recall, headline (warm users, warm relevant items)

| Model | M | users | macro recall | micro recall | macro 95% CI |
|---|---|---|---|---|---|
| Global Item Popularity | 100 | 5766 | 0.2656 | 0.2618 | [0.2586, 0.2726] |
| Global Item Popularity | 200 | 5766 | 0.3906 | 0.3923 | [0.3826, 0.3985] |
| Global Item Popularity | 500 | 5766 | 0.6179 | 0.6311 | [0.6095, 0.6262] |
| Item-CF (re-tuned) | 100 | 5766 | 0.4016 | 0.3542 | [0.3936, 0.4094] |
| Item-CF (re-tuned) | 200 | 5766 | 0.5659 | 0.5193 | [0.5578, 0.5738] |
| Item-CF (re-tuned) | 500 | 5766 | 0.7880 | 0.7623 | [0.7813, 0.7945] |
| Two-Tower | 100 | 5766 | 0.5134 ± 0.0007 | 0.4171 ± 0.0006 | [0.5049, 0.5220] |
| Two-Tower | 200 | 5766 | 0.6507 ± 0.0010 | 0.5622 ± 0.0009 | [0.6439, 0.6601] |
| Two-Tower | 500 | 5766 | 0.8224 ± 0.0006 | 0.7612 ± 0.0016 | [0.8168, 0.8290] |

### Test candidate recall, all relevant items (cold users: popularity list; cold items unreachable)

| Model | M | users | macro recall | micro recall |
|---|---|---|---|---|
| Global Item Popularity | 100 | 5767 | 0.2656 | 0.2618 |
| Global Item Popularity | 200 | 5767 | 0.3905 | 0.3923 |
| Global Item Popularity | 500 | 5767 | 0.6178 | 0.6310 |
| Item-CF (re-tuned) | 100 | 5767 | 0.4015 | 0.3541 |
| Item-CF (re-tuned) | 200 | 5767 | 0.5658 | 0.5192 |
| Item-CF (re-tuned) | 500 | 5767 | 0.7878 | 0.7622 |
| Two-Tower | 100 | 5767 | 0.5133 ± 0.0007 | 0.4171 ± 0.0006 |
| Two-Tower | 200 | 5767 | 0.6506 ± 0.0010 | 0.5622 ± 0.0009 |
| Two-Tower | 500 | 5767 | 0.8222 ± 0.0006 | 0.7611 ± 0.0016 |

### Paired bootstrap differences in macro recall (headline users)

| Difference | M | mean [95% CI] | excludes 0 |
|---|---|---|---|
| Two-Tower − Item-CF (re-tuned) | 100 | +0.1119 [+0.1036, +0.1208] | True |
| Two-Tower − Item-CF (re-tuned) | 200 | +0.0862 [+0.0780, +0.0947] | True |
| Two-Tower − Item-CF (re-tuned) | 500 | +0.0349 [+0.0286, +0.0415] | True |
| Two-Tower − Global Item Popularity | 100 | +0.2479 [+0.2373, +0.2583] | True |
| Two-Tower − Global Item Popularity | 200 | +0.2615 [+0.2510, +0.2722] | True |
| Two-Tower − Global Item Popularity | 500 | +0.2049 [+0.1955, +0.2147] | True |
| Item-CF (re-tuned) − Global Item Popularity | 100 | +0.1360 [+0.1281, +0.1436] | True |
| Item-CF (re-tuned) − Global Item Popularity | 200 | +0.1753 [+0.1674, +0.1832] | True |
| Item-CF (re-tuned) − Global Item Popularity | 500 | +0.1701 [+0.1626, +0.1775] | True |

### Cold coverage of the test split (relative to train+valid)

- Test rows 100546; with cold user 0; with cold item 27.
- Users with a relevant item 5767; evaluated warm 5766; cold users on popularity 0.
- Relevant pairs 51747; dropped for cold user 0, cold item 7.
- Fit users without a positive 2 (evaluated: 0); fit items without a positive 190 of 3684.

### Candidate-list diagnostics

| Model | M | share of slots on items without a fit positive | share of zero-score slots | short lists |
|---|---|---|---|---|
| Global Item Popularity | 100 | 0.0000 | - | 0 |
| Global Item Popularity | 200 | 0.0000 | - | 0 |
| Global Item Popularity | 500 | 0.0000 | - | 0 |
| Item-CF (re-tuned) | 100 | 0.0000 | 0.0000 | 0 |
| Item-CF (re-tuned) | 200 | 0.0000 | 0.0000 | 0 |
| Item-CF (re-tuned) | 500 | 0.0000 | 0.0001 | 0 |
| Two-Tower | 100 | 0.0154 | - | 0 |
| Two-Tower | 200 | 0.0169 | - | 0 |
| Two-Tower | 500 | 0.0231 | - | 0 |

### Validation grid (selection data)

| Model | params | recall@100 | best epoch / run |
|---|---|---|---|
| Item-CF | {'k_neighbors': 20, 'shrink': 0} | 0.4168 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 10} | 0.4164 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 50} | 0.4128 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 100} | 0.4083 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 200} | 0.4015 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 0} | 0.4247 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 10} | 0.4246 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 50} | 0.4235 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 100} | 0.4208 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 200} | 0.4119 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 0} | 0.4249 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 10} | 0.4262 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 50} | 0.4227 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 100} | 0.4156 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 200} | 0.4060 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 0} | 0.4179 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 10} | 0.4175 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 50} | 0.4120 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 100} | 0.4034 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 200} | 0.3918 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 0} | 0.4035 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 10} | 0.4007 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 50} | 0.3918 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 100} | 0.3834 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 200} | 0.3715 | - |
| Two-Tower | {'dim': 64, 'temperature': 0.05, 'lr': 0.001} | 0.5194 | 16 / 21 |
| Two-Tower | {'dim': 64, 'temperature': 0.05, 'lr': 0.003} | 0.5302 | 15 / 20 |
| Two-Tower | {'dim': 64, 'temperature': 0.1, 'lr': 0.001} | 0.5316 | 25 / 30 |
| Two-Tower | {'dim': 64, 'temperature': 0.1, 'lr': 0.003} | 0.5418 | 24 / 29 |
| Two-Tower | {'dim': 64, 'temperature': 0.2, 'lr': 0.001} | 0.5061 | 19 / 24 |
| Two-Tower | {'dim': 64, 'temperature': 0.2, 'lr': 0.003} | 0.5163 | 27 / 32 |
| Two-Tower | {'dim': 128, 'temperature': 0.05, 'lr': 0.001} | 0.5259 | 11 / 16 |
| Two-Tower | {'dim': 128, 'temperature': 0.05, 'lr': 0.003} | 0.5311 | 9 / 14 |
| Two-Tower | {'dim': 128, 'temperature': 0.1, 'lr': 0.001} | 0.5463 | 22 / 27 |
| Two-Tower | {'dim': 128, 'temperature': 0.1, 'lr': 0.003} | 0.5488 | 13 / 18 |
| Two-Tower | {'dim': 128, 'temperature': 0.2, 'lr': 0.001} | 0.5223 | 27 / 32 |
| Two-Tower | {'dim': 128, 'temperature': 0.2, 'lr': 0.003} | 0.5232 | 19 / 24 |
| Two-Tower | {'dim': 256, 'temperature': 0.1, 'lr': 0.003} | 0.5517 | 10 / 15 |
| Two-Tower | {'dim': 128, 'temperature': 0.1, 'lr': 0.01} | 0.5451 | 15 / 20 |

## Protocol: global_chronological_robustness

Split sizes {'train': 800164, 'valid': 100024, 'test': 100021}.
Selected on validation (max validation macro candidate recall@100 (headline)): `{'item_cf': {'k_neighbors': 50, 'shrink': 0, 'threshold': 4.0}, 'two_tower': {'dim': 128, 'temperature': 0.4, 'lr': 0.001, 'weight_decay': 1e-05, 'batch_size': 2048, 'dropout': 0.1, 'history': 50, 'max_epochs': 50, 'patience': 5, 'min_delta': 0.0001, 'seed': 42, 'threshold': 4.0, 'selection_budget': 100, 'budgets': [100, 200, 500], 'deterministic': True}, 'two_tower_best_epoch': 2}`.
Grid edges: `{'item_cf': {'shrink': {'side': 'low', 'rising': True, 'extended_to': None, 'final_best_at_extension': False}}, 'two_tower': {'dim': {'side': 'high', 'rising': True, 'extended_to': 256, 'final_best_at_extension': False}, 'temperature': {'side': 'high', 'rising': True, 'extended_to': 0.4, 'final_best_at_extension': True}, 'lr': {'side': 'low', 'rising': True, 'extended_to': 0.0003, 'final_best_at_extension': False}}}`.
Determinism repeat: `{'same_epoch_count': True, 'identical_curves': True, 'identical_item_embeddings': True, 'max_abs_item_embedding_diff': 0.0, 'max_abs_curve_diff': 0.0, 'deterministic_flag': True, 'device': 'cuda'}`.

### Test candidate recall, headline (warm users, warm relevant items)

| Model | M | users | macro recall | micro recall | macro 95% CI |
|---|---|---|---|---|---|
| Global Item Popularity | 100 | 1158 | 0.2845 | 0.2467 | [0.2734, 0.2959] |
| Global Item Popularity | 200 | 1158 | 0.4131 | 0.3835 | [0.4011, 0.4256] |
| Global Item Popularity | 500 | 1158 | 0.6398 | 0.6268 | [0.6270, 0.6524] |
| Item-CF (re-tuned) | 100 | 1158 | 0.3168 | 0.2583 | [0.3045, 0.3292] |
| Item-CF (re-tuned) | 200 | 1158 | 0.4620 | 0.4020 | [0.4489, 0.4753] |
| Item-CF (re-tuned) | 500 | 1158 | 0.7070 | 0.6523 | [0.6945, 0.7191] |
| Two-Tower | 100 | 1158 | 0.2939 ± 0.0023 | 0.2516 ± 0.0020 | [0.2809, 0.3042] |
| Two-Tower | 200 | 1158 | 0.4371 ± 0.0026 | 0.3943 ± 0.0019 | [0.4208, 0.4468] |
| Two-Tower | 500 | 1158 | 0.6774 ± 0.0027 | 0.6478 ± 0.0016 | [0.6613, 0.6858] |

### Test candidate recall, all relevant items (cold users: popularity list; cold items unreachable)

| Model | M | users | macro recall | micro recall |
|---|---|---|---|---|
| Global Item Popularity | 100 | 1188 | 0.2854 | 0.2484 |
| Global Item Popularity | 200 | 1188 | 0.4145 | 0.3854 |
| Global Item Popularity | 500 | 1188 | 0.6405 | 0.6288 |
| Item-CF (re-tuned) | 100 | 1188 | 0.3168 | 0.2594 |
| Item-CF (re-tuned) | 200 | 1188 | 0.4621 | 0.4030 |
| Item-CF (re-tuned) | 500 | 1188 | 0.7060 | 0.6531 |
| Two-Tower | 100 | 1188 | 0.2944 ± 0.0022 | 0.2531 ± 0.0019 |
| Two-Tower | 200 | 1188 | 0.4379 ± 0.0025 | 0.3957 ± 0.0018 |
| Two-Tower | 500 | 1188 | 0.6772 ± 0.0027 | 0.6489 ± 0.0016 |

### Paired bootstrap differences in macro recall (headline users)

| Difference | M | mean [95% CI] | excludes 0 |
|---|---|---|---|
| Two-Tower − Item-CF (re-tuned) | 100 | -0.0244 [-0.0344, -0.0148] | True |
| Two-Tower − Item-CF (re-tuned) | 200 | -0.0282 [-0.0382, -0.0186] | True |
| Two-Tower − Item-CF (re-tuned) | 500 | -0.0333 [-0.0445, -0.0223] | True |
| Two-Tower − Global Item Popularity | 100 | +0.0079 [-0.0016, +0.0169] | False |
| Two-Tower − Global Item Popularity | 200 | +0.0206 [+0.0103, +0.0308] | True |
| Two-Tower − Global Item Popularity | 500 | +0.0339 [+0.0240, +0.0438] | True |
| Item-CF (re-tuned) − Global Item Popularity | 100 | +0.0323 [+0.0221, +0.0426] | True |
| Item-CF (re-tuned) − Global Item Popularity | 200 | +0.0488 [+0.0378, +0.0602] | True |
| Item-CF (re-tuned) − Global Item Popularity | 500 | +0.0672 [+0.0560, +0.0787] | True |

### Cold coverage of the test split (relative to train+valid)

- Test rows 100021; with cold user 4209; with cold item 90.
- Users with a relevant item 1188; evaluated warm 1158; cold users on popularity 29.
- Relevant pairs 54452; dropped for cold user 2345, cold item 44.
- Fit users without a positive 4 (evaluated: 2); fit items without a positive 187 of 3678.

### Candidate-list diagnostics

| Model | M | share of slots on items without a fit positive | share of zero-score slots | short lists |
|---|---|---|---|---|
| Global Item Popularity | 100 | 0.0000 | - | 0 |
| Global Item Popularity | 200 | 0.0000 | - | 0 |
| Global Item Popularity | 500 | 0.0000 | - | 0 |
| Item-CF (re-tuned) | 100 | 0.0001 | 0.0028 | 0 |
| Item-CF (re-tuned) | 200 | 0.0002 | 0.0047 | 0 |
| Item-CF (re-tuned) | 500 | 0.0006 | 0.0156 | 0 |
| Two-Tower | 100 | 0.0002 | - | 0 |
| Two-Tower | 200 | 0.0005 | - | 0 |
| Two-Tower | 500 | 0.0016 | - | 0 |

### Validation grid (selection data)

| Model | params | recall@100 | best epoch / run |
|---|---|---|---|
| Item-CF | {'k_neighbors': 20, 'shrink': 0} | 0.3018 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 10} | 0.3085 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 50} | 0.3060 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 100} | 0.3045 | - |
| Item-CF | {'k_neighbors': 20, 'shrink': 200} | 0.3062 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 0} | 0.3189 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 10} | 0.3151 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 50} | 0.3180 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 100} | 0.3128 | - |
| Item-CF | {'k_neighbors': 50, 'shrink': 200} | 0.3161 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 0} | 0.3043 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 10} | 0.3036 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 50} | 0.3057 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 100} | 0.3046 | - |
| Item-CF | {'k_neighbors': 100, 'shrink': 200} | 0.3080 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 0} | 0.2956 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 10} | 0.2942 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 50} | 0.2951 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 100} | 0.3005 | - |
| Item-CF | {'k_neighbors': 200, 'shrink': 200} | 0.3025 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 0} | 0.3036 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 10} | 0.2998 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 50} | 0.2928 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 100} | 0.2945 | - |
| Item-CF | {'k_neighbors': 400, 'shrink': 200} | 0.2951 | - |
| Two-Tower | {'dim': 64, 'temperature': 0.05, 'lr': 0.001} | 0.2919 | 5 / 10 |
| Two-Tower | {'dim': 64, 'temperature': 0.05, 'lr': 0.003} | 0.2906 | 4 / 9 |
| Two-Tower | {'dim': 64, 'temperature': 0.1, 'lr': 0.001} | 0.2957 | 11 / 16 |
| Two-Tower | {'dim': 64, 'temperature': 0.1, 'lr': 0.003} | 0.2987 | 3 / 8 |
| Two-Tower | {'dim': 64, 'temperature': 0.2, 'lr': 0.001} | 0.3024 | 10 / 15 |
| Two-Tower | {'dim': 64, 'temperature': 0.2, 'lr': 0.003} | 0.2964 | 4 / 9 |
| Two-Tower | {'dim': 128, 'temperature': 0.05, 'lr': 0.001} | 0.2951 | 4 / 9 |
| Two-Tower | {'dim': 128, 'temperature': 0.05, 'lr': 0.003} | 0.2936 | 2 / 7 |
| Two-Tower | {'dim': 128, 'temperature': 0.1, 'lr': 0.001} | 0.2972 | 8 / 13 |
| Two-Tower | {'dim': 128, 'temperature': 0.1, 'lr': 0.003} | 0.2927 | 4 / 9 |
| Two-Tower | {'dim': 128, 'temperature': 0.2, 'lr': 0.001} | 0.3049 | 11 / 16 |
| Two-Tower | {'dim': 128, 'temperature': 0.2, 'lr': 0.003} | 0.2961 | 3 / 8 |
| Two-Tower | {'dim': 256, 'temperature': 0.2, 'lr': 0.001} | 0.2982 | 4 / 9 |
| Two-Tower | {'dim': 128, 'temperature': 0.4, 'lr': 0.001} | 0.3057 | 2 / 7 |
| Two-Tower | {'dim': 128, 'temperature': 0.2, 'lr': 0.0003} | 0.3004 | 2 / 7 |
