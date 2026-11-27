# Phase 3.1 report — tie-safe splits, blocked Item-CF, MF convergence, provenance, statistics

All numbers come from executed code: run `baselines_ml1m_phase3_1_run2` (`outputs/results/baselines_ml1m_phase3_1_run2/{results.json,tables.md,config.yaml,process.json,run.log}`), `outputs/results/phase3_1_item_cf_comparison.json`, `outputs/results/phase3_1_measurements.json`, or the verification runs listed in `docs/EXPERIMENT_LOG.md`. Run1 (Phase 3) is preserved byte-for-byte (`results.json` md5 `228a63a9d61eabe1fd3caec28b688214`, unchanged). Nothing was committed or pushed. MovieLens 1M only; no new dependency.

## 0. Run record
- Command: `python scripts/run_tracked.py --out outputs/results/baselines_ml1m_phase3_1_run2 -- python scripts/run_baselines.py --config configs/baselines_ml1m.yaml --run-id baselines_ml1m_phase3_1_run2 ...`
- **Exit code 0**, status `completed`, wall 1,781.6 s (21:02:24–21:32:06 UTC), captured by `scripts/run_tracked.py` (`process.json`); the log has 0 error/warning/traceback lines.
- Provenance stored in `results.json`: `git.commit = null` (no commit exists), branch `claude/happy-curie-9qiug9`, working tree not clean (89 untracked, 0 modified), source manifest of 36 files, tree sha256 `5e1e75c59f5db527…`, config fingerprint `9c8a9ce611e4`, dataset archive sha256 `a6898adb…c54e20`. No source file changed after the run (compared file by file); only `scripts/measure_models.py` was added.
- Host: 4 vCPU Intel Xeon 2.1 GHz, 15 GiB RAM, no GPU, Python 3.12.3, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1.

## 1. Task 1 — timestamp-tie-safe splitting
**Defect (measured):** the Phase 3 per-user split divided 5,731 (user, timestamp) groups across partitions (legacy split on ML-1M).
**Fix:** per user, interactions are grouped by distinct timestamp; boundaries are chosen between groups so the cumulative train and train+valid counts are as close as possible to 80% / 90% (exact O(m) search, ties toward the smaller boundary); users with fewer than 3 distinct timestamps (needed for non-empty train, valid, test) or fewer than 5 interactions stay entirely in train and are counted. The legacy behaviour is kept behind `tie_safe=False` only for reproduction. Strict check `assert_per_user_strict_time_order` (max train < min valid, max valid < min test, per user) runs in every experiment.
**ML-1M result (per-user tie-safe):** train / valid / test = 799,023 / 100,640 / 100,546 rows = 79.89% / 10.06% / 10.05% (target 80/10/10); tied groups across partitions = 0; 6,039 users split, 1 user train-only (fewer than 3 distinct timestamps). Deviation from the target is documented, not hidden: mean per-user absolute deviation train 1.46 pp, valid 1.56 pp, test 1.18 pp; 557 users have at least one part off by more than 5 pp; the worst user is off by 56 pp (train share), because of large same-second bursts.
**Global split:** timestamps are cut at two cut values with ties assigned to the later partition, so no timestamp is shared between partitions. Verified on ML-1M: 0 shared timestamps and 0 divided (user, timestamp) groups. The issue never existed there.
**Tests** (`tests/test_tie_safe_split.py`, 9): legacy split does divide ties (fixture), tie-safe does not; hand-built boundary case; large burst stays whole and the deviation is recorded; users with too few distinct timestamps; min-interaction rule; near-target proportions; brute-force optimality of the boundary search on 200 random cases; global split never shares a timestamp; the strict check detects a tie-straddling split.

## 2. Task 2 — blocked top-K sparse Item-CF
Same definitions as before (binary positives at rating >= 4; `sim = co/(sqrt(n_i n_j)+shrink)`; zero diagonal; stable tie-break by item index; top-k neighbours). Implementation: `H^T[block] @ H` is computed for a block of 512 items, turned into similarities, pruned to top-k, and only the retained neighbours are stored in a CSR matrix (at most k per item); no full dense matrix exists. The dense Phase 3 code is kept as `item_cf_reference.py` for validation only.
**Comparison on ML-1M** (train split of the tie-safe per-user protocol, all 6,040 users, each implementation in a fresh process):

| k, shrink | identical top-10 lists | max abs score difference (500 users) | peak RSS above pre-fit, dense → blocked | fit s, dense → blocked | recommend all users s, dense → blocked |
|---|---|---|---|---|---|
| 200, 0 | 6,040 / 6,040 | 0.0 | 513 → 95 MiB | 1.75 → 1.49 | 2.41 → 2.13 |
| 50, 10 | 6,040 / 6,040 | 0.0 | 513 → 60 MiB | 1.72 → 1.32 | 2.36 → 1.47 |
| 400, 200 | 6,040 / 6,040 | 0.0 | 514 → 112 MiB | 1.70 → 1.48 | 2.80 → 2.84 |

Stored similarity entries: 13,446,889 (dense) vs 680,379 / 172,330 / 1,335,168 (blocked). In addition, the refactored Item-CF on the legacy split reproduces run1's stored test metrics exactly (Recall 0.08700039284904686, nDCG 0.08853546586448621, 5,777 users).
**Tests** (`tests/test_item_cf_blocked.py`, 19 cases): similarity matrix equal to the dense reference for k in {1, 5, 10, 200}, shrink in {0, 3, 10}, block sizes {1, 7, 512}; identical recommendations and scores; storage bounded by k per item and not dense; hand-computed similarity and shrinkage; seen-item exclusion and deterministic ties; parameter validation.
**Remaining limitation:** row sorting is still O(n_items² log n_items) time (acceptable for ML-1M, untested above it); the memory gain was measured on ML-1M only.

## 3. Task 3 — Biased MF convergence
**Investigation (Phase 3 evidence + new curves):** with 15 sweeps the training RMSE was still falling by 0.0004–0.0006 per sweep (run1 isolated fits). Low-regularisation, high-factor models overfit within a few sweeps, which fixed 15 sweeps hid.
**Change:** `BiasedMF.fit(train, valid)` records train and validation RMSE per sweep and stops after `patience=3` sweeps without a validation-RMSE improvement of at least `min_delta=1e-4` (max 80 sweeps), restoring the best sweep. The stopping signal is validation RMSE on warm pairs only; test data is never used, and the final model on train+valid is refitted with exactly the validation-found `best_sweep` and no validation frame. Selection stays separate: RMSE-tuned (minimum validation RMSE) and nDCG-tuned (maximum validation nDCG@10). Unit tests cover curves, best-sweep restoration, no effect of validation on the fit, determinism, and that a fixed-sweep refit reproduces the early-stopped model. The regression test that alters only test labels (Phase 3) still passes.
**Search space — expanded only where run1 validation justified it:** Item-CF k_neighbors {20, 50, 100, 200, **400**} × shrink {0, 10, 50, 100, **200**} (global-protocol validation nDCG was rising at the old edges in both); MF n_factors {0, 8, 16, 32, 64, **128**} (validation nDCG rose monotonically to the old edge at reg=0.05 in both protocols) × reg {0.02, 0.05, 0.1, 0.2} (unchanged: best reg was interior). Per-user Item-CF showed a plateau between k=100 and 200 in run1 (+0.0001), so no further k expansion was justified by that protocol alone.
**Outcome:** 0 of 24 fits per protocol reached the 80-sweep cap; all stopped early.

| Protocol | Selection | factors | reg | sweeps run | best sweep | train RMSE @best | valid RMSE @best |
|---|---|---|---|---|---|---|---|
| per-user | RMSE-tuned | 8 | 0.05 | 25 | 25 | 0.7727 | 0.8667 |
| per-user | nDCG-tuned | 128 | 0.05 | 9 | 7 | 0.5429 | 0.8701 |
| global | RMSE-tuned | 128 | 0.1 | 11 | 11 | 0.7852 | 0.8595 |
| global | nDCG-tuned | 128 | 0.05 | 8 | 5 | 0.5626 | 0.8612 |

Validation nDCG@10 versus sweep (diagnostic, validation only): the nDCG-tuned models peak at sweep 6 (per-user 0.0297; global 0.0683) and fall slightly by sweep 8, matching the RMSE-based stopping point (7 and 5). The per-user RMSE-tuned model's nDCG keeps creeping up (0.0055 at sweep 8 → 0.0063 at 24), irrelevant for its selection. The per-user RMSE-tuned run stopped at sweep 25 with the best sweep equal to the last: its validation RMSE was still improving, but by less than 1e-4 per sweep for 3 sweeps, i.e. convergence is defined by that tolerance, not exact.

## 4. Task 4 — provenance
`git_commit` is now `null` when no commit exists (never `HEAD`); stored with branch, working-tree status (clean flag, untracked and modified counts), a SHA-256 manifest of all `src/**/*.py`, `scripts/*.py`, `configs/*.yaml` and `pytest.ini` plus a tree hash, the config fingerprint, dataset archive hash and environment. Each run gets a unique run id and refuses to overwrite an existing result; `scripts/run_tracked.py` runs the experiment as a child process and writes its real exit code, PID, times and combined log to `process.json`/`run.log` (tests: exit 0 recorded, exit 3 recorded as `failed`, a used directory is refused). Run1 is untouched; its `git_commit: "HEAD"` defect remains documented in the log.

## 5. Task 5 — statistics
Method: percentile bootstrap over users (users resampled with replacement; macro mean of per-user values); paired version resamples the same users for both models and bootstraps the mean of per-user differences; 95% intervals; **10,000 resamples; seed 0**; computed in chunks. Model rows use the first seed's per-user vectors; ± is the standard deviation over seeds 42/123/2026 for seeded models.

### 5a. PRIMARY protocol: per-user chronological warm-start, tie-safe (test, 5,766 evaluated users)
| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random | 0.0028 ± 0.0001 | 0.0031 ± 0.0003 | [0.0026, 0.0038] | −0.0837 [−0.0879, −0.0796] |
| Global Item Popularity | 0.0515 | 0.0595 | [0.0564, 0.0628] | −0.0273 [−0.0309, −0.0238] |
| **Item-CF** (k=400, shrink=0) | **0.0819** | **0.0869** | [0.0829, 0.0911] | – |
| Biased MF, RMSE-tuned (f=8, reg=0.05, 25 sweeps) | 0.0076 ± 0.0004 | 0.0065 ± 0.0003 | [0.0059, 0.0076] | −0.0801 [−0.0842, −0.0763] |
| Biased MF, nDCG-tuned (f=128, reg=0.05, 7 sweeps) | 0.0274 ± 0.0002 | 0.0305 ± 0.0005 | [0.0289, 0.0333] | −0.0558 [−0.0597, −0.0520] |

**Paired bootstrap, Item-CF minus Popularity (5,766 users, 10,000 resamples, seed 0):** Recall@10 **+0.0305 [+0.0264, +0.0346]**; nDCG@10 **+0.0273 [+0.0238, +0.0309]**; both intervals exclude 0.
Rating prediction (test): global mean RMSE 1.1615 / MAE 0.9587; Biased MF RMSE-tuned RMSE 0.8720 ± 0.0003 / MAE 0.6820 ± 0.0002; nDCG-tuned 0.8752 ± 0.0004 / 0.6863 ± 0.0003 (warm pairs).

### 5b. SECONDARY protocol: global chronological robustness (test, 1,158 evaluated users)
| Model | Recall@10 | nDCG@10 | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |
|---|---|---|---|---|
| Random | 0.0027 ± 0.0005 | 0.0138 ± 0.0006 | [0.0114, 0.0172] | −0.2316 [−0.2465, −0.2169] |
| Global Item Popularity | 0.0568 | 0.2123 | [0.1977, 0.2268] | −0.0335 [−0.0419, −0.0249] |
| **Item-CF** (k=400, shrink=200) | **0.0666** | **0.2458** | [0.2305, 0.2612] | – |
| Biased MF, RMSE-tuned (f=128, reg=0.1, 11 sweeps) | 0.0179 ± 0.0001 | 0.0454 ± 0.0002 | [0.0403, 0.0506] | −0.2006 [−0.2140, −0.1871] |
| Biased MF, nDCG-tuned (f=128, reg=0.05, 5 sweeps) | 0.0327 ± 0.0011 | 0.1088 ± 0.0012 | [0.0996, 0.1183] | −0.1369 [−0.1492, −0.1246] |

**Paired bootstrap, Item-CF minus Popularity (1,158 users, 10,000 resamples, seed 0):** Recall@10 **+0.0098 [+0.0049, +0.0148]**; nDCG@10 **+0.0335 [+0.0249, +0.0419]**; both exclude 0.
Rating prediction (test): global mean RMSE 1.0893 / MAE 0.9025 (all rows); Biased MF RMSE-tuned 0.8909 / 0.6975 (warm; std 0.0000 to four decimals), nDCG-tuned 0.8971 ± 0.0007 / 0.7017 ± 0.0004.
The two protocols must not be compared with each other (different users, calendar structure and relevant-item counts; in the global test set ~47 relevant items per evaluated user cap Recall@10 near 10/|G|, so nDCG ≫ Recall there).

### 5c. Evaluated users and cold-start coverage (relative to the fit data)
| | Per-user valid | Per-user test | Global valid | Global test |
|---|---|---|---|---|
| Eval rows | 100,640 | 100,546 | 100,024 | 100,021 |
| Rows with a cold user | 0 | 0 | 76,176 | 4,209 |
| Rows with a cold item | 18 | 27 | 17 | 90 |
| Users with ≥1 relevant item | 5,779 | 5,767 | 1,103 | 1,188 |
| Evaluated warm users (headline) | 5,779 | 5,766 | 492 | 1,158 |
| Cold users served by popularity fallback | 0 | 0 | 611 | 29 |
| Relevant pairs total | 53,567 | 51,747 | 57,812 | 54,452 |
| Dropped from headline: cold user / cold item | 0 / 5 | 0 / 7 | 45,159 / 1 | 2,345 / 44 |

### 5d. Selected parameters and criteria (validation only)
| Protocol | Item-CF (max validation nDCG@10) | Biased MF RMSE-tuned (min validation RMSE) | Biased MF nDCG-tuned (max validation nDCG@10) |
|---|---|---|---|
| per-user | k=400, shrink=0 (k at grid edge; plateau: nDCG 0.0912 at k=200 → 0.0914 at k=400) | f=8, reg=0.05, 25 sweeps | f=128, reg=0.05, 7 sweeps (f at grid edge) |
| global | k=400, shrink=200 (both at grid edge) | f=128, reg=0.1, 11 sweeps (f at grid edge) | f=128, reg=0.05, 5 sweeps (f at grid edge) |

### 5e. What changed relative to run1 (same protocol names; not a clean ablation)
Per-user: Item-CF with the old parameters (k=200, shrink=0) scores Recall 0.0870 / nDCG 0.0885 on the legacy split and 0.0845 / 0.0873 on the tie-safe split (split effect alone: −0.0025 / −0.0012; Popularity 0.0502 / 0.0578 → 0.0515 / 0.0595). Validation then selected k=400, which scored 0.0819 / 0.0869 on test, slightly below k=200 on the same split (0.0845 / 0.0873); validation differed by only +0.0002 nDCG, i.e. within noise, and selection was not changed after seeing test. Global (identical split to run1): Item-CF 0.0690 / 0.2429 → 0.0666 / 0.2458; MF nDCG-tuned 0.0261 / 0.0897 → 0.0327 / 0.1088; MF RMSE-tuned 0.0169 / 0.0437 → 0.0179 / 0.0454. The Item-CF advantage over Popularity remains statistically clear in both protocols but is somewhat smaller per-user once ties are removed. That tied (same-second) interactions had favoured Item-CF in the legacy split is plausible but was not separately tested.

## 6. Timing and memory (isolated, one fresh process each; tie-safe per-user train split; CPU)
| Model | fit s | recommend all 6,040 users s (ms/user) | peak RSS above pre-fit (MiB) |
|---|---|---|---|
| Popularity | 0.3 | 1.29 (0.21) | 58 |
| Item-CF blocked, k=400, shrink=0 | 1.4 | 2.57 (0.43) | 111 |
| Item-CF blocked, k=400, shrink=200 | 1.4 | 2.76 (0.46) | 111 |
| Item-CF dense reference, k=400, shrink=0 | 1.7 | 2.49 (0.41) | 514 |
| Biased MF f=8, 25 sweeps | 10.3 | 1.43 (0.24) | 99 |
| Biased MF f=128, 7 sweeps | 32.2 | 1.50 (0.25) | 1,563 |
| Biased MF f=128, 11 sweeps | 52.5 | 1.57 (0.26) | 1,563 |

The full run's cumulative peak RSS was 2,307 MiB (the whole process incl. grids and bootstrap); `tables.md` columns are cumulative, not per model. The large Biased MF f=128 peak (1.56 GiB) is probably caused by gathering `P[u]` and `Q[i]` for all 799k training rows when computing the per-sweep training RMSE (2 × 799,023 × 128 × 8 B ≈ 1.64 GB, matching the observation); this explanation comes from arithmetic and was not confirmed by profiling. It scales with ratings × factors and needs a chunked computation before 10M+.

## 7. Tests
`pytest`: **73 passed, 1 skipped** without the archive; **74 passed** with `RECSYS_ML1M_PATH` set (final numbers repeated in the log).

## 8. Remaining limitations
1. **Grid edges still binding:** global Item-CF k=400 and shrink=200 are both the largest values and validation nDCG was still rising along both axes (e.g. shrink=200 row: 0.1385 at k=100, 0.1399 at k=200, 0.1469 at k=400); MF n_factors=128 is the largest value for three of the four MF selections and validation nDCG was still rising with factors. Another expansion is justified by the same rule but was not run (outside the Phase 3.1 scope).
2. Early stopping uses validation RMSE for both MF selections; for nDCG-tuned configs this coincides closely with the nDCG peak (sweep 6 vs best 7 per-user; 6 vs 5 global) but is not itself an nDCG criterion. The sweep count is found once at seed 42 and reused for the other seeds.
3. Biased MF ranks by predicted rating; it remains a weak top-N baseline. No ranking-oriented MF (BPR, implicit ALS).
4. Biased MF f=128 memory (see Section 6) is not yet optimised.
5. The tie-safe split deviates from 80/10/10 for some users (557 users off by > 5 pp; worst 56 pp); aggregate proportions 79.89/10.06/10.05.
6. The global protocol's validation set has only 492 evaluated users; selection there is noisy and its test headline covers 1,158 users.
7. Single dataset, single positive threshold (4); no sensitivity analysis; uncorrected multiple comparisons; bootstrap resamples users only (no uncertainty over the split itself).
8. Item-CF blocked: row sorting is still quadratic-log in the number of items; untested above ML-1M.
9. Provenance has no commit hash (none exists); reproducibility relies on the source manifest, config, seeds and archive hash. Run1 lacks a captured exit code and carries the wrong `git_commit` value (kept as is).
10. All CPU, single process; the timings are not serving-latency claims.
