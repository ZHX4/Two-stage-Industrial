# EXPERIMENT_LOG

Only executed runs are recorded. Model-quality experiments: none yet.

## 2026-11-27 — DATA-PROFILE-001: ml-1m profiling and split diagnostics (not a model experiment)
- Code: `scripts/profile_dataset.py` at the working-tree state of Phase 1/2 (uncommitted, no commit hash exists yet).
- Command: `python scripts/profile_dataset.py --dataset ml-1m --source <ml-1m.zip>` (venv Python 3.12.3, pandas 3.1.1, numpy 2.5.5). Output `outputs/local/profile.json` (git-ignored).
- Host: cloud VM, 4 vCPU, 15 GiB RAM, no GPU. Seeds: none (deterministic, no randomness).
- Leakage checks passed for both protocols: no (user,item) overlap; global: train < valid < test in time; per-user: train ≤ valid ≤ test per user.
- Global temporal 80/10/10: cuts at 975,768,738 and 978,133,414; sizes train 800,164 / valid 100,024 / test 100,021.
- **Finding (global split, ML-1M):** 76.2% of validation rows (76,176 of 100,024; 611 users) and 19.3% of test rows (19,326; 200 users) belong to users with no training history. Only 492 validation users and 992 test users keep a warm relevant item (`rating>=4`). Users in ML-1M all joined in 2000, so a calendar cutoff mostly splits users, not their histories.
- Per-user chronological (10%/10%, min 5 interactions): train 800,309 / valid 99,950 / test 99,950; 0 cold users; 5,793 valid and 5,776 test users evaluated. Cold items 13 relevant test pairs dropped.
- Unit tests: `pytest` 22 passed + 1 skipped without the real archive; 23 passed with `RECSYS_ML1M_PATH` set.

## 2026-11-27 — BASELINES-ML1M-001: Phase 3 classical baselines (primary + secondary protocol)
- **Command:** `python scripts/run_baselines.py --config configs/baselines_ml1m.yaml --out outputs/results/baselines_ml1m_run1` with `RECSYS_ML1M_PATH` = the attached `ml-1m.zip` (sha256 `a6898adb…c54e20`). Wall time about 22 min (20:01–20:23 UTC); the exit code was not captured (started with nohup), but the process ended with its final "written to …" line, produced all outputs and the log contains no traceback, warning or error line.
- **Config:** `configs/baselines_ml1m.yaml`, fingerprint `423a85b6b14b` (copy stored beside the results). Result files: `outputs/results/baselines_ml1m_run1/{results.json,tables.md,config.yaml}`.
- **Code state:** uncommitted working tree; `src/` sha256 (first 16 hex) at run time `3d81ca68c9ee98d0`. Known metadata defect: `results.json` stores `git_commit: "HEAD"` (the git call printed the literal `HEAD` because no commit exists); it means "no commit". Fixed afterwards in `tracking.py`; the stored file was left untouched.
- **Host:** cloud VM, 4 vCPU Intel Xeon 2.1 GHz, 15 GiB RAM, no GPU, Python 3.12.3, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1.
- **Protocols (evaluated separately, each with its own validation-only tuning):**
  - PRIMARY `per_user_chronological_warm_start`: per user earliest 80% train / next 10% valid / latest 10% test. Sizes 800,309 / 99,950 / 99,950.
  - SECONDARY `global_chronological_robustness`: 80/10/10 by timestamp (cuts 975,768,738 and 978,133,414). Sizes 800,164 / 100,024 / 100,021.
- **Procedure:** tune on valid with models fit on train; freeze; refit on train+valid; evaluate test once. Seeds 42/123/2026 for Biased MF and Random (MF tuning used seed 42). Positive = rating >= 4; K = 10; macro over users; Recall denominator = relevant items (headline: warm only).
- **Results:** see the tables in `docs/PHASE3_REPORT.md` (copied verbatim from `tables.md`).
- **Post-run verification (VERIFY-001):** (a) test-stage Popularity and Item-CF re-fitted in a separate process reproduce the stored Recall@10/nDCG@10 exactly (0.05019739678904313 / 0.05779962157954237 and 0.08700039284904686 / 0.08853546586448621); (b) Popularity recommended 0 already-seen items across all 6,040 users; (c) new regression test `test_selection_and_validation_results_independent_of_test_labels` passes, and fails when a test-dependent term is injected into the selection (mutation check, reverted); (d) isolated per-model timing/memory runs (below).
- **Isolated fit/inference measurements (per-user train split, one fresh process each, 1 thread-pool default):**

| Model | fit s | recommend all 6,040 users s (batch 1,024) | RSS before fit MiB | RSS after fit MiB | peak RSS MiB |
|---|---|---|---|---|---|
| Popularity | 0.3 | 1.32 | 362 | 363 | 391 |
| Item-CF (k=200, shrink=0) | 3.1 | 2.82 | 362 | 465 | 876 |
| Biased MF (f=8) | 7.1 | 1.58 | 362 | 364 | 412 |
| Biased MF (f=64) | 34.2 | 1.58 | 362 | 364 | 1,146 |

  The 362 MiB baseline is the Python process holding the loaded ML-1M frames. The `peak RSS` column in `tables.md` is cumulative for the whole run, not per model; use this table for per-model memory.
- **ALS convergence (train RMSE by sweep):** f=8: 0.8935 → 0.7745 over 15 sweeps (last step -0.0004); f=64: 0.8021 → 0.5883 (last step -0.0006). Training error was still decreasing slowly at sweep 15, so the models are close to, not at, convergence. The number of sweeps was fixed, not tuned.

## 2026-11-27 — Phase 3.1 entries (MovieLens 1M only; run1 above is preserved unchanged, md5 `228a63a9d61eabe1fd3caec28b688214`)

### SPLIT-TIE-AUDIT-001 (data diagnostics, no model)
- Legacy per-user split (`tie_safe=False`): 5,731 (user, timestamp) groups divided across partitions. Tie-safe split: 0. Global split: 0 shared timestamps, 0 divided groups.
- Tie-safe sizes 799,023 / 100,640 / 100,546 (79.89% / 10.06% / 10.05%); 6,039 users split, 1 user train-only (< 3 distinct timestamps); 557 users with a part off by > 5 pp (max 56 pp).

### ITEMCF-COMPARE-001
- `python scripts/compare_item_cf.py --source <ml-1m.zip>` -> `outputs/results/phase3_1_item_cf_comparison.json`. Blocked sparse top-k Item-CF vs dense reference, three configurations, all 6,040 users: top-10 lists identical (6,040/6,040 each), max score difference 0.0. Peak RSS above pre-fit 513/513/514 MiB (dense) vs 95/60/112 MiB (blocked); fit 1.75/1.72/1.70 s vs 1.49/1.32/1.48 s.

### BASELINES-ML1M-002 (run id `baselines_ml1m_phase3_1_run2`)
- Command: `python scripts/run_tracked.py --out outputs/results/baselines_ml1m_phase3_1_run2 -- python scripts/run_baselines.py --config configs/baselines_ml1m.yaml --run-id baselines_ml1m_phase3_1_run2 --out outputs/results/baselines_ml1m_phase3_1_run2` with `RECSYS_ML1M_PATH` = the attached archive.
- **Exit code 0** (`process.json`), started 21:02:24 UTC, wall 1,781.6 s, 0 error/warning lines in `run.log`.
- Config fingerprint `9c8a9ce611e4` (`configs/baselines_ml1m.yaml`; the Phase 3 config is kept as `configs/legacy/baselines_ml1m_phase3_run1.yaml`). Source manifest tree sha256 `5e1e75c59f5db527…` (36 files); git commit null, branch `claude/happy-curie-9qiug9`, tree not clean; dataset sha256 `a6898adb…c54e20`.
- Protocols: PRIMARY per-user chronological warm-start, tie-safe, 80/10/10; SECONDARY global chronological. Item-CF grid 5×5; Biased MF grid 6×4 with validation-RMSE early stopping (max 80 sweeps, patience 3, min_delta 1e-4); seeds 42/123/2026; bootstrap 10,000 resamples, seed 0. Results: `docs/PHASE3_1_REPORT.md`, `tables.md`, `results.json`.
- Selections (validation only): per-user Item-CF k=400 shrink=0, MF RMSE f=8 reg=0.05 (25 sweeps), MF nDCG f=128 reg=0.05 (7 sweeps); global Item-CF k=400 shrink=200, MF RMSE f=128 reg=0.1 (11 sweeps), MF nDCG f=128 reg=0.05 (5 sweeps). 0/24 MF fits per protocol hit the sweep cap.

### VERIFY-002 (independent recomputation in separate processes)
- Refactored Item-CF (k=200, shrink=0) on the legacy split reproduces run1: Recall 0.08700039284904686, nDCG 0.08853546586448621, 5,777 users.
- Run2 recomputed: Item-CF 0.0819249243134455 / 0.08688449645552997; Popularity 0.05145409505617303 / 0.0595469335550669; Biased MF RMSE-tuned (3 seeds, fixed best sweep) Recall 0.007580, nDCG 0.006544, RMSE 0.872019: all equal to the stored values.
- No source file changed after run2 started (file-by-file hash comparison); `scripts/measure_models.py` was added afterwards.

### MEASURE-001 (`python scripts/measure_models.py --source <ml-1m.zip>` -> `outputs/results/phase3_1_measurements.json`)
- Isolated fresh process per model, tie-safe per-user train split. fit s / recommend all users s / peak above pre-fit MiB: Popularity 0.3 / 1.29 / 58; Item-CF blocked (400,0) 1.4 / 2.57 / 111; Item-CF dense reference (400,0) 1.7 / 2.49 / 514; Biased MF f=8 25 sweeps 10.3 / 1.43 / 99; f=128 7 sweeps 32.2 / 1.50 / 1,563; f=128 11 sweeps 52.5 / 1.57 / 1,563.

## 2026-11-27 — ENV-VERIFY-001: local Windows environment verification (not a model experiment)
- Host: Windows 11, Ryzen 5 5600G, 15.8 GiB RAM, RTX 3060 12 GB (driver 621.40), Python 3.12.13, PyTorch 2.15.0+cu132 (CUDA 13.2, cuDNN 92600). Git commit `147585f`, branch `main`, tree clean when checks started. Details: `docs/ENVIRONMENT_AUDIT.md`.
- `python scripts/check_environment.py --json` exit 0; `python -m pytest -q -rs` with `RECSYS_ML1M_PATH`: 78 passed, exit 0; `pip check` exit 0.
- `python scripts/profile_dataset.py --dataset ml-1m --source <RECSYS_ML1M_PATH> --out <temporary dir>` exit 0; `ml-1m.zip` SHA-256 `a6898adb…c54e20`; protocol sections equal the earlier local profile.
- GPU check (temporary script, not committed): 2048×2048 matmul seed 0, relative error 8.1e-07 against CPU float64; bf16 backward finite; exit 0.
- `scripts/verify_manifest.py` on run2: 33 files reported changed; all 36 manifest hashes match committed blobs and LF-normalised files (CRLF checkout, Q14).
- No model was trained and no package was installed.

## 2026-11-28 — Phase 4 smoke attempts (no model trained)
- Code: uncommitted Phase 4 working tree on `6909808`; tests 97 passed before the attempts (78 earlier + 19 new, CUDA determinism test included).
- `two_tower_ml1m_smoke1`: **failed, exit 1**, `ModuleNotFoundError: torch`: the tracked runner's child `python` resolved to the base interpreter. Record kept locally in the git-ignored `outputs/local/two_tower_ml1m_smoke1_failed/` (its log contains a machine path).
- `two_tower_ml1m_smoke2`: **stopped by the preflight memory gate, exit 3**: free commit 2.56 GiB < 3.0 GiB inside the process (free physical 2.96 GiB); process peak commit 1.29 GiB; GPU allocation 0; 0.7 s. Record: `outputs/results/two_tower_ml1m_smoke2/` (uncommitted).
- Diagnostic (temporary script): importing PyTorch commits about 1.25 GiB, CUDA context and one matmul bring the process to 1.66 GiB. System commit limit 32.57 GiB; largest consumers by private bytes: Opera 7.6 GiB, Claude 3.9 GiB, node 1.8 GiB.

## 2026-11-28 — Phase 4 smoke runs after memory was freed
- Host for all entries below: Windows 11, Ryzen 5 5600G, 15.8 GiB RAM, RTX 3060 12 GB (driver 621.40), Python 3.12.13, PyTorch 2.15.0+cu132 (CUDA 13.2). Git `6909808`, uncommitted Phase 4 tree. Seed 42.
- Command form: `.venv\Scripts\python.exe scripts\run_tracked.py --out outputs\results\<id> -- .venv\Scripts\python.exe scripts\run_retrieval.py --config configs/two_tower_ml1m.yaml --run-id <id> --out outputs/results/<id> --smoke`
- `two_tower_ml1m_smoke3`: exit 0, all gates passed (code before the per-training RAM gate; kept locally, uncommitted).
- `two_tower_ml1m_smoke4`: exit 0, 24.7 s, all gates passed, same source manifest as run1. Validation Recall@100: Popularity 0.2708, Item-CF (k=800) 0.4035, Two-Tower (d=128, 2 epochs) 0.4781; losses 7.1346, 6.3391 (identical to smoke3). Peak GPU allocation 0.35 GiB; lowest available RAM 6.01 GiB; worst-case projection 2.28 h.

## 2026-11-28 — TWO-TOWER-ML1M-001 (run id `two_tower_ml1m_run1`)
- Same command form without `--smoke`. **Exit code 0**, wall 1,832.5 s (23:38:33 to 00:09:05 UTC). Config fingerprint `ea1d6b62d06b`; seeds: tuning 42, test 42/123/2026, bootstrap 0. Dataset `ml-1m.zip` (`RECSYS_ML1M_PATH`), SHA-256 `a6898adb…c54e20`. Source manifest `d15b3e4a3ce63ba5…` (47 files), unchanged during the run.
- Resources: lowest available RAM 6.56 GiB, lowest at a training start 8.00 GiB (37 trainings, 0 pauses); process peak working set 1.20 GiB; PyTorch peak GPU allocated 0.73 GiB; device memory peak 1,923 MiB; GPU utilization mean 38%, max 99%.
- Results and selections: `docs/PHASE4_REPORT.md`, `outputs/results/two_tower_ml1m_run1/tables.md`.
- VERIFY-003: `python scripts/verify_retrieval.py outputs/results/two_tower_ml1m_run1` exit 0: 30 values recomputed, max difference 1.1e-16, 26 artifact hashes match. Popularity and Item-CF top-10 on the same splits reproduce the Phase 3.1 stored Recall@10/nDCG@10 exactly. `python -m pytest -q`: 101 passed. Leakage mutation check failed the guard test as intended, then reverted.
- Large artifacts (not in Git), `RECSYS_ARTIFACT_ROOT/two_tower/two_tower_ml1m_run1/`, about 86 MB; sizes and SHA-256 of every test artifact are in `results.json`. Final checkpoints:

| File | Bytes | SHA-256 |
|---|---|---|
| per_user_chronological_warm_start_seed42.pt | 12656533 | ac4b05f6bfffa673e04709ecdff7c1866bb94868140928fbdf30dab7f7c4e199 |
| per_user_chronological_warm_start_seed123.pt | 12656549 | be2001117d138578e7275362ef016a8a7003557f6fd69552afe217f05fb23537 |
| per_user_chronological_warm_start_seed2026.pt | 12656565 | a1af1204dfc0549c8c33e7e8f294172a4e9f1622b4b3efd80d7743140b007c6d |
| global_chronological_robustness_seed42.pt | 5671733 | ba3f33f98f87f351f95ede1809a40b0937c52c37301c9f807ccca27312e7a1ec |
| global_chronological_robustness_seed123.pt | 5671749 | 1397d075baf4e86416352aa16debe992faa7475d986f89ba747b48e24993aac2 |
| global_chronological_robustness_seed2026.pt | 5671765 | c4939b1c8dd80197fbc0ad3b442d8bbec21f44cba5ceb499d3d4c5fef15819ff |
