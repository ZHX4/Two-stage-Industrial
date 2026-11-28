# Phase 4 hand-off for a local Windows Claude Code session

Status when this file was last updated: Phases 0 to 3.1 are complete and are on `main` in the consolidated initial snapshot (`0ddfd5b`). **Phase 4 has not started.** Primary machine from now on: Abed's local Windows PC (reported: RTX 3060 12 GB, 16 GB RAM; unverified until `scripts/check_environment.py` says so). Follow `docs/LOCAL_SETUP_WINDOWS.md` first.

**Update 2026-11-27:** the environment was verified (`docs/ENVIRONMENT_AUDIT.md`); the detailed Phase 4 proposal is in `docs/PHASE4_PLAN.md` once committed.

**Update 2026-11-28:** Phase 4 is complete (`docs/PHASE4_REPORT.md`); this hand-off is now historical.

## 1. First prompt to paste into the local Claude Code session (Plan mode)
```text
This is a new local Claude Code session on Abed's Windows PC. Follow the "Session initialization" section of CLAUDE.md completely
(read the listed documents, inspect Git, run scripts/check_environment.py, state the current phase and the next authorized action),
and also read docs/PHASE3_REPORT.md, docs/PHASE3_1_REPORT.md and docs/PHASE4_LOCAL_HANDOFF.md.
Then do ENVIRONMENT VERIFICATION ONLY and report:
1. Git: status, branch, remotes, last commits; confirm local main equals origin/main (fast-forward only if behind).
2. python scripts/check_environment.py and nvidia-smi: GPU model, VRAM, driver, RAM, Python version, whether PyTorch is installed and sees CUDA.
3. RECSYS_ML1M_PATH and RECSYS_ARTIFACT_ROOT: set, existing, and the artifact root outside the repository.
4. python -m pytest -q and python scripts/profile_dataset.py --dataset ml-1m --source <the ML-1M path>; report the results.
5. Which packages are missing for Phase 4 (PyTorch with CUDA only) and the exact install commands you propose.
Do NOT install anything, train anything, or start Phase 4 until I approve the environment report.
Do not install FAISS or LightGBM at any point during Phase 4.
```
The environment report may be saved as `docs/ENVIRONMENT_AUDIT.md` (from `docs/ENVIRONMENT_AUDIT_TEMPLATE.md`); that is a completed, verified documentation deliverable and is committed and pushed under the permanent Git policy in `CLAUDE.md`.

## 2. What the local session may and may not do
- **Phase 4 restrictions (unchanged):** (1) environment verification first; (2) no package installation and no training until Abed approves the environment report; (3) after approval only the approved PyTorch (CUDA) build is installed; **FAISS and LightGBM are not installed during Phase 4** (they belong to Phases 5 and 6 and need their own approval); (4) no modification of raw data and no other datasets (100K, 10M, 20M, 25M, 32M, Amazon, RetailRocket, Belief are unverified and out of scope).
- Allowed after the environment report is approved: install the approved PyTorch build into `.venv`, implement Phase 4, train on the GPU, write artifacts to `RECSYS_ARTIFACT_ROOT`.
- **Git (permanent policy in `CLAUDE.md`, replaces the earlier "ask before committing" rule):** when Phase 4 is fully completed and verified (acceptance criteria below met, full test suite passing, experiments run with recorded exit codes, `docs/PROGRESS.md`, `docs/EXPERIMENT_LOG.md`, `docs/PROJECT_HISTORY.md`, decision register and a `docs/PHASE4_REPORT.md` updated), commit it to `main` and push without asking again, using explicit staging and the Claude co-author trailer. Never commit incomplete work, never force-push or rewrite history, never set a student's identity as author, and never start Phase 5 without approval. A documentation-only handoff update describing unfinished work may be pushed, but the unfinished work itself stays uncommitted.
- Phase 3 results must not be edited. New experiments get new run ids. Changes to any file listed in a result's source manifest should be deliberate (`scripts/verify_manifest.py` shows what changed since a run).
- Binding decisions: Q07 (per-user chronological warm-start primary; global split secondary; cold users/items reported separately; ID mappings fitted on training data only), Q08 (retrieval model trained on an earlier window, ranker labelled on a later window; ranker labels 4-5 positive, 1-2 negative, 3 excluded, unobserved unknown; sampled negatives in the Two-Tower loss documented as an assumption), Q09 (one popularity baseline), Q10 (ML-1M only for now).

## 3. Phase 4 scope (proposal for the team to confirm)
Goal: a PyTorch Two-Tower retrieval model whose candidate recall at budgets 100, 200 and 500 is measured on the existing per-user tie-safe split, with exact (brute-force matrix-product) retrieval. FAISS is Phase 5; LightGBM is Phase 6.
Proposed design (each point must be written into `docs/` as a decision before training; none of this is approved yet):
- Item tower: item-id embedding plus genre multi-hot (genres exist in every MovieLens version). User tower: user-id embedding plus mean-pooled embeddings of the user's training-history items. Demographics (`users.dat`) exist only in ML-1M, so keep them out of the common-feature model and treat them as a separate, labelled ablation.
- Output vectors L2-normalised so inner product equals cosine; the same metric must be used later by FAISS.
- Loss: in-batch sampled softmax with a logQ popularity correction and a temperature; positives are interactions with rating >= 4 (state this); the sampled negatives are assumed to be non-relevant, which is an assumption to document (Q08).
- Training data: training split only (fit ID mappings on it); early stopping and tuning on the validation split only; test evaluated once. Seeds 42/123/2026, deterministic flags noted, GPU non-determinism documented.
- Evaluation: candidate recall at 100/200/500 on the same warm ground truth and seen-item exclusion as the baselines (reuse `recsys.evaluation` and the validators in `recsys.splits.checks`), compared against Popularity and Item-CF used as Stage-1 generators at the same budgets; cold users/items reported separately; macro and micro recall.
- Windows memory probe: add a verified Windows implementation of `recsys.experiments.tracking.memory_snapshot` plus GPU memory (`torch.cuda.max_memory_allocated`).
- Open design point for Phase 6 (Q08 mechanics): how to cut the training portion into a retrieval window and a ranker-labelling window per user (tie-safe, chronological). Decide with the team before Phase 6.

## 4. Acceptance criteria for Phase 4
Tests for the towers, loss, negative sampling, ID mappings and retrieval output (shapes, uniqueness, seen-item exclusion, budget 100-500, determinism with a seed); a config file with every hyper-parameter; an experiment record with config fingerprint, seed, source manifest, environment (torch/CUDA/driver versions) and the real exit code (`scripts/run_tracked.py`); candidate recall tables per budget and protocol, with bootstrap intervals; updated `docs/PROGRESS.md`, `docs/EXPERIMENT_LOG.md`, `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`; one commit for the phase, under the committing student's own identity.

## 5. Known issues to be aware of
- Grid-edge selections in Phase 3.1 (global Item-CF k=400 and shrink=200; Biased MF 128 factors) and the Biased MF f=128 memory spike (~1.56 GiB, probable cause: gathering factors for all training rows when computing training RMSE).
- `scripts/measure_models.py` and `scripts/compare_item_cf.py` need `/proc` (Linux/WSL).
- The booklet PDF is not in the repository (see `reference/README.md`); place your copy locally.
- Results from Phases 3 and 3.1 have no commit hash (none existed when they were produced); results produced from now on record both the source manifest and the real `git.commit`. Pull before starting so that the local checkout matches `origin/main` (the initial snapshot `0ddfd5b` plus later documentation/phase commits).
