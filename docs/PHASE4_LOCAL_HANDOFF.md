# Phase 4 hand-off for a local Windows Claude Code session

Status when this file was written: Phases 0 to 3.1 complete and consolidated in the initial snapshot. **Phase 4 has not started.** Primary machine from now on: Abed's local Windows PC (reported: RTX 3060 12 GB, 16 GB RAM; unverified until `scripts/check_environment.py` says so). Follow `docs/LOCAL_SETUP_WINDOWS.md` first.

## 1. First prompt to paste into the local Claude Code session (Plan mode)
```text
Read CLAUDE.md, docs/PROJECT_HISTORY.md, docs/PROJECT_SPEC.md, docs/IMPLEMENTATION_PLAN.md, docs/03_DECISIONS_AND_OPEN_QUESTIONS.md,
docs/06_EXPERIMENT_PROTOCOL.md, docs/PHASE3_REPORT.md, docs/PHASE3_1_REPORT.md and docs/PHASE4_LOCAL_HANDOFF.md.
Do ENVIRONMENT VERIFICATION ONLY, then stop and report:
1. git status, branch, remotes; confirm main matches origin/main; do not commit or push.
2. python scripts/check_environment.py (and nvidia-smi): confirm the GPU, VRAM, RAM, Python version, and whether PyTorch sees CUDA.
3. Confirm RECSYS_ML1M_PATH and RECSYS_ARTIFACT_ROOT point to existing locations outside the repository.
4. Run python -m pytest -q and python scripts/profile_dataset.py --dataset ml-1m --source %RECSYS_ML1M_PATH%; report results.
5. List which packages are missing for Phase 4 (torch with CUDA) and propose exact install commands. Do not install anything until I approve.
Do not start Phase 4 implementation until I approve the environment report.
```

## 2. What the local session may and may not do
- Allowed after the environment report is approved: install the approved packages into `.venv`, implement Phase 4, train on the GPU, write artifacts to `RECSYS_ARTIFACT_ROOT`.
- Not allowed without explicit approval: installing packages, modifying raw data, touching other datasets (100K, 10M, 20M, 25M, 32M, Amazon, RetailRocket, Belief are still unverified and out of scope), committing or pushing, rewriting history.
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
- No stored result has a commit hash (none existed); from now on commits exist, so the manifest and `git.commit` will both be recorded.
