# Progress Log

## Current state (authoritative; rewritten at the end of every session)

- **Updated:** 2026-11-27, local Claude Code session on the Windows PC (Ryzen 5 5600G, 15.8 GiB RAM, RTX 3060 12 GB).
- **Repository:** https://github.com/ZHX4/Two-stage-Industrial, branch `main`. The consolidated initial snapshot of Phases 0 to 3.1 is commit `0ddfd5bb242d20f1f965336e03109443d47c5525`; later commits are listed by `git log`. At the start of this session `HEAD` = `origin/main` = `147585f`.
- **Completed and on `main`:** Phase 0 (audit), Phases 1 and 2 (foundation, ML-1M data pipeline), Phase 3 (classical baselines), Phase 3.1 (tie-safe split, blocked Item-CF, MF early stopping, provenance, statistics), local environment verification (`docs/ENVIRONMENT_AUDIT.md`: 78 tests passed, dataset hash and split profile confirmed, GPU computation checked).
- **Current phase:** Phase 4 (Two-Tower retrieval) is **NOT started**. A detailed plan is written and awaits approval.
- **Environments:** cloud VM used for Phases 0 to 3.1; the local Windows PC is verified and is the primary machine from Phase 4 on. PyTorch 2.15.0+cu132 installed (by the team); FAISS and LightGBM not installed.
- **Blockers and open questions:** approval of the Phase 4 plan; Q11 (grid-edge expansion), Q14 (CRLF checkout breaks source-manifest comparison; fix proposed in the plan), Q12, Q13 (Phase 6), instructor questions Q01 to Q06, other datasets not inspected (Q10). Free system RAM was low at audit time (3.2 GiB).
- **Uncommitted work:** `docs/PHASE4_PLAN.md` (proposal, kept uncommitted until approved; local to the Windows PC).
- **Next authorized action:** review of the environment audit and of `docs/PHASE4_PLAN.md` by the user. **Not authorized without that approval:** Phase 4 code, training, package installation. FAISS and LightGBM are not to be installed during Phase 4.
- **Git policy in force:** `CLAUDE.md`, "Git policy": completed and verified phases are committed and pushed to `main` automatically; incomplete work is never committed; no force-push; no fabricated authorship.

> **How to read the entries below.** They are chronological records written at the time and are kept unchanged. Statements such as "Phase 0 audit pending", "Nothing committed or pushed", "no commits, remote `main` empty" and "booklet copied into `reference/`" were true when written and are **superseded** by this Current state block and by `docs/PROJECT_HISTORY.md`: the first commit (`0ddfd5b`, a consolidated snapshot, not reconstructed per-phase history) was made and pushed after all of those entries were written, and the booklet PDF is not committed (`reference/README.md`).

## Initial state

- [x] Project starter pack prepared.
- [x] Official 2026–2027 project booklet copied into `reference/`.
- [x] Professor announcement text preserved as supplied.
- [x] Repository URL recorded.
- [ ] Phase 0 repository audit.
- [ ] Phase 0 dataset inventory.
- [ ] Phase 0 environment audit.
- [ ] Instructor clarifications obtained.
- [ ] Architecture/methodology approved by the team.
- [ ] Phase 1 implementation foundation.

No model training or experimental results have been performed as part of preparing this starter pack.

## Update policy

For every phase, record date, responsible student, summary, files changed, tests run, actual outcomes, commit/PR reference and open risks. Do not mark a task complete without evidence.


## 2026-11-27 — Phase 0 (partial) and Phase 1/2 foundation for ML-1M

- [x] Repository audit: no commits, remote `main` empty (verified).
- [x] Environment audit of the cloud session only (4 vCPU, 15 GiB, no GPU, Python 3.12.3 `.venv` with numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, pyarrow 26.0.1, pytest 9.2.0; torch, faiss, lightgbm NOT installed). The team's own PC is NOT verified.
- [x] ml-1m archive verified and profiled (`docs/DATASET_INVENTORY.md`).
- [ ] Other datasets: not attached, so not inventoried.
- [x] Project-control docs created: `PROJECT_SPEC.md`, `IMPLEMENTATION_PLAN.md`, `DATASET_INVENTORY.md`, `EXPERIMENT_LOG.md`; decisions D16–D24 and Q07–Q10 added to `03`.
- [x] Foundation code in `src/recsys/`: canonical schema, adapter base + registry, ml-1m adapter, train-only `IdMapper`, global and per-user splits, leakage checks, candidate validators, Recall/nDCG/candidate-recall, relevance helpers, `scripts/profile_dataset.py`.
- [x] Tests: 22 passed + 1 skipped (23 passed with the real archive).
- [ ] Nothing committed or pushed (students must review and commit under their own identities).
- No model has been trained and no model metric exists.


## 2026-11-27 — Phase 3 (classical baselines) implemented and audited

- [x] Q07-Q10 decisions recorded (`docs/03` section F).
- [x] Baselines: Global Item Popularity, Item-CF, Biased MF (+ Random sanity floor) in `src/recsys/models/baselines/`.
- [x] Harness: `experiments/{evaluate,runner,reporting,tracking}.py`, `scripts/run_baselines.py`, `configs/baselines_ml1m.yaml`, `evaluation/{rating_metrics,stats}.py`.
- [x] Executed: BASELINES-ML1M-001 on both protocols; results in `outputs/results/baselines_ml1m_run1/`; analysis in `docs/PHASE3_REPORT.md`.
- [x] Tests: 38 passed + 1 skipped without the archive; 39 passed with `RECSYS_ML1M_PATH`.
- [ ] Open issues found by the audit: Item-CF densifies its similarity matrix; grid-edge selections; timestamp ties at split boundaries; `git_commit` field wrong in run1 JSON.
- [ ] Phase 4 not started. Nothing committed or pushed.

## 2026-11-27 — Phase 3.1 (corrective work on Phase 3), MovieLens 1M only

- [x] Task 1: tie-safe per-user split (5,731 divided tie groups in the legacy split -> 0), global split verified tie-free; regression tests.
- [x] Task 2: blocked top-k sparse Item-CF; identical top-10 lists for all 6,040 users vs the dense reference; peak extra memory 513 -> 60-112 MiB; dense version kept as `item_cf_reference.py`.
- [x] Task 3: validation-RMSE early stopping for Biased MF with per-sweep train/validation curves; grids expanded only where validation justified it; separate RMSE/nDCG selection kept.
- [x] Task 4: provenance fixed (commit null when absent, branch, tree status, source manifest, unique run ids, real exit codes via `scripts/run_tracked.py`); run1 preserved (md5 unchanged).
- [x] Task 5: paired bootstrap Item-CF vs Popularity (10,000 resamples, seed 0) per protocol with user counts.
- [x] Corrected run `baselines_ml1m_phase3_1_run2` finished with exit code 0; results in `docs/PHASE3_1_REPORT.md`.
- [x] Tests: 73 passed + 1 skipped without the archive; 74 passed with it.
- [ ] Open: global Item-CF and MF n_factors still selected at grid edges; Biased MF f=128 memory (1.56 GiB) not optimised; positive-threshold sensitivity not run.
- [ ] Phase 4 not started. Nothing committed or pushed.


## 2026-11-27 — Initial repository snapshot (consolidated) and execution-strategy change

- [x] Working tree reviewed file by file; secrets/PII scan clean; raw data, archives, `.venv`, caches, `outputs/local/` and the booklet PDF excluded.
- [x] `docs/PROJECT_HISTORY.md` written (honest consolidation of Phases 0-3.1; no fabricated history).
- [x] Local Windows setup and Phase 4 hand-off written (`docs/LOCAL_SETUP_WINDOWS.md`, `docs/PHASE4_LOCAL_HANDOFF.md`); `scripts/check_environment.py`, `scripts/verify_manifest.py`, `src/recsys/utils/paths.py` added with tests.
- [x] Primary machine for Phase 4+: Abed's local Windows PC with the RTX 3060 (hardware reported by the team, not yet verified).
- [x] Tests at snapshot time: 77 passed + 1 skipped without the archive; 78 passed with `RECSYS_ML1M_PATH` set.
- [ ] Phase 4 not started.


## 2026-11-27 — Permanent operating instructions and stale-document audit

- [x] `CLAUDE.md` extended with permanent rules: session initialization, GitHub as shared source of truth (cloud/local sync), progress tracking, environment/GPU provenance, session handoff, and the Git policy (automatic commit and push of completed and verified phases to `main`; never incomplete work; no force-push; no fabricated authorship).
- [x] `docs/PHASE4_LOCAL_HANDOFF.md` made consistent with that policy; Phase 4 restrictions kept (environment verification first, no installs or training before Abed approves the environment report, no FAISS or LightGBM during Phase 4).
- [x] Stale statements corrected or marked as superseded (README, START_HERE, AGENT_FIRST_TASK, PACKAGE_MANIFEST, docs/04, 07, 08, IMPLEMENTATION_PLAN, PROGRESS); historical records preserved.
- [x] No source code, experiment result or Phase 3.1 provenance changed (`scripts/verify_manifest.py` output unchanged).
- [ ] Phase 4 not started.


## 2026-11-27 — Local environment verification (Windows PC)

- [x] Session initialization per `CLAUDE.md`; local `main` equal to `origin/main` (`147585f`), tree clean.
- [x] `docs/ENVIRONMENT_AUDIT.md` and `requirements/environment_local_windows_20261127.txt` written (ENV-VERIFY-001).
- [x] Tests: 78 passed, 0 skipped. ML-1M hash and both split profiles confirmed. GPU computation checked.
- [x] Finding: CRLF checkout makes `verify_manifest.py` report false differences (Q14). No code changed.
- [ ] Phase 4 not started; plan awaiting approval. Nothing installed.
