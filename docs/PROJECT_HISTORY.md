# PROJECT_HISTORY — how this repository came to be

## Why one consolidated snapshot
Phases 0 to 3.1 were developed in a single working tree **before the first Git commit existed**. The remote repository (`https://github.com/ZHX4/Two-stage-Industrial`) was empty (`git ls-remote origin` returned no refs) and the local branch `claude/happy-curie-9qiug9` had no commits. We therefore do **not** reconstruct or fabricate per-phase commits and we do not pretend earlier pushes happened. Everything below is contained in **one initial snapshot commit**. From now on every completed phase gets its own commit, authored by whoever actually ran and reviewed that work.

## Who did what (stated honestly)
- All code, tests, documents and experiment runs listed below were produced by **Claude Code** (an AI coding agent) in cloud sessions on **2026-11-27**, working from the team's starter pack and instructions. The snapshot commit is authored by the Git identity configured in that environment (`Claude <noreply@anthropic.com>`), **not** by Abed Zakaria Seif Alislem or Bachtouti Faouzi.
- The team reviewed and decided at gates: the Phase 0 report (decisions Q07 to Q10 and the vision message), the Phase 3 report (acceptance as a functional milestone and the Phase 3.1 task list). A gate review of a report is **not** a line-by-line code review. Per `CLAUDE.md` and `docs/10_ACADEMIC_INTEGRITY_AND_AI_USE.md`, both students must still read, run and understand the code before presenting it as their own work, and the AI use must be disclosed in the report's "Tools Used" section.
- `docs/CONTRIBUTION_LOG.md` intentionally contains no student contribution entries; they must be added when real work happens.

## Milestones (what exists and how it was verified)
| Step | Content | Verification recorded |
|---|---|---|
| Starter pack | `Project20-ClaudeCode-Starter.zip` (sha256 `68d3726f…fb6893c`) supplied by the team: charter, official-requirement summaries, specification, decision register, dataset/experiment/team/roadmap/submission docs, `CLAUDE.md`, `AGENT_FIRST_TASK.md`, provisional config and dependency list. Copied to the repository root. | Package manifest in `PACKAGE_MANIFEST.md`. The booklet PDF inside the zip is **not** committed (see `reference/README.md`). |
| Phase 0, read-only audit | Repository, environment and ML-1M review; no files written. Findings: repo and remote empty; the cloud VM (4 vCPU, 15 GiB, no GPU) cannot see the team's `C:\` drive, so only the attached `ml-1m.zip` could be inspected; the other archives stayed unverified. | Report given in the session; its facts were later re-verified and stored in `docs/DATASET_INVENTORY.md`. |
| Phase 1/2, foundation and data pipeline (ML-1M) | Package `src/recsys/`: canonical schema, adapter base and registry, ML-1M adapter (zip or directory, Latin-1 `movies.dat`, string zip codes, integrity checks), train-only ID mappings, global and per-user splits, leakage checks, ground-truth helpers, Recall/nDCG/candidate-recall, `scripts/profile_dataset.py`. Project-control documents created (`PROJECT_SPEC`, `IMPLEMENTATION_PLAN`, `DATASET_INVENTORY`, `EXPERIMENT_LOG`). | 23 tests (22 + 1 real-archive test). Archive sha256 `a6898adb…c54e20`: 1,000,209 ratings, 6,040 users, 3,706 rated of 3,883 catalogued movies. Finding: a global 80/10/10 cut leaves 76% of validation rows with cold users. |
| Decisions Q07 to Q10 | Team approved: per-user chronological warm-start as primary protocol, global split as separate robustness experiment; Q08 independent windows for ranker labels (binding for Phase 6); one popularity baseline; other archives deferred. | `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md` section F. |
| Phase 3, classical baselines | Global Item Popularity, Item-CF, Biased MF (ALS), Random floor; evaluation harness with validation-only tuning, train+valid refit, bootstrap intervals, RMSE/MAE; run `baselines_ml1m_run1`; audit of ten checks. | 38 tests; run1 preserved unchanged (`outputs/results/baselines_ml1m_run1/`). Known defects of run1 are documented, not edited: `git_commit` stored as `"HEAD"`, no captured exit code. |
| Phase 3.1, corrective work | Tie-safe per-user split (legacy split divided 5,731 tied groups), blocked sparse top-k Item-CF (identical top-10 lists for all 6,040 users, 513 to 60-112 MiB extra memory), Biased MF validation early stopping with curves, provenance (commit null when absent, source hash manifest, real exit codes), paired bootstrap; run `baselines_ml1m_phase3_1_run2` (exit code 0). | `docs/PHASE3_1_REPORT.md`; independent recomputation reproduced stored metrics exactly; regression test with a mutation check that tuning cannot see test labels. |
| Initial snapshot commit | All of the above consolidated into commit `0ddfd5bb242d20f1f965336e03109443d47c5525` on `main`, pushed 2026-11-27 (106 files). This is the only commit that represents Phases 0 to 3.1. | Verified on the remote by `git ls-remote`, a fresh fetch (identical tree) and the GitHub API. |
| Snapshot preparation | `docs/PROJECT_HISTORY.md`, local-PC setup (`docs/LOCAL_SETUP_WINDOWS.md`, `docs/PHASE4_LOCAL_HANDOFF.md`), `scripts/check_environment.py`, `scripts/verify_manifest.py`, `src/recsys/utils/paths.py`, README rewrite, `.gitignore` corrections. | At snapshot time: see the commit message and `docs/PROGRESS.md` for the test counts. |

## What is in the repository and what is not
- Included: source, tests, configs, scripts, all documentation, and the small verified result files of run1, run2, the Item-CF comparison and the model measurements (about 1 MB in total; each run directory has `results.json`, `tables.md`, `config.yaml`; run2 also `process.json` and `run.log`).
- Excluded on purpose: raw MovieLens data and any ZIP/archive, `.venv`, caches, `outputs/local/`, checkpoints and indices, the booklet PDF (redistribution unconfirmed).
- Provenance of results: run2's `results.json` stores a hash manifest of the source files used. All files of that manifest are byte-identical in this snapshot except the files added later (`scripts/measure_models.py`, `scripts/check_environment.py`, `scripts/verify_manifest.py`, `src/recsys/utils/*`, new tests); `python scripts/verify_manifest.py outputs/results/baselines_ml1m_phase3_1_run2/results.json` shows this. There is no commit hash in any stored result because no commit existed when they were produced.

## Execution strategy change
The cloud VM (4 vCPU, ~15 GiB RAM, no GPU) was used for Phases 0 to 3.1. Phase 4 onward (PyTorch Two-Tower and larger experiments) moves to Abed's local Windows PC (NVIDIA RTX 3060 12 GB, 16 GB RAM, these hardware facts are reported by the team and **not yet verified** by any tool). See `docs/LOCAL_SETUP_WINDOWS.md` and `docs/PHASE4_LOCAL_HANDOFF.md`.

## Rules from here on
One commit per completed phase or coherent task, with a message naming the phase; commits made under the Git identity configured in the environment where the work ran (never another person's identity), with the AI co-author trailer when Claude produced the work; no force-push or history rewriting; results committed only if small and generated by committed code (config, seed, source manifest, exit code recorded). Since 2026-11-27 completed and verified phases are committed and pushed to `main` automatically (`CLAUDE.md`, "Git policy"); starting a phase and installing packages still need approval.

## Commits after the initial snapshot
| Commit | Date | Content |
|---|---|---|
| `0ddfd5b` | 2026-11-27 | Consolidated initial snapshot of Phases 0 to 3.1 (see above). |
| next commit after `0ddfd5b` (`git log`) | 2026-11-27 | Documentation only: permanent session/handoff and Git rules in `CLAUDE.md`, consistent Phase 4 hand-off, stale statements corrected or marked superseded. No source code, results or provenance changed. |

Statements in older documents such as "nothing committed" or "the repository is empty" were true when written; they were annotated, not deleted.
