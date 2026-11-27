# Project 20 — Claude Code Starter Pack

> **Status note (2026-11-27): historical onboarding document.** Phases 0 to 3.1 are complete and on `main` (consolidated initial snapshot `0ddfd5b`, see `docs/PROJECT_HISTORY.md`). The current operating rules are in `CLAUDE.md` ("Session initialization", "Git policy") and the current state is in `docs/PROGRESS.md`. Sections 1 to 4 below describe the situation when the pack was created (empty repository, Phase 0 read-only boundary, no pushes) and are **no longer in force**; they are kept unchanged for the record.

**Team:** Abed Zakaria Seif Alislem and Bachtouti Faouzi  
**Repository:** https://github.com/ZHX4/Two-stage-Industrial  
**Project:** 20 — Industrial Two-Stage Recommendation Pipeline  
**Course:** Machine Learning / Recommendation Systems, 2026–2027  
**Instructor:** Prof. Abdelouahab Moussaoui  

## What this package is

This package is a project charter, source-of-truth instruction set, implementation roadmap, research protocol draft, and submission checklist for Claude Code. It is designed to be extracted into the root of the local clone of `ZHX4/Two-stage-Industrial`.

It is **not** a finished implementation and it does not contain MovieLens data, pretrained models, or fabricated experimental results. Claude Code must begin with a read-only Phase 0 audit and wait for approval before installing packages, changing data, training models, or implementing the pipeline.

## 1. Put this pack into the GitHub repository

The GitHub repository was checked when this pack was prepared: it exists, is public, has `main` as its default branch, and was empty at that time. Re-check its state before acting; the remote may have changed.

In PowerShell:

```powershell
cd "$HOME\Documents"
git clone https://github.com/ZHX4/Two-stage-Industrial.git
cd Two-stage-Industrial
```

Extract this ZIP and copy the **contents** of `Project20-ClaudeCode-Starter/` into the repository root. Do not leave an unnecessary nested `Project20-ClaudeCode-Starter/Project20-ClaudeCode-Starter/` directory.

Then check:

```powershell
git status --short
Get-ChildItem -Force
```

Do not push, publish, or overwrite remote content until the local `git status` and remote state have been reviewed.

## 2. Open Claude Code

Start Claude Code in the repository root:

```powershell
claude
```

Use Plan mode for the first task. Paste the contents of `AGENT_FIRST_TASK.md`, or ask Claude Code to read that file and follow it exactly.

## 3. Required reading order for Claude Code

1. `CLAUDE.md`
2. `docs/00_PROJECT_CHARTER.md`
3. `docs/01_OFFICIAL_REQUIREMENTS.md`
4. `docs/02_PROJECT20_SPECIFICATION.md`
5. `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`
6. `docs/04_DATASET_STRATEGY.md`
7. `docs/05_SYSTEM_ARCHITECTURE.md`
8. `docs/06_EXPERIMENT_PROTOCOL.md`
9. `docs/07_TEAM_AND_GIT_WORKFLOW.md`
10. `docs/08_IMPLEMENTATION_ROADMAP.md`
11. `docs/09_SUBMISSION_CHECKLIST.md`
12. `docs/10_ACADEMIC_INTEGRITY_AND_AI_USE.md`
13. `AGENT_FIRST_TASK.md`

In the starter pack the source booklet PDF was included under `reference/`; it is not committed to this public repository (see `reference/README.md`). The user-provided professor announcement is also preserved under `reference/` as supplied; its date conflicts with the booklet and must not be silently corrected.

## 4. Non-negotiable starting boundary

**Phase 0 only:** inspect local environment and dataset folder, read dataset documentation, inventory files and schemas, identify risks, and propose a detailed plan. Phase 0 is read-only.

Do not:
- delete, move, rename, overwrite, or modify raw data;
- download or extract datasets without explicit approval;
- install, upgrade, or remove software;
- train models or generate metrics;
- invent dataset presence, row counts, model results, or hardware facts;
- push to GitHub or alter repository settings;
- generate the final report from hypothetical results.

After Phase 0, return the audit and wait for Abed's explicit approval.

## 5. Current known project facts

- Local dataset directory supplied by the team: `C:\Users\ZHX4\Downloads\Datasets`.
- Team target: use the available stable MovieLens versions as **independent benchmarks**, not one merged dataset: 100K, 1M, 10M, 20M, 25M, and 32M. Their presence and integrity have not yet been verified.
- The official Project 20 page explicitly offers Amazon Reviews (chosen category) or MovieLens 1M / 10M. The broader six-version benchmark is the team's proposed extension, not an instructor requirement stated on the Project 20 page.
- Proposed main pipeline: Two-Tower candidate generation → FAISS approximate nearest-neighbour retrieval → LightGBM re-ranking → final Top-N.
- Proposed baselines: popularity, Item-based Collaborative Filtering, and Biased Matrix Factorization.
- Proposed research extensions: (1) multi-scale benchmark across stable MovieLens sizes; (2) retrieval-budget / re-ranking / latency trade-off study.
- Possible optional extras, only after the mandatory work is complete: NCF comparison and a small Streamlit demo.
- Main code language: Python. Do not use R.

## 6. Do not mistake plans for results

All model hyperparameters, thresholds, data splits, metrics, timings, and performance claims are provisional until implemented and measured. Every result in the report must be generated by the committed code from a recorded configuration and dataset version.
