# Claude Code First Task — Phase 0 (READ-ONLY)

> **COMPLETED 2026-11-27 — historical.** Phase 0 is done (results in `docs/PROGRESS.md`, `docs/DATASET_INVENTORY.md`, `docs/PROJECT_HISTORY.md`). Its restrictions, including "do not commit, push, create branches", applied to Phase 0 only and no longer apply; current rules are in `CLAUDE.md`. The text below is kept unchanged for the record. Of the files it proposed, `docs/ENVIRONMENT_AUDIT.md` and `docs/PHASE0_RECOMMENDATIONS.md` were never created: the audit was reported in the session and its results were recorded in `docs/DATASET_INVENTORY.md`, `docs/PROJECT_SPEC.md`, `docs/IMPLEMENTATION_PLAN.md` and `docs/PROGRESS.md`; `docs/ENVIRONMENT_AUDIT.md` will be created by the local environment verification (`docs/PHASE4_LOCAL_HANDOFF.md`).

Read `CLAUDE.md` and every document listed in `START_HERE.md`. Then perform only this audit. Use Plan mode. Do not implement anything yet.

## A. Repository audit

1. Inspect `git status`, current branch, remotes, commit history, and remote repository content.
2. Confirm whether `main` is still empty or has changed since this pack was made.
3. Do not commit, push, create branches, or overwrite remote files.
4. Report the safe next Git initialization/integration steps.

## B. Dataset inventory

Inspect the user-provided directory:

`C:\Users\ZHX4\Downloads\Datasets`

If operating in WSL, first verify the mapped path `/mnt/c/Users/ZHX4/Downloads/Datasets`. Do not assume it exists. If inaccessible, report that and stop dataset inspection.

For every file and directory, record:
- relative path, size, extension, archive/directory status;
- likely MovieLens version and whether identification is verified or tentative;
- README/license/usage instructions;
- original filenames and schemas;
- delimiter, header, encoding and timestamp units;
- interaction columns and metadata columns;
- approximate and, where safe, exact counts using memory-safe methods;
- archive integrity / extraction completeness where safely checkable;
- duplicates, repeated copies and ambiguous versions;
- whether raw data appears stable, latest/changing, or synthetic.

Do not extract archives, move files, rename files, delete duplicates, or modify data. Do not download missing data. Read documentation inside already extracted folders only.

Target stable benchmark versions requested by the team: 100K, 1M, 10M, 20M, 25M, 32M. Also identify other MovieLens variants but do not mix them into the main benchmark suite. Confirm actual local presence; do not infer it from filenames alone.

## C. Local hardware and software audit

Inspect, without installing/upgrading/removing anything:
- Windows / WSL / Linux environment and version;
- Python interpreter(s), virtual environments and package managers;
- RAM, CPU, free disk space;
- GPU model, VRAM, driver and CUDA availability;
- Git version and configured identity (do not disclose secrets);
- Claude Code version if available;
- installed versions / availability of PyTorch, NumPy, Pandas, scikit-learn, FAISS, LightGBM, Matplotlib, Seaborn, PyArrow, Polars, Jupyter.

The user previously reported an RTX 3060 12 GB and 16 GB RAM, but this is historical context only. Verify the current machine. Do not print credentials, tokens, private environment values or unrelated personal information.

## D. Architecture / methodology review

Review the professor's Project 20 description and make a concrete proposal for:
- baseline definitions;
- Two-Tower inputs, embeddings, loss and negative sampling;
- FAISS metric/index and exact-versus-approximate search comparison;
- LightGBM pointwise vs ranking formulation;
- temporally valid candidate generation for ranker training;
- leakage-safe temporal split;
- explicit/implicit relevance policy for MovieLens ratings;
- user/item cold-start and seen-item filtering;
- candidate recall and end-to-end Recall@K / nDCG@K;
- latency measurement protocol;
- reproducibility and storage of results;
- memory-aware experiments across six datasets.

Do not train models or generate performance claims.

## E. Required audit output

Create a human-readable report in the Claude Code response and propose these files for later creation/update:

1. `docs/DATASET_INVENTORY.md` — verified inventory, schema and completeness.
2. `docs/ENVIRONMENT_AUDIT.md` — verified hardware/software.
3. `docs/PHASE0_RECOMMENDATIONS.md` — architecture and methodology recommendations.
4. `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md` — update open questions and mark status.
5. `docs/PROGRESS.md` — record Phase 0 status.

Before creating these audit files, explain which files you intend to write. The first task is read-only with respect to datasets and environment; writing audit documentation inside the project repository is allowed only after reporting the planned files. No source-code implementation.

## F. Final response format

Return:
1. Executive summary.
2. Repository status.
3. Dataset inventory table.
4. Data schema differences.
5. Hardware/software audit.
6. Dataset risks and feasibility, especially 32M / memory.
7. Proposed model and evaluation methodology.
8. Proposed experiment matrix.
9. Proposed phase plan and risk register.
10. Decisions that require Abed/Faouzi approval or instructor clarification.
11. Exact commands executed and any failures.

Explicitly separate **verified facts**, **inferences**, and **recommendations**. End by waiting for explicit approval. Do not continue to Phase 1.
