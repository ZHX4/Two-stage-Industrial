# 08 — Implementation Roadmap and Phase Gates

> **Status 2026-11-27:** Phases 0 to 3.1 are complete and on `main` (initial snapshot `0ddfd5b`); Phase 4 is not started. See `docs/PROGRESS.md` (authoritative) and `docs/IMPLEMENTATION_PLAN.md`. The Phase 0 limits listed below applied to Phase 0 only; current Git rules are in `CLAUDE.md`.

This plan follows the booklet calendar. The dates are targets, not proof that any task is complete. Current schedule must be rechecked against instructor clarifications.

## Phase 0 — Audit (first; read-only)

**Goal:** verify repository, datasets, hardware and software.  
**Allowed:** read-only inspection and reporting.  
**Forbidden:** installs, downloads, extraction, data modification, training, commits/pushes.  
**Exit:** verified dataset and environment reports, proposed methodology, open questions. Explicit Abed approval required.

## Phase 1 — Project foundation

- Agree branch strategy and group leader.
- Create package skeleton, configs, logging, tests and README.
- Define dataset inventory/provenance format.
- Establish environment and dependency policy.
- Pin exact tested dependency versions only after verified installation.
- Create CI or local test commands if suitable.

**Exit:** clean import/test skeleton and reproducible environment instructions.

## Phase 2 — Data pipeline

- Dataset-specific adapters for every present target version.
- Schema validation and normalized interaction representation.
- Memory-aware preprocessing.
- Leakage-safe temporal splitting.
- Positive-label and user/item eligibility policy.
- Dataset profiling reports.

**Exit:** tests pass; all available target datasets parse; missing/incomplete versions documented; split artifacts reproducible.

## Phase 3 — Classical baselines

- Popularity baseline.
- Item-based collaborative filtering.
- Biased matrix factorization.
- Unified recommendation/evaluation interface.

**Exit:** metrics on validation and test protocol are reproducible; methods and tuning recorded. At least one baseline ready before checkpoint 2.

## Phase 4 — Two-Tower retrieval

- Define user/item towers and training objective.
- Implement negative sampling and training loop.
- Train on small benchmark first.
- Validate mappings, embeddings and retrieval quality.
- Save checkpoints/configs.

**Exit:** working candidate generator with documented outputs.

## Phase 5 — FAISS integration

- Export item embeddings from the allowed training snapshot.
- Build exact index baseline and an approximate index if justified.
- Search, filter seen items, enforce candidate budgets.
- Evaluate Stage-1 recall and retrieval latency.

**Exit:** candidate generation returns 100–500 candidates where possible and passes invariants/tests.

## Phase 6 — Re-ranking

- Create temporally valid candidate-based training data.
- Engineer only serving-available features.
- Train LightGBM pointwise or ranking formulation (decision documented).
- Use validation for tuning and early stopping.
- Implement scoring/sorting interface.

**Exit:** end-to-end pipeline creates final Top-N from Stage-1 candidates.

## Phase 7 — End-to-end correctness and evaluation

- Candidate Recall.
- Recall@K and nDCG@K.
- Baseline comparisons.
- Leakage and seen-item tests.
- Candidate-count trade-off.
- Latency component breakdown.

**Exit:** reliable test metrics, results logs and reproducible plots.

## Phase 8 — Multi-scale benchmark extension

- Execute comparable experiments across all verified stable versions.
- Use staged settings appropriate to hardware, but maintain comparable primary protocol.
- Record failed/unavailable runs honestly.
- Analyze scaling, memory, latency, recall and nDCG.

**Exit:** benchmark tables/figures and clear notes where exact comparability is limited.

## Phase 9 — Retrieval/ranking optimization extension

- Compare candidate budgets 100/200/500.
- Compare retrieval methods where feasible.
- Compare re-ranker variants/feature ablation.
- Provide accuracy-cost trade-off plots.

**Exit:** evidence-based recommendations and limitations.

## Phase 10 — Optional extras

Only after Phases 0–9 are secure:
- NCF re-ranker comparison.
- Streamlit demo.

Stop optional work if it threatens quality, deadline or clean reproducibility.

## Phase 11 — Documentation and defense

- Technical documentation 8–12 pages.
- Scientific report 15–20 pages, 10+ references.
- User manual and architecture diagrams.
- 10–15 slides, both PDF and PPTX.
- 3–5 minute demo video per checklist.
- Practice 15–20 minute defense and questions.
- AI/tools disclosure.

Never write quantitative results before the experiments finish.

## Phase 12 — Submission audit

- Run tests in a clean environment.
- Verify exact file extensions and required structure.
- Generate uncompressed directory and `.rar` archive with identical contents.
- Compare file manifests/checksums.
- Test USB on another machine.
- Upload archive by confirmed official deadline.
- Hand in new USB on exam day.

## Calendar mapping from booklet

- 10 Dec 2026: Checkpoint 1 — topic, model, data and task distribution.
- 22 Dec 2026: Checkpoint 2 — preliminary functional version with one baseline + one advanced model.
- 5 Jan 2027: platform deadline in booklet (confirm conflict with announcement).
