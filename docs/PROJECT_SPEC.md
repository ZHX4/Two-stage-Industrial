# PROJECT_SPEC — Vision, Scope and Provenance of Every Requirement

Status date: 2026-11-27. Every statement belongs to exactly one of the four classes below. Never promote a lower class to a higher one without evidence (CLAUDE.md source-of-truth hierarchy).

## 1. Official professor requirements (source: booklet printed p. 80, plus pp. 19–29 for grading/deliverables)
- Title: Project 20 — Industrial Two-Stage Recommendation Pipeline (DIFFICILE, COUP DE CŒUR, 5–6 weeks).
- Datasets allowed: Amazon Reviews (chosen category) **or** MovieLens 1M / 10M.
- Stage 1 returns **100–500 candidates per user** (Two-Tower, Item-CF, popularity + ANN, or embedding ANN index).
- Stage 2 re-ranks with a richer model (MF, NCF, gradient-boosted trees, or small Transformer).
- Mandatory MVP: (1) Stage 1, (2) Stage 2, (3) end-to-end Recall@K / nDCG@K, (4) Stage-1 recall + discussion, (5) short serving-latency / production-optimisation analysis.
- Key reference: Covington et al., RecSys 2016.
- Booklet warning: a complex model that does not beat a well-tuned Item-kNN / biased MF has limited scientific value, so strong baselines are required.
- Deliverables, 18-item checklist, checkpoints (10 Dec 2026, 22 Dec 2026), deadline 5 Jan 2027 (conflicts with the announcement's "2026"; Q01), grading grid, two-person adjustment (MVP + 2 extensions): see `docs/01`, `docs/09`.
- NOT required by the instructor: FAISS, LightGBM, PyTorch, six datasets, a rating threshold, global-vs-per-user split, Top-10, three seeds.

## 2. Approved engineering decisions (stated by the team in the 2026-11-27 vision message; status TEAM-AGREED)
- Reusable, modular, adapter-based framework (`src/recsys/`); not hard-coded to ML-1M.
- Main stack: PyTorch Two-Tower → FAISS → LightGBM → Top-10. Baselines: popularity (global + item), Item-CF, biased MF. NCF optional.
- ML-1M is the reference/development dataset; every MovieLens version is an independent benchmark, never merged.
- Primary protocol (updated by Q07): per-user chronological warm-start 80/10/10; global chronological split is a separate robustness experiment (originally planned as primary); positive = `rating >= 4`; ratings preserved; unobserved ≠ negative; explicit leakage checks; per-user chronological as supplementary; fixed seeds; 3 seeds where practical.
- Candidate budgets 100/200/500; Stage 2 must consume real Stage-1 candidates.
- Q08/Q09/Q10 approved 2026-11-27 (see `docs/03` section F). Phase 3 approved and executed (`docs/PHASE3_REPORT.md`).
- Priorities 1–6 in the vision message (ML-1M MVP first; Amazon/RetailRocket/Belief last).
- Raw data, checkpoints and large outputs stay outside Git.

## 3. Proposed extensions (not yet implemented; none may be claimed done)
- E1: multi-scale benchmark on the six stable MovieLens versions.
- E2: retrieval/ranking optimisation (budget trade-offs, alternative retrievers, re-ranker contribution, feature ablations, latency/memory).
- Optional: NCF; Streamlit demo; Amazon (one category); RetailRocket (implicit, session/next-item); Belief 2024.
- Whether E1/E2 satisfy the "two extensions" rule is the instructor's call (Q03).

## 4. Unverified assumptions (must be verified before use)
| # | Assumption | Status |
|---|---|---|
| U1 | `ml-100k/10m/20m/25m/32m/latest-small/latest` archives exist at `C:\Users\ZHX4\Downloads\Datasets` | NOT VERIFIED (only ml-1m was attached; local folder unreachable) |
| U2 | 10M/20M/25M/32M are stable, fixed releases | NOT VERIFIED; check each README and record download date |
| U3 | `ml_belief_2024*.zip` is related to MovieLens and what it contains | NOT VERIFIED (name only; may be a GroupLens belief-elicitation release, which is an inference) |
| U4 | Amazon category choice, schema, license | NOT VERIFIED; not chosen yet |
| U5 | RetailRocket schema and license | NOT VERIFIED |
| U6 | The team's RTX 3060 12 GB / 16 GB RAM | NOT VERIFIED (this session is a 4-vCPU, 15 GiB, no-GPU VM). **Superseded 2026-11-27:** verified locally, see `docs/ENVIRONMENT_AUDIT.md` |
| U7 | Peak memory/time feasibility of 20M–32M | NOT MEASURED |

## 5. Verified facts about ml-1m (archive `cb4d6213-ml-1m.zip`, SHA-256 `a6898adb…c54e20`, zip integrity test passed)
See `docs/DATASET_INVENTORY.md`.
