# IMPLEMENTATION_PLAN (revised 2026-11-27)

Supersedes the ordering in `docs/08_IMPLEMENTATION_ROADMAP.md` only where stated; phases keep their numbers.

## A. Review of the vision against the sources
**Consistent with the booklet:** two-stage design, 100–500 candidates, Two-Tower/FAISS/LightGBM, Recall@K/nDCG@K, candidate recall, latency analysis, ML-1M/10M and Amazon as allowed datasets.

**Contradictions / gaps found**
1. Documents named in the request (`PROJECT_SPEC.md`, `IMPLEMENTATION_PLAN.md`, `DATASET_INVENTORY.md`, `EXPERIMENT_PROTOCOL.md`) did not exist; the starter pack uses `docs/00`–`12`. I created the first three plus `EXPERIMENT_LOG.md`; `docs/06` is the protocol.
2. `docs/05` named the package `project20`; the vision says `recsys`. Adopted `recsys` (D16).
3. "Six stable versions" vs eight archives listed: `latest-small` and `latest` are exploratory, not stable; their download date/version must be recorded.
4. Earlier note "raw IDs not necessarily contiguous": true for movies only; user IDs are contiguous 1..6040 (verified).
5. **Global chronological split is poorly suited to ML-1M** (76% of validation rows from users with no history; see Q07). The user-chosen primary protocol is kept for now, but this needs a decision before baselines are compared.
6. **Ranker/candidate consistency (Q08):** a retriever trained on the same data it labels makes candidates unrealistically good, so the training-candidate distribution would differ from validation/test. A two-slice temporal scheme is proposed.
7. "Global popularity" vs "item popularity" are undefined (Q09).
8. ml-100k (planned smoke dataset) is not attached; its adapter cannot be verified yet.
9. Claiming "six datasets" as extension: only counts once implemented, evaluated and documented; and the instructor has not confirmed it (Q03).
10. Environment: torch, faiss and lightgbm are not installed, and this VM has no GPU. Installing them needs approval and, for realistic Two-Tower training, the team's GPU or Colab.
11. Technical risks: Item-CF similarity on 3,706 items is cheap, but the item-item matrix grows quickly on 10M+; FAISS exact `Flat` may beat approximate indices at ML-1M scale (3.7k vectors); the lightgbm group sizes must equal candidate counts; cold items (13–43 relevant test pairs) cap achievable recall.
12. Git: no commit history existed when this was written, so "preserve history" was trivially satisfied (historical). **Superseded 2026-11-27:** the consolidated initial snapshot `0ddfd5b` now exists on `main` and is not presented as per-phase history; the permanent Git policy in `CLAUDE.md` applies, with honest AI-authorship attribution.

## B. Phase plan
| Phase | Content | Status |
|---|---|---|
| 0 | Audit | Done for repo, environment (cloud VM), ml-1m. Other archives pending (Q10). |
| 1 | Foundation: package skeleton, config, tests, adapter base | **Done** (code + 23 tests). Missing: README run instructions, config loader, pinned `requirements.txt` (needs a clean install). |
| 2 | ML-1M data pipeline | **Done** for ML-1M: adapter, mapper, both splits, leakage checks, ground truth, profiling. Q07 decided (per-user primary). Processed-data cache not needed yet. |
| 3 | Baselines: popularity, Item-CF, biased MF, shared eval harness | **Implemented and executed on ML-1M (both protocols); awaiting team review.** See `docs/PHASE3_REPORT.md`. Follow-ups: sparse Item-CF, wider grids, tie handling. |
| 3.1 | Corrective phase: tie-safe split, blocked Item-CF, MF early stopping, provenance, statistics | **Implemented and executed (run2); awaiting review.** See `docs/PHASE3_1_REPORT.md`. |
| 4 | Two-Tower (PyTorch) | **Done 2026-11-28** on ML-1M, awaiting team review. See `docs/PHASE4_REPORT.md`. |
| 5 | FAISS exact + approximate index, budgets 100/200/500 | Needs approval to install faiss-cpu. |
| 6 | LightGBM re-ranker (design Q08) | Needs lightgbm. |
| 7 | End-to-end evaluation, latency breakdown, seeds | |
| 8 | E1: other MovieLens versions, one adapter each | After 7. |
| 9 | E2: trade-off study, ablations | |
| 10 | Optional: NCF, Streamlit, Amazon/RetailRocket/Belief | Only after 9. |
| 11–12 | Documentation, defense, submission | |

Checkpoint 1 (10 Dec): can already show verified ML-1M facts, architecture, split finding (Q07) and baselines plan.

## C. Next step (historical, written before Phase 3; superseded by section E)
Phase 3 with Popularity + Item-CF + Biased MF on ML-1M under whichever protocol Q07 settles, using only already-installed packages. Phases 4–6 need package installs.


## D. Update after Phase 3 review items
- Primary protocol: per-user chronological warm-start (Q07 approved); global split = separate robustness experiment.
- Q08 (independent windows for retrieval training vs ranker labels; ranker labels 4-5 positive, 1-2 negative, 3 excluded) is binding for Phase 6.
- Phase 4+ needs approval to install torch, faiss-cpu, lightgbm and a GPU path; Phase 3 used only installed packages.
- Before scaling to 10M+ (Phase 8): replace the dense Item-CF similarity matrix.


## E. Status after the initial snapshot (2026-11-27; authoritative state is `docs/PROGRESS.md`)
- Phases 0, 1, 2, 3 and 3.1 are complete and on `main` (initial snapshot `0ddfd5b`).
- Next: Phase 4 (Two-Tower) on Abed's local Windows PC, starting with environment verification only (`docs/PHASE4_LOCAL_HANDOFF.md`). No installs or training before Abed approves the environment report; FAISS (Phase 5) and LightGBM (Phase 6) are not installed during Phase 4.
- Each later completed and verified phase is committed and pushed to `main` automatically (`CLAUDE.md`, "Git policy"); starting a phase still needs approval.
