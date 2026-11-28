# 03 — Decisions and Open Questions Register

Update this file whenever a decision changes. Use statuses `PROPOSED`, `TEAM-AGREED`, `INSTRUCTOR-CONFIRMATION-REQUIRED`, `APPROVED`, or `REJECTED`.

## A. Working decisions

| ID | Topic | Current value | Status | Notes |
|---|---|---|---|---|
| D01 | Repository | `ZHX4/Two-stage-Industrial` | TEAM-AGREED | Public, default `main`; repository was empty when checked. Re-check before writes. |
| D02 | Team | Abed Zakaria Seif Alislem + Bachtouti Faouzi | TEAM-AGREED | Exactly two students. |
| D03 | Local data root | `C:\Users\ZHX4\Downloads\Datasets` | TEAM-AGREED | Contents not yet inspected. |
| D04 | Main dataset plan | Six stable versions: 100K, 1M, 10M, 20M, 25M, 32M | TEAM-AGREED | Presence and official status must be verified; extension beyond P20 minimum. |
| D05 | Stage 1 | Two-Tower | PROPOSED | Instructor permits this family. |
| D06 | ANN | FAISS | PROPOSED | Index type/metric to be benchmarked. |
| D07 | Stage 2 | LightGBM | PROPOSED | Gradient-boosted trees are listed by instructor. Choose ranker/classifier formulation after design review. |
| D08 | Baselines | Popularity, Item-CF, Biased MF | PROPOSED | Align with booklet's recommendation to use strong baselines. |
| D09 | Top-K | K=10 initial main result | PROPOSED | Can additionally report K=5/20 as secondary metrics if feasible. |
| D10 | Candidate budgets | 100, 200, 500 | PROPOSED | Within instructor range; test actual eligible catalogue size. |
| D11 | Seeds | 3 where feasible | PROPOSED | Record all runs; report mean/std. |
| D12 | Demo | Local Streamlit | OPTIONAL | Only after MVP; Gradio is also mentioned in user's announcement but not required by P20. |
| D13 | Extra model | NCF comparison | OPTIONAL | Only after MVP and extensions. |
| D14 | Report language | English | PROPOSED | Confirm team preference/instructor expectation if uncertain. |
| D15 | Group leader | Not supplied | INSTRUCTOR/TEAM ACTION | Must be designated for two-person group under booklet. |

## B. Instructor clarifications required

| ID | Question | Why it matters | Status |
|---|---|---|---|
| Q01 | Confirm platform deadline: announcement says 5 Jan 2026; booklet says 5 Jan 2027. | The announcement date is in the past and contradicts the booklet calendar. | INSTRUCTOR-CONFIRMATION-REQUIRED |
| Q02 | Does P20 receive the difficult multiplier ×1.10? | P20 is labelled DIFFICILE but the grade table maps P11–P15 only. | INSTRUCTOR-CONFIRMATION-REQUIRED |
| Q03 | Do the six-version benchmark and trade-off study count as the two extensions expected for a two-person group? | Avoid assuming the team adjustment eligibility. | INSTRUCTOR-CONFIRMATION-REQUIRED |
| Q04 | Is the project registration/allocation confirmed for this group and section? | The booklet says no duplicates in the same section and final allocation is published 28 Nov 2026. | TEAM/DELEGATE ACTION |
| Q05 | Confirm whether the 10% missed-checkpoint penalty is applied per checkpoint and how it interacts with the 5-point checkpoint row in the grading grid. | Announcement and booklet wording should be interpreted by instructor. | INSTRUCTOR-CONFIRMATION-REQUIRED |
| Q06 | Confirm what the “one of the 15 projects” wording in the allocation section means, since the booklet lists 20 projects. | Possible editing inconsistency. | OPTIONAL CLARIFICATION |

## C. Instructor-announcement inconsistencies

- Announcement: submission `January 05, 2026`; booklet: `5 January 2027`.
- Announcement: “Four weeks”; booklet calendar: development 29 Nov 2026 – 5 Jan 2027; Project 20 effort 5–6 weeks.
- Announcement says “06 detailed projects” while supplied booklet table of contents lists 20 projects. Clarify if this refers to a separate handout or is a typo.
- The announcement uses “Quantum Computing Projectsé” in its planning paragraph; P20 is a recommendation-systems project. Do not interpret that phrase as changing P20's topic.

## D. Methodology decisions to make after Phase 0

1. Per-user chronological split vs global temporal cutoff; consider both if feasible and explain chosen primary protocol.
2. Positive threshold for ratings (e.g. >=4) and sensitivity analysis.
3. Treatment of rating 3, missing ratings and sampled negatives.
4. Candidate retrieval loss / sampling design for Two-Tower.
5. Dot-product vs cosine score and corresponding FAISS metric.
6. FAISS exact Flat index vs approximate index per scale.
7. LightGBM pointwise classifier vs learning-to-rank objective.
8. How temporally valid retrieved candidates are constructed for ranker training.
9. Cold-start evaluation and fallback policy.
10. Macro vs micro aggregation and users with zero relevant test items.
11. Latency measurement hardware, warm-up, batch size, percentiles and included stages.
12. Exact library versions and Python version.

Do not freeze these based on convenience alone. Document the reasoning and impact.


## E. Additions from the 2026-11-27 vision message and ML-1M verification

| ID | Topic | Value | Status |
|---|---|---|---|
| D16 | Package name | `src/recsys/` (supersedes `src/project20/` in `docs/05`) | TEAM-AGREED |
| D17 | Dataset architecture | Adapter-per-dataset-version; canonical interaction table with `event_type`, `value`, `timestamp`, optional `session_id`; extra columns preserved | TEAM-AGREED |
| D18 | Reference dataset | ML-1M first; others only after full ML-1M MVP | TEAM-AGREED |
| D19 | Primary split | **Superseded by Q07 (2026-11-27):** primary = per-user chronological warm-start (80/10/10 per user); global chronological = secondary robustness experiment | APPROVED |
| D20 | Per-user split parameters | Earliest 80% train / next 10% valid / latest 10% test per user, min 5 interactions (ML-1M min is 20, so no user is excluded) | APPROVED (now primary) |
| D21 | Positive label | `rating >= 4`; ratings kept; eval restricted to warm users/items with dropped counts reported | TEAM-AGREED (provisional) |
| D22 | Recall@K denominator | `|G_u|`: headline = warm relevant items; an `all_relevant` variant also counts cold items | APPROVED with Phase 3 |
| D23 | Ranker candidates | Independent chronological scheme (Q08 approved): retrieval trained on an earlier window, ranker labelled on a later window; valid/test never enter either | APPROVED (implement in Phase 6) |
| D24 | Raw data access | Adapter reads ZIP or directory read-only; derived data goes to git-ignored dirs | PROPOSED |

| ID | Open question | Status |
|---|---|---|
| Q07 | Measured on ML-1M: the global 80/10/10 cut leaves 76% of validation rows and 19% of test rows with cold users (users joined in 2000). Options: keep global split but evaluate only warm users (small, 492 val / 992 test users); choose cutoffs differently; or make per-user chronological the co-primary protocol. | TEAM DECISION REQUIRED |
| Q08 | Ranker training data: candidates generated by a Two-Tower trained on the same rows it labels are over-optimistic. Proposed fix: fit retrieval on an earlier train slice A and build ranker examples from later slice B, then refit for validation/test. | TEAM DECISION REQUIRED (Phase 6) |
| Q09 | "Global popularity" and "item popularity" baselines: are they different? Proposed: global all-time count vs. recent-window count. | TEAM CLARIFICATION |
| Q10 | ml-100k and the other archives are not attached; supply them (or run locally) before their adapters can be written and verified. `ml_belief_2024*` meaning and license unknown. | TEAM ACTION |


## F. Decisions received 2026-11-27 (after the Phase 0/1/2 review)

| ID | Decision | Status |
|---|---|---|
| Q07 | Primary protocol = per-user chronological **warm-start** evaluation (not a global production timeline); global chronological split = separate robustness experiment; cold-user and cold-item coverage reported separately; ID mappings fitted on training data only | **APPROVED** |
| Q08 | Two-Tower trains on an earlier window; LightGBM labels come from a later window. Ranker labels: rating 4-5 positive, 1-2 negative, 3 excluded initially, unobserved unknown. Sampled negatives in the Two-Tower objective are a documented assumption | **APPROVED** (Phase 6) |
| Q09 | One popularity baseline: Global Item Popularity = number of training interactions with rating >= 4; seen items excluded; Item-CF stays separate | **APPROVED** |
| Q10 | Remaining archives are not supplied now; ML-1M stays the development dataset; future datasets stay in the roadmap and are unverified until audited | **APPROVED** |
| D25 | Phase 3 choices made by the assistant (please review): hyper-parameters tuned on validation only, then refit on train+valid for the single test evaluation; Item-CF tuned on validation nDCG@10; Biased MF reported both RMSE-tuned and nDCG-tuned; Biased MF = ALS with biases (FunkSVD-equivalent model); seeds 42/123/2026 for seeded models; a Random baseline added as a sanity floor | PROPOSED |
| D26 | Positive threshold stays `rating >= 4`; sensitivity analysis (other thresholds) not yet run | open |


## G. Phase 3.1 decisions made by the assistant (please review)

| ID | Decision | Status |
|---|---|---|
| D27 | Tie-safe per-user split: boundaries between (user, timestamp) groups minimising |cum - 0.8n| + |cum - 0.9n|; users with < 3 distinct timestamps stay in train | PROPOSED (implemented) |
| D28 | Biased MF early stopping on validation RMSE (patience 3, min_delta 1e-4, max 80 sweeps); refit on train+valid with the found sweep count | PROPOSED (implemented) |
| D29 | Grid expansion rule: extend an axis one step only if the best configuration is at its edge AND validation nDCG was still rising there | PROPOSED (applied once; global Item-CF and MF factors remain at edges) |
| D30 | Bootstrap: percentile, over users, 10,000 resamples, seed 0, 95% | PROPOSED (implemented) |
| Q11 | Run a further expansion for the grid-edge selections (Item-CF k > 400, shrink > 200; MF factors > 128) before Phase 4? | TEAM DECISION |


## H. Repository and execution decisions (2026-11-27)

| ID | Decision | Status |
|---|---|---|
| D31 | One consolidated initial snapshot commit for Phases 0-3.1, pushed to `main`; one commit per phase afterwards; no fabricated history | APPROVED (instruction from the team) |
| D32 | Local Windows PC (RTX 3060) is the primary machine for PyTorch training and large experiments from Phase 4; large artifacts live outside Git under `RECSYS_ARTIFACT_ROOT` | APPROVED |
| D33 | The instructor's booklet PDF is not committed (public repository, redistribution rights unconfirmed); it is git-ignored and summarised in `docs/01`, `docs/02` | PROPOSED (assistant decision, please confirm) |
| Q12 | May the booklet PDF be shared publicly in the repository? Ask the instructor. | INSTRUCTOR-CONFIRMATION-REQUIRED |
| Q13 | Retrieval-window vs ranker-labelling-window cut per user for Q08 (Phase 6) | TEAM DECISION (before Phase 6) |
| Q14 | On Windows (`core.autocrlf=true`) the source manifest hashes CRLF files, so `verify_manifest.py` reports unchanged code as changed and Windows manifests differ from Linux ones. Proposed: hash LF-normalised content in `source_manifest` (Phase 4, see `docs/PHASE4_PLAN.md`) | PROPOSED |


## I. Permanent operating rules (2026-11-27)

| ID | Decision | Status |
|---|---|---|
| D34 | Permanent session rules in `CLAUDE.md`: session initialization, GitHub as shared source of truth between cloud and local sessions, progress tracking (`docs/PROGRESS.md` authoritative), environment/GPU provenance, session handoff | APPROVED (instruction from Abed) |
| D35 | Git policy: every fully completed and verified phase is committed and pushed to `main` automatically without further approval; never commit incomplete work; never force-push or rewrite history; never fabricate student authorship. Starting a new phase, installing packages and training before approval of the environment report still need approval. Supersedes the earlier "no commit/push without approval" rule (D31 remains valid for the initial snapshot) | APPROVED (instruction from Abed) |
| D36 | Assistant interpretation of D35 (please confirm): a documentation-only handoff/status update describing blocked or unfinished work may be committed and pushed, while the unfinished work itself is never committed | PROPOSED |


## J. Phase 4 decisions (2026-11-28)

| ID | Decision | Status |
|---|---|---|
| D37 | Phase 4 design and grid as in `docs/PHASE4_PLAN.md` sections 3-4, both protocols; old nDCG grids not extended first (Q11 not blocking) | APPROVED (user, 2026-11-28) |
| D38 | Memory safety gate and explicit cold-user / cold-item handling (`docs/PHASE4_PLAN.md` section 13) | PROPOSED (assistant values, requested by the user; please confirm); the 6 GiB start floor is D40 |
| D39 | Q14: source manifest hashes LF-normalised content | APPROVED (user, 2026-11-28), implemented in the Phase 4 commit |
| D40 | No GPU training starts with less than 6 GiB available system RAM (applied at launch and before each training, pausing up to 600 s) | APPROVED (floor set by the user 2026-11-28; per-training pause is the assistant's implementation) |
| Q15 | Global protocol: the Two-Tower is below Item-CF (`docs/PHASE4_REPORT.md` section 4). Investigate (diagnostics on validation only) before Phase 6, or report as a limitation? | TEAM DECISION |
