# 06 — Experiment Protocol (provisional; approve before final runs)

## 1. Principles

- Reproducible, leakage-safe, comparable experiments.
- One independent experiment per dataset version and configuration.
- Train/validation/test boundaries must be explicit and persisted.
- Validation is used for model selection/hyperparameter tuning; test is reserved for final evaluation.
- Run multiple seeds if compute permits and report mean and standard deviation.
- Every metric must be traceable to a config, dataset fingerprint, code commit and output log.

## 2. Data split (decision pending)

Primary proposal: chronological evaluation. Decide between:

**Per-user chronological split:** order each user's interactions by timestamp, use earlier interactions for train, following interactions for validation and latest interactions for test. Advantages: tests personalized future prediction for users with history. Risks: short histories and items introduced after training.

**Global time cutoff:** choose timestamp boundaries globally. Advantages: simulates a deployment date; risks: some users may have no history or no test interactions.

The team must choose and justify the primary protocol after inventory. A proposed starting ratio is 80/10/10 by time, but the precise splitting method and minimum interaction rules must be documented and tested. Never use random row splitting as the only evaluation for a temporal recommendation claim.

## 3. Relevance definition

MovieLens ratings are explicit. Proposed primary threshold: `rating >= 4` = relevant. This is not specified by the professor and must be labelled as the team's operational definition. Treat alternative thresholds as sensitivity analysis if feasible. Do not claim missing/unobserved pairs are confirmed negatives.

## 4. Candidate generation

For each eligible test user:
1. Build user representation from allowed pre-test history only.
2. Query Stage 1 for a chosen budget M in {100, 200, 500}.
3. Remove already-seen items using allowed history.
4. Ensure candidates are unique and in catalogue.
5. Record actual candidate count and retrieval scores/ranks.
6. Match candidates against the user's relevant held-out test items.

If fewer than M eligible unseen items exist, return the available eligible set and report it. State candidate-budget distributions.

## 5. Stage-1 candidate recall

Per-user:

`CandidateRecall_u = |C_u ∩ G_u| / |G_u|`

where:
- `C_u` is the set of retrieved candidates for user u after eligibility/seen filtering;
- `G_u` is the set of relevant held-out test items for u.

Define the evaluation population. Exclude users with `|G_u| = 0` from per-user recall macro average, and report how many were excluded. Also report aggregate hit/ground-truth counts or micro recall where useful. Candidate recall must not be calculated from a different relevance definition than final Recall@K.

## 6. End-to-end ranking metrics

Final recommendations `L_K(u)` are the first K results after Stage 2. Proposed primary K is 10.

`Recall@K(u) = |L_K(u) ∩ G_u| / |G_u|`.

For binary relevance:

`DCG@K(u) = sum_{j=1..K} rel_j / log2(j+1)`

`nDCG@K(u) = DCG@K(u) / IDCG@K(u)`.

If graded relevance is used, define the gain function (e.g. `2^rel - 1`) explicitly. Avoid mixing the binary and graded formula silently. Aggregate macro across eligible users and report aggregation policy.

Invariant: if final items are only selected from candidates and both metrics use same eligible test ground truth, end-to-end Recall@K cannot exceed candidate recall for the same user/aggregation setup. Add a test for this property where mathematically applicable.

## 7. Training Two-Tower

Must document:
- user/item feature inputs;
- embedding dimension;
- architecture and activation functions;
- scoring function (dot product or cosine);
- objective/loss;
- positive and negative sample definitions;
- negative sampling method and seed;
- optimizer, learning rate, batch size, epochs;
- regularization, dropout/weight decay;
- validation policy, early stopping and checkpoint selection;
- item embedding export and mapping version.

Do not pick hyperparameters only because they are common online. Run validation-driven experiments and record actual values.

## 8. FAISS experiments

For each scale compare appropriate retrieval options when feasible:
- exact inner-product/cosine Flat search;
- one suitable approximate index.

Record index type, vector normalization, metric, parameters, build duration, index memory, query latency and candidate recall. At small sizes exact Flat search may be the better baseline; do not assume ANN always wins.

## 9. Re-ranker training

- Re-ranker uses candidate items only.
- Document pointwise vs ranking formulation.
- Use training candidates generated without future leakage and as similar as possible to serving candidates.
- All user/item features must be available at request time and calculated from allowed history.
- Use validation for hyperparameter choice and early stopping.
- Test final selected configuration only after choices are frozen.

## 10. Baselines

At minimum:
- Popularity.
- Item-based CF.
- Biased MF.

Report ranking metrics under the same candidate eligibility, split and ground truth. If a baseline does not have a candidate-generation/re-ranking structure, explain how its end-to-end Top-K output is compared fairly.

## 11. Scale matrix

Run independent suite for each verified stable dataset: 100K, 1M, 10M, 20M, 25M, 32M.

For each capture:
- counts and source fingerprint;
- preprocessing time and peak memory if available;
- model training time;
- embedding generation time;
- FAISS index build time and memory;
- candidate recall at M;
- final Recall@10 and nDCG@10;
- reranking time and full serving latency;
- failures/limitations.

If hardware/time prevents a full configuration, mark the run `NOT RUN` and explain. Do not substitute estimated results for measured results.

## 12. Latency protocol

Separate:
- offline preprocessing time;
- training time;
- item embedding export time;
- index build time;
- per-request user embedding time;
- ANN retrieval time;
- feature construction time;
- reranker inference time;
- sorting/output time;
- end-to-end serving-style latency.

Record device, GPU/CPU, RAM, software versions, batch size, warmup, number of measured requests, cache state, concurrency (if tested), and p50/p95/p99 where sample size supports it. Clearly state if timings are single-process local measurements.

## 13. Statistical reporting

Run at least three seeds for primary claims if feasible. Report mean ± standard deviation, sample counts and confidence/limitations. If only one seed is feasible, disclose this as a limitation.

## 14. Required outputs

Store machine-readable results (CSV/Parquet/JSON) plus scripts that generate report tables and plots. Preserve failed runs and logs. Every chart must have title, axis labels, legend where needed, units and source/config annotation.

---
## Update 2026-11-27
Measured on ML-1M: the global 80/10/10 split gives mostly cold validation users (see Q07 and `docs/EXPERIMENT_LOG.md`, DATA-PROFILE-001). The protocol above is therefore not frozen until Q07 is decided. Recall@K uses denominator `|G_u|` (D22). This file is the project's EXPERIMENT_PROTOCOL; no separate copy exists.


## Update 2026-11-27 (Phase 3): operative protocol
- PRIMARY: per-user chronological warm-start (earliest 80% / next 10% / latest 10% of each user's interactions). It is not a global production timeline. SECONDARY: global chronological 80/10/10, reported separately (Q07).
- Tuning on validation only (models fit on train); final test = refit on train+valid, history for seen-item exclusion = train+valid, test evaluated once per frozen configuration.
- Headline metrics: warm users and warm relevant items; `all_relevant` variant keeps cold items in the denominator and sends cold users to the popularity fallback. Cold coverage is always printed.
- Ground truth: items with rating >= 4 in the evaluation split; unobserved pairs are never negatives. Recall@10 denominator = number of relevant items; nDCG binary with IDCG over min(|G|,10).
- Ranker labels (Phase 6, Q08): earlier window for retrieval training, later window for ranker labels; 4-5 positive, 1-2 negative, 3 excluded, unobserved unknown.
- Uncertainty: std over seeds for seeded models; 95% bootstrap over users (1,000 resamples, seed 0) and paired bootstrap differences vs Item-CF.

---
## Update 2026-11-27 (Phase 3.1): operative protocol changes
- **Per-user split is tie-safe:** a user's interactions sharing a timestamp are never divided across train/valid/test. Boundaries are chosen between distinct-timestamp groups to be closest to 80% / 90% cumulative counts. Users with fewer than 3 distinct timestamps (or fewer than `min_interactions`) stay entirely in train and are counted; per-user and aggregate deviations from 80/10/10 are recorded in the split metadata (ML-1M: aggregate 79.89/10.06/10.05; 557 users off by > 5 pp). The row-rank split remains available only as `tie_safe=False` for reproducing run1. Strict per-user ordering (max train < min valid, max valid < min test) is asserted in every run. The global split shares no timestamp between partitions by construction (verified).
- **Biased MF stopping:** validation-RMSE early stopping (patience 3, min_delta 1e-4, max 80 sweeps); best sweep restored; final train+valid refit uses exactly that sweep count; RMSE-tuned and nDCG-tuned selections stay separate; test data is never used for stopping or selection.
- **Item-CF:** blocked top-k sparse implementation, numerically identical to the dense reference on ML-1M.
- **Grids:** expanded only where validation was still improving at the edge; the edge flag of every selection is stored in the results.
- **Statistics:** paired percentile bootstrap over users, 10,000 resamples, seed 0, 95% intervals; primary comparison Item-CF minus Popularity, reported separately per protocol with the number of evaluated users.
- **Provenance:** every run has a unique run id, git state (commit `null` if none), source-file hash manifest, config fingerprint, archive hash, and a process record with the real exit code (`scripts/run_tracked.py`); existing runs are never overwritten.
