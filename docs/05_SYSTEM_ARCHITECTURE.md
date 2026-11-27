# 05 — Proposed System Architecture

## 1. End-to-end flow

```text
Raw MovieLens version (one benchmark at a time)
       |
       v
Version-specific adapter and validation
       |
       v
Normalized interactions + metadata tables
       |
       v
Leakage-safe temporal split
       |
       +-----------------------> Classical baselines
       |
       v
Two-Tower training (Stage 1)
       |
       +--> user embedding at request time
       +--> precomputed item embeddings
                         |
                         v
                 FAISS item index
                         |
                         v
            100 / 200 / 500 candidates
                         |
                         v
             User-item feature builder
                         |
                         v
              LightGBM re-ranking
                         |
                         v
                Final Top-N list
                         |
                         v
          Recall@K / nDCG@K / latency
```

## 2. Component boundaries

### Dataset adapters

One adapter per source schema or compatible family. Adapters produce a normalized DataFrame/Arrow table with canonical columns and explicit metadata. Do not force incompatible files through one brittle parser.

### Baselines

- Popularity: rank eligible items by training-only interaction count or a documented popularity score.
- Item-CF: compute item similarities from training interactions; define similarity, shrinkage/normalization and candidate generation method.
- Biased MF: predict user-item preference using global mean, user/item biases and latent factors, or another clearly documented biased matrix factorization implementation.

All baseline comparisons must use the same temporal split, user eligibility, seen-item filtering, relevance ground truth and candidate/test protocol where applicable.

### Stage 1 — Two-Tower

- User tower maps user/history features to a dense vector.
- Item tower maps item ID and permissible item features to a dense vector.
- Both output same-dimensional vectors.
- Training objective and negative sampling must be selected/documented.
- Item vectors may be precomputed for an index snapshot.
- User vector is calculated for a recommendation request.
- Candidate IDs and retrieval scores flow to Stage 2.

Initial retrieval budgets: 100, 200, 500. All are within the instructor's 100–500 requirement. If the requested count exceeds the eligible unseen catalogue size, return all eligible items and explicitly report the shortfall.

### FAISS

FAISS provides nearest-neighbour search over item embeddings. Decide exact Flat vs approximate index based on benchmark evidence. Record metric, normalization, index type, construction parameters, search parameters, build duration, memory, query latency and retrieval quality.

Never use an index containing item embeddings trained/constructed with held-out information unavailable at evaluation time.

### Stage 2 — LightGBM

Input: retrieved candidate user-item pairs plus features available at serving time.

Potential features (only use when genuinely available):
- Two-Tower retrieval score;
- user historical interaction count and rating statistics;
- item training-only popularity and interaction statistics;
- item/user genre or metadata compatibility where available;
- recency/activity features based only on pre-request history;
- MF score as a feature if computed leakage-safely.

Choose pointwise classification/regression vs learning-to-rank after testing data requirements. If using a ranking objective, group rows by user/query and ensure group sizes align exactly with the ordered rows. Document relevance labels and metric.

Candidate training rows should resemble inference candidates. Prefer temporally valid retrieval-generated candidates for ranker training; do not create an unrealistically easy or leaky ranker training set.

### Final output

For each user return unique, unseen, eligible candidates ordered by Stage-2 score. Store item ID, retrieval rank/score, rerank score and final rank to support explanations and audits.

## 3. Proposed repository modules

```text
src/
  project20/
    config/              # configuration loading and validation
    data/                # dataset inventory, adapters, validation, splits
    baselines/           # popularity, item-CF, biased MF
    retrieval/           # Two-Tower, embedding export, FAISS index/search
    ranking/             # features, LightGBM trainer and predictor
    pipeline/            # orchestration and serving-style interfaces
    evaluation/          # candidate recall, Recall@K, nDCG@K, latency
    utils/               # seeds, paths, logging, hardware, serialization
```

Actual structure may change after Phase 0, but maintain clear separation between reusable source code and exploratory notebooks.

## 4. Proposed run modes

- `audit`: inspect input data without model training.
- `preprocess`: create version-specific processed data/cache.
- `train-baselines`: train classical baselines.
- `train-retrieval`: train Two-Tower.
- `build-index`: export item vectors and build FAISS index.
- `train-ranker`: create training candidates/features and train LightGBM.
- `evaluate`: run candidate and final ranking metrics.
- `benchmark`: record build/training/serving timings.
- `recommend`: generate Top-N for a known eligible user.

CLI commands are design targets; do not claim they exist until implemented and tested.

## 5. Offline vs online-style work

Offline:
- preprocessing;
- model training;
- item embedding generation;
- FAISS index construction;
- feature statistics computation.

Online-style request:
- load/compute user representation;
- retrieve candidates;
- compute request-time features;
- score candidates with ranker;
- sort and return Top-N.

Report offline training/index time separately from serving latency. Do not describe local benchmark latency as production service-level performance.

---
## Update 2026-11-27: package layout (D16/D17)
The importable package is `src/recsys/` (not `project20`). Implemented so far: `data/schema.py`, `data/adapters/{base,movielens}.py`, `preprocessing/mappings.py`, `splits/{temporal,per_user,checks}.py`, `evaluation/{metrics,ground_truth}.py`. Planned adapters (`amazon_reviews`, `retailrocket`, `belief`) and `models/`, `experiments/`, `splits/session.py` do not exist yet. See `docs/IMPLEMENTATION_PLAN.md`.
