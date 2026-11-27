# 02 — Project 20 Specification (source-grounded)

## Source location

Official booklet, section 17.20, printed page 80 (PDF page 81), with title page on printed page 79/PDF page 80.

## Title and classification

**Project 20 — Industrial Two-Stage Recommendation Pipeline**  
Difficulty: `DIFFICILE`  
Appeal: `COUP DE CŒUR`  
Estimated effort: 5–6 weeks.

## Learning objectives stated by the instructor

1. Design and implement a two-stage architecture mirroring production systems: a cheap candidate-generation stage followed by a more expressive re-ranking stage.
2. Measure candidate-generation recall (how many eventual ground-truth items are retrieved) and end-to-end ranking quality.
3. Discuss latency, scalability and practical trade-offs between stages.

## Dataset options stated by the instructor

- Amazon Reviews (chosen category), or
- MovieLens 1M / 10M.

The six-version MovieLens benchmark is the team's proposed extension. Verify which local versions exist before promising full-scale runs.

## Architecture stated by the instructor

### Stage 1 — Candidate generation

Produce **100–500 candidates per user**. Possible methods listed:
- Two-Tower retrieval;
- Item-CF;
- Popularity + approximate nearest neighbours;
- A simple embedding ANN index.

### Stage 2 — Re-ranking

Score candidates with a richer model that can use more features and computation. Options listed:
- Matrix Factorization (MF);
- Neural Collaborative Filtering (NCF);
- Gradient-boosted trees;
- A small Transformer.

The booklet's diagram shows: `User + context → Stage 1 Candidate generation → Stage 2 Re-ranking → Top-N`.

## Mandatory MVP (five tasks)

1. Implement Stage 1 returning 100–500 candidates per user.
2. Implement Stage 2 re-ranking those candidates with a stronger model.
3. Report end-to-end `Recall@K` / `nDCG@K`.
4. Report Stage-1 recall (fraction of test items present among candidates) and discuss implications for end-to-end quality.
5. Provide short analysis of estimated serving latency and possible production optimizations.

## Key references listed by the instructor

- Covington et al., “Deep Neural Networks for YouTube Recommendations”, RecSys, 2016.
- Industrial two-tower and multi-stage systems at Google / YouTube / Pinterest / TikTok, etc. (This is a pointer to industrial practice, not a complete bibliographic citation.)

## Project interpretation for this team

Proposed main configuration:
- Two-Tower for Stage 1.
- FAISS for vector candidate retrieval.
- LightGBM for Stage 2.
- Popularity, Item-CF and Biased MF baselines.
- MovieLens stable versions as independent benchmark datasets.

This choice stays within the method families listed by the instructor. FAISS is a proposed retrieval implementation detail. LightGBM is one gradient-boosted-tree implementation. None of these specific package choices is mandated by the Project 20 page.

## Acceptance criteria

- A callable end-to-end pipeline with clear Stage-1 and Stage-2 interfaces.
- Candidate count within 100–500 where enough eligible unseen items exist.
- Each final recommendation originates from the candidate set.
- Candidate recall is separately computed and reported.
- End-to-end Recall@K and nDCG@K computed on held-out relevant test interactions.
- Leakage prevention and eligibility filtering are tested.
- Serving latency is measured/reported with methodology and hardware details.
- Baselines and limitations are documented.
