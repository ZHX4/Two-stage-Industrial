# 00 — Project Charter

## 1. Project identity

- Official title: **Project 20 — Industrial Two-Stage Recommendation Pipeline**.
- Proposed research subtitle: **Scale-Aware Evaluation of an Industrial Two-Stage Recommendation Pipeline Across MovieLens Benchmarks**.
- Course: Machine Learning — Recommendation Systems.
- Instructor: Prof. Abdelouahab Moussaoui.
- University: Ferhat Abbas University — Sétif 1.
- Academic year: 2026–2027.
- Team: Abed Zakaria Seif Alislem and Bachtouti Faouzi.
- Repository: `https://github.com/ZHX4/Two-stage-Industrial`.

The subtitle is a proposed description of the team's extension; it does not replace the official project title.

## 2. Problem statement

Large catalogues make it computationally expensive to score every item with a rich model for every user request. The project implements a two-stage recommendation architecture:

1. **Candidate generation:** retrieve a relatively small set of promising items quickly.
2. **Re-ranking:** apply a more expressive model to order those candidates and produce final Top-N recommendations.

The project must evaluate candidate retrieval separately from end-to-end recommendation quality and discuss latency, scalability and production trade-offs.

## 3. Research question

Primary question:

> How effectively can a two-stage recommendation pipeline retrieve relevant items, rank them, and control serving cost?

Proposed extension question:

> How do retrieval recall, ranking quality, memory use and latency change across independently evaluated MovieLens dataset scales?

## 4. Goals

- Implement a reproducible candidate-generation stage returning 100–500 candidates per eligible user.
- Implement a stronger re-ranking stage operating only on those candidates.
- Measure Stage-1 candidate recall.
- Measure end-to-end Recall@K and nDCG@K.
- Compare against strong classical baselines.
- Measure offline build/training cost and online-style serving latency separately.
- Explain cold-start, sparsity, candidate loss, popularity bias and scalability limitations.
- Produce code, technical documentation, scientific report, defense material and demo required by the booklet.

## 5. Scope

### Mandatory core

- A functioning two-stage pipeline.
- Stage-1 candidates: 100–500 where catalogue eligibility permits.
- Stage-2 re-ranking.
- Candidate recall and final ranking metrics.
- Latency and production optimization discussion.
- Baselines and complete submission deliverables.

### Planned team extensions

1. Independent multi-scale benchmark across the available stable MovieLens versions: 100K, 1M, 10M, 20M, 25M, 32M.
2. Controlled retrieval-budget / reranking / latency trade-off study.

These are team-proposed extensions. Their recognition for the two-student adjustment should be confirmed with the instructor.

### Optional stretch work

- NCF as a second re-ranker comparison.
- Streamlit local demo.
- Additional exact-vs-approximate retrieval experiment.

Optional work must not delay or compromise the mandatory MVP.

## 6. Out of scope unless approved

- Commercial production deployment.
- Public user accounts or personal data collection.
- Mobile application.
- Payment or transaction functionality.
- Claiming real-world production throughput based only on local offline tests.
- Combining all MovieLens datasets into one artificial interaction matrix.

## 7. Success criteria

The project is successful when:
- The pipeline runs reproducibly from documented commands.
- Stage 2 only re-ranks Stage-1 candidates.
- All metrics are computed from a leakage-safe test protocol.
- Results are traceable to dataset, config, seed, code version and logs.
- Baselines are compared fairly.
- The team can explain architecture and failures.
- Every deliverable and physical submission requirement is satisfied.

## 8. Constraints

- Python only; no R.
- Raw data remains outside Git.
- The team uses Claude Code as the primary coding agent but reviews and understands all generated work.
- No fabricated data, results, timings, references or contributions.
