# Results Schema and Experiment Traceability

Every run should write a machine-readable record. Suggested fields (adapt as necessary, but preserve provenance):

- `run_id`
- `timestamp_utc`
- `git_commit`
- `dataset_version`
- `dataset_fingerprint`
- `split_protocol`
- `relevance_definition`
- `seed`
- `retrieval_model`
- `retrieval_loss`
- `faiss_index_type`
- `faiss_metric`
- `candidate_budget`
- `reranker_model`
- `reranker_objective`
- `k`
- `candidate_recall_macro`
- `candidate_recall_micro`
- `recall_at_k_macro`
- `ndcg_at_k_macro`
- `eligible_user_count`
- `excluded_user_count`
- `preprocessing_seconds`
- `training_seconds`
- `embedding_export_seconds`
- `index_build_seconds`
- `index_memory_bytes`
- `retrieval_latency_p50_ms` / `p95_ms` / `p99_ms` if measured
- `feature_latency_ms`
- `rerank_latency_ms`
- `end_to_end_latency_p50_ms` / `p95_ms` / `p99_ms` if measured
- `hardware_description`
- `software_environment_id`
- `config_path`
- `log_path`
- `status` (`SUCCESS`, `FAILED`, `NOT_RUN`)
- `notes`

Do not fill metric or timing fields with guesses. Use null/empty plus a clear status when not measured. Store per-user metric output separately when appropriate; avoid huge files in Git.
