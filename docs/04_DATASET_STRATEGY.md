# 04 — Dataset Strategy and Data Governance

## 1. User-supplied location

Windows data root:

`C:\Users\ZHX4\Downloads\Datasets`

WSL equivalent if applicable:

`/mnt/c/Users/ZHX4/Downloads/Datasets`

The directory has not yet been inspected by Claude Code. Treat every dataset's presence, size, schema and completeness as **unverified** until Phase 0.

**Update 2026-11-27:** Phase 0 could not see this folder (the cloud VM has no access to the team's `C:` drive). Only the attached `ml-1m.zip` was verified (see `docs/DATASET_INVENTORY.md`); every other archive, and the local folder itself, is still unverified until a local session inspects it.

## 2. Target stable MovieLens benchmark set

The team's requested independent benchmark set is:

| Label | Expected family | Local presence |
|---|---|---|
| ml-100k | 100K | UNVERIFIED |
| ml-1m | 1M | VERIFIED 2026-11-27 (attached archive, see `docs/DATASET_INVENTORY.md`) |
| ml-10m | 10M | UNVERIFIED |
| ml-20m | 20M | UNVERIFIED |
| ml-25m | 25M | UNVERIFIED |
| ml-32m | 32M | UNVERIFIED |

Use each version independently. Do not merge interactions across versions. Some versions may differ in metadata, schema, user features, movie features, timestamps, licenses or archive layout. Read included README files before loading.

The official P20 page itself names MovieLens 1M / 10M as an option. The additional versions are a proposed benchmark extension. The team should confirm with the professor that this satisfies one of the expected two extensions for a two-person group.

## 3. Variants to inventory but not mix into main stable benchmark

Identify, classify and report:
- `ml-latest-small`;
- `ml-latest`;
- synthetic MovieLens 1B;
- any other versions, archive copies or partial extractions.

A changing `latest` snapshot should not be mixed into reproducible stable benchmark claims without a dated snapshot and explicit methodological justification. Synthetic data must be clearly labelled synthetic and kept separate from real benchmark results.

## 4. Phase 0 inventory requirements

For every file/archive/folder capture:
- path relative to root;
- file size;
- archive format and integrity if checkable without extraction;
- dataset version identification and confidence;
- README/usage terms;
- files present and missing;
- schema, separator, header and encoding;
- rating scale, timestamp units and feature availability;
- row counts (exact only if safely verified);
- unique users/items;
- missing values and duplicate rows, if safe to inspect;
- extraction completeness;
- checksum (SHA-256) if practical;
- whether memory-safe processing is feasible.

Never modify originals. Do not extract archives or download missing data in Phase 0.

## 5. Common internal interaction schema

Proposed normalized schema:

| Column | Type | Meaning |
|---|---|---|
| `user_id` | string or integer key | Original user identifier retained/mapped consistently |
| `item_id` | string or integer key | Original movie identifier retained/mapped consistently |
| `rating` | numeric | Explicit rating in source scale |
| `timestamp` | integer/datetime | Source timestamp normalized to UTC or documented unit |
| `dataset_version` | string | Dataset provenance identifier |

Optional metadata should live in separate tables where appropriate:
- `items`: item ID, title, genres, tags or other available attributes;
- `users`: user ID and only source-supported attributes;
- `tags`: user/item/tag/time if available.

Do not fabricate absent features. Preserve original IDs or maintain reversible mapping tables.

## 6. Preprocessing policy

1. Read the dataset-specific README and source terms.
2. Parse with a version-specific adapter.
3. Normalize data types and timestamp units.
4. Validate rating ranges and key uniqueness assumptions.
5. Record duplicates; decide how to handle them with evidence.
6. Build consistent user/item mappings using training data only for model inputs.
7. Preserve raw source files unchanged.
8. Write derived data to a separate cache/processed area, never back into raw folders.
9. Use chunked/streaming or columnar formats for larger datasets if needed.
10. Record preprocessing config and dataset fingerprint.

## 7. Feedback and relevance labels

MovieLens provides explicit ratings. The P20 page does not prescribe a positive-rating threshold. A candidate primary definition is `rating >= 4` as relevant, but this is provisional. Consider a sensitivity check at alternative thresholds when practical.

Do not assume unobserved interactions are true negative preferences. For sampled-negative training, record sampling strategy, random seed and candidate distribution.

## 8. Dataset split protocol

Use a time-aware split. The precise choice (per-user temporal holdout vs global timestamp cut) is a methodological decision to be approved after Phase 0. Prevent all temporal leakage. Keep train, validation and test user-item interactions disjoint for the intended evaluation protocol. Explain whether the protocol is warm-start only and separately report users/items with insufficient history or cold-start cases.

## 9. Storage and Git

- Raw dataset archives and extracted data remain outside Git.
- Do not put large derived matrices, embeddings, ANN indices, checkpoints or prediction dumps in Git unless they are tiny and explicitly approved.
- Git should contain loader code, preprocessing config, data links, small synthetic unit-test fixtures, and instructions to reproduce.
- Use `.gitignore` for data, checkpoints, caches, logs and local secrets.
- Do not redistribute MovieLens data; refer to the official source and its usage terms.

## 10. Six-scale experiment policy

Run each dataset independently using comparable protocols. Report differences in dataset composition and available side information. Common-feature comparisons should use fields available consistently across all versions. Any additional metadata experiment must be labelled separately because it may not be comparable across versions.
