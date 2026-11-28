# Project 20 — Industrial Two-Stage Recommendation Pipeline

**Team:** Abed Zakaria Seif Alislem and Bachtouti Faouzi  
**University:** Ferhat Abbas University — Sétif 1 (Computer Science, AI Engineering)  
**Instructor:** Prof. Abdelouahab Moussaoui — **Course year:** 2026–2027  
**Repository:** https://github.com/ZHX4/Two-stage-Industrial

A modular, adapter-based recommender framework (`src/recsys/`) for the official Project 20 task: Stage 1 candidate generation (100–500 candidates per user) followed by Stage 2 re-ranking, evaluated with candidate recall, Recall@K and nDCG@K, plus a serving-latency analysis. Development dataset: MovieLens 1M; other datasets are future work behind the same adapter interface.

## Status (see `docs/PROGRESS.md`)
| Phase | State |
|---|---|
| 0 Audit, 1 Foundation, 2 ML-1M data pipeline | done (`docs/PROJECT_HISTORY.md`) |
| 3 Baselines (Popularity, Item-CF, Biased MF) and 3.1 corrections | done, reports in `docs/PHASE3_REPORT.md`, `docs/PHASE3_1_REPORT.md` |
| 4 Two-Tower retrieval (Stage 1) | done on ML-1M, report in `docs/PHASE4_REPORT.md` |
| 5 FAISS, 6 LightGBM re-ranking | **not started** |
| 7+ end-to-end evaluation, multi-scale benchmark, extensions, report, defense | planned (`docs/IMPLEMENTATION_PLAN.md`) |

No FAISS or LightGBM code exists yet, so there is no two-stage result yet.

Stage-1 candidate recall (test, macro, exact retrieval; run `two_tower_ml1m_run1`):

| Protocol (users) | Model | @100 | @200 | @500 |
|---|---|---|---|---|
| Per-user chronological (5,766) | Popularity / Item-CF / Two-Tower | 0.266 / 0.402 / 0.513 | 0.391 / 0.566 / 0.651 | 0.618 / 0.788 / 0.822 |
| Global chronological (1,158) | Popularity / Item-CF / Two-Tower | 0.285 / 0.317 / 0.294 | 0.413 / 0.462 / 0.437 | 0.640 / 0.707 / 0.677 |

Classical top-10 baselines on ML-1M (test split, K=10, per-user chronological warm-start protocol, 5,766 evaluated users; run `baselines_ml1m_phase3_1_run2`, full tables and the global-split robustness results in `docs/PHASE3_1_REPORT.md`):

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| Random (sanity floor) | 0.0028 | 0.0031 |
| Global Item Popularity | 0.0515 | 0.0595 |
| Item-CF (tuned) | 0.0819 | 0.0869 |
| Biased MF (nDCG-tuned) | 0.0274 | 0.0305 |

## Git state and working with Claude Code
`main` starts with the consolidated initial snapshot `0ddfd5b` (Phases 0 to 3.1, developed before the first commit existed; see `docs/PROJECT_HISTORY.md`); every later completed phase gets its own commit. `docs/PROGRESS.md` ("Current state") is the authoritative status. Claude Code sessions, cloud or local, follow the permanent rules in `CLAUDE.md`: read the documents and inspect Git at the start, record environment/GPU provenance, leave a handoff record, and commit and push completed, verified phases to `main` automatically (never incomplete work, never force-push, never fabricated authorship). Starting a new phase, installing packages and training still need Abed's approval.

## Repository map
| Path | Content |
|---|---|
| `src/recsys/` | `data/` (schema, adapters), `preprocessing/` (ID mappings), `splits/` (global, per-user tie-safe, leakage checks), `models/baselines/`, `evaluation/`, `experiments/` (runner, tracking, reporting), `utils/` |
| `tests/` | unit and integration tests (synthetic data; one real-archive test needs `RECSYS_ML1M_PATH`) |
| `scripts/` | `profile_dataset.py`, `run_baselines.py`, `run_tracked.py`, `check_environment.py`, `verify_manifest.py`, `compare_item_cf.py`, `measure_models.py` |
| `configs/` | experiment configs (`baselines_ml1m.yaml`; `legacy/` = Phase 3 config) |
| `outputs/results/` | small verified result files (run1, run2, Item-CF comparison, measurements) |
| `docs/` | project control and reports (see below) |

Key documents: `CLAUDE.md` (operating rules), `docs/PROJECT_SPEC.md` (official requirements vs team decisions vs extensions vs unverified assumptions), `docs/IMPLEMENTATION_PLAN.md`, `docs/DATASET_INVENTORY.md`, `docs/06_EXPERIMENT_PROTOCOL.md` (the experiment protocol), `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`, `docs/PROGRESS.md`, `docs/EXPERIMENT_LOG.md`, `docs/05_SYSTEM_ARCHITECTURE.md`, `docs/PROJECT_HISTORY.md`, `docs/LOCAL_SETUP_WINDOWS.md`.

## Installation and run commands
Local Windows setup with GPU: `docs/LOCAL_SETUP_WINDOWS.md`. Minimal CPU setup (Phases 1–3):
```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements/environment_phase3_cloud_reference.txt   # versions used for the Phase 3 results
export RECSYS_ML1M_PATH=/path/to/ml-1m.zip                 # raw data stays outside Git
python -m pytest -q
python scripts/profile_dataset.py --dataset ml-1m --source "$RECSYS_ML1M_PATH"
python scripts/run_tracked.py --out outputs/results/<new_run_id> -- \
    python scripts/run_baselines.py --config configs/baselines_ml1m.yaml --run-id <new_run_id> --out outputs/results/<new_run_id>
```
Phase 4 on the Windows GPU PC (use the `.venv` interpreter for both processes; set `RECSYS_ARTIFACT_ROOT` outside the checkout; versions in `requirements/environment_local_windows_20261127.txt`):
```powershell
.\.venv\Scripts\python.exe scripts\run_tracked.py --out outputs\results\<new_run_id> -- .venv\Scripts\python.exe scripts\run_retrieval.py --config configs/two_tower_ml1m.yaml --run-id <new_run_id> --out outputs/results/<new_run_id>
.\.venv\Scripts\python.exe scripts\verify_retrieval.py outputs\results\<new_run_id>
```
Add `--smoke` after `--out ...` for the short gate check.

The final pinned `requirements.txt` is created only after a clean install and test run on the team machine (not yet done; `requirements/requirements.in` is the provisional list).

## Data, licence and integrity
Raw MovieLens data and archives are never committed (`docs/04_DATASET_STRATEGY.md`). MovieLens is used under the GroupLens terms (research use, cite Harper & Konstan, ACM TiiS 5(4), 2015, DOI 10.1145/2827872; no redistribution). The instructor's booklet PDF is not redistributed here (`reference/README.md`). The code was written by an AI coding agent (Claude Code) and must be reviewed and understood by both students; AI use is to be disclosed in the report (`docs/10_ACADEMIC_INTEGRITY_AND_AI_USE.md`, `docs/PROJECT_HISTORY.md`).
