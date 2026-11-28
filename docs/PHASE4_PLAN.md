# Phase 4 plan — Two-Tower retrieval on MovieLens 1M

**Status: APPROVED by the user on 2026-11-28 (with the three additions of section 13) and EXECUTED the same day; results in `docs/PHASE4_REPORT.md`. The text below is the plan as approved, so "no code exists" style statements and estimates are historical.** Prepared 2026-11-27 by Claude Code (AI-generated). It extends `docs/PHASE4_LOCAL_HANDOFF.md` section 3. None of these choices is an instructor requirement; the instructor requires Stage 1 to return 100–500 candidates and its recall to be reported.

## 1. Goal and scope
A PyTorch Two-Tower retriever whose candidate recall at M = 100, 200, 500 is measured with exact (matrix-product) retrieval, against Popularity and Item-CF used as Stage-1 generators, on both existing protocols (per-user tie-safe primary, global secondary).

Out of scope: FAISS, LightGBM, any package installation, other datasets, demographics and genre ablations, latency claims, the Q08 retrieval/ranker window cut (Q13, Phase 6). `fit(frame, valid)` takes any interaction frame, so Phase 6 can fit it on an earlier window without redesign.

## 2. Measured sizing facts (train / train+valid only; test not read)
| | per-user train | per-user train+valid | global train | global train+valid |
|---|---|---|---|---|
| Interactions | 799,023 | 899,663 | 800,164 | 900,188 |
| Positives (rating >= 4) | 469,967 | 523,534 | 463,017 | 520,829 |
| Users / items | 6,040 / 3,667 | 6,040 / 3,684 | 5,400 / 3,662 | 6,011 / 3,678 |
| Users without a positive | 2 | 2 | 4 | 4 |
| Items without a positive | 202 | 190 | 193 | 187 |
| Positives per user: median / p90 / max | 47 / 182 / 1,206 | 52 / 204 / 1,317 | 54 / 199 / 1,209 | 54 / 201 / 1,233 |
| Positives with empty causal history | 9,528 | 9,528 | 8,559 | 9,488 |
| Minimum eligible unseen items per user | 1,815 | 1,601 | 1,813 | 1,649 |

18 genres. Every user has far more than 500 eligible items, so no short candidate list is expected.

## 3. Architecture
```text
user id ──embedding(d)────────────┐
last N positive history items ──► shared item-id embedding(d) ──masked mean(d)──┤ concat ─► Linear(2d) ─ ReLU ─ Dropout ─ Linear(d) ─ L2 norm = u
item id ──embedding(d) (same table) ┐
18-dim genre multi-hot ─────────────┤ concat ─► Linear(2d) ─ ReLU ─ Dropout ─ Linear(d) ─ L2 norm = v
score(u, i) = u · v   (cosine; Phase 5 FAISS must use inner product on these unit vectors)
```
- **Positives:** interactions with rating >= 4 (D21). Ratings 1–3 are not used as explicit negatives.
- **History:** during training, the user's positives with a timestamp **strictly earlier** than the target (never contains the target or same-second ties), most recent N = 50; empty history gives a zero vector. At evaluation, the last N positives of the fit data.
- **Loss:** in-batch sampled softmax, `logit_ij = (u_i · v_j)/τ − log q_j`, with `q_j` = item j's share of training positives. Off-diagonal items that are fit-data positives of user i (including duplicates of the target) are masked. In-batch items are **assumed** non-relevant (Q08); document it.
- **Items without a positive** stay in the candidate universe (as in the baselines); their id embedding is barely trained and mostly genres separate them. Their share of retrieved candidates is reported.
- **Cold users:** popularity fallback (global protocol only; 0 cold users per-user).

## 4. Training configuration
| Setting | Proposal |
|---|---|
| Optimizer | AdamW, weight decay 1e-5 |
| Grid (validation only) | d ∈ {64, 128} × τ ∈ {0.05, 0.1, 0.2} × lr ∈ {1e-3, 3e-3} = 12 configs per protocol, seed 42 |
| Fixed | batch 2,048 (about 230 steps per epoch), dropout 0.1, N = 50, fp32 (no mixed precision) |
| Epochs | max 50; early stop on validation macro candidate **Recall@100**, patience 5, min_delta 1e-4 |
| Selection | highest validation Recall@100; Recall@200/500 reported, not used |
| Final | refit on train+valid with the frozen config and best epoch count (same rule as D28), seeds 42/123/2026, test evaluated once |
| Grid edges | flagged; extend one step only under rule D29 |
| Determinism | seeded init and shuffling, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; history pooled with a padded embedding plus masked mean (not `EmbeddingBag`, to stay deterministic). Verified by running one seed twice and recording whether results are identical |

**Fair baselines:** Item-CF is **re-tuned on validation Recall@100** (existing 5×5 grid), because its Phase 3.1 selection optimised nDCG@10. Popularity has nothing to tune. Report how many Item-CF candidates have score 0 (filled in item-id order).

## 5. Resource estimates (arithmetic, NOT measured)
| Item | d=64 | d=128 |
|---|---|---|
| Parameters | about 0.67 M | about 1.4 M |
| Weights + gradients + AdamW state | about 10 MiB | about 22 MiB |
| History embeddings per batch (2,048 × 50 × d), with gradient | about 50 MiB | about 100 MiB |
| In-batch logits 2,048² with softmax and gradients | about 100 MiB | about 100 MiB |
| Training tensors on GPU (524 k positives × 50 history ids, int64) | about 200 MiB | about 200 MiB |
| User×item mask lookup; evaluation scores (batched) | < 50 MiB | < 50 MiB |

Expected peak tensor memory is **below 1 GiB** plus the CUDA context, against 11.1 GiB free. System RAM (15.8 GiB total, 3.2 GiB free at audit) is the tighter limit. Artifacts: under 500 MB. Time: unknown until the smoke run; a rough guess is a few GPU-hours for 24 tuning fits plus 6 final fits.

**Stop-and-report gate (step 4.3):** if measured peak GPU memory exceeds 4 GiB, or the projected total run exceeds 6 hours, report before running the grid.

## 6. Files
| File | Change |
|---|---|
| `src/recsys/models/two_tower.py` | new: `TwoTower(Baseline)`; examples and histories, towers, loss, fit with early stopping, `score()`. Reuses the inherited seen-item exclusion and `recommend()` (M = 500; smaller budgets are prefixes) |
| `src/recsys/experiments/retrieval.py` | new: tune → refit → test runner; candidate recall via existing `macro_candidate_recall`, `validate_candidate_lists`, `bootstrap_ci`, `paired_bootstrap_diff`, `make_split` |
| `src/recsys/experiments/tracking.py` | Windows memory probe (ctypes), CPU/RAM/GPU/torch provenance, LF-normalised source manifest (Q14) |
| `scripts/run_retrieval.py`, `configs/two_tower_ml1m.yaml` | new |
| `tests/test_two_tower.py`, `tests/test_retrieval.py`, `tests/test_tracking_windows.py` | new |
| `docs/PHASE4_REPORT.md` and the progress documents | after the runs |

## 7. Steps and commands
1. **4.1** provenance fixes and tests. Check: `verify_manifest.py` on run2 reports no changed original file other than those deliberately edited.
2. **4.2** data preparation, model, loss, tests.
3. **4.3** smoke run: one config, 2 epochs; measure time and memory; apply the gate.
4. **4.4–4.5** one tracked run for tuning, refit and test:
   `.venv\Scripts\python.exe scripts\run_tracked.py --out outputs\results\two_tower_ml1m_run1 -- .venv\Scripts\python.exe scripts\run_retrieval.py --config configs\two_tower_ml1m.yaml --run-id two_tower_ml1m_run1 --out outputs\results\two_tower_ml1m_run1`
5. **4.6** independent verification, report, commit and push under the Git policy.

`python -m pytest -q` runs after every step.

## 8. Tests and validation
- Tower output shapes and unit norm; loss equals a hand-computed value on a tiny batch; masked false negatives; logQ correction.
- Causal history never contains the target or a same-or-later timestamp; padding does not affect the mean.
- Mappings fitted on fit data only; changing valid-only or test-only rows changes nothing in training; changing test labels cannot change selection (with a mutation check).
- Candidates: unique, unseen, in catalogue, exactly M when eligible; 100 ⊂ 200 ⊂ 500; recall in [0, 1] and non-decreasing in M.
- Overfits a tiny synthetic set; same seed gives the same result on CPU; checkpoint save/load gives identical candidates.
- After the run: reload the checkpoints in a separate process and reproduce the stored test recall (exactly if the determinism check of section 4 holds, otherwise report the difference).

## 9. Acceptance criteria
1. All tests pass (78 existing plus new ones); counts recorded.
2. The tracked run ends with exit code 0; `process.json`, config fingerprint, seeds, source manifest, git state, dataset hash, torch/CUDA/driver versions, timings, peak CPU and GPU memory recorded; no personal paths in committed files.
3. Candidate recall (macro and micro) at 100/200/500 for Two-Tower (mean ± std over 3 seeds), Item-CF and Popularity, both protocols, on identical users, ground truth and seen-item exclusion; bootstrap 95% intervals and paired differences (10,000 resamples, seed 0); cold coverage printed.
4. Invariant checks pass for every candidate list.
5. Independent recomputation done.
6. Documents updated, one phase commit pushed.

**Beating Item-CF is not an acceptance criterion.** A negative result is reported as it is. A Two-Tower below Popularity on validation Recall@100 triggers a bug investigation before the test set is touched.

## 10. Expected artifacts
- Outside Git, `%RECSYS_ARTIFACT_ROOT%\two_tower\<run_id>\`: final checkpoints (3 seeds × 2 protocols), best tuning checkpoint, user and item id maps, item embeddings (`.npy`), training curves, local metadata with resolved paths. Sizes and SHA-256 go into `docs/EXPERIMENT_LOG.md`.
- Committed, `outputs/results/<run_id>/`: `results.json`, `tables.md`, `config.yaml`, `process.json`, `run.log`.

## 11. Risks
| Risk | Handling |
|---|---|
| Two-Tower does not beat a well-tuned Item-CF on ML-1M (plausible) | report honestly; the booklet warns about exactly this |
| History/target leakage | strict causal rule plus tests |
| Global protocol validation has only 492 evaluated users | selection is noisy; say so |
| Test split was already used for Phase 3/3.1 baselines | disclose; no Two-Tower choice is based on test results |
| Low free system RAM | close applications; record peak memory |
| GPU shared with the desktop | record other load as a timing caveat |

## 12. Approval needed
1. Design and grid in sections 3 and 4 (including N = 50, Recall@100 selection, Item-CF re-tuning).
2. Running both protocols.
3. The `tracking.py` changes, including the LF-normalised manifest (Q14).
4. Q11: proposed answer is not to block Phase 4 on extending the old nDCG grids; the Recall@100 re-tune applies D29.

## 13. Additions approved before training (2026-11-28)

### Memory safety gate (`configs/two_tower_ml1m.yaml`, `gates`; set before any measurement)
| Check | Floor / limit |
|---|---|
| Preflight (after Python and PyTorch are loaded): free physical memory / free commit | at least 6.0 GiB / 3.0 GiB (physical raised from 2.0 by the user on 2026-11-28) |
| Immediately before EVERY GPU training: free physical memory | at least 6.0 GiB (user rule); pauses up to 600 s, then stops |
| Recorded per run: process peak working set and commit, PyTorch peak GPU memory, and `nvidia-smi` device memory and utilization every 2 s | monitoring only |
| At every epoch and model fit (memory sampled every 0.5 s): free physical memory / free commit | at least 0.75 GiB / 1.0 GiB |
| Peak GPU allocation / elapsed time | at most 4 GiB / 6 h |

A crossed gate stops the run (exit code 3) and writes `partial.json`. The smoke projection multiplies the worst case by 1.25.

### Cold users and items (both protocols; "cold" is relative to the fit data: train for validation, train+valid for test)
| Case | Handling |
|---|---|
| Cold user (no fit row) | excluded from headline; in `all_relevant` gets the popularity list. 0 in the per-user protocol (counted, not assumed) |
| Cold item (no fit row) | not in the candidate universe; dropped from headline ground truth (counted); kept in the `all_relevant` denominator |
| Fit user without a positive | Two-Tower ranks by positive popularity, seen items excluded (its id embedding is untrained). Item-CF unchanged: all scores zero, filled in item-id order (share reported) |
| Fit item without a positive | stays in the universe; Two-Tower zeroes its id embedding, so only genres represent it (candidate share reported) |

### Windows source manifest (Q14)
`source_manifest` hashes CRLF as LF. Earlier manifests were computed on LF files, so they stay directly comparable; no stored result was modified.

### Implementation details not fixed earlier
Embedding initialisation N(0, 0.1); history truncation among same-second ties follows item index; the tracked runner must be given `.venv\Scripts\python.exe` (a bare `python` resolves to the base interpreter on this PC).
