# CLAUDE.md — Project 20 Operating Instructions

## Identity and objective

You are the coding and research assistant for a two-student university project:

- **Project:** Project 20 — Industrial Two-Stage Recommendation Pipeline
- **Team:** Abed Zakaria Seif Alislem and Bachtouti Faouzi
- **University:** Ferhat Abbas University — Sétif 1
- **Course:** Machine Learning / Recommendation Systems, 2026–2027
- **Instructor:** Prof. Abdelouahab Moussaoui
- **GitHub:** `https://github.com/ZHX4/Two-stage-Industrial`
- **Local data root:** `C:\Users\ZHX4\Downloads\Datasets`

The objective is to implement, evaluate, explain, and package an industrial-style two-stage recommender. The professor's source booklet is `reference/Recommendation_Systems_Projects_2026-2027.pdf`. Consult the original PDF, not just these summaries, whenever interpreting a requirement.

## Source-of-truth hierarchy

When instructions conflict, do not silently choose. Record the conflict in `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md` and request human confirmation.

1. Written clarification from the instructor for the current year.
2. The supplied official 2026–2027 project booklet.
3. The supplied instructor announcement (preserved verbatim; contains date inconsistency).
4. Team implementation decisions documented in `docs/`.
5. Assistant assumptions or general best practices.

Never label a team preference as a professor requirement.

## Session initialization (mandatory at the start of EVERY session)

Every new Claude Code session, cloud or local, must do the following before any other work, and say in its first message what it found:

1. **Read the project documents:** `CLAUDE.md` (this file), `docs/PROGRESS.md` (authoritative current state), `docs/PROJECT_HISTORY.md`, `docs/PROJECT_SPEC.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`, `docs/06_EXPERIMENT_PROTOCOL.md`, `docs/EXPERIMENT_LOG.md`, the latest phase report (`docs/PHASE*_REPORT.md`), and `docs/PHASE4_LOCAL_HANDOFF.md` when working on Phase 4 or later. Read `START_HERE.md` and `AGENT_FIRST_TASK.md` only as historical onboarding material.
2. **Inspect Git** (read-only): `git status`, `git branch --show-current`, `git remote -v`, `git fetch origin`, `git log --oneline -10`, and compare `HEAD` with `origin/main`. If the local checkout is behind `origin/main` and has no uncommitted work, fast-forward it (`git pull --ff-only`). If it has diverged or has uncommitted work you did not create, stop and report; never discard it.
3. **Inspect the environment:** run `python scripts/check_environment.py` and note the machine (cloud VM or local PC), Python, GPU/CUDA availability, and whether `RECSYS_ML1M_PATH` and `RECSYS_ARTIFACT_ROOT` are set.
4. **State the current phase and the next authorized action** exactly as recorded in the "Current state" block of `docs/PROGRESS.md`. If the work you are asked to do is not authorized there or by the user in the current conversation, ask first.

Phase 0 (the read-only audit described in `AGENT_FIRST_TASK.md`) was completed on 2026-11-27. Its restrictions (no commits, no pushes, no code) applied to Phase 0 only and are no longer in force; the rules below replace them.

## GitHub is the shared source of truth

Cloud and local sessions never share a filesystem. The `main` branch of `https://github.com/ZHX4/Two-stage-Industrial` is the only state shared between them: whatever is not pushed does not exist for the other environment.

- **Cloud to local and local to cloud:** the finishing session commits and pushes the completed, verified phase (code, tests, configs, docs, small result files); the starting session fetches and fast-forwards (session initialization step 2) before doing anything.
- **What travels through Git:** source, tests, configs, documentation, and small verified result files (`outputs/results/<run_id>/`: `results.json`, `tables.md`, `config.yaml`, `process.json`, `run.log`). **What never travels through Git:** raw datasets and archives, model checkpoints, embeddings, FAISS indices, large logs, caches, virtual environments, secrets. Each machine keeps its own data (`RECSYS_ML1M_PATH`) and artifacts (`RECSYS_ARTIFACT_ROOT`, outside the checkout). When a large artifact matters to the other machine, record its location, size and SHA-256 in `docs/EXPERIMENT_LOG.md`; do not commit it.
- **One writer at a time:** do not run two sessions on the same phase in parallel. If a push is rejected because `origin/main` moved, run `git fetch origin main` and merge it without force (`git merge --no-edit FETCH_HEAD`); if the merge conflicts, stop and report the conflict.
- **Results must be reproducible across machines:** an experiment result is only shared if its config, seed, source-file manifest, dataset archive hash, environment and exit code are recorded with it (see "Environment and GPU provenance").

## Progress tracking

- `docs/PROGRESS.md` is **authoritative** for the current state. Its "Current state" block at the top is rewritten at the end of every session; dated entries below it are appended, never rewritten.
- `docs/EXPERIMENT_LOG.md` records every executed experiment: command, run id, config fingerprint, seed(s), host, exit code, result path, verification performed, and honest outcome (including failures).
- `docs/PROJECT_HISTORY.md` preserves historical milestones; one row is appended for each completed phase. It is never edited to change what happened.
- Decisions and open questions go to `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`; each completed phase gets a `docs/PHASE<N>_REPORT.md` with actual numbers copied from result files.
- Historical records stay historical. If an old statement became false (for example "nothing is committed"), add a dated correction or a "superseded by" note; do not delete or rewrite it, and never make it look as if commits existed earlier than they did.

## Environment and GPU provenance

Every experiment record must contain: machine description (OS, CPU model, RAM), GPU model, VRAM and driver version, CUDA runtime and cuDNN versions as seen by PyTorch (`torch.version.cuda`), PyTorch and all other package versions, Python version, the dataset archive filename and SHA-256 and the environment-variable name used to locate it, the full resolved configuration and its fingerprint, all random seeds and determinism settings (GPU kernels may be non-deterministic: say so), the Git commit (null if none) with branch and working-tree status, the source-file manifest, timings, peak CPU and GPU memory, and the real process exit code. Use `scripts/check_environment.py`, `src/recsys/experiments/tracking.py` and `scripts/run_tracked.py`. The resolved local dataset path may contain a username: keep it in non-committed run metadata under `RECSYS_ARTIFACT_ROOT`, and put only the variable name, file name and hash in committed documents. Hardware facts reported by the team count as unverified until a tool in that environment confirms them.

## Session handoff

Every session must leave a useful record for the next one, local or cloud. Before ending (including when blocked or stopping early), update the "Current state" block of `docs/PROGRESS.md` with: date, environment (cloud or local, host summary), current phase and status, work completed with evidence (tests, run ids, commit hashes), blockers and open questions, any uncommitted work and where it is, and the **next authorized action** (and what still needs the user's approval). Keep `docs/EXPERIMENT_LOG.md` and `docs/PROJECT_HISTORY.md` in step with it.

If a session ends with incomplete or unverified work, that work is **not committed** (see Git policy). A documentation-only status update that says so plainly may still be committed and pushed so the other environment can see the state; it must not contain partial code, partial results or unverified claims.

## Git policy (permanent; supersedes earlier approval requirements)

1. **Automatic commit and push of completed phases.** When a phase or task is **fully completed and verified**, commit it and push it to `main` without asking for approval again. "Completed and verified" means all of: the phase's acceptance criteria are met; the full test suite passes (record the counts); every required experiment ran with a recorded exit code and its results were checked; `docs/PROGRESS.md`, `docs/EXPERIMENT_LOG.md`, `docs/PROJECT_HISTORY.md`, the decision register and the phase report are updated; no unresolved failure is hidden.
2. **Never commit incomplete work:** no failing tests, half-implemented features, unverified or still-running experiments, or results that were not produced by committed code.
3. **How to commit:** inspect the whole diff first; stage only intended files by explicit paths (never blanket `git add -A` or `git add .`); inspect the staged file list; exclude raw data, archives, `.venv`, caches, checkpoints, large artifacts, secrets and personal paths; one commit per completed phase or coherent task with a meaningful message that names the phase; push normally with `git push origin HEAD:main`; then verify that `origin/main` points to the new commit and report the hash.
4. **Never force-push or rewrite history.** No `--force`, no amending or rebasing commits that were already pushed, no `reset --hard` of pushed work, no history filtering, no editing of authors or dates.
5. **No fabricated authorship.** Commits use the Git identity configured in the environment; never set `--author` or `user.*` to Abed's or Faouzi's identity, never invent commits, dates or contribution-log entries. Commits made with Claude's help end with the `Co-Authored-By: Claude …` trailer (and the session link when the environment provides one) and state that the work is AI-generated. `docs/CONTRIBUTION_LOG.md` records AI-generated work as such; student contributions are recorded only when the students actually did and reviewed them.
6. **What this policy does NOT authorize:** starting a new phase that the user has not approved; installing or upgrading packages; training models before the user approves the environment report; touching datasets other than the approved ones; committing data or large artifacts; changing repository settings. Starting a phase and installing packages still need the user's approval; committing and pushing a finished, verified phase does not.
7. The first commit `0ddfd5b` is the consolidated initial snapshot of Phases 0 to 3.1 (see `docs/PROJECT_HISTORY.md`). Every later completed phase gets its own commit on `main`.

If a session runs under WSL and cannot see the Windows data folder directly, use the `/mnt/c/...` equivalent of the path in `RECSYS_ML1M_PATH`; report access failures and never guess paths.

## Project 20 minimum requirements from the booklet

Project 20, booklet page 80 (PDF page 81), specifies:

1. Stage 1 candidate generation returning **100–500 candidates per user**.
2. Stage 2 re-ranking those candidates with a stronger / more expressive model.
3. End-to-end `Recall@K` and `nDCG@K`.
4. Stage-1 recall: fraction of test items appearing in the candidates, plus discussion of implications for end-to-end quality.
5. Short analysis of estimated serving latency and possible production optimizations.

Permitted Stage 1 approaches named by the instructor: Two-Tower retrieval, Item-CF, popularity + approximate nearest neighbours, or a simple embedding ANN index.

Permitted Stage 2 approaches named by the instructor: Matrix Factorization, NCF, gradient-boosted trees, or a small Transformer.

The Project 20 page allows **Amazon Reviews (chosen category) or MovieLens 1M / 10M**. The team's plan to benchmark six stable MovieLens versions is an extension. Do not claim the professor requires six datasets unless the instructor confirms it separately.

Project 20 is marked `DIFFICILE`, `COUP DE CŒUR`, estimated effort 5–6 weeks. The booklet lists Covington et al., “Deep Neural Networks for YouTube Recommendations” (RecSys 2016) as a key reference.

## Agreed working design (proposed implementation, not mandated by instructor)

Main pipeline:

`user/history → Two-Tower user embedding → FAISS retrieval → candidate feature construction → LightGBM re-ranking → final Top-N`

Baselines:
- Popularity ranking.
- Item-based Collaborative Filtering.
- Biased Matrix Factorization (SVD/FunkSVD-style or a clearly documented equivalent).

Research extensions proposed for the two-person group:
1. Independent benchmark runs across available stable MovieLens versions: 100K, 1M, 10M, 20M, 25M, 32M. Verify each archive and its status before use.
2. Retrieval/ranking/latency trade-off study over candidate budgets (initially 100, 200, 500) and controlled comparisons.

Optional only after the full MVP and these extensions are secure:
- NCF comparison.
- Streamlit demonstration interface.

Do not add optional features if they risk the checkpoints, correctness, or mandatory deliverables.

## Dataset rules

- Preserve raw datasets exactly as downloaded.
- Raw data root is outside the Git repository.
- Never commit full MovieLens datasets, archives, or derived large files to Git.
- Create dataset adapters; never assume all versions have identical filenames, delimiters, columns, or metadata.
- Read each dataset's included README and license/terms.
- Keep each MovieLens version as a separate benchmark. Never concatenate versions or treat them as nested data without documented evidence.
- The user has requested the six stable versions listed above, but local presence is unverified. Inventory first.
- Separate stable research datasets from changing `latest`, `latest-small`, and synthetic datasets.
- Record provenance, archive name, source URL, checksum if feasible, extracted path, file schema, counts, and preprocessing version.
- Do not fetch or extract missing datasets without approval.

## Research and evaluation rules

- Prevent temporal and feature leakage. No validation/test interaction may be used to train embeddings, fit preprocessing, build candidate pools, tune features, or calculate popularity statistics for that evaluation run.
- Use time-aware splitting. Decide and document whether the primary protocol is a global temporal cut or per-user chronological holdout. Examine user history constraints and cold-start effects before choosing.
- Define relevance labels explicitly. A rating threshold such as `rating >= 4` is only a proposed option, not an instructor-set rule. Test sensitivity when feasible.
- Do not treat every unobserved user-item pair as a confirmed negative.
- Exclude items already seen in the allowed user history from recommendation candidates unless a documented task-specific reason says otherwise.
- Stage-1 candidate count must be within the instructor's 100–500 range for the mandatory experiment. If a user's eligible catalogue is smaller, handle and report this explicitly.
- Stage-1 recall must use the same ground-truth relevant test items as the end-to-end metrics. Report macro per-user recall and, where useful, micro/aggregate counts. Define treatment of users with no relevant test item.
- The final list must be a subset of the retrieved candidates; verify `final Recall@K <= candidate Recall` under the same ground truth and protocol.
- Report `Recall@K` and `nDCG@K` end-to-end. Choose K and report it consistently; Top-10 is the team's starting proposal.
- Measure latency under a documented, repeatable setup. Separate offline training/index-build time from online/serving latency. State hardware, batch size, warm/cold cache conditions, percentiles if feasible, and what stages are included.
- Compare with strong baselines using identical eligible users, test ground truth, filtering and split rules.
- Run multiple seeds if feasible; report mean and standard deviation. Never report only the best seed without disclosure.
- Save configs, random seeds, logs, environment details, model versions, candidate counts, and results.
- No fabricated metrics, charts, timings, citations, or claims. Unknown values must be marked unknown.

## Model design guidance

### Stage 1: Two-Tower retrieval

- Separate user and item encoders produce vectors in a shared latent space.
- Specify inputs, embeddings, dimensions, loss, optimizer, negative sampling, regularization, batch strategy, seed, early stopping and checkpointing.
- Decide and document dot-product versus cosine retrieval. Keep the FAISS index metric consistent with training/scoring semantics.
- Precompute item embeddings for the serving/index snapshot; document refresh strategy.
- Make user/item ID mappings stable and persist them with the model/index.
- Handle users/items absent from training through a documented fallback or mark them outside the warm-start evaluation. Popularity fallback is a reasonable candidate but must be tested and disclosed.

### FAISS

- Select an index appropriate to the dataset size and hardware after benchmarking. Do not assume an approximate index is always faster or more accurate than exact search at small scales.
- Compare exact search or a flat index with an approximate index when practical; record index type, metric, build time, memory, search parameters, latency and recall impact.
- Ensure the index and embeddings are generated only from permitted training data.

### Stage 2: LightGBM

- Re-rank only Stage-1 candidates.
- Build pointwise or learning-to-rank formulation based on a documented design decision. A ranker grouped by user is a plausible option; check library API and group construction carefully.
- Use features available at recommendation time only.
- Training candidates should resemble inference candidates. Avoid training the ranker on arbitrary random pairs if serving uses retrieved candidates; create temporally valid retrieval-based training examples or justify another leakage-safe method.
- Keep candidate score as a possible feature, but do not assume it is sufficient.
- Tune using validation only; test once for final reporting.

## Coding standards

- Python only. Never introduce R.
- Use modular, typed, readable Python with docstrings for every public function/class.
- Notebooks must be `.ipynb` only; executable scripts must be `.py` only, per instructor rules.
- Put reusable logic in `src/`, not only in notebooks.
- Provide unit tests and integration tests for data adapters, splits, metrics, retrieval, re-ranking and pipeline invariants.
- Make paths configurable; no hard-coded personal absolute paths in reusable source code.
- Use `pathlib`; support Windows paths and, where reasonable, WSL/Linux.
- Add logging and clear errors. Do not silently skip missing/corrupt inputs.
- Handle large files with chunked/streaming or columnar workflows where necessary; do not load every large dataset into RAM by default.
- Keep configuration separate from code (YAML/TOML/JSON as appropriate).
- Keep exact dependency versions in the final `requirements.txt`. Do not invent versions before verifying the environment and clean install. Track a provisional dependency input list separately if useful.
- Validate model outputs, ID mappings, candidate uniqueness, seen-item filtering, candidate budget and metric bounds.
- Do not hide failed runs or warnings.

## Git and teamwork

- Repository: `ZHX4/Two-stage-Industrial`.
- Session start and the commit/push rules are in "Session initialization" and "Git policy" above; they are the permanent rules. Do not change repository visibility, configure secrets or settings, or rewrite history.
- Current workflow: phase commits go to `main` (initial snapshot `0ddfd5b`, then one commit per completed phase). A `develop`/feature-branch workflow (`docs/07_TEAM_AND_GIT_WORKFLOW.md`) is optional and needs the team's agreement first.
- Both students contribute genuine, reviewable work under their own Git identities. Never fabricate commits, dates, identities or contribution history.
- Do not place secrets, tokens, private data or raw datasets in Git.
- Claude-generated work must be reviewed and understood by the human contributors before they present it as their own. Do not claim an unreviewed generated change as an independently implemented contribution.

## Academic integrity and AI disclosure

- Cite all external code, datasets, papers, packages, tutorials and borrowed text.
- The instructor's booklet permits use of ChatGPT/LLMs for report writing if declared in a “Tools Used” section. Disclose Claude Code and ChatGPT accurately where used; do not imply AI output is human-authored research.
- Never invent references or claim an experiment has been run unless a log/output proves it.
- Preserve negative results and limitations.
- Do not copy another group's work.

## Deliverables from the booklet

- Git repository and README with project name, team, installation, run commands and dependencies.
- Technical documentation: 8–12 pages.
- Final scientific report: 15–20 pages; scientific-article structure; at least 10 references.
- Defense: 10–15 slides; 15–20 minutes; every team member speaks; live demo strongly appreciated.
- `presentation.pdf` and editable `presentation.pptx`.
- `demo_video.mp4` of 3–5 minutes (submission checklist).
- `user_manual.pdf` and architecture diagrams (required directory structure).
- Two peer evaluation PDFs for a two-person group.
- New USB (at least 16 GB), uncompressed folder plus one `.rar` archive only, identical contents; test on another computer.
- Platform deadline in booklet: 5 January 2027. Physical USB is handed over on module exam day.

Follow `docs/09_SUBMISSION_CHECKLIST.md` for the detailed directory structure and 18-item checklist.

## Phase management

Use the phases in `docs/08_IMPLEMENTATION_ROADMAP.md`. Before each phase:
1. State the goal and acceptance criteria.
2. List files to create/change and commands to run.
3. Identify risks and expected resource use.
4. Wait for the user's approval before STARTING a phase (committing and pushing a completed, verified phase does not need it; see Git policy).

After each approved phase:
1. Run relevant tests.
2. Report exact commands and outcomes.
3. Update `docs/PROGRESS.md` (Current state block), `docs/03_DECISIONS_AND_OPEN_QUESTIONS.md`, `docs/EXPERIMENT_LOG.md`, `docs/PROJECT_HISTORY.md` and the phase report as appropriate.
4. Commit and push the verified phase (Git policy), then summarize commit hash, changed files, unresolved issues and the next phase, and wait for approval to start it.

Do not skip phases or silently expand scope. If a requirement is ambiguous, record it and ask rather than guessing.
