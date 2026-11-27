# 07 — Team Roles, Git and Collaboration

## 1. Team

- Abed Zakaria Seif Alislem
- Bachtouti Faouzi

The booklet requires a designated leader for a group of two. The leader's identity is not supplied in this starter pack; the team must fill it in before registration/checkpoint documentation.

## 2. Proposed responsibility split

This is a suggested distribution, to be confirmed by both students. Both must be able to explain the whole system.

| Area | Suggested lead | Reviewer / collaborator |
|---|---|---|
| Dataset inventory/adapters | Abed | Faouzi |
| Preprocessing/temporal split | Abed | Faouzi |
| Popularity + Item-CF | Abed | Faouzi |
| Biased MF baseline | Abed | Faouzi |
| Two-Tower architecture/training | Faouzi | Abed |
| FAISS integration/index benchmarking | Faouzi | Abed |
| Re-ranking and feature construction | Faouzi | Abed |
| Evaluation integration/metric tests | Shared | Shared |
| Multi-scale experiments | Shared | Shared |
| Report and documentation | Shared | Shared |
| Defense and demo | Shared | Shared |

Do not present this as completed contribution history. Record actual work as it occurs.

## 3. Git repository

`https://github.com/ZHX4/Two-stage-Industrial`

Repository status at pack creation: public, default branch `main`, empty at that moment. Re-check before first write.

## 4. Proposed branch model

- `main`: clean, reviewed, submission-ready snapshots.
- `develop`: integration branch.
- feature branches named for real work, e.g. `feature/data-adapters`, `feature/baselines`, `feature/two-tower`, `feature/faiss`, `feature/reranker`, `feature/evaluation`.

The team may use contributor-specific branch names if preferred. Agree this before creating branches.

## 5. Identity and contribution evidence

- Each student configures their own Git author name/email.
- Each student commits their own genuine work under their own identity.
- Never fabricate commits, authorship, dates or artificial activity.
- Use pull requests or reviewed merges for substantial changes where practical.
- Commit in small, coherent increments.
- Claude Code can draft/modify files, but a student must review, test and understand the changes before committing.
- Keep a contribution log with task, author, review and commit/PR reference.

## 6. Suggested issue labels

`data`, `baseline`, `retrieval`, `faiss`, `ranking`, `evaluation`, `docs`, `testing`, `reproducibility`, `checkpoint`, `submission`, `blocked`.

## 7. Code review checklist

- Does it match the documented design?
- Are types, IDs and split boundaries correct?
- Does it leak validation/test data?
- Are missing values and cold-start cases handled?
- Are random seeds/configs recorded?
- Are tests added and passing?
- Are logs/errors informative?
- Are docstrings and comments clear?
- Are raw data, secrets and large artifacts excluded from Git?
- Can the contributor explain the implementation?

## 8. Team evidence

Maintain a `docs/CONTRIBUTION_LOG.md` with real dates and links to commits/PRs. Keep both peer-evaluation forms for final submission. Never create retrospective false entries.
