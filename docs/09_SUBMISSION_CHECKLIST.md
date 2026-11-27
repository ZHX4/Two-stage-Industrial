# 09 — Mandatory Deliverables, Folder Structure and Checklist

## 1. Required deliverables

### A. Source code
- Git repository.
- README: project title, group members, installation, exact run commands, dependencies.
- `requirements.txt` with exact tested dependency versions.
- Functions/classes documented with docstrings.
- Clean-environment execution.
- `.ipynb` for notebooks; `.py` for scripts.
- Large datasets not committed; use official download links/instructions.

### B. Technical documentation
- 8–12 pages.
- Data pipeline/preprocessing decisions.
- Architecture and hyperparameters.
- Difficulties and limitations.
- Quantitative results.

### C. Final report
- 15–20 pages.
- Scientific article structure.
- State of the art 1–2 pages.
- Results tables/figures and ablations.
- Discussion: limitations, bias, scalability and industrial deployment.
- At least 10 references.

### D. Defense
- 10–15 slides.
- Both PDF and editable PPTX.
- 15–20 minutes plus questions.
- Both students speak.
- Live demo strongly appreciated.
- `demo_video.mp4` 3–5 minutes appears in the booklet's physical checklist.
- `user_manual.pdf` appears in the required directory structure.

## 2. Required physical directory structure

The booklet's example uses this structure. Replace `<GroupNumber>` with the actual assigned group number and use the official project title consistently.

```text
PROJECT_<GroupNumber>_Two-Stage_Industrial_Recommendation_Pipeline/
|
+-- 01_REPORT/
|   +-- final_report.pdf
|   +-- figures/
|
+-- 02_DOCUMENTATION/
|   +-- technical_documentation.pdf
|   +-- architecture_diagrams/
|   +-- user_manual.pdf
|
+-- 03_CODE/
|   +-- README.md
|   +-- requirements.txt
|   +-- src/
|   |   +-- models/
|   |   +-- data/
|   |   +-- evaluation/
|   +-- notebooks/          # .ipynb only
|   +-- .git/
|
+-- 04_DEFENSE/
|   +-- presentation.pdf
|   +-- presentation.pptx
|   +-- demo_video.mp4
|
+-- 05_DATASETS/
|   +-- dataset_links.md
|
+-- 06_PEER_EVALUATION/
|   +-- member1_evaluation.pdf
|   +-- member2_evaluation.pdf
|
+-- 07_EXTRA/
    +-- screenshots/
```

The development repository may contain extra folders such as configs, tests, scripts, logs, experiment records and CI files. The final physical copy should preserve all required items and a clear structure; do not remove the source code's tests/configs merely to match the abbreviated example.

## 3. Eighteen-item physical checklist from booklet

- [ ] 1. New empty flash drive (at least 16 GB recommended by booklet).
- [ ] 2. Complete uncompressed version with full directory structure.
- [ ] 3. Compressed version as `.rar` only.
- [ ] 4. Signed `final_report.pdf`, 15–20 pages.
- [ ] 5. Technical documentation, 8–12 pages.
- [ ] 6. Architecture diagrams.
- [ ] 7. Code includes models, baselines and evaluation.
- [ ] 8. `README.md` with instructions.
- [ ] 9. Notebooks saved as `.ipynb`.
- [ ] 10. `requirements.txt` with exact versions.
- [ ] 11. Git history proving contributions.
- [ ] 12. `presentation.pdf`, 10–15 slides.
- [ ] 13. Editable `presentation.pptx`.
- [ ] 14. `demo_video.mp4`, 3–5 minutes.
- [ ] 15. Dataset links or small sample files.
- [ ] 16. Peer evaluation forms (two for a two-person group).
- [ ] 17. Physical label on flash drive.
- [ ] 18. All files readable; test on another machine.

## 4. Archive rules

- One new USB drive per group.
- Format FAT32 or exFAT according to booklet.
- Copy both the uncompressed final folder and a single `.rar` archive.
- Both copies must contain exactly the same files.
- Do not use `.zip`, `.7z` or `.tar.gz` as the final physical compressed archive.
- The starter pack being a ZIP is only for transferring setup instructions to Claude Code. It is **not** the professor's final submission archive.

## 5. Date reminders

The booklet says platform deposit 5 January 2027 and USB handover on module exam day. The user-provided announcement says 5 January 2026. Confirm in writing. Do not wait until the last day to create or test the archive.
