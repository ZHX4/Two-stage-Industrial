# 01 — Official Requirements and Calendar

## Source

Primary source: `reference/Recommendation_Systems_Projects_2026-2027.pdf`, University Ferhat Abbas — Sétif 1, Prof. Abdelouahab Moussaoui, 2026–2027.

Important page references below refer to the **printed page labels** in the booklet; PDF page indices are typically one higher because of the cover.

## 1. Course grading context (booklet printed page 19)

- Final project: 60% of the TP/Project grade.
- Remaining 40%: written test and regular laboratory work.
- The project is assessed through implementation, evaluation, written work and mandatory oral defense.
- The announcement additionally says that written-exam questions will test understanding of the selected project's architecture, methodology and results.

Do not describe the project as 60% of the entire module grade unless the instructor separately confirms that interpretation.

## 2. Group rules (printed page 20)

- One or two students per group; two is the absolute maximum.
- Groups form freely.
- A two-person group must designate a leader.
- No student may belong to two groups.
- The booklet's registration deadline is 25 November 2026 at midnight; the class delegate submits the final list by email.
- It states no group changes after 25 November 2026.

The project allocation pages (printed page 21) say no duplicate project within the same section and prefer coverage of different projects across sections. The text contains one reference to “15 projects” although the booklet's contents list 20 projects; ask the instructor if this wording affects anything. Do not infer a different assignment from this typographical inconsistency.

## 3. Calendar (printed page 22)

| Event | Booklet date | Description |
|---|---|---|
| Launch | 20 November 2026 | Topics and group formation |
| Registration | 25 November 2026 | Final list via class delegate |
| Allocation | 26–28 November 2026 | Instructor verifies/publishes allocation |
| Development | 29 November 2026 – 5 January 2027 | Autonomous work and two checkpoints |
| Platform deposit | 5 January 2027 | Complete archive uploaded to official platform |
| USB | Module exam day | Physical handover |
| Defense | January 2027 exam session | 15–20 minute presentation + questions |
| Grades | End of January 2027 | Grade publication |

The booklet says late work after the official platform deadline receives 0 unless documented medical/force majeure justification. Physical USB is due on module exam day.

## 4. Deliverables (printed pages 22–23)

### Deliverable 1 — Source code

- Git repository containing the code.
- `README.md` with project name, members, installation, run commands and dependencies (`requirements.txt`).
- Comments/docstrings for functions and classes.
- Do not include large dataset files; provide download scripts or official links instead.
- Code must run in a clean environment.
- Notebooks: `.ipynb` only. Scripts: `.py` only.

### Deliverable 2 — Technical documentation

- 8–12 pages.
- Data pipeline and preprocessing choices.
- Model architecture and hyperparameters.
- Difficulties (sparsity, cold-start, scalability, etc.).
- Quantitative results (RMSE, nDCG, Recall@K, etc., as relevant).

### Deliverable 3 — Final report

- 15–20 pages.
- Scientific-article structure:
  - Introduction: problem, motivation, objectives.
  - State of the art: 1–2 pages on existing recommendation approaches for the task.
  - Methodology: dataset, preprocessing, model, optimizer, evaluation protocol.
  - Results: tables, figures and ablations.
  - Discussion: limitations, bias, scalability and possible industrial deployment.
  - Conclusion: summary and perspectives.
  - References: at least 10 references.

### Deliverable 4 — Oral defense

- 10–15 slides.
- 15–20 minutes plus questions.
- Every group member must speak.
- Live demo strongly appreciated.

## 5. Mandatory checkpoints (printed page 23)

| Checkpoint | Date | Required content |
|---|---|---|
| 1 | 10 December 2026 | 5-minute presentation: chosen topic, planned model, dataset, task distribution |
| 2 | 22 December 2026 | Demonstration of preliminary functional version: at least one baseline + one advanced model |

Booklet: absence without justification results in a 10% penalty on the final project grade. The announcement also mentions 10% per missed checkpoint. Confirm exact penalty application if needed.

## 6. Individual assessment and grading (printed pages 24–25)

Individual grade = group grade × individual coefficient.

Coefficient range: 0.5 to 1.2. It is based on checkpoint attendance, demonstrated code contribution / Git history, defense participation and peer evaluation. The booklet says the average coefficient must be 1.0.

100-point grid:

| Criterion | Points |
|---|---:|
| Model design and implementation | 25 |
| Data pipeline and preprocessing | 10 |
| Classical / strong baselines | 15 |
| Final report | 20 |
| Technical documentation | 10 |
| Oral defense | 10 |
| Ethics / limitations | 5 |
| Checkpoint attendance | 5 |
| **Total** | **100** |

## 7. Difficulty and group adjustment (printed page 25)

The table maps:
- Facile: P1–P5, base 12–14, multiplier ×1.00.
- Moyen: P6–P10, base 14–16, multiplier ×1.05.
- Difficile: P11–P15, base 16–18, multiplier ×1.10.

A separate table gives a two-student group +0.5/20 adjustment and expects full MVP + 2 extensions. Formula:

`Final project grade = [Base grade + Adjustment] × Difficulty multiplier × Individual coefficient`

Capped at 20, floored at 0; individual coefficient is applied afterwards.

**Ambiguity:** Project 20 is labelled DIFFICILE but is outside the P11–P15 range printed in the difficulty table. The ×1.10 mapping for P20 is not explicitly stated. Ask instructor; do not assume.

## 8. Integrity (printed pages 25–26)

- Cite all borrowed code in comments and report.
- Uncited copied text is plagiarism.
- Identical group submissions are sanctioned.
- Use of ChatGPT / LLMs for report writing is allowed if declared in a “Tools Used” section.
- The team must accurately disclose Claude Code and ChatGPT use where relevant.

## 9. Physical USB and archive (printed pages 26–29)

- One new USB per group, at least 16 GB; USB 3.0 recommended.
- Format FAT32 or exFAT; verify empty before copying.
- Include two complete identical versions: uncompressed folders and one `.rar` archive.
- `.rar` is the only accepted compressed format. `.zip`, `.7z`, `.tar.gz` are expressly forbidden for the final physical compressed copy.
- Test the USB on another computer.

Required directory structure and 18-item checklist: see `docs/09_SUBMISSION_CHECKLIST.md`.

## 10. Date conflict in user-provided announcement

The announcement pasted by the team says “January 05, 2026” for submission and also says four weeks. The official booklet says 5 January 2027 and gives development from 29 November 2026 to 5 January 2027, with 5–6 weeks estimated for Project 20. This package preserves the announcement exactly in `reference/PROFESSOR_ANNOUNCEMENT_USER_PROVIDED.md`. Seek written confirmation. In planning, tentatively use 5 January 2027 because it matches the official booklet calendar, but mark it pending confirmation.
