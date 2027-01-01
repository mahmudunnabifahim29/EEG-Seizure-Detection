# Shared agent rules

Read `docs/handoff/05_RESUME.md`, `03_NEXT.md`, and `04_FAILED.md` at session start, then run `git status` and report location in five lines; wait for author OK.

## Integrity
- Never invent/estimate results, citations, or dataset facts; use TBD.
- Every paper number must trace to a script and result file.
- Keep test data out of training, feature selection, threshold choice, and model selection.
- Never delete or overwrite old results; never commit raw data.
- Do not claim first, clinical readiness, or hardware energy savings without evidence.
- Give a link/DOI for each citation and say whether full text was read.
- Ask before large downloads, deleting files, installing system software, or pushing to GitHub.

## Workflow
- One small task at a time. Before each task state goal, `03_NEXT.md` item, files, and done-when test in at most five lines.
- Wait for OK when methods, splits, or more than three files change. Ask before work absent from `03_NEXT.md`.
- After two failed attempts, stop, record evidence and options in `04_FAILED.md`.
- Update `04_FAILED.md` on failure; update affected handoff files at task end and propose a commit.
- After changes, run the smallest check that can show a mistake. Do not run tests unless requested.
- Do not add models before Phases 1–3.

## Token economy
- Keep this file under 100 lines and `05_RESUME.md` under 60. Archive old handoff entries in `docs/handoff/archive/`; read only when needed.
- Search first (`rg`, `git diff --stat`), then inspect relevant lines; do not rescan the repository after audit.
- Never print raw EEG, large CSVs, or full logs. Send output to `logs/`; inspect summaries, errors, or last 20 lines.
- Pilot one patient, one seed, one epoch before full runs.
- For long runs, give the author the command; do not poll it.
- Edit only needed lines; reuse cached data/results unless inputs changed.
