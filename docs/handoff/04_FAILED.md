# Failed work and known limitations

No failed command attempt has been established from the artifacts inspected. Do not invent one; append failures with evidence when they occur.

## Confirmed limitations
- Bonn patient identity is not verified; file splits cannot establish patient independence.
- Advanced Bonn exploratory results reused the test split.
- External benchmark uses seizure-enriched selected excerpts, not full continuous recordings; excerpt selection depends on seizure times and can bias alarm rates.
- Energy values are arithmetic estimates and omit components documented in README/methods; they are not hardware energy.
- Working tree contains deletions/modifications/untracked files. Cause/intent unknown (guess: prior ongoing work); preserve them and do not reset/clean.

No remediation attempts or causes are confirmed. Avoid claiming external metrics represent full-day clinical performance.
