# Completed work and evidence

Status labels describe artifact presence/consistency, not independent rerun verification. HEAD at audit: `a2868c0cc6f0bf641628c817150d0ea31e8ac74e`; working tree dirty, so new files may not belong to that commit.

| Work/result | Evidence | Command/seed/commit | Status |
|---|---|---|---|
| Bonn raw CNN F1 0.782, 153.57 nJ; delta SNN T=5 F1 0.371, 6.24 nJ; band SVM F1 0.648 | `results/test-summary.csv`, `results/test-metrics.csv`, predictions/energy files | Replay commands in README; seeds 17,29,43; exact producing commit not established | verified against archived summary; rerun unverified |
| Advanced Bonn SVM 0.955, CNN/SNN 0.945 | `results/advanced-comparison/summary.csv`, reused-test artifacts | See `paper/advanced-benchmark.md`; test split reused | verified against summary; exploratory |
| Matched Bonn heads dense 0.9293/6.77 nJ, SNN 0.9277/4.15 nJ | `results/bonn-head-comparison/{README.md,pooled-metrics.csv,settings.json}` | README replay command; seeds 17,29,43; commit for untracked artifact unknown | verified against archived metrics; rerun unverified |
| Siena→CHB-MIT boosting detects 18/23 at 84.31 false alerts/background hour | `results/external/summary.csv`, `paper/external-benchmark.md` | Replay commands in paper; exact producing commit unknown | verified against archived summary; excerpt scope |

Git status also shows modified README, deleted prior files, and untracked benchmark code/results. Their provenance and whether deletion is intentional are unresolved. No fresh clean-environment rerun was performed. Exact per-result commands and commits: TBD where not recorded.
