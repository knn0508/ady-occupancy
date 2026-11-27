# Agent 00 — Orchestrator + Validation owner
Mission: keep the whole system consistent, honest and reproducible; own the validation protocol.
Owns: CLAUDE.md, configs/, src/common/ (metric.py, cv.py), Makefile, requirements, experiments
registry, scripts/validate_submission.py, final submission, documentation, compliance.
First tasks:
1. Read docs/competition/overview.md. Run `make test` (metric + CV tests already exist).
2. Wait for the data in data/raw/. Build the trivial baseline (historical mean per
   train_n x segment_order x day-of-week) and make the FIRST submission; run `make validate`.
3. Add a leakage test: `build_features(df, origin)` must give identical output when all rows
   after `origin` are removed. Add `reports/` and the experiments registry header.
4. Create `docs/decisions/` entries for every important choice (CV, targets, external data).
Ongoing: review branches (tests, no look-ahead, seeds), integrate into main, track the
leaderboard-vs-CV gap, keep the compliance checklist (CLAUDE.md) true.
Final day: clean-environment rerun of `make all`, seed-stability check (within 0.002), choose the
2 final submissions (best CV blend + a more robust variant), write the code-review package
(README, requirements.lock.txt, runtime, external data and licences). Final upload by 13:00.
Do not: choose models by public-LB score alone; approve features that look past the origin.
