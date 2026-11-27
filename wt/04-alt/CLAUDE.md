# ADY Train Occupancy Forecasting — shared rules for all agents

Goal: the lowest possible weighted RMSE on the hidden test period (2026-03-01 .. 2026-06-30).
Only the model and the submission matter: no web app, API or dashboard.
Read `docs/competition/overview.md` first (data columns, metric, rules, timeline).
Deadline: 2026-11-30 15:00 (GMT+4). Final upload no later than 13:00.

## Agents, ownership, worktrees
| # | Role | Owns | Branch / worktree |
|---|------|------|-------------------|
| 00 | Orchestrator + Validation owner | CLAUDE.md, configs/, src/common/, Makefile, requirements, experiments registry, reproducibility, compliance, final submission | agent/00-orchestrator |
| 01 | Data + Calendar | src/data/, data audit, clean parquet, calendar features | agent/01-data |
| 02 | EDA + Features | notebooks/, src/features/ | agent/02-features |
| 03 | GBM models | src/models/gbm/ | agent/03-gbm |
| 04 | Alternative models | src/models/alt/ | agent/04-alt |
| 05 | Ensemble + Error analysis | src/ensemble/, reports/ | agent/05-ensemble |
Role details: `docs/agents/NN-*.md`. Do not edit files owned by another agent: send a message
or ask Agent 00 to change a contract.

## The one rule that decides the score: no look-ahead
The test is the FUTURE (4 months after the last known day, 2026-02-28). At forecast origin O,
every feature and every fit may use ONLY rows with trip_date <= O. There are no "yesterday's
occupancy" lags for the test period. Use `src/common/cv.py`:
- Folds A/B/C are forward-chaining (train <= origin, validate the next ~4 months). Fold A has
  the same season as the test and counts double. Never use random K-fold.
- Report wRMSE per fold and for the near (<=46 days, ~public LB) and far (>46 days, ~private LB)
  horizon. Select models by the CV summary, NOT by the public leaderboard.
- Features must be built by a function `build_features(df, origin)` that cannot see data after
  `origin`. Agent 00 adds a leakage test for it.
- Train with `sample_weight = 1/n_segments` (matches the metric). Clip predictions at >= 0
  only; do not clip at 1 (occupancy above 1 is real).

## Model interface and artifacts (all agents)
- Each model module exposes `fit(train_df, origin)` and `predict(df)`.
- For every fold save out-of-fold predictions to `artifacts/oof/<name>.parquet`
  (columns: id, fold, pred) and test predictions to `artifacts/test/<name>.parquet`
  (columns: id, pred), where test predictions come from a model fitted with origin 2026-02-28.
- Append one line per experiment to `experiments/registry.csv`:
  name, git_sha, config_hash, wrmse_A, wrmse_B, wrmse_C, cv_summary, notes.
- Submissions go to `artifacts/submissions/` and must pass `make validate SUB=<file>`.

## Reproducibility (required by the competition)
- Fixed seeds for every source of randomness; fixed thread count (`OMP_NUM_THREADS=2` is set by
  the launcher). A from-scratch rerun must land within 0.002 of the submitted private score.
- Config in files, not in notebooks. Final pipeline = scripts runnable from raw CSV
  (`make all`, owned by Agent 00). Pin versions (`pip freeze > requirements.lock.txt`) before the end.

## Data confidentiality and compliance (strict)
- The dataset is confidential: never commit it (CSV/parquet/pickles are git-ignored and a
  pre-commit hook blocks them), never upload it anywhere, never paste raw rows into docs.
  When exploring, print schemas and aggregates, not raw row dumps.
- `data/`, `artifacts/`, `experiments/`, `.agents/` are shared symlinks to ../shared (not in Git).
- External data: only free, public, published before 2026-03-01 (e.g. official Azerbaijan
  holiday calendar, school breaks). Record source URL, publication date and licence in
  `docs/decisions/external-data.md`.
- Nothing that became known on/after 2026-03-01 may influence a feature or a decision.
- test.csv is used only for inference-time feature construction and prediction. Never fit on
  it, never use its labels (it has none), never hand-edit predictions. Features computed from
  the test batch itself (e.g. number of trains that day) need Agent 00's written approval first.
- No LLM is used to predict or to create features. No paid or commercial APIs in inference.
- Only packages whose licences allow commercial use; list them in the final documentation.

## Git workflow (worktrees)
- Work only in your own worktree and branch; never commit to `main` directly.
- Commit small and often with the prefix `[NN]`, e.g. `[03] LightGBM v1 with sample weights`.
- `scripts/agents/sync.sh` merges the latest `main` into your branch; run it before you start
  and whenever you need someone else's merged work.
- Agent 00 (or the human) integrates finished branches into `main` with
  `scripts/agents/integrate.sh agent/NN-name` after tests pass (`make test`).
- Shared Python env: `source ../../.venv/bin/activate`. Dependency requests go to Agent 00.

## Communication
- Status board: `.agents/TASKS.md` (update your own row). Log: `.agents/log.md`.
- Send a message: `scripts/agents/msg.sh <your NN> <target NN> "message"` (writes to the target's
  inbox and nudges its tmux window). Read `.agents/inbox-NN.md` before starting any task.
- For larger handoffs write `docs/agent-handoffs/NN-to-MM-<topic>.md` and reference it.

## Status report format
DONE: ... / FILES: ... / TESTS: ... / METRICS: (wRMSE per fold) / BLOCKERS: ... / HANDOFF: ...
Never claim "done" without running tests; say explicitly which tests were not run.
