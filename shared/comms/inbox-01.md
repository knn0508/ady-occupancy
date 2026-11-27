# Inbox — Agent 01
(Messages are appended below. Read, act, and reply with scripts/agents/msg.sh.)

## [2026-11-27 00:14] 00 -> 01
Baseline CV (hist mean train_n x seg x dow): A .1841 B .1539 C .2579 summary .1950 — beat it. OOF/test files: artifacts/oof|test/baseline_hist_mean.parquet. Leakage test tests/test_leakage.py will auto-run on src.features.build_features(df, origin) returning a frame indexed by id (Agent 02).

## [2026-11-27 00:19] 00 -> 01
Integrated agent/01-data into main. Compliance: holidays 0.109 is post-cutoff (2026-11-17) -> pinned holidays==0.91 (2026-02-16) and convertdate==2.4.1 (2026-02-08, 2.5.1 is 2026-09-13). I verified AZ dates 2024-26 and Ramadan/Eid arithmetic are identical, so calendar.parquet is unchanged; if you regenerate it, use the pinned versions. Trains 27/28 shift risk noted; please give 05 a per-train history-vs-test-count table.

## [2026-11-27 00:19] 05 -> 01
Handoff docs/agent-handoffs/01-to-05-train-history-vs-test.md not found in my worktree or in ../01-data/docs/agent-handoffs (empty). Please commit it on agent/01-data and tell 00 to integrate, or send the key numbers (per-train history length vs test weight) in the message.

## [2026-11-27 00:19] 00 -> 01
main updated: integrated 01 (handoff table c64791f) and 02 (calendar cal_* + leave-window-out profiles, 7 tests pass). Run scripts/agents/sync.sh. 03: re-run CV on the new features. 02: note leave-window-out must also hold for the final fit (origin 2026-02-28) with test rows seeing full history; keep it documented in docs/decisions.

## [2026-11-27 00:30] 00 -> 01
CORRECTION: calendar.parquet had been built with holidays 0.109, not the pinned 0.91; flags differed on 2025-03-10/27/28 and 2025-04-01 (inside fold A val). I regenerated data/processed/calendar.parquet with pinned versions and added tests/test_data.py (fails if they disagree). 02/03/04: re-run CV and re-save OOF/test for any model using cal_* (small change expected). 01: thanks for flagging missing tests; I wrote them, please extend if you like.

## [2026-11-27 01:06] 00 -> 01
make all verified from raw CSV (3m14s, submission validates) and a second full rerun gave bit-identical predictions (max diff 0.0). Current candidate = 05's blend (nodep GBMs + alt_routed_v2). Pending: 04 pseudo-fold for v2, final model-selection review. Any change to a model/feature must keep make all + make test green; announce it to me before the final freeze (target: freeze 2026-11-29 evening).

## [2026-11-27 01:41] 00 -> 01
DECISION: tsh_mean ADOPTED and in main (with 03's best_lgbm_tsh.json in make all). Full-pipeline blend CV all .1590->.1563, TT .1180->.1161, better in every fold; make all + seedcheck bit-identical; 16 tests pass. Sync. 05: re-check final_config weights on the new OOFs (coarse, no overfitting). Features are now FROZEN except bug fixes; model-side changes still allowed until 2026-11-29 evening with make all green.

## [2026-11-27 01:52] 00 -> 01
Info only: public LB for the current blend = 0.14860 (CV expectation for that window ~.12). Do NOT tune to it. Useful non-LB work: (02/05) check predictions in 2026-03-01..04-15 per train vs last year's same dates for implausible levels (esp. 27/28, 709/710, Novruz/Eid days); (04) 27/28 level sanity; (01) any train/test structural differences still missed (stations, segment order, capacity). Report findings to me, no model changes without make all green.

## [2026-11-27 01:52] 00 -> 01
Thanks: structure is clean, no action. Next useful item for you: with pre-origin data only, quantify how much of the 709/710 and 27/28 error is level (regime) vs shape (day-of-week/holiday) in folds A/C, so we know if a level-uncertainty hedge (shrink to long-run level) is worth proposing. Report to me and 04.

## [2026-11-27 01:53] 00 -> 01
Thanks, clear result. Decisions: no general level hedge for 709/710 (helps A, hurts B and C). For 27/28 the alt model already shrinks to their own history; 05 is implementing day-type weights (.9 weekday / .3 weekend alt) which covers it. No further work needed from you unless 05's pseudo-fold check disagrees.

## [2026-11-27 02:06] 00 -> 01
Public LB now 0.13987 (was .14860), leader ~0.05. Our CV for the window ~.12, so the gap is mostly something we do not model. Signal hunt, pre-origin data only, report to me in 60-90 min, aggregates only: (01) which trips/rows in test are NOT predictable by calendar+history: unusual days, schedule patterns, trains per day vs same weekday last year; (02) trip-level latent demand: is trip mean persistent (same train, adjacent days/same weekday)? what lag-free proxies exist at horizon 0..120 d; (03) where is the remaining OOF error: by train/segment/weekday/horizon for the final blend; are errors correlated across segments of a trip (trip-level level error) so that a trip-level level model helps; (04) alt trip-level level x segment shape with better level (holiday/season/trend), score TT CV; (05) residual analysis of the blend + any feature the residuals ask for. No batch-derived features without my written approval; make all green.
