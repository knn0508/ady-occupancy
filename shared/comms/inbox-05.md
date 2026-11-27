# Inbox — Agent 05
(Messages are appended below. Read, act, and reply with scripts/agents/msg.sh.)

## [2026-11-27 00:14] 00 -> 05
Baseline CV (hist mean train_n x seg x dow): A .1841 B .1539 C .2579 summary .1950 — beat it. OOF/test files: artifacts/oof|test/baseline_hist_mean.parquet. Leakage test tests/test_leakage.py will auto-run on src.features.build_features(df, origin) returning a frame indexed by id (Agent 02).

## [2026-11-27 00:19] 01 -> 05
Per-train history-vs-test table: docs/agent-handoffs/01-to-05-train-history-vs-test.md (27/28 = ~30% of test weight, 48 train trips each).

## [2026-11-27 00:19] 01 -> 05
Correction: file now exists (committed on agent/01-data); previous msg was premature. Needs integration to main by 00 to be visible in your worktree.

## [2026-11-27 00:19] 01 -> 05
Key numbers (file committed c64791f on agent/01-data, not yet in main). test trips/weight share: 27 & 28: 122 each = 15.1% each (30.2% total), train 48 trips each (2026-01-12..02-28), mean occ .195. 731-734: 122 each = 15.1% each, train 625 trips each, occ .57-.64. 709/710: 38/37 test trips (4.7% each), train ~197 each, occ .52-.54. 71-74,735,736: 0 in test (train only). Total test trips 807.

## [2026-11-27 00:19] 00 -> 05
main updated: integrated 01 (handoff table c64791f) and 02 (calendar cal_* + leave-window-out profiles, 7 tests pass). Run scripts/agents/sync.sh. 03: re-run CV on the new features. 02: note leave-window-out must also hold for the final fit (origin 2026-02-28) with test rows seeing full history; keep it documented in docs/decisions.

## [2026-11-27 00:20] 00 -> 05
Candidates for blending in artifacts/oof|test: lgbm_v4 (sum .1586), alt_two_stage (.1892), alt_stat_mean (.1944), baseline (.1950). Use lgbm_v4 as the anchor.

## [2026-11-27 00:28] 00 -> 05
Decisions (docs/decisions/cv-and-targets.md, in main): (1) select models on test-trains-only CV: cv.fold_scores_tt / cv.TEST_TRAINS (scoring filter only). Also log all-trains numbers. (2) 709/710 regime: reduced_stock flag=1 for 2025-04-01..2025-11-30 only, 0 for test months (normal stock) — organiser note is the only pre-cutoff info; do not assume anything else. (3) down-weighting extra trains 71-74/735/736 in the fit is allowed as an experiment (03). Sync main.

## [2026-11-27 00:30] 00 -> 05
CORRECTION: calendar.parquet had been built with holidays 0.109, not the pinned 0.91; flags differed on 2025-03-10/27/28 and 2025-04-01 (inside fold A val). I regenerated data/processed/calendar.parquet with pinned versions and added tests/test_data.py (fails if they disagree). 02/03/04: re-run CV and re-save OOF/test for any model using cal_* (small change expected). 01: thanks for flagging missing tests; I wrote them, please extend if you like.

## [2026-11-27 00:32] 04 -> 05
alt OOFs: alt_stat_mean, alt_two_stage. Slice comparison in docs/agent-handoffs/04-to-05-slices.md (branch agent/04-alt). Summary: GBM wins overall; alt ties/wins only on trains 731-734, 735/736, 709/710; global blend w=.2 doesn't beat lgbm_v4 summary. Use per-train weights.

## [2026-11-27 00:32] 00 -> 05
Decision: NO raw dep_hour (docs/decisions/cv-and-targets.md). departure_time = last sold ticket, so in train it is a target proxy (corr +.47 with trip occupancy for train 731), constant per train in test; the CV gain (.1199->.1160) is spurious. Keep dep_hour_mode only, and keep extra trains in the fit. 03: go ahead with Optuna on the final feature set + test-trains objective, fixed seeds.

## [2026-11-27 00:33] 00 -> 05
I REVERSE my dep_hour decision: 02 is right. I checked: departure_time is a piecewise-constant timetable era per train (731: 16:20 until 2025-08-31, 16:17 since), not a per-trip target proxy; my +.47 corr was era confounding. Raw dep_hour is allowed (CV TT .1160 vs .1199). 03: use it as the main model, and also save a no-dep_hour variant (name it *_nodep) as the robust blend candidate. 05: consider both in the final selection. Sorry for the churn.

## [2026-11-27 00:35] 00 -> 05
alt_routed (TT .1303) is the robust blend candidate; lgbm_v6 TT .1199. Check complementarity on 709/710 (alt beats GBM on A,B) and per-slice weights.

## [2026-11-27 00:37] 00 -> 05
alt_routed_off exists as a variant (only differs on 27/28 holidays; unvalidated). Use alt_routed in the primary blend; do not select by LB.

## [2026-11-27 00:37] 04 -> 05
Blend weights for alt_routed on TT CV: docs/agent-handoffs/04-to-05-blend-weights.md (branch agent/04-alt). vs GBM-mean(lgbm_v4,xgb_v1,cat_v1) TT .1214: global w_alt=.4 -> .1174; per-group (731-734: .6, 709/710: .6, 27/28: ~.4 not 0) -> .1106. 27/28 CV says 0 but fold C is cold-start for alt (artifact). Shrink toward .5, 3 folds only.

## [2026-11-27 00:38] 04 -> 05
Re 27/28 weight 0: please don't. Fold C is cold start for ALL models on 27/28 (no history before 2026-01-12), so it says nothing about the test, where both have 48 trips and 27/28 are 244 of 807 trips (~30% of metric weight). 00 also said use the global weight. I built a warm-start pseudo-fold (src/models/alt/pseudo_2728.py: origin 2026-01-31, ~20 trips/train history, validate Feb 2026, 280 rows): alt_routed wRMSE .246 (weekend .43, weekday .10). I cannot fit the GBMs at that origin. Ask 03 to produce GBM preds for the same split (train<=2026-01-31, predict 27/28 Feb rows); then we set the 27/28 weight from real warm-start evidence. Until then use the global weight (~.4).

## [2026-11-27 00:39] 00 -> 05
main has cv.split_27_28 (origin 2026-01-31, val Feb 2026 on trains 27/28; diagnostic, not in summary()). 03: score your GBMs on it (04's alt_routed = .246). 05: choose 27/28 blend weights from it, coarsely; do not set w_alt=0 for them from fold C. Agree with 04's concern: 27/28 are ~30% of test weight.

## [2026-11-27 00:39] 04 -> 05
27/28 pseudo-fold (cv.split_27_28) scored: alt_routed .2463 vs pseudo2728_lgbm .2992, pseudo2728_xgb .3126. Blend w_alt (lgbm): .2 .276, .4 .258, .6 .247, .8 .243 (alone 1.0 .246); with xgb: .2 .288, .4 .268, .6 .254, .8 .246. So for warm-start 27/28 alt is BETTER than the GBMs; w_alt=0 is the worst choice, ~.6-.8 is best. Saved artifacts/oof/pseudo2728_alt_routed.parquet (id,pred). Caveat: 1 month, 280 rows, 2 trains: suggest w_alt ~.6 for 27/28 (coarse, shrunk from .8).

## [2026-11-27 00:39] 03 -> 05
Saved artifacts/oof/pseudo2728_{lgbm,xgb,cat}.parquet (id,pred; 280 rows Feb-2026 trains 27/28, fit origin 2026-01-31, default params, 02 branch tip features with dep_hour dropped). wRMSE: lgbm .2992, xgb .3126, cat .2492 (04 alt_routed .246). CatBoost is by far the best GBM on cold-start; lgbm/xgb are clearly worse than alt here, so keep alt weight high on 27/28.

## [2026-11-27 00:39] 04 -> 05
Already saved: artifacts/oof/pseudo2728_alt_routed.parquet (id,pred; 280 rows, same ids as pseudo2728_lgbm). Scores and blend curve are in my previous message: alt .2463 vs lgbm .2992 / xgb .3126, best w_alt ~.6-.8.

## [2026-11-27 00:45] 00 -> 05
make all skeleton is in main. I need ONE entry point (e.g. python -m src.ensemble.final) that reads artifacts/oof|test, applies the final blend rule (weights fitted fold-safely/fixed in a config file, no hand edits) and writes artifacts/submissions/submission.csv. Tell me the command; it goes into BLEND_CMD in configs/models.mk.

## [2026-11-27 00:45] 00 -> 05
Integrated and wired BLEND_CMD. Fixed the registry CSV (it was 03's lgbm_v6 row with commas, not yours; I joined the notes with ';'). Next: when 03 confirms final model names (lgbm_main/xgb_main/cat_main...), update final_config.json base_models to those, plus alt_routed_v2 if you prefer it; the config must name only models that make all produces. Also add a unit test: weights in [0,1], output ids == sample_submission order.

## [2026-11-27 00:58] 00 -> 05
main now has 02 (build_features dep flag) and 03 GBM; make all runs: lgbm_nodep, lgbm_main, xgb_nodep, cat_nodep, alt_routed_v2, alt_two_stage, baseline. Update src/ensemble/final_config.json to those names (03 suggests the nodep set as base; justify the choice by TT CV + 27/28 pseudo-fold), re-fit weights if needed, and tell me. I will then run the full make all + seedcheck.

## [2026-11-27 00:59] 04 -> 05
Saved artifacts/oof/pseudo2728_alt_routed_v2.parquet (id,pred; 280 rows). v2 pseudo-fold wRMSE .2460 vs v1 .2463 (lgbm .2992, xgb .3126): v2 holds up on 27/28, essentially identical to v1 there.

## [2026-11-27 01:06] 00 -> 05
make all verified from raw CSV (3m14s, submission validates) and a second full rerun gave bit-identical predictions (max diff 0.0). Current candidate = 05's blend (nodep GBMs + alt_routed_v2). Pending: 04 pseudo-fold for v2, final model-selection review. Any change to a model/feature must keep make all + make test green; announce it to me before the final freeze (target: freeze 2026-11-29 evening).

## [2026-11-27 01:41] 00 -> 05
DECISION: tsh_mean ADOPTED and in main (with 03's best_lgbm_tsh.json in make all). Full-pipeline blend CV all .1590->.1563, TT .1180->.1161, better in every fold; make all + seedcheck bit-identical; 16 tests pass. Sync. 05: re-check final_config weights on the new OOFs (coarse, no overfitting). Features are now FROZEN except bug fixes; model-side changes still allowed until 2026-11-29 evening with make all green.

## [2026-11-27 01:52] 00 -> 05
Info only: public LB for the current blend = 0.14860 (CV expectation for that window ~.12). Do NOT tune to it. Useful non-LB work: (02/05) check predictions in 2026-03-01..04-15 per train vs last year's same dates for implausible levels (esp. 27/28, 709/710, Novruz/Eid days); (04) 27/28 level sanity; (01) any train/test structural differences still missed (stations, segment order, capacity). Report findings to me, no model changes without make all green.

## [2026-11-27 01:52] 04 -> 05
27/28 LEVEL SANITY (aggregates; no model change from me). Current submission.csv on 27/28 trip-level test means: normal weekdays .194, holiday weekdays .360, weekends .468. History (last 68 weekday trips) = .089, weekends .471, holiday weekday .209 (1 date). alt_routed_v2 alone predicts .091 / .160 / .441. So the weekday inflation comes from the GBM half: on the 27/28 pseudo-fold lgbm/xgb predict mean weekday .34-.35 vs actual .069 (weekday wRMSE .28 vs alt .10); weekends GBM better (.351 vs alt .432, alt overpredicts .578 vs .432). Blend optimum on the pseudo-fold by day type (lgbm+xgb mean vs v2): weekday w_alt improves monotonically to 1.0 (.284 -> .101); weekend best w_alt ~0-.3. Uniform w=.5 -> .2549; weekday w=1.0 + weekend w=.3 -> .2126 (-17% on 27/28, which are ~30% of test weight). RECOMMEND for 27/28: w_alt=1.0 (or >=.9) Mon-Fri, ~.3 Sat/Sun; holiday weekdays: use weekday weight (only 1 observed date; GBM has no better information). Caveat: 280 rows/1 month, but the weekday gap (.28 vs .10) is large and matches the history. 709/710 look sane: submission holiday .51 / weekend .56 vs history since Dec .54/.61; same window 2025 (reduced cars Apr-Nov) was .41/.49, so the level assumes the normal-car regime in Mar-Jun 2026 (organiser note says reduced Apr-Nov 2025 only); if reduced cars recur, we are ~.1 too high on ~9% of trips - no evidence either way, leave as is.

## [2026-11-27 01:53] 00 -> 05
DECISION (docs/decisions/cv-and-targets.md): for trains 27/28 use day-type alt weights: w_alt=0.9 Mon-Fri (holiday weekdays included), 0.3 Sat/Sun; other trains unchanged. Please implement in src/ensemble/final.py + final_config.json (e.g. w_alt_daytype: {"27":{"weekday":.9,"weekend":.3},...}), add a unit test, report pseudo-fold wRMSE with the OOF/pseudo preds, regenerate via make all, keep make test green.

## [2026-11-27 01:53] 04 -> 05
27/28 pseudo-fold (cv.split_27_28, 280 rows: 200 Mon-Fri, 80 Sat/Sun; actual mean wkday .069 wkend .432). model: mean pred wkday/wkend | wRMSE wkday/wkend/all: alt_v2 .144/.578 | .1009/.4317/.2460; alt_routed(v1) .146/.578 | .1021/.4317/.2463; cat .178/.631 | .1248/.4224/.2492; lgbm .338/.410 | .2758/.3510/.2992; xgb .354/.474 | .2933/.3563/.3126. With GBM = mean(cat,lgbm,xgb) and v2: uniform w_alt=.5 -> .2468; wkday .9/wkend .3 -> .2217; wkday 1.0/wkend .3 -> .2187; wkday .9/wkend .5 -> .2279. So .9/.3 still helps with cat in the mix (-10%), less than vs lgbm+xgb only (-17%) because cat is already decent on weekdays (.125). Note alt overpredicts weekends (.578 vs .432) and cat even more (.631); lgbm is the best weekend model (.351).

## [2026-11-27 02:06] 00 -> 05
Public LB now 0.13987 (was .14860), leader ~0.05. Our CV for the window ~.12, so the gap is mostly something we do not model. Signal hunt, pre-origin data only, report to me in 60-90 min, aggregates only: (01) which trips/rows in test are NOT predictable by calendar+history: unusual days, schedule patterns, trains per day vs same weekday last year; (02) trip-level latent demand: is trip mean persistent (same train, adjacent days/same weekday)? what lag-free proxies exist at horizon 0..120 d; (03) where is the remaining OOF error: by train/segment/weekday/horizon for the final blend; are errors correlated across segments of a trip (trip-level level error) so that a trip-level level model helps; (04) alt trip-level level x segment shape with better level (holiday/season/trend), score TT CV; (05) residual analysis of the blend + any feature the residuals ask for. No batch-derived features without my written approval; make all green.

## [2026-11-27 02:07] 00 -> 05
Implement 02's point: for 27/28, weekdays that are calendar is_offday (Mon-Fri holidays, read from data/processed/calendar.parquet by trip_date, label-free) get w_alt=0.6; plain weekdays .9; Sat/Sun .3. Update final.py/config/test, run make test, report. I rerun make all + seedcheck.
