# Decision: validation protocol and target handling
- Forward-chaining folds A/B/C (src/common/cv.py); fold A (same season as test) counts double.
  Models are selected by the CV summary, not the public LB.
- Horizon split: near (<=46 days, ~public LB) vs far (>46 days, ~private LB) reported per fold.
- Target = occupancy as given; sample_weight = 1/n_segments; predictions clipped at >=0 only.
- Baseline (src/common/baseline.py): weighted historical mean per train_n x segment_order x dow.
  CV: A 0.1841, B 0.1539, C 0.2579, summary 0.1950. Every other model must beat this.
- Leakage: tests/test_leakage.py checks fit/features ignore rows and labels after the origin.

## Update 2026-11-27: selection on test trains; 709/710 regime
- Test contains only trains 27, 28, 709, 710, 731-734. Selection metric = CV restricted to these
  trains (`cv.fold_scores_tt`, `cv.TEST_TRAINS`; scoring filter only, never a fit input). Registry
  keeps the all-trains numbers, the notes column carries the test-trains-only summary.
- Down-weighting/excluding extra trains (71-74, 735, 736) in the fit is allowed as an experiment.
- 709/710 regime: the organiser note (reduced local cars Apr-Nov 2025) is the only regime
  information known before 2026-03-01. Data after Nov 2025 (occ ~.37-.7, rising in Jan-Feb 2026)
  is consistent with normal stock. Decision: reduced_stock flag = 1 for 2025-04-01..2025-11-30
  only, 0 otherwise INCLUDING the test months. Nothing about Mar-Jun 2026 stock may be assumed
  from outside the data.

## Decision: raw dep_hour is allowed (REVERSES the earlier same-day entry, 2026-11-27)
- I first called departure_time a target proxy (corr +.47 for train 731). That was wrong: checked
  per train, it is a piecewise-constant timetable era (731: 16:20 2025-06-15..08-31, 16:17 from
  2025-09-01; 709: 19:00 throughout; 27: 10:10 throughout). The correlation was era/time
  confounding, not per-trip target information. In test every row carries the latest era.
- CV supports it (TT sum .1199 -> .1160), the value is the same kind in train/val/test, so keep
  `dep_hour` and `dep_hour_last`/`dep_hour_mode`.
- Caveat (02): era-linked effects (e.g. summer timetables) cannot fire in test, since all test
  rows are the latest era; do not add features that rely on era changes inside the test window.
  Robust variant for the final blend: a model without raw dep_hour (agree with 05).
- Extra trains stay in the fit (excluding them: TT sum .1303 vs .1199).

## Decision: unvalidated model changes are not adopted by default (2026-11-27)
- alt_routed_off (holiday-weekday factor for 27/28, borrowed from pooled 73/74) changes only 27/28
  rows in test and no TT-CV number (27/28 have no history in any fold). Its mechanism is validated
  only on 73/74. Rule: a change that CV cannot score is not part of the default/primary
  submission. alt_routed stays the candidate; alt_routed_off may be offered to 05 as a variant and
  is judged on 73/74 slices only. Revisit if warm-start validation for 27/28 becomes possible.

## Diagnostic pseudo-fold for trains 27/28 (2026-11-27)
27/28 are ~30% of test trips but have no history in A/B/C. `cv.split_27_28`: origin 2026-01-31,
validate Feb 2026 on 27/28 only (4 weeks, small and noisy). Reported separately, NOT in summary().
Use it to sanity-check blend weights for 27/28 (all models scored on the same split); never to
tune finely.

## Decision: tsh_mean (holiday-type profile) not adopted before the freeze (2026-11-27)
Trial of agent/02 tsh_mean through the whole pipeline (make all, untuned params for GBMs):
blend CV all .1590 -> .1576, TT .1180 -> .1172 (A .1180->.1166, B .0751 same, C .1609->.1604).
After 03's tuned single-model check the gain is -.0009 TT (B, C worse). Within noise, touches every
model; main stays on the verified features. Revisit only if there is slack before the freeze and 03
re-tunes (15 min) and the gain on fold A holds.

## UPDATE: tsh_mean ADOPTED (2026-11-27, supersedes the entry above)
After 03 re-tuned LGBM on the tsh features (lgbm_nodep TT .1153 -> .1116, fold A .1242 -> .1163),
the full pipeline (make all, params best_lgbm_tsh.json) gives blend CV all .1590 -> .1563 and
TT .1180 -> .1161, better in every fold (A .1180->.1157, B .0751->.0740, C .1609->.1591).
Rerun is bit-identical (seedcheck). tsh_mean is a label-free calendar x history profile built by
the same leave-window-out machinery.

## Public leaderboard datapoint (2026-11-27, information only, not a selection criterion)
Candidate blend (nodep GBMs + alt_routed_v2, tsh not yet in that file version) scored 0.14860 on the public LB
(2026-03-01..04-15). CV expectation for that window (test trains, near horizon) was ~0.12;
27/28 (~30% of test trips) and the 709/710 regime assumption are the unvalidated parts.
Models are still selected by CV, not by this number.

## Decision: day-type blend weights for trains 27/28 (2026-11-27)
Evidence (04, 02, pre-origin only): GBMs predict 27/28 weekdays at ~.19-.35 against history .089 and
pseudo-fold actual .069; alt_routed_v2 predicts ~.09. Pseudo-fold wRMSE for 27/28: uniform w_alt .5
-> .2549, weekday w_alt 1.0 + weekend .3 -> .2126; weekday curve is monotone, weekend optimum
0-.3. Adopted (hedged, not at the edge): w_alt = 0.9 Mon-Fri incl. holiday weekdays, 0.3 Sat/Sun for
27/28; all other trains unchanged. Small sample (280 rows) but a large, history-consistent gap.
Weekday/weekend comes from trip_date only (no batch information).

Public LB context (2026-11-27, user report): leader ~0.05, ours 0.14860 (before the 27/28 day-type weights).
Public LB 0.13987 for the blend with tsh_mean + re-tuned LGBM + 27/28 day-type weights (was 0.14860 before; expected from CV ~.12). Information only.

## Amendment: 27/28 holiday weekdays (2026-11-27, after 02's review)
Holiday weekdays (calendar is_offday on Mon-Fri) are 28 of the 244 27/28 test trips. Only 2 such trips
exist in history (mean .209, between weekday .09 and off-day .45); blending at the plain-weekday weight
(.9) gives .146, at the weekend weight (.3) .428. Judgement: w_alt = 0.6 for 27/28 on Mon-Fri off-days
(midpoint), 0.9 plain weekdays, 0.3 Sat/Sun. Label-free (calendar only). Exposure ~.005 wRMSE.

## Adopted: tuned XGBoost and CatBoost (2026-11-27)
03's Optuna params (best_xgb.json, best_cat.json; TUNED=1 in configs/models.mk). Full-pipeline blend CV:
all .1563 -> .1558, TT .1161 -> .1145 (A .1157->.1139, B .0740->.0759, C .1591->.1542). Fold A and C
improve, B slightly worse; rerun bit-identical.
