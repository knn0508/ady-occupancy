# Feature encoding: leave-window-out profiles (Agent 02)

`src/features/build.py::build_features(df, origin)` hides every target with trip_date > origin,
then builds shrunk target encodings (train_n x segment x dow/month levels, empirical-Bayes,
K=5) from history only.

- **Rows with trip_date <= origin (training rows):** every group sum/count excludes history rows
  of the same group within +-WINDOW (60) days of the row's date. This removes the row's own trip,
  its neighbouring days and same-month neighbours, so the nearest known day is ~horizon days
  away, as for validation/test rows. (Whole-trip and leave-one-row-out both left train/val
  mismatch; fold A suffered.)
- **Rows with trip_date > origin (val/test):** nothing is excluded; they see the full history
  <= origin. This holds for the final fit (origin 2026-02-28): test rows get full history, the
  training rows get leave-window-out.
- Other features: last-year same day (364 d) and +-7 d window, YoY ratio / recent level (per train,
  last 56 d up to origin; still contain own trip for in-window training rows - known, minor),
  static columns, horizon, and Agent 01's date-only calendar (`cal_*`).
- Test: `tests/test_features_leak.py` (post-origin targets perturbed -> features unchanged).

## Tried and rejected: row-anchored recent_level / yoy_ratio (99a501c, reverted)
Anchoring the 56-day window at trip_date-60d for training rows removed the own-trip overlap but
lowered CV on every fold (lgbm A .1668->.1775, B .1109->.1240, C .1898->.2043, sum .1586->.1708).
Val/test rows are unaffected either way (built from <=origin), so CV stays honest; the original
origin-anchored construction is kept, with the minor own-trip overlap for in-window training rows.

## Holiday-type profile (added) and pooled station profile (rejected)
Default LGBM params, test-trains-only CV (A/B/C -> summary): baseline .1253/.0861/.1328 -> .1174;
+ tsh (train x segment x is_holiday x is_offday, shrunk to ts_mean) .1220/.0859/.1246 -> .1136 (kept);
+ sto (pooled from/to station x is_offday) .1347/.1004/.1359 -> .1264 (rejected, cold-start idea
for 27/28 did not pay off); tsh+sto together .1341/.0824/.1352 -> .1215.
