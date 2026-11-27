# Error breakdown of lgbm_v4 OOF (Agent 02) — script: notebooks/error_breakdown.py

1. **Test has only 8 trains**: 27, 28, 709, 710, 731-734. Extra trains 71-74, 735, 736 (train only)
   are ~10% of OOF weight and never occur in test. Their errors (train 74 rmse .43, 73 .34, 72 .34,
   735 .47) dominate the raw CV (.1611). On test trains only lgbm_v4 is A .1287 B .0859 C .1329
   (overall .1184). Suggest: report/select on test-trains-only CV; try excluding or down-weighting
   extra-train rows in the fit (Agent 00 owns cv.py; 03 owns fit).
2. **709/710 are 42% of test-train SSE** (rmse ~.23, bias +.10..+.13). Over-prediction is +.13..+.31
   in 2025-03..2025-10 (reduced local cars Apr-Nov 2025: lower passengers vs median-capacity
   denominator) and flips to under-prediction in 2025-11 / 2026-01 (-.04/-.14). Calendar-only
   features cannot explain it: needs a regime flag (reduced_stock window) for training; the open
   question is what regime the test months (Mar-Jun 2026) run in -> decision for Agent 00 /
   organiser note (Apr-Nov 2025 reduced; assume normal in test unless told otherwise).
3. **27/28 are the Ganja-Qabala trains (start 2026-01-12), so they appear only in fold C val with zero history** (cold start, bias +.09, rmse .25, 23% of SSE);
   the final fit has history for them, so fold C overstates this.
4. **731-734** (the bulk of rows, weight ~) are good: rmse .06-.09; holidays rmse .12 vs .06 normal.
5. Holidays: rmse .29 vs .13 (all trains), 38% of SSE; on test trains .18 vs .11. Peak days still
   under-resolved; Eid/Novruz clusters (is_novruz rmse .26).
Next (02): regime flag features for 709/710 (+weekend-only period), holiday-specific train x
holiday-type profile, cold-start features for 27/28 and Ganja-Qabala.
