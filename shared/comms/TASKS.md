# TASKS — shared status board (not in Git; each agent updates its own row)

| Agent | Status | Current work | Blocked on |
|-------|--------|--------------|------------|
| 00 | IN PROGRESS | make all verified; README, licences, compliance done; waiting for freeze 11-29 eve, then clean-env rerun + final picks | model changes from 03/04 |
| 01 | DONE | audit, loader, calendar, adversarial validation done; available for requests | - |
| 02 | IN PROGRESS | build_features v1 committed on agent/02-features (30 feats); next: calendar join, EDA, ablations | 01 calendar (optional) |
| 03 | DONE | all GBM work integrated; tuned lgbm/xgb/cat in make all; no pending items | - |
| 04 | IN PROGRESS | alt_routed (CV .1851, TT .1303); pseudo-fold 27/28: alt .246 beats lgbm .299, xgb .313 -> told 05 w_alt~.6 for 27/28 | - |
| 05 | IN PROGRESS | blend skeleton done (src/ensemble/blend.py); waiting for 03/04 OOF | 03/04 OOF files |
