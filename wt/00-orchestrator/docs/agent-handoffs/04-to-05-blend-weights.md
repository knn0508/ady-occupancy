# 04 -> 05: alt_routed blend weights on test-trains CV (aggregates only)
Script: `python -m src.models.alt.blend_tt alt_routed lgbm_v4 xgb_v1 cat_v1`. Reference GBM = mean(lgbm_v4, xgb_v1, cat_v1).
Determinism: alt_routed refit in 2 fresh processes (OMP 2 vs 4 threads) -> test preds identical (max diff 0.0) and equal to the saved file. No RNG.

TT CV (A, B, C, summary with A double):
| model | A | B | C | summary |
|---|---|---|---|---|
| GBM mean | .1301 | .0886 | .1367 | .1214 |
| alt_routed | .1173 | .0858 | .2007 | .1303 |
| global blend w_alt=.4 | .1173 | .0787 | .1563 | .1174 |
| per-group blend (below) | .1146 | .0781 | .1349 | .1106 |

Per-group optimum w_alt (coarse 0.1 grid; curves are flat within +-.1-.2 of the optimum):
- 731-734: .6 (group TT .0717 vs GBM .0811; alt better on A, B, C: .0853/.0556/.0607 vs .0947/.0615/.0733)
- 709/710: .6 (.2135 vs GBM .2322; alt better on A, B, worse on C)
- 27/28: CV says 0.0, but DO NOT trust it: fold C is the only fold with these trains and there alt has no history (cold start,
  err .458 vs GBM .269). In the final fit alt has 48 trips of history. Use a neutral ~.3-.5 or the GBM-heavy global .4; not 0.

Caveats: 3 folds, weights picked on the same CV (mild optimism): shrink toward .5. Fold C is the weak spot for alt blends overall
(mostly 27/28 cold start). alt_routed_off (27/28 holiday pull) is a variant, not adopted (00).
