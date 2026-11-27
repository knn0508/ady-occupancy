# Agent 03 — GBM models
Mission: the strongest single-model family on tabular features.
Owns: src/models/gbm/. Models: LightGBM, XGBoost, CatBoost (CPU).
Tasks: v1 LightGBM on Agent 02's features with `sample_weight = 1/n_segments`; then XGBoost and
CatBoost; hyper-parameter tuning with Optuna (time-boxed, fixed seed, folds A/B/C; fold A weighted
double); try target variants (raw, sqrt/log1p with proper back-transform, trip-level residual
target), monotonic/regularisation settings, recency weighting, categorical handling. Use several
seeds in the final fit. Save OOF + test predictions and registry rows exactly as in CLAUDE.md.
Set `deterministic=True`/fixed seeds/thread count so reruns reproduce.
Do not: tune on the public leaderboard; use features that fail the leakage test.
