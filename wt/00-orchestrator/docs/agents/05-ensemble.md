# Agent 05 — Ensemble + Error analysis
Mission: turn the model zoo into the final prediction and find remaining errors.
Owns: src/ensemble/, reports/.
Tasks: blend OOF predictions (non-negative least squares / ridge with weights per fold-safe
procedure; optionally separate weights for near/far horizon); error analysis by train, segment,
holiday/normal days, new routes, horizon; post-processing tests (clip >= 0, light smoothing along
the trip's segments) accepted only if CV improves in all folds; stability simulation of public/
private splits; generate `artifacts/submissions/submission.csv` and run `make validate`.
Do not: fit blend weights on the public leaderboard; leave a blend that wins only on one fold unexplained.
