# Agent 04 — Alternative models (diversity for the ensemble)
Mission: models that make different errors than the GBMs.
Owns: src/models/alt/. Order of work:
1. Statistical baselines: seasonal naive / historical mean with YoY scaling and holiday adjustment.
2. Two-stage model: trip-level demand (e.g. peak or mean occupancy) x segment shape per
   train_n/direction, with shrinkage for short-history trains.
3. Small neural model over the segment sequence of a trip (GRU/MLP) only if time allows; keep it
   small, seeded and deterministic.
Same interface, folds and artifacts as Agent 03. Report where each model beats the GBMs
(by train, segment, holiday vs normal day, horizon) so Agent 05 can weight them.
