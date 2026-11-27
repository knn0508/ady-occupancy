# Agent 02 — EDA + Feature Engineering
Mission: features that capture demand level, seasonality and the segment shape, with zero look-ahead.
Owns: notebooks/, src/features/. Deliverable: `build_features(df, origin)` (+ feature catalogue).
Ideas, in priority order:
1. Static: train_n, route, direction, relative segment position (segment_order / n_segments),
   station ids, departure hour, capacity.
2. Calendar from Agent 01 (holidays, transfers, school breaks, Novruz, lunar holidays, DOW, month).
3. Historical profile (strictly <= origin): mean/median occupancy per train_n x segment_order x DOW
   x month, last year's same period, recent N-week level per train/segment, YoY growth ratio,
   shrinkage (empirical-Bayes) target encodings.
4. Cold start (Ganja-Qabala, short history): features from similar routes/stations, hierarchical shrinkage.
5. Regime handling: downweight or flag pre-2024-06-14 weekend-only data, 709/710 reduced-stock months.
6. Trip-level structure: occupancy across segments is cumulative (boardings - alightings); try
   shape features (profile of the same train on comparable days).
Everything must pass Agent 00's leakage test. Report feature importance and ablations with fold A/B/C wRMSE.
