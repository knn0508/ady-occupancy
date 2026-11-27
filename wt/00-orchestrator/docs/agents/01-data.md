# Agent 01 — Data + Calendar
Mission: know the data perfectly and provide clean inputs plus calendar features.
Owns: src/data/, configs for data, data/interim and data/processed outputs, docs/competition/data-audit.md.
Tasks:
1. Audit (print schemas/aggregates only): id parsing = train_n_tripdate_from_to, duplicates,
   capacity constancy per train_n, segment topology and ordering per train_n/direction, n_segments
   consistency, occupancy distribution (zeros, values > 1), missing days, train vs test schema/
   category drift, trips per day, regime changes listed in docs/competition/overview.md.
2. Adversarial validation (train vs test feature distribution) and a list of risky drifts.
3. Write clean parquet files (data/interim) with a loader `src/data/load.py` used by everyone.
4. Build `data/processed/calendar.parquet` for 2024-01-01..2026-06-30: Azerbaijan public holidays and
   official working-day transfers, Novruz, lunar holidays (Ramadan/Eid and Kurban computed from the
   official calendar or a documented library), school breaks, day-of-week, bridge days, days-to/from
   holiday. Only sources published before 2026-03-01; log them in docs/decisions/external-data.md.
5. Flag "demand-peak days" from the presence of extra trains (71-74, 735, 736) in train: useful for
   learning holiday effects, but those trains never appear in test.
Do not: build model features beyond calendar/data facts (Agent 02), tune models.
