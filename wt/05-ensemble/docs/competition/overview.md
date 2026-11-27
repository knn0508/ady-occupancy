# Competition facts (summary — the platform page is the source of truth)

**Task.** Predict `occupancy` for every row of test.csv. One row = one train, one trip date, one
adjacent-station segment. Predictions are made "as of 2026-03-01".

**Timeline.** Ends 2026-11-30 15:00 (GMT+4). Plan to have the final upload done by 13:00.
Results 2026-12-01. Top solutions get a code review; the participant has 48 h to answer the
e-mail request, otherwise disqualification.

**Data.** train.csv: 3,353 trips / 38,247 rows, 2024-01-01 .. 2026-02-28. test.csv: 807 trips /
8,014 rows, 2026-03-01 .. 2026-06-30 (no `occupancy`). Public leaderboard = 2026-03-01..04-15,
private = 2026-04-16..06-30.

**Columns.** id (`train_n_tripdate_fromstation_tostation`), train_n, trip_date (date the train
leaves its origin), departure_time (HH:MM, from the last sold ticket), route, direction,
segment_order (1 = first segment), n_segments, from_station_id/name, to_station_id/name,
capacity (median seats on sale over training, constant per train_n), occupancy (target =
passengers on the segment / capacity). Refunded and free tickets are excluded. Extra cars make
occupancy > 1 possible (no upper bound). Passengers = round(occupancy * capacity).

**Metric.** Weighted RMSE, weight_i = 1 / n_segments_i, so every trip has total weight 1:
score = sqrt( sum(w*(y-p)^2) / sum(w) ). Predictions < 0 are treated as 0.

**Submission.** CSV with columns exactly `id,occupancy`; every test id exactly once; numeric only.

**Data notes (from the organisers).**
- Cancelled trips are removed from train and test; every test trip really ran.
- 2024-01 .. 2024-06-14: trains ran mostly on weekends. Daily service starts 2024-06-14.
- Ganja-Qabala-Ganja started 2026-01-12 (little history).
- Trains 71-74 (Baku-Agstafa) and holiday trains 735, 736 are extra trains added on
  high-demand days; they appear in train only.
- Trains 731-734 run to Gazakh from 2025-06-15; earlier they ended at Agstafa (12 segments,
  no Agstafa-Gazakh segment; for 731 and 733 segment_order starts at 2 on those trips).
- Trains 709/710 (Baku-Qabala) run on weekends and holidays; Apr-Nov 2025 they ran with fewer
  local cars.

**Rules (summary).**
- Predictions must come from the participant's own original model and source code. Cheating,
  outside help, or unauthorised sharing of the data => disqualification + 6-month ban.
- Training must be reproducible: fixed seeds everywhere; a from-scratch rerun must give a
  private-LB score within 0.002 of the submitted one.
- Models <= 12B parameters; inference RAM <= 16 GB; CPU or one 16 GB GPU (T4).
- Nothing that became known on/after 2026-03-01 may be used (news, weather, ADY reports, ...).
- External data is allowed only if free, public and published before 2026-03-01 (e.g. official
  holiday calendars, school breaks); it must be declared in the documentation.
- Using test.csv for training and hand-editing predictions are forbidden.
- LLMs must not be used to predict directly. (This project does not use LLMs in the pipeline.)
- All external packages/models need commercial-use-friendly licences and must be declared.
- No paid cloud / commercial APIs / trials in the inference code.
- The dataset may only be used for this competition: never upload it to GitHub, Kaggle,
  Hugging Face or anywhere public, never share it. Delete every copy after the competition.
- Code package for review: documentation, requirements, environment, approximate runtime,
  external data and pre-trained models declared.
