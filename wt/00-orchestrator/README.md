# ADY Train Occupancy Forecasting — solution package
Predict seat occupancy per train, trip date and adjacent-station segment for 2026-03-01 .. 2026-06-30
(metric: weighted RMSE, weight = 1 / n_segments). The dataset is confidential and NOT in this repository.

## Approach
1. Leak-free features `src/features/build.py::build_features(df, origin)`: only rows with
   trip_date <= origin and a known label are history; empirical-Bayes target profiles
   (train x segment x weekday/month/holiday type), last-year same-day windows, YoY level, static
   columns, a date-only calendar. Training rows use leave-window-out (+-60 d) encodings so their
   features look like those of rows `horizon` days ahead.
2. Models: LightGBM (tuned with Optuna, 5-seed average), XGBoost, CatBoost (3-seed averages) and
   an alternative statistical model `src/models/alt/routed.py` (hierarchical shrunk means,
   damped trend, 709/710 regime flag).
3. Blend `src/ensemble/final.py`: mean of the GBMs mixed with the alt model by fixed per-train
   weights (`src/ensemble/final_config.json`); predictions clipped at >= 0.
4. Validation: forward-chaining folds A/B/C (`src/common/cv.py`), fold A (test season) counted
   double, scored on the trains that exist in the test period; pseudo-fold for trains 27/28.
   Models were selected by CV, never by the public leaderboard.

## Run
    python -m venv .venv && . .venv/bin/activate && pip install -r requirements.lock.txt
    # put train.csv, test.csv, sample_submission.csv into data/raw/
    make test        # unit + leakage tests
    make all         # calendar -> models -> blend -> artifacts/submissions/submission.csv -> validate
    make seedcheck   # full rerun, must reproduce the submission (max abs diff < 0.002)
Python 3.12.3, Linux, CPU only (2 cores, 11 GB RAM). `make all` takes about 3.5 minutes.
Seeds are fixed in code and in the Makefile (`OMP_NUM_THREADS=2`, `PYTHONHASHSEED=0`); two
consecutive full reruns gave bit-identical predictions.

## Rules compliance
- External data: only the Azerbaijan public-holiday calendar computed by `holidays==0.91`
  (PyPI 2026-02-16) and `convertdate==2.4.1` (2026-02-08) plus approximate school-break windows
  written in code. Details, dates and licences: `docs/decisions/external-data.md`.
- Nothing known on/after 2026-03-01 is used. test.csv is used only to build inference-time
  date/train features and to predict; no labels exist for it and it is never fitted on.
- No LLMs, no pre-trained models, no paid APIs. Licences: `docs/licences.md`.
- Decisions and validation protocol: `docs/decisions/`, error analysis: `reports/`.

## Layout
`src/data` loader + calendar, `src/features`, `src/models/{gbm,alt}`, `src/ensemble`,
`src/common` (metric, CV, baseline), `configs/` (pipeline, final model list), `tests/`.
