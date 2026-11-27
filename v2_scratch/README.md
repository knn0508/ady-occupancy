# ADY Train Occupancy Forecasting (`v2_scratch`)

Clean, standalone, deterministic pipeline for the DataRace.ai competition **ADY — Qatar Doluluğunun Proqnozlaşdırılması**.

## Architecture
- **Corridor 1 (`731–734`, 60.5% test weight):** Rank-2 Dual-Leg decomposition at Gəncə (`station_id = 295`) into **Trunk** (`Gəncə↔Bakı`, 8 segs) and **West** (`Qazax↔Gəncə`, 4 core segs excl. Gazakh `304`), with 5 diverse models (`c731_dual_ts`, `c731_dual_lgbm`, `c731_dual_cat`, `c731_dual_xgb`, `c731_seg_lgbm`).
- **Corridor 2 (`709/710`, 9.3% test weight):** Exact 3-Zone collapse, pre-origin reduced-stock normalization, decoupled Deep-Ramadan & Post-Mega-Block exhaustion multipliers, and 4 models (`c709_analog_ridge`, `c709_huber`, `c709_lgbm`, `c709_cat`).
- **Corridor 3 (`27/28`, 30.2% test weight):** Zero `731–734` contamination, Qabala-only transfer, 3 models (`c27_steady`, `c27_bayes_ridge`, `c27_cat`) validated on Rolling Feb 2026 `W1–W4`.
- **Ensembling:** Per-corridor Leave-One-Fold-Out (LOFO) convex simplex optimization on fold-weighted wRMSE + global zero-stop pass-through tying + `clip(>= 0)`.

## External Data & Compliance
All external data sources were publicly published **before the `2026-03-01` cutoff** (zero look-ahead into the test period) and are bundled offline in the repository:
- `holidays==0.91` (PyPI `2026-02-16`, MIT) — Azerbaijan official public holidays & substituted workdays.
- `convertdate==2.4.1` (PyPI `2026-02-08`, MIT) — Islamic Hijri calendar conversion for Ramadan days.
- `calendar_2026_pre_cutoff.csv` — Official Azerbaijan Cabinet of Ministers decrees (`nk.gov.az` & `sosial.gov.az`, published pre-2026) for 2025–2026 school breaks (including the `May 1–5` primary school spring break and `June 14` school year end) and 2026 holiday/moved-day-off calendar.
- `ady_events_pre_cutoff.csv` — Official ADY schedule announcements (`published <= 2026-02-25` via `report.az`, `azertag.az`, `redaktor.az`, `1news.az`) defining the `May 31 – Oct 10` Baku–Qabala Sat/Sun dual-direction schedule regime and `2026-03-19..30` Novruz/Ramadan extra relief trains.
- `qabala_hotel_nights_2025_derived.csv` & `data/external/stat_tourism_pre_cutoff.csv` — State Statistical Committee of Azerbaijan (`stat.gov.az/source/tourism/`) pre-cutoff hotel bulletins (`Mehmanxana_2024_illik.zip` `2025-02-12`, `Mehmanxana_2025_yanvar-mart.zip` `2025-05-08`, `Mehmanxana_2025_yanvar-iyun.zip` `2025-08-08`, `Mehmanxana_2025_yanvar-sentyabr.zip` `2025-11-07`, `Mehmanxana_2025_yanvar-dekabr.zip` `2026-02-16`, and `Daxili_turizm_yanvar-sentyabr_2025.zip` `2025-12-02`). Post-cutoff files (`Daxili_turizm_2025.zip` `2026-03-04` and live `.xls` tables) are excluded.
- Zero look-ahead past forecast origin (`2026-02-28` for test); CPU-only; exact determinism verified by `--seedcheck`.

## Reproduction
```powershell
cd v2_scratch
$env:OMP_NUM_THREADS='2'; $env:PYTHONHASHSEED='0'
python -m src.run_all --seedcheck
pytest -q
```
Outputs:
- `artifacts/submissions/submission_v2.csv`
- `configs/ensemble.json`
- `reports/evaluation_v2.md`
