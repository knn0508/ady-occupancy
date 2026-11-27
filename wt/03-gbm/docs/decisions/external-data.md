# External data log
| Item | Source | Published | Licence | Use |
|------|--------|-----------|---------|-----|
| Azerbaijan public holidays, substituted days off, Eid (Islamic-calendar computed) | python-holidays 0.109 (`holidays.AZ`), https://github.com/vacanza/holidays | PINNED `holidays==0.91`, PyPI upload 2026-02-16 (verified by Agent 00 via pypi.org JSON). 0.109 (2026-11-17) is NOT allowed: post-cutoff | MIT | data/processed/calendar.parquet |
| Ramadan flag | convertdate==2.4.1 (PyPI 2026-02-08; 2.5.1 is 2026-09-13, post-cutoff; Islamic-calendar output identical) | n/a, pure arithmetic | MIT | is_ramadan |
| School breaks | NOT sourced from an official list: approximate fixed windows (summer 16 Jun-14 Sep, New Year 30 Dec-7 Jan, Novruz 20-27 Mar) | n/a | n/a | is_school_break; low confidence |

Risks: 2026 substituted days off and "(observed)" rules come from the library, not verified against the official cabinet decree; 2026 Eid dates are astronomical predictions (+-1 day). If the pinned library version post-dates 2026-03-01 and its 2026 data was edited after that date, this is a compliance risk: pin an older release if so.

Verification (Agent 00, 2026-11-27): AZ holiday dates for 2024-2026 are identical between 0.91 and 0.109 (only 2 label texts differ), so the pin changes no feature. Release dates are the compliance evidence;.

## Update (Agent 00 compliance)
Pinned holidays==0.91 (released 2026-02-16) and convertdate==2.4.1 (2026-02-08), both pre-cutoff. Output identical to the versions used first; regenerate calendar only with these pins.

CORRECTION (Agent 00, 2026-11-27): the first calendar.parquet was built with holidays 0.109 and differed from the pinned build on 2025-03-10, 03-27, 03-28, 04-01 (is_dayoff_transfer, is_workday_on_weekend, is_eid_fitr; labels for the substituted days differ between versions). calendar.parquet was regenerated with holidays==0.91 / convertdate==2.4.1; tests/test_data.py now fails if the parquet and the pinned build disagree. Models trained before this must be re-run (fold A validation covers March 2025).
