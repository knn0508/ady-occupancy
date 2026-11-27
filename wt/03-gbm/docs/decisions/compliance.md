# Compliance audit (Agent 00, 2026-11-27; re-run on the final freeze)
| Check | Result |
|---|---|
| Dataset files in Git | none tracked (CSV/parquet/pickle git-ignored; `git ls-files` shows no data files) |
| test.csv usage | read for inference: feature construction for test rows, predictions, id/train_n lookup in the blend, validation. Never fitted on (no labels exist) |
| Features from the test batch itself | none: `build_features` aggregates only history rows (trip_date <= origin, label known); GBM/alt `predict` reuse stored training history and only look up per-row columns (train_n, segment, date, departure_time given in test.csv) |
| Look-ahead | tests/test_leakage.py, tests/test_features_leak.py: labels after the origin are scrambled / rows removed, features and predictions identical (build_features, baseline, stat_mean, two_stage, routed) |
| External data | holiday calendar via holidays==0.91 / convertdate==2.4.1 (both released before 2026-03-01), school-break windows hard-coded; see external-data.md |
| Network / paid APIs / LLMs | none in src/ or scripts/ (grep for requests/urllib/http/openai/anthropic is empty) |
| Pre-trained models | none |
| Package licences | docs/licences.md; PyMeeus (LGPLv3) and nvidia-nccl (unused, CPU only) flagged |
| Hand-edited predictions | none: submission = `python -m src.ensemble.final` with fixed weights in final_config.json |
| Seeds / reproducibility | fixed seeds, OMP_NUM_THREADS=2, two full reruns bit-identical (make seedcheck) |
Open points: clean-environment rerun and final freeze re-audit; school-break windows are approximate.
