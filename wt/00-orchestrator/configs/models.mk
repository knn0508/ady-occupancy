# Final model list. Each target writes artifacts/oof|test/<name>.parquet and a registry row.
# Add 03's GBM commands and 05's blend entry once they are final (marked TODO).
MODEL_TARGETS = m_baseline m_alt_routed_v2 m_alt_two_stage m_lgbm_nodep m_lgbm_main m_xgb_nodep m_cat_nodep

m_baseline:
	$(PY) scripts/run_baseline.py
m_alt_two_stage:
	$(PY) -m src.models.alt.run_cv alt_two_stage two_stage
m_alt_routed_v2:
	$(PY) -m src.models.alt.run_cv alt_routed_v2 routed

# Agent 03 final GBM commands (seed lists fixed in code; TUNED_FILE = best_lgbm_tsh.json for the tsh features)
m_lgbm_nodep:
	SEEDS=5 TUNED=1 TUNED_FILE=src/models/gbm/best_lgbm_tsh.json DEP=0 $(PY) -m src.models.gbm.run_cv lgbm_nodep lgbm 'tuned Optuna TT'
m_lgbm_main:
	SEEDS=5 TUNED=1 TUNED_FILE=src/models/gbm/best_lgbm_tsh.json DEP=1 $(PY) -m src.models.gbm.run_cv lgbm_main lgbm 'tuned Optuna TT'
m_xgb_nodep:
	SEEDS=3 TUNED=1 DEP=0 $(PY) -m src.models.gbm.run_cv xgb_nodep xgb 'tuned Optuna TT'
m_cat_nodep:
	SEEDS=5 TUNED=1 DEP=0 $(PY) -m src.models.gbm.run_cv cat_nodep cat 'tuned Optuna TT'
# 05: blend config src/ensemble/final_config.json names the models it needs; keep it in sync with MODEL_TARGETS
BLEND_CMD = $(PY) -m src.ensemble.final --out $(SUB)
