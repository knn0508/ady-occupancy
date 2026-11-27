# Agent 00 owns this file.
#   make all  = raw data -> calendar/interim -> models (OOF + test preds) -> blend -> submission -> validate
# Every stage is a script runnable from raw CSV; seeds/threads fixed here.
PY ?= python
SUB ?= artifacts/submissions/submission.csv
export OMP_NUM_THREADS ?= 2
export PYTHONHASHSEED = 0
export PYTHONWARNINGS = ignore

.PHONY: test validate all data models blend submit seedcheck
test:
	$(PY) -m pytest -q

validate:
	$(PY) scripts/validate_submission.py --test data/raw/test.csv --sub $(SUB)

all: data models blend submit validate

# 1. external calendar (pinned holidays/convertdate) + typed interim parquet
data:
	$(PY) -m src.data.calendar
	$(PY) -m src.data.load

# 2. each model: CV -> artifacts/oof/<name>.parquet, final fit -> artifacts/test/<name>.parquet, registry row.
#    The list of final models lives in configs/models.mk (owner: Agent 00, content agreed with 03/04/05).
include configs/models.mk
models: $(MODEL_TARGETS)

# 3. blend + final submission (Agent 05 entry point, see configs/models.mk BLEND_CMD)
blend:
	$(BLEND_CMD)

submit:
	@test -f $(SUB) || { echo "missing $(SUB): BLEND_CMD must write it"; exit 1; }

# Reproducibility: rerun all and compare with the previous submission (must be within 0.002 of private score)
seedcheck:
	cp $(SUB) $(SUB).prev && $(MAKE) all && $(PY) scripts/compare_submissions.py $(SUB).prev $(SUB)
