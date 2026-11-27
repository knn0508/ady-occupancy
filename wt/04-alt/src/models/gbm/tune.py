"""Optuna tuning for LightGBM, time-boxed, seeded; objective = test-trains-only CV summary (A double). No LB use.
Usage: python -m src.models.gbm.tune [minutes]"""
import sys, os, json
import optuna, pandas as pd
from src.common import cv
from src.models.gbm import lgbm

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 20
out = sys.argv[2] if len(sys.argv) > 2 else "src/models/gbm/best_lgbm.json"
lgbm.DEP = os.environ.get("DEP", "1") == "1"
df = pd.read_csv("data/raw/train.csv")
base = dict(lgbm.PARAMS)


def objective(trial):
    lgbm.PARAMS.update(base, learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        num_leaves=trial.suggest_int("num_leaves", 8, 96, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        lambda_l2=trial.suggest_float("lambda_l2", 0.1, 50, log=True),
        n_estimators=trial.suggest_int("n_estimators", 200, 1200, step=100))
    sc = {}
    for k, f in cv.FOLDS.items():
        tr, va = cv.split(df, k)
        sc[k] = cv.fold_scores_tt(va, lgbm.LGBMModel().fit(tr, f["origin"]).predict(va), k)
    return cv.summary(sc)


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, timeout=minutes * 60)
print(study.best_value, json.dumps(study.best_params))
json.dump(study.best_params, open(out, "w"), indent=1)
