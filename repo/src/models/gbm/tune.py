"""Optuna tuning (lgbm | xgb | cat), time-boxed, seeded; objective = test-trains-only CV summary
(A double), single fixed model seed. No LB use.
Usage: KIND=cat DEP=0 python -m src.models.gbm.tune <minutes> <out.json>"""
import sys, os, json
import optuna, pandas as pd
from src.common import cv
from src.models.gbm import lgbm, xgb, cat

kind = os.environ.get("KIND", "lgbm")
minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 20
out = sys.argv[2] if len(sys.argv) > 2 else f"src/models/gbm/best_{kind}.json"
lgbm.DEP = os.environ.get("DEP", "1") == "1"
mod, Model = {"lgbm": (lgbm, lgbm.LGBMModel), "xgb": (xgb, xgb.XGBModel), "cat": (cat, cat.CatModel)}[kind]
df = pd.read_csv("data/raw/train.csv")
base = dict(mod.PARAMS)


def space(t):
    if kind == "lgbm":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.08, log=True),
                    num_leaves=t.suggest_int("num_leaves", 8, 96, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 10, 200, log=True),
                    feature_fraction=t.suggest_float("feature_fraction", 0.4, 1.0),
                    bagging_fraction=t.suggest_float("bagging_fraction", 0.5, 1.0),
                    lambda_l2=t.suggest_float("lambda_l2", 0.1, 50, log=True),
                    n_estimators=t.suggest_int("n_estimators", 200, 1200, step=100))
    if kind == "xgb":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    max_depth=t.suggest_int("max_depth", 3, 8),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 60, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 0.5, 50, log=True),
                    n_estimators=t.suggest_int("n_estimators", 200, 1200, step=100))
    return dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                depth=t.suggest_int("depth", 4, 8),
                l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 40, log=True),
                rsm=t.suggest_float("rsm", 0.4, 1.0),
                bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 3.0),
                iterations=t.suggest_int("iterations", 300, 1200, step=100))


def objective(trial):
    mod.PARAMS.update(base, **space(trial))
    sc = {}
    for k, f in cv.FOLDS.items():
        tr, va = cv.split(df, k)
        sc[k] = cv.fold_scores_tt(va, Model().fit(tr, f["origin"]).predict(va), k)
    return cv.summary(sc)


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, timeout=minutes * 60)
print(study.best_value, json.dumps(study.best_params))
json.dump(study.best_params, open(out, "w"), indent=1)
