"""3-seed stability of the final model: max/mean abs diff of test predictions + CV summary per seed.
Usage: DEP=0 python -m src.models.gbm.seed_check lgbm   (TUNED params loaded from best_<kind>.json)"""
import sys, os, json
import numpy as np, pandas as pd
from src.common import cv
from src.models.gbm import lgbm, xgb, cat

kind = sys.argv[1] if len(sys.argv) > 1 else "lgbm"
mod = {"lgbm": lgbm, "xgb": xgb, "cat": cat}[kind]
Model = {"lgbm": lgbm.LGBMModel, "xgb": xgb.XGBModel, "cat": cat.CatModel}[kind]
mod.PARAMS.update(json.load(open(f"src/models/gbm/best_{kind}.json")))
lgbm.DEP = os.environ.get("DEP", "1") == "1"
key = {"lgbm": "random_state", "xgb": "random_state", "cat": "random_seed"}[kind]
df, test = pd.read_csv("data/raw/train.csv"), pd.read_csv("data/raw/test.csv")
preds, summ = [], []
for seed in (42, 7, 123):
    mod.PARAMS[key] = seed
    sc = {}
    for k, f in cv.FOLDS.items():
        tr, va = cv.split(df, k)
        sc[k] = cv.fold_scores_tt(va, Model().fit(tr, f["origin"]).predict(va), k)
    summ.append(cv.summary(sc))
    preds.append(Model().fit(df, cv.FINAL_ORIGIN).predict(test))
P = np.array(preds)
print("TT summary per seed", [round(x, 4) for x in summ])
print("test pred max abs diff", float(np.abs(P - P.mean(0)).max()), "max pairwise", float(np.ptp(P, axis=0).max()),
      "mean pairwise", float(np.ptp(P, axis=0).mean()))
