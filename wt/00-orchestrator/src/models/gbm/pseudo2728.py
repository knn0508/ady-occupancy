"""GBM preds for 04's warm-start pseudo-fold (trains 27/28): origin 2026-01-31, predict Feb 2026.
Usage: python -m src.models.gbm.pseudo2728 [lgbm xgb cat]  -> artifacts/oof/pseudo2728_<model>.parquet"""
import sys, os, json
import pandas as pd
from src.common.metric import wrmse
from src.models.gbm import lgbm, xgb, cat

O = "2026-01-31"
lgbm.DEP = os.environ.get("DEP", "1") == "1"
TAG = os.environ.get("TAG", "")   # e.g. TAG=_tuned: load best_<kind>.json params, save pseudo2728_<kind><TAG>.parquet
M = {"lgbm": lgbm.LGBMModel, "xgb": xgb.XGBModel, "cat": cat.CatModel}
tr = pd.read_csv("data/raw/train.csv")
v = tr[(tr.trip_date >= "2026-02-01") & tr.train_n.isin([27, 28])]
a = tr[pd.to_datetime(tr.trip_date) <= O]
print("val rows", len(v))
for k in sys.argv[1:] or ["lgbm"]:
    if os.environ.get("TUNED") == "1":
        {"lgbm": lgbm, "xgb": xgb, "cat": cat}[k].PARAMS.update(json.load(open(os.environ.get("TUNED_FILE", f"src/models/gbm/best_{k}.json"))))
    p = M[k]().fit(a, O).predict(v)
    pd.DataFrame({"id": v["id"].values, "pred": p}).to_parquet(f"artifacts/oof/pseudo2728_{k}{TAG}.parquet", index=False)
    print(k, round(wrmse(v.occupancy, p, v.n_segments), 4))
