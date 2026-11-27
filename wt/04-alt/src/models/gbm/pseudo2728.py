"""GBM preds for 04's warm-start pseudo-fold (trains 27/28): origin 2026-01-31, predict Feb 2026.
Usage: python -m src.models.gbm.pseudo2728 [lgbm xgb cat]  -> artifacts/oof/pseudo2728_<model>.parquet"""
import sys
import pandas as pd
from src.common.metric import wrmse
from src.models.gbm import lgbm, xgb, cat

O = "2026-01-31"
M = {"lgbm": lgbm.LGBMModel, "xgb": xgb.XGBModel, "cat": cat.CatModel}
tr = pd.read_csv("data/raw/train.csv")
v = tr[(tr.trip_date >= "2026-02-01") & tr.train_n.isin([27, 28])]
a = tr[pd.to_datetime(tr.trip_date) <= O]
print("val rows", len(v))
for k in sys.argv[1:] or ["lgbm"]:
    p = M[k]().fit(a, O).predict(v)
    pd.DataFrame({"id": v["id"].values, "pred": p}).to_parquet(f"artifacts/oof/pseudo2728_{k}.parquet", index=False)
    print(k, round(wrmse(v.occupancy, p, v.n_segments), 4))
