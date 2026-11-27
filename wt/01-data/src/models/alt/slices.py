"""Per-slice wRMSE of alt vs GBM OOFs. Prints aggregates only. usage: python -m src.models.alt.slices alt gbm"""
import sys
import numpy as np, pandas as pd
from src.common import cv
from src.common.metric import wrmse

a_name, g_name = sys.argv[1], sys.argv[2]
tr = pd.read_csv("data/raw/train.csv")
cal = pd.read_parquet("data/processed/calendar.parquet")
cal["trip_date"] = cal["date"].astype(str).str[:10]
d = tr.merge(cal[["trip_date", "is_offday", "is_holiday", "is_summer_break"]], on="trip_date", how="left")
for n in (a_name, g_name):
    d = d.merge(pd.read_parquet(f"artifacts/oof/{n}.parquet").rename(columns={"pred": n}).drop(columns="fold"), on="id")
d["fold"] = d["id"].map(pd.read_parquet(f"artifacts/oof/{a_name}.parquet").set_index("id")["fold"])
d["blend"] = 0.5 * d[a_name] + 0.5 * d[g_name]
d["h"] = 0
for f, g in d.groupby("fold"):
    d.loc[g.index, "h"] = cv.horizon_days(g, cv.FOLDS[f]["origin"])
d["far"] = np.where(d["h"] > 46, "far", "near")
d["pos"] = pd.cut(d["segment_order"] / d["n_segments"], [0, .34, .67, 1.0], labels=["first", "mid", "last"])
d["daytype"] = np.where(d["is_holiday"].fillna(False).astype(bool), "holiday", np.where(d["is_offday"].fillna(False).astype(bool), "offday", "normal"))

def sc(g):
    return pd.Series({m: wrmse(g.occupancy, g[m], g.n_segments) for m in (a_name, g_name, "blend")} | {"n": len(g)})

for col in ["fold", "far", "daytype", "pos", "train_n", "direction"]:
    print(f"\n== by {col}")
    r = d.groupby(col, observed=True).apply(sc, include_groups=False)
    r["alt-gbm"] = r[a_name] - r[g_name]
    print(r.round(4).to_string())
print("\n== overall", sc(d).round(4).to_dict())
for w in (0.2, 0.3, 0.5):
    p = w * d[a_name] + (1 - w) * d[g_name]
    s = {f: wrmse(g.occupancy, p[g.index], g.n_segments) for f, g in d.groupby("fold")}
    print("blend w_alt", w, {k: round(v, 4) for k, v in s.items()}, "summary", round(cv.summary({k: {"all": v} for k, v in s.items()}), 5))
