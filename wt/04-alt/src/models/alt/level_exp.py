"""Experiment: trip-level level model from calendar features for given trains vs current alt level. Aggregates only."""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from src.common import cv
from src.common.metric import wrmse
import src.models.alt.routed as m

trains = json.loads(sys.argv[1]); alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
tr = pd.read_csv("data/raw/train.csv")
cal = pd.read_parquet("data/processed/calendar.parquet"); cal["trip_date"] = cal["date"].astype(str).str[:10]
CF = ["is_holiday", "is_school_break", "is_bridge", "offblock_len", "offblock_pos", "is_novruz", "is_eid_fitr", "is_eid_adha", "is_ramadan", "is_summer_break", "is_weekend"]

def feats(t):
    x = t.merge(cal[["trip_date", "dow", "doy"] + CF], on="trip_date", how="left")
    X = pd.DataFrame(index=x.index)
    for c in CF: X[c] = x[c].fillna(0).astype(float)
    X["offblock_len"] = X["offblock_len"].clip(upper=6) / 6; X["offblock_pos"] = X["offblock_pos"].clip(upper=6) / 6
    for k in range(7): X[f"dow{k}"] = (x["dow"] == k).astype(float)
    for h in (1, 2): X[f"s{h}"] = np.sin(2 * np.pi * h * x["doy"] / 365); X[f"c{h}"] = np.cos(2 * np.pi * h * x["doy"] / 365)
    X["reg"] = ((x.train_n.isin([709, 710])) & (x.trip_date >= "2025-04-01") & (x.trip_date <= "2025-11-30")).astype(float)
    for n in trains: X[f"t{n}"] = (x.train_n == n).astype(float)
    return X

for f in cv.FOLDS:
    a, v = cv.split(tr, f); o = pd.Timestamp(cv.FOLDS[f]["origin"])
    v = v[v.train_n.isin(trains)].copy(); a = a[a.train_n.isin(trains)]
    if v.empty or a.empty: continue
    m.fit(cv.split(tr, f)[0], cv.FOLDS[f]["origin"]); v["p"] = m.predict(v)
    ta = a.groupby(["train_n", "trip_date"], as_index=False).occupancy.mean()
    ta = ta[ta.trip_date >= "2024-06-14"]
    w = 0.5 ** ((o - pd.to_datetime(ta.trip_date)).dt.days / 400.0)
    r = Ridge(alpha=alpha).fit(feats(ta), ta.occupancy, sample_weight=w)
    tv = v.groupby(["train_n", "trip_date"], as_index=False).agg(pm=("p", "mean"))
    tv["rm"] = np.clip(r.predict(feats(tv)), 0, None)
    v = v.merge(tv[["train_n", "trip_date", "rm", "pm"]], on=["train_n", "trip_date"])
    v["p_r"] = v.p * v.rm / v.pm.clip(lower=1e-6)
    out = {"cur": wrmse(v.occupancy, v.p, v.n_segments), "ridge": wrmse(v.occupancy, v.p_r, v.n_segments)}
    for wt in (.3, .5, .7): out[f"mix{wt}"] = wrmse(v.occupancy, wt * v.p_r + (1 - wt) * v.p, v.n_segments)
    print(f, len(v), {k: round(x, 4) for k, x in out.items()})
