"""Decompose alt_routed_v2 error on TT rows into trip-level (level) vs segment-shape error. Aggregates only."""
import numpy as np, pandas as pd
from src.common import cv
from src.common.metric import wrmse
import src.models.alt.routed as m

tr = pd.read_csv("data/raw/train.csv")
rows = []
for f in cv.FOLDS:
    a, v = cv.split(tr, f)
    v = v[v.train_n.isin(cv.TEST_TRAINS)].copy()
    m.fit(a, cv.FOLDS[f]["origin"]); v["p"] = m.predict(v)
    g = v.groupby(["train_n", "trip_date"])
    v["ym"] = g.occupancy.transform("mean"); v["pm"] = g.p.transform("mean")
    v["p_orl"] = v.p * (v.ym / v.pm.clip(lower=1e-6))          # oracle level, own shape
    v["p_ors"] = v.pm + 0 * v.p                                 # flat shape at predicted level
    v["p_ors2"] = v.ym                                          # oracle level, flat shape
    for name, mask in [("731-734", v.train_n.between(731, 734)), ("709/710", v.train_n.isin([709, 710])), ("27/28", v.train_n.isin([27, 28]))]:
        x = v[mask]
        if len(x):
            rows.append(dict(fold=f, grp=name, n=len(x), model=wrmse(x.occupancy, x.p, x.n_segments),
                             oracle_level=wrmse(x.occupancy, x.p_orl, x.n_segments),
                             flat_shape_pred_level=wrmse(x.occupancy, x.p_ors, x.n_segments),
                             oracle_level_flat_shape=wrmse(x.occupancy, x.p_ors2, x.n_segments)))
print(pd.DataFrame(rows).round(4).to_string(index=False))
