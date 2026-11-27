"""Pseudo-fold for the Ganja-Qabala trains 27/28 (warm start): origin 2026-01-31, validate Feb 2026. Aggregates only.
usage: python -m src.models.alt.pseudo_2728 '{"k":3}' '{"half_life":60}' ..."""
import json, sys
import pandas as pd
from src.common.metric import wrmse
import src.models.alt.two_stage as m

tr = pd.read_csv("data/raw/train.csv")
a = tr[pd.to_datetime(tr.trip_date) <= "2026-01-31"]
v = tr[(tr.trip_date >= "2026-02-01") & tr.train_n.isin([27, 28])]
base = dict(hol_mult=False, half_life=150, k_shape=1, regime=True, damp=True, phi=0.95, alpha=0.5)
print("n val rows", len(v), "hist trips/train", a[a.train_n.isin([27, 28])].groupby("train_n").trip_date.nunique().to_dict())
for a_ in sys.argv[1:] or ["{}"]:
    kw = {**base, **json.loads(a_)}
    m.fit(a, "2026-01-31", **kw)
    p = m.predict(v)
    wk = pd.to_datetime(v.trip_date).dt.dayofweek.to_numpy() >= 5
    print(a_, round(wrmse(v.occupancy, p, v.n_segments), 4), "wkend", round(wrmse(v.occupancy[wk], p[wk], v.n_segments[wk]), 4),
          "wkday", round(wrmse(v.occupancy[~wk], p[~wk], v.n_segments[~wk]), 4))
