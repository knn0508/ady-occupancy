"""Blend-weight study on test-trains CV: w*alt + (1-w)*GBM-mean, global and per train group. Aggregates only."""
import sys
import numpy as np, pandas as pd
from src.common import cv
from src.common.metric import wrmse

alt = sys.argv[1]; gbms = sys.argv[2:]
tr = pd.read_csv("data/raw/train.csv")
d = tr[tr.train_n.isin(cv.TEST_TRAINS)].copy()
o = pd.read_parquet(f"artifacts/oof/{alt}.parquet").set_index("id")
d = d.join(o, on="id", how="inner").rename(columns={"pred": "alt"})
d["gbm"] = np.mean([pd.read_parquet(f"artifacts/oof/{g}.parquet").set_index("id")["pred"].reindex(d.id).to_numpy() for g in gbms], axis=0)
d = d.dropna(subset=["gbm"])
grp = {"731-734": [731, 732, 733, 734], "709/710": [709, 710], "27/28": [27, 28]}
W = np.round(np.arange(0, 1.01, 0.1), 2)

def summ(p, mask=None):
    s = {}
    for f, g in d.groupby("fold"):
        gi = g.index if mask is None else g.index[mask[g.index]]
        s[f] = {"all": wrmse(d.loc[gi, "occupancy"], p[gi], d.loc[gi, "n_segments"])}
    return s, cv.summary(s)

print("ref gbm-mean TT:", {f: round(v["all"], 4) for f, v in summ(d["gbm"])[0].items()}, round(summ(d["gbm"])[1], 5))
print("alt TT:", {f: round(v["all"], 4) for f, v in summ(d["alt"])[0].items()}, round(summ(d["alt"])[1], 5))
print("\nglobal w_alt -> per-fold / summary")
for w in W:
    s, t = summ(w * d["alt"] + (1 - w) * d["gbm"])
    print(w, {f: round(v["all"], 4) for f, v in s.items()}, round(t, 5))
best = {}
for name, tn in grp.items():
    m = d.train_n.isin(tn)
    print(f"\n{name}: per-fold wRMSE by w_alt (group only)")
    res = []
    for w in W:
        p = w * d["alt"] + (1 - w) * d["gbm"]
        s = {}
        for f, g in d[m].groupby("fold"):
            s[f] = {"all": wrmse(g.occupancy, p[g.index], g.n_segments)}
        res.append((cv.summary(s), w, s))
    for t, w, s in res:
        print(w, {f: round(v["all"], 4) for f, v in s.items()}, round(t, 5))
    best[name] = min(res)[1]
print("\nbest per-group w_alt:", best)
w = d.train_n.map({n: best[g] for g, tn in grp.items() for n in tn}).to_numpy()
p = w * d["alt"].to_numpy() + (1 - w) * d["gbm"].to_numpy()
s, t = summ(pd.Series(p, index=d.index))
print("per-group blend TT:", {f: round(v["all"], 4) for f, v in s.items()}, round(t, 5))
