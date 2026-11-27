"""Error analysis + public/private stability simulation of the final blend (aggregates only).
Usage: python -m src.ensemble.analysis > reports/error_analysis.md"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.cv import FOLDS, TEST_TRAINS, fold_scores_tt, horizon_days, summary
from src.common.metric import wrmse
from src.ensemble.blend import ROOT, load

cfg = json.loads((Path(__file__).parent / "final_config.json").read_text())
names = cfg["base_models"] + [cfg["alt_model"]]
d = load(names)
d = d[d.train_n.isin(TEST_TRAINS)].copy()
w = d.train_n.map(lambda t: cfg["w_alt_by_train"].get(str(t), cfg["w_alt_default"]))
d["pred"] = np.maximum((1 - w) * d[cfg["base_models"]].mean(axis=1) + w * d[cfg["alt_model"]], 0)
d["we"] = pd.to_datetime(d.trip_date).dt.dayofweek >= 5
d["h"] = 0
for k in FOLDS:
    m = d.fold == k
    d.loc[m, "h"] = horizon_days(d[m], FOLDS[k]["origin"]).to_numpy()
d["grp"] = d.train_n.map(lambda t: "27/28" if t in (27, 28) else "709/710" if t in (709, 710) else "731-734")
f = lambda x: round(wrmse(x.occupancy, x.pred, x.n_segments), 4)
r = {k: fold_scores_tt(d[d.fold == k], d.loc[d.fold == k, "pred"], k) for k in FOLDS}
print("# Error analysis (final blend, test trains, OOF)\n")
print("Fold wRMSE:", {k: {m: round(v, 4) for m, v in s.items()} for k, s in r.items()}, "summary", round(summary(r), 4))
print("\n27/28 in fold C are cold-start (no history before 2026-01-12): not representative of test.\n")
for title, key in [("train group", "grp"), ("weekend", "we")]:
    print(f"\n## wRMSE by {title} x fold\n\n| {title} | A | B | C |\n|---|---|---|---|")
    for g, x in d.groupby(key):
        print(f"| {g} | " + " | ".join(str(f(x[x.fold == k])) if (x.fold == k).any() else "-" for k in FOLDS) + " |")
print("\n## wRMSE by train_n x fold\n\n| train | A | B | C |\n|---|---|---|---|")
for g, x in d.groupby("train_n"):
    print(f"| {g} | " + " | ".join(str(f(x[x.fold == k])) if (x.fold == k).any() else "-" for k in FOLDS) + " |")
print("\n## Bias (mean pred - mean occ) by group x fold\n")
for g, x in d.groupby("grp"):
    print(g, {k: round(float((x[x.fold == k].pred - x[x.fold == k].occupancy).mean()), 3) for k in FOLDS if (x.fold == k).any()})

# stability: bootstrap trip dates; near (<=46d) vs far (>46d) wRMSE spread, fold A and C
rng = np.random.default_rng(0)
print("\n## Public/private stability (bootstrap over days, 500 draws, seed 0)\n")
print("| fold | near mean/sd | far mean/sd | P(near<far) |\n|---|---|---|---|")
for k in FOLDS:
    x = d[d.fold == k]
    days = x.trip_date.unique()
    by = {t: g for t, g in x.groupby("trip_date")}
    nr, fr = [], []
    for _ in range(500):
        s = pd.concat([by[t] for t in rng.choice(days, len(days))])
        nr.append(wrmse(s[s.h <= 46].occupancy, s[s.h <= 46].pred, s[s.h <= 46].n_segments))
        fr.append(wrmse(s[s.h > 46].occupancy, s[s.h > 46].pred, s[s.h > 46].n_segments))
    nr, fr = np.array(nr), np.array(fr)
    print(f"| {k} | {nr.mean():.4f}/{nr.std():.4f} | {fr.mean():.4f}/{fr.std():.4f} | {(nr < fr).mean():.2f} |")
