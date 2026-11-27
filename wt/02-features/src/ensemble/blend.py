"""Blend OOF predictions with NNLS (weight = 1/n_segments). Fold-safe check: weights for fold k
are fitted on the other folds only, then scored on k. Usage: python -m src.ensemble.blend [names...]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.common.cv import FOLDS, TEST_TRAINS, fold_scores, fold_scores_tt, summary

ROOT = Path(__file__).resolve().parents[2]


def load(names):
    lab = pd.read_csv(ROOT / "data/raw/train.csv",
                      usecols=["id", "train_n", "trip_date", "n_segments", "occupancy"])
    df = None
    for n in names:
        o = pd.read_parquet(ROOT / f"artifacts/oof/{n}.parquet").rename(columns={"pred": n})
        df = o if df is None else df.merge(o[["id", n]], on="id")
    return df.merge(lab, on="id")


def fit_weights(d, names):
    sw = np.sqrt(1.0 / d["n_segments"].to_numpy())
    X = d[names].to_numpy() * sw[:, None]
    w, _ = nnls(X, d["occupancy"].to_numpy() * sw)
    return w


def cv_blend(names):
    d = load(names)
    res, preds = {}, []
    for k in FOLDS:
        tr, va = d[d.fold != k], d[d.fold == k]
        w = fit_weights(tr[tr.train_n.isin(TEST_TRAINS)], names)  # fit on test-trains only
        p = np.maximum(va[names].to_numpy() @ w, 0)
        res[k] = fold_scores_tt(va, p, k)  # selection metric: test-trains-only CV
        res[k]["all_trains"] = fold_scores(va, p, k)["all"]
        preds.append(pd.DataFrame({"id": va["id"], "fold": k, "pred": p}))
    return res, pd.concat(preds), fit_weights(d[d.train_n.isin(TEST_TRAINS)], names)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in (ROOT / "artifacts/oof").glob("*.parquet"))
    d = load(names)
    for n in names:
        print(n, {k: round(fold_scores_tt(d[d.fold == k], d.loc[d.fold == k, n], k)["all"], 4) for k in FOLDS})
    res, _, w = cv_blend(names)
    print("blend", {k: {m: round(v, 4) for m, v in r.items()} for k, r in res.items()})
    print("summary", round(summary(res), 4), "weights", dict(zip(names, w.round(3))))
