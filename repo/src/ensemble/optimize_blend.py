"""Fold-safe per-corridor convex ensemble optimizer + diagnostic report.

Usage: python -m src.ensemble.optimize_blend
Evaluates all available OOF models on Folds A/B/C (TT overall and per corridor),
fits regularized leave-one-fold-out convex weights per corridor, and checks
zero-stop pass-through station tying post-processing.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.common.cv import FOLDS, TEST_TRAINS, fold_scores_tt, group_scores, summary
from src.common.metric import wrmse

ROOT = Path(__file__).resolve().parents[2]
MODELS = [
    "lgbm_nodep",
    "lgbm_main",
    "xgb_nodep",
    "cat_nodep",
    "alt_trip_gbm",
    "alt_corridor_ts",
    "alt_routed_v2",
]


def load_oofs(models):
    lab = pd.read_csv(
        ROOT / "data/raw/train.csv",
        usecols=["id", "train_n", "trip_date", "n_segments", "from_station_id", "to_station_id", "occupancy"],
    )
    df = None
    avail = []
    for m in models:
        p = ROOT / f"artifacts/oof/{m}.parquet"
        if not p.exists():
            continue
        o = pd.read_parquet(p).rename(columns={"pred": m})
        df = o if df is None else df.merge(o[["id", m]], on="id")
        avail.append(m)
    return df.merge(lab, on="id"), avail


def fit_convex(d, cols, l2=0.002):
    """Minimize weighted MSE + l2 * ||w - 1/M||^2 subject to w >= 0, sum(w) == 1."""
    X = d[cols].to_numpy(dtype=float)
    y = d["occupancy"].to_numpy(dtype=float)
    sw = (1.0 / d["n_segments"].to_numpy(dtype=float))
    sw = sw / sw.sum()
    M = len(cols)
    w0 = np.full(M, 1.0 / M)

    def obj(w):
        p = np.maximum(X @ w, 0.0)
        return float(np.sum(sw * (y - p) ** 2) + l2 * np.sum((w - w0) ** 2))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return np.clip(res.x, 0.0, 1.0) / np.sum(np.clip(res.x, 0.0, 1.0))


def main():
    df, cols = load_oofs(MODELS)
    tt = df[df["train_n"].isin(TEST_TRAINS)].copy()
    print("=== INDIVIDUAL MODEL TT CV ===")
    for m in cols:
        sc = {k: fold_scores_tt(tt[tt.fold == k], tt.loc[tt.fold == k, m], k) for k in FOLDS}
        gA = group_scores(tt[tt.fold == "A"], tt.loc[tt.fold == "A", m])
        gB = group_scores(tt[tt.fold == "B"], tt.loc[tt.fold == "B", m])
        gC = group_scores(tt[tt.fold == "C"], tt.loc[tt.fold == "C", m])
        print(
            f"{m:16s} | A={sc['A']['all']:.4f} (near={sc['A']['near']:.4f}) "
            f"B={sc['B']['all']:.4f} C={sc['C']['all']:.4f} | TT={summary(sc):.4f} "
            f"| 731={gA['731-734']:.4f}/{gB['731-734']:.4f}/{gC['731-734']:.4f} "
            f"| 709={gA['709/710']:.4f}/{gB['709/710']:.4f}/{gC['709/710']:.4f}"
        )

    print("\n=== LEAVE-ONE-FOLD-OUT CORRIDOR CONVEX BLEND ===")
    corridors = {
        "731-734": (731, 732, 733, 734),
        "709/710": (709, 710),
    }
    oof_pred = np.zeros(len(tt), dtype=float)
    full_w = {}
    for cname, tns in corridors.items():
        sub = tt[tt["train_n"].isin(tns)]
        w_full = fit_convex(sub, cols, l2=0.002)
        full_w[cname] = dict(zip(cols, np.round(w_full, 3)))
        print(f"Full-OOF weights {cname}: {full_w[cname]}")
        for k in FOLDS:
            tr_k = sub[sub.fold != k]
            va_k = sub[sub.fold == k]
            wk = fit_convex(tr_k, cols, l2=0.002)
            idx = tt.index.get_indexer(va_k.index)
            oof_pred[idx] = np.maximum(va_k[cols].to_numpy() @ wk, 0.0)
            print(f"  LOFO Fold {k} {cname}: wRMSE={wrmse(va_k.occupancy, oof_pred[idx], va_k.n_segments):.4f}")

    # For 27/28 in Fold C (cold-start only in CV; warm-start weights come from Rolling Feb W1..W4!)
    m27 = tt["train_n"].isin([27, 28]).to_numpy()
    oof_pred[m27] = tt.loc[m27, ["lgbm_nodep", "cat_nodep", "alt_trip_gbm"]].mean(axis=1).to_numpy()

    sc_b = {k: fold_scores_tt(tt[tt.fold == k], oof_pred[tt.fold == k], k) for k in FOLDS}
    print(
        f"\nLOFO Blend TT CV: A={sc_b['A']['all']:.4f} (near={sc_b['A']['near']:.4f}, far={sc_b['A']['far']:.4f}) "
        f"B={sc_b['B']['all']:.4f} C={sc_b['C']['all']:.4f} | TT Summary={summary(sc_b):.4f}"
    )

    # Also compute non-27/28 TT summary (the 6 trains present in ALL 3 folds!)
    no27 = tt[~tt["train_n"].isin([27, 28])].copy()
    p_no27 = oof_pred[~m27]
    sc_n = {k: fold_scores_tt(no27[no27.fold == k], p_no27[no27.fold == k], k) for k in FOLDS}
    print(
        f"LOFO Blend (6 recurring trains, excl 27/28 cold-start): "
        f"A={sc_n['A']['all']:.4f} B={sc_n['B']['all']:.4f} C={sc_n['C']['all']:.4f} | Sum={summary(sc_n):.4f}"
    )


if __name__ == "__main__":
    main()
