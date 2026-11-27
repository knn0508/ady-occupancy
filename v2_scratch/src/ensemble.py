"""Per-corridor Leave-One-Fold-Out (LOFO) convex ensembling and submission builder.

Optimizes non-negative simplex weights (sum=1, w>=0) with small L2 shrinkage toward uniform
directly on fold-weighted wRMSE, separately for each corridor:
- c731 (731-734): Folds A (2x), B (1x), C (1x)
- c709 (709/710): Folds A (2x), B (1x), C (1x)
- c27  (27/28):   Rolling Feb-2026 W1..W4 (1x each)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .cv import FINAL_ORIGIN
from .metric import wrmse
from .spatial import apply_tied_groups, learn_tied_groups


def fit_convex_folds(fold_data, model_names, fold_weights=None, l2=0.001):
    """Find simplex weights minimizing fold-weighted wRMSE + l2 * ||w - 1/M||^2.

    fold_data: dict {fold_name: (y_true, X_mat, n_segments)}
    """
    m = len(model_names)
    if m == 1:
        return np.array([1.0], dtype=float)
    fnames = list(fold_data.keys())
    fw = np.array([fold_weights.get(f, 1.0) if fold_weights else 1.0 for f in fnames], dtype=float)
    fw = fw / fw.sum()
    u = np.full(m, 1.0 / m, dtype=float)

    def obj(alpha):
        loss = 0.0
        for wi, fn in zip(fw, fnames):
            y, X, n = fold_data[fn]
            loss += wi * wrmse(y, X @ alpha, n)
        return float(loss + l2 * np.sum((alpha - u) ** 2))

    res = minimize(
        obj,
        x0=u.copy(),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda a: np.sum(a) - 1.0}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.maximum(res.x, 0.0)
    s = float(w.sum())
    return w / s if s > 0 else u


def lofo_corridor_blend(fold_dfs, model_names, fold_weights=None, l2=0.001):
    """Run Leave-One-Fold-Out convex blending and fit full-fold weights for test.

    fold_dfs: dict {fold_name: DataFrame with columns ['occupancy', 'n_segments', *model_names]}
    Returns (final_weights_dict, lofo_weights_dict, oof_blended_dict).
    """
    fold_data = {
        fn: (
            df["occupancy"].to_numpy(dtype=float),
            df[model_names].to_numpy(dtype=float),
            df["n_segments"].to_numpy(dtype=float),
        )
        for fn, df in fold_dfs.items()
        if len(df) > 0
    }
    fnames = list(fold_data.keys())
    lofo_weights = {}
    oof_blended = {}
    for held in fnames:
        train_folds = {f: fold_data[f] for f in fnames if f != held}
        if train_folds:
            w = fit_convex_folds(train_folds, model_names, fold_weights=fold_weights, l2=l2)
        else:
            w = np.full(len(model_names), 1.0 / len(model_names), dtype=float)
        lofo_weights[held] = {nm: float(val) for nm, val in zip(model_names, w)}
        _, Xh, _ = fold_data[held]
        oof_blended[held] = np.maximum(Xh @ w, 0.0)

    w_final = fit_convex_folds(fold_data, model_names, fold_weights=fold_weights, l2=l2)
    final_weights = {nm: float(val) for nm, val in zip(model_names, w_final)}
    return final_weights, lofo_weights, oof_blended


def save_ensemble_config(weights_by_corridor, lofo_by_corridor, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "final_weights": weights_by_corridor,
        "lofo_weights": lofo_by_corridor,
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_submission(train_df, test_df, sample_df, test_preds_by_corridor, weights_by_corridor, out_path):
    """Blend per-corridor test predictions, enforce global zero-stop tying, clip >= 0, and save."""
    pred = np.full(len(test_df), np.nan, dtype=float)
    corridor_trains = {
        "c731": (731, 732, 733, 734),
        "c709": (709, 710),
        "c27": (27, 28),
    }
    for cname, trains in corridor_trains.items():
        mask = test_df["train_n"].isin(trains).to_numpy()
        if not mask.any():
            continue
        p_df = test_preds_by_corridor[cname]
        w_map = weights_by_corridor[cname]
        blended = np.zeros(len(p_df), dtype=float)
        for nm, w in w_map.items():
            blended += float(w) * p_df[nm].to_numpy(dtype=float)
        pred[mask] = blended

    if np.isnan(pred).any():
        raise ValueError(f"NaN predictions found on {int(np.isnan(pred).sum())} test rows.")

    # Enforce exact zero-stop pass-through equality learned strictly from train <= FINAL_ORIGIN
    tr_hist = train_df[train_df["trip_date"] <= pd.Timestamp(FINAL_ORIGIN)]
    tied = learn_tied_groups(tr_hist)
    pred = apply_tied_groups(test_df, pred, tied)
    pred = np.maximum(pred, 0.0)

    pred_map = pd.DataFrame({"id": test_df["id"].to_numpy(), "occupancy": pred})
    sub = sample_df[["id"]].merge(pred_map, on="id", how="left")
    if len(sub) != len(sample_df):
        raise ValueError(f"Submission row count mismatch: {len(sub)} vs {len(sample_df)}")
    if not (sub["id"].to_numpy() == sample_df["id"].to_numpy()).all():
        raise ValueError("Submission ID ordering does not match sample_submission.csv")
    if not np.isfinite(sub["occupancy"].to_numpy()).all():
        raise ValueError("Non-finite values in submission")
    if (sub["occupancy"].to_numpy() < 0.0).any():
        raise ValueError("Negative values in submission")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    return sub
