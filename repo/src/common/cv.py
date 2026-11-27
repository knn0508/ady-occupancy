"""Forward-chaining validation that mimics the real task.

At forecast origin O only data with trip_date <= O may be used for ANY feature or fit; the
validation window is the next ~4 months (the test is 2026-03-01..06-30 after origin 2026-02-28).
Fold A has the same season as the test and gets double weight in the summary score.
"""
import pandas as pd

from .metric import wrmse

FOLDS = {
    "A": dict(origin="2025-02-28", val_start="2025-03-01", val_end="2025-06-30", weight=2.0),
    "B": dict(origin="2025-06-30", val_start="2025-07-01", val_end="2025-10-31", weight=1.0),
    "C": dict(origin="2025-10-31", val_start="2025-11-01", val_end="2026-02-28", weight=1.0),
}
FINAL_ORIGIN = "2026-02-28"   # last training date; used for the final fit + test features
PUBLIC_DAYS = 46              # 2026-03-01..04-15 = public leaderboard horizon


def split(df, fold, date_col="trip_date"):
    """Return (train, val) for a fold. Train = rows with trip_date <= origin."""
    f = FOLDS[fold]
    d = pd.to_datetime(df[date_col])
    train = df[d <= pd.Timestamp(f["origin"])]
    val = df[(d >= pd.Timestamp(f["val_start"])) & (d <= pd.Timestamp(f["val_end"]))]
    return train, val


def horizon_days(df, origin, date_col="trip_date"):
    """Days between the forecast origin and each row's trip_date."""
    return (pd.to_datetime(df[date_col]) - pd.Timestamp(origin)).dt.days


def fold_scores(val, pred, fold, target="occupancy", nseg="n_segments", date_col="trip_date"):
    """wRMSE overall and split by horizon (<=46 days ~ public LB, >46 ~ private LB)."""
    h = horizon_days(val, FOLDS[fold]["origin"], date_col).to_numpy()
    y, p, n = val[target].to_numpy(), pd.Series(pred).to_numpy(), val[nseg].to_numpy()
    out = {"all": wrmse(y, p, n)}
    near, far = h <= PUBLIC_DAYS, h > PUBLIC_DAYS
    if near.any():
        out["near"] = wrmse(y[near], p[near], n[near])
    if far.any():
        out["far"] = wrmse(y[far], p[far], n[far])
    return out


def summary(scores_by_fold):
    """Weighted mean of per-fold `all` scores (fold A counts double)."""
    num = sum(FOLDS[k]["weight"] * v["all"] for k, v in scores_by_fold.items())
    den = sum(FOLDS[k]["weight"] for k in scores_by_fold)
    return num / den


# Trains that exist in the test period (extra trains 71-74, 735, 736 are train-only).
# Used ONLY to choose which validation rows are scored; never as a fit input.
TEST_TRAINS = (27, 28, 709, 710, 731, 732, 733, 734)


def fold_scores_tt(val, pred, fold, **kw):
    """Same as fold_scores but restricted to validation rows of trains present in the test."""
    m = val["train_n"].isin(TEST_TRAINS).to_numpy()
    return fold_scores(val[m], pd.Series(pred).to_numpy()[m], fold, **kw)


# Diagnostic pseudo-fold for the Ganja-Qabala trains 27/28 (~30% of test trips) which have no
# history in A/B/C. Not part of summary(); report it separately. Same no-look-ahead rule.
PSEUDO_27_28 = dict(origin="2026-01-31", val_start="2026-02-01", val_end="2026-02-28", trains=(27, 28))


def split_27_28(df, date_col="trip_date"):
    """(train, val): train = all rows <= origin; val = Feb 2026 rows of trains 27/28."""
    p = PSEUDO_27_28
    d = pd.to_datetime(df[date_col])
    val = df[(d >= p["val_start"]) & (d <= p["val_end"]) & df["train_n"].isin(p["trains"])]
    return df[d <= pd.Timestamp(p["origin"])], val


# Rolling weekly forward-chaining splits for trains 27/28 across Feb 2026
# (captures post-winter-break W1, Valentine's W2, Ramadan onset W3, Ramadan steady W4).
ROLLING_27_28 = [
    dict(name="W1", origin="2026-01-31", val_start="2026-02-01", val_end="2026-02-07"),
    dict(name="W2", origin="2026-02-07", val_start="2026-02-08", val_end="2026-02-14"),
    dict(name="W3", origin="2026-02-14", val_start="2026-02-15", val_end="2026-02-21"),
    dict(name="W4", origin="2026-02-21", val_start="2026-02-22", val_end="2026-02-28"),
]


def split_rolling_27_28(df, date_col="trip_date"):
    """Yield (name, origin, train, val) for each rolling Feb 2026 split on trains 27/28."""
    d = pd.to_datetime(df[date_col])
    for sp in ROLLING_27_28:
        tr = df[d <= pd.Timestamp(sp["origin"])]
        va = df[(d >= sp["val_start"]) & (d <= sp["val_end"]) & df["train_n"].isin((27, 28))]
        yield sp["name"], sp["origin"], tr, va


def group_scores(val, pred, target="occupancy", nseg="n_segments"):
    """wRMSE broken down by corridor group (731-734, 709/710, 27/28)."""
    p = pd.Series(pred, index=val.index).to_numpy()
    out = {}
    for name, tns in [("731-734", (731, 732, 733, 734)), ("709/710", (709, 710)), ("27/28", (27, 28))]:
        m = val["train_n"].isin(tns).to_numpy()
        if m.any():
            out[name] = wrmse(val[target].to_numpy()[m], p[m], val[nseg].to_numpy()[m])
    return out
