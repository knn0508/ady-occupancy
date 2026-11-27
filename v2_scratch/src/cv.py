"""Forward-chaining validation. At origin O every fit/feature uses only rows with trip_date <= O.

- Legacy-comparable folds A/B/C (same origins as the old repo; A = test season, counts double).
- Rolling weekly Feb-2026 splits for the Ganja-Qabala trains 27/28 (no history in A/B/C).
"""
import pandas as pd

from .metric import wrmse

FOLDS = {
    "A": dict(origin="2025-02-28", start="2025-03-01", end="2025-06-30", weight=2.0),
    "B": dict(origin="2025-06-30", start="2025-07-01", end="2025-10-31", weight=1.0),
    "C": dict(origin="2025-10-31", start="2025-11-01", end="2026-02-28", weight=1.0),
}
FINAL_ORIGIN = "2026-02-28"
PUBLIC_DAYS = 46

ROLLING_27_28 = [
    dict(name="W1", origin="2026-01-31", start="2026-02-01", end="2026-02-07"),
    dict(name="W2", origin="2026-02-07", start="2026-02-08", end="2026-02-14"),
    dict(name="W3", origin="2026-02-14", start="2026-02-15", end="2026-02-21"),
    dict(name="W4", origin="2026-02-21", start="2026-02-22", end="2026-02-28"),
]


def split(df, fold):
    f = FOLDS[fold]
    d = pd.to_datetime(df["trip_date"])
    return df[d <= pd.Timestamp(f["origin"])], df[(d >= f["start"]) & (d <= f["end"])]


def rolling_27_28(df):
    d = pd.to_datetime(df["trip_date"])
    for sp in ROLLING_27_28:
        tr = df[d <= pd.Timestamp(sp["origin"])]
        va = df[(d >= sp["start"]) & (d <= sp["end"]) & df["train_n"].isin((27, 28))]
        yield sp["name"], sp["origin"], tr, va


def horizon_scores(df, pred, origin):
    """wRMSE all / near (<=46 d, ~public LB) / far (>46 d, ~private LB)."""
    h = (pd.to_datetime(df["trip_date"]) - pd.Timestamp(origin)).dt.days.to_numpy()
    y, n = df["occupancy"].to_numpy(), df["n_segments"].to_numpy()
    p = pd.Series(pred).to_numpy()
    out = {"all": wrmse(y, p, n)}
    for name, m in (("near", h <= PUBLIC_DAYS), ("far", h > PUBLIC_DAYS)):
        if m.any():
            out[name] = wrmse(y[m], p[m], n[m])
    return out


def summary(scores):
    """Fold-weighted mean of `all` scores (A counts double)."""
    num = sum(FOLDS[k]["weight"] * v for k, v in scores.items())
    return num / sum(FOLDS[k]["weight"] for k in scores)
