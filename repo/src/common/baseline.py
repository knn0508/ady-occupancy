"""Trivial baseline: historical mean occupancy per train_n x segment_order x day-of-week.

Uses only rows with trip_date <= origin. Fallbacks: (train_n, segment_order) -> global mean.
"""
import pandas as pd

KEYS = ["train_n", "segment_order", "dow"]
FALLBACK = ["train_n", "segment_order"]


def _prep(df):
    d = df.copy()
    d["dow"] = pd.to_datetime(d["trip_date"]).dt.day_of_week
    return d


def fit(train_df, origin):
    tr = _prep(train_df[pd.to_datetime(train_df["trip_date"]) <= pd.Timestamp(origin)])
    tr["w"] = 1.0 / tr["n_segments"]
    tr["wy"] = tr["w"] * tr["occupancy"]

    def wmean(keys):
        g = tr.groupby(keys)[["wy", "w"]].sum()
        return (g["wy"] / g["w"]).rename("p").reset_index()

    return dict(main=wmean(KEYS), fb=wmean(FALLBACK), glob=tr["wy"].sum() / tr["w"].sum())


def predict(model, df):
    d = _prep(df)[["train_n", "segment_order", "dow"]].copy()
    d["idx"] = range(len(d))
    m = d.merge(model["main"], on=KEYS, how="left").merge(
        model["fb"].rename(columns={"p": "p2"}), on=FALLBACK, how="left")
    p = m.sort_values("idx")["p"].fillna(m.sort_values("idx")["p2"]).fillna(model["glob"])
    return p.clip(lower=0).to_numpy()
