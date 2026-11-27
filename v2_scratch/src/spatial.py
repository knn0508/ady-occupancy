"""Spatial invariants learned from history only.

Zero-stop pass-through segments (no boarding/alighting between them) carry exactly the same passengers,
e.g. 731: Ucar-Kurdemir == Kurdemir-Bilecari, 709/710 zone 2 = three identical segments. Groups are found
from training rows (mean |difference| < 1e-4 over >= 30 trips) and predictions are set to the group mean.
"""
import numpy as np
import pandas as pd


def learn_tied_groups(train_df, min_trips=30, tol=1e-4):
    groups = []
    for tn, g in train_df.groupby("train_n"):
        piv = g.pivot_table(index="trip_date", columns="seg_key", values="occupancy")
        cols = list(piv.columns)
        parent = {c: c for c in cols}

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                both = piv[[cols[i], cols[j]]].dropna()
                if len(both) >= min_trips and float((both.iloc[:, 0] - both.iloc[:, 1]).abs().mean()) < tol:
                    a, b = find(cols[i]), find(cols[j])
                    if a != b:
                        parent[b] = a
        comps = {}
        for c in cols:
            comps.setdefault(find(c), []).append(int(c))
        for members in comps.values():
            if len(members) > 1:
                groups.append((int(tn), tuple(sorted(members))))
    return groups


def apply_tied_groups(df, pred, groups):
    pred = np.asarray(pred, dtype=float).copy()
    if not groups or len(df) == 0:
        return pred
    tn = df["train_n"].to_numpy()
    sk = df["seg_key"].to_numpy()
    td = pd.to_datetime(df["trip_date"]).to_numpy()
    for train, members in groups:
        m = (tn == train) & np.isin(sk, members)
        if m.sum() < 2:
            continue
        pred[m] = pd.Series(pred[m]).groupby(td[m]).transform("mean").to_numpy()
    return pred


class LegShapeModel:
    """Hierarchical recency-weighted segment shape r = occupancy / leg_level + zero-stop tying.

    k_s1=0.05 prevents low-occupancy terminal segments (e.g. Gazakh 303<->304 ~0.048) from being
    pulled upward toward 1.0, while k_s2/k_s3 stabilize off-day and day-of-week shape variations.
    """
    def __init__(self, half_life=240.0, k_s1=0.05, k_s2=2.0, k_s3=3.0):
        self.half_life = half_life
        self.k_s1 = k_s1
        self.k_s2 = k_s2
        self.k_s3 = k_s3

    def fit(self, df, origin, level_col="leg_level", cal_df=None):
        o = pd.Timestamp(origin)
        d = df[df["trip_date"] <= o].copy()
        if cal_df is not None and "is_offday" not in d.columns:
            c = cal_df.reindex(d["trip_date"])
            d["is_offday"] = c["is_offday"].to_numpy()
            d["dow"] = c["dow"].to_numpy()
        ok = d[level_col] > 0.02
        s = d[ok].copy()
        s["r"] = s["occupancy"] / s[level_col]
        s["w"] = 0.5 ** ((o - s["trip_date"]).dt.days.to_numpy(dtype=float) / self.half_life)
        s["wr"] = s["w"] * s["r"]
        self.s1 = s.groupby(["train_n", "seg_key"])[["w", "wr"]].sum()
        self.s2 = s.groupby(["train_n", "seg_key", "is_offday"])[["w", "wr"]].sum()
        self.s3 = s.groupby(["train_n", "seg_key", "dow"])[["w", "wr"]].sum()
        self.tied = learn_tied_groups(d)
        return self

    def reconstruct(self, df, leg_level_pred, cal_df=None):
        d = df.copy()
        if cal_df is not None and "is_offday" not in d.columns:
            c = cal_df.reindex(d["trip_date"])
            d["is_offday"] = c["is_offday"].to_numpy()
            d["dow"] = c["dow"].to_numpy()
        a = d[["train_n", "seg_key"]].merge(self.s1, how="left", left_on=["train_n", "seg_key"], right_index=True)
        s1 = ((a["wr"].fillna(0.0) + self.k_s1 * 1.0) / (a["w"].fillna(0.0) + self.k_s1)).to_numpy()
        b = d[["train_n", "seg_key", "is_offday"]].merge(
            self.s2, how="left", left_on=["train_n", "seg_key", "is_offday"], right_index=True
        )
        s2 = ((b["wr"].fillna(0.0) + self.k_s2 * s1) / (b["w"].fillna(0.0) + self.k_s2)).to_numpy()
        c = d[["train_n", "seg_key", "dow"]].merge(
            self.s3, how="left", left_on=["train_n", "seg_key", "dow"], right_index=True
        )
        s3 = ((c["wr"].fillna(0.0) + self.k_s3 * s2) / (c["w"].fillna(0.0) + self.k_s3)).to_numpy()
        pred = np.maximum(np.asarray(leg_level_pred, dtype=float) * s3, 0.0)
        return apply_tied_groups(d, pred, self.tied)
