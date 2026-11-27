"""Two-Stage Trip-Level LightGBM x Invariant-Core Segment Shape (zero look-ahead, deterministic).

Stage 1: Invariant-core segment shape S_{i,t} = y_{i,t} / L_t + learned zero-stop station tying
         (reused from CorridorTwoStage).
Stage 2: 5-seed LightGBM trained strictly at the TRIP LEVEL (1 row = 1 trip, exact metric weight 1)
         predicting regime-normalized invariant-core trip level L_t, using domain calendar,
         directional holiday-block geometry, Ramadan phase, and adaptive leave-window-out trip profiles.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from .corridor_ts import (
    CorridorTwoStage,
    _core_trip_levels,
    _enrich_trips,
    _seg_key,
    DAILY_START,
    REDUCED_START,
    REDUCED_END,
)

SEEDS = [42, 7, 123, 2024, 99]
PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=20,
    feature_fraction=0.75,
    bagging_fraction=0.80,
    bagging_freq=1,
    lambda_l2=10.0,
    n_estimators=450,
    deterministic=True,
    force_row_wise=True,
    num_threads=2,
    verbose=-1,
)

TRIP_LEVELS = [
    ("t", ["train_n"]),
    ("td", ["train_n", "dow"]),
    ("tm", ["train_n", "month"]),
    ("tr", ["train_n", "day_role"]),
    ("th", ["train_n", "is_holiday", "is_offday"]),
]


def _trip_window_sums(d, hist, keys, win_map, y_col="level_norm"):
    day = lambda x: (x["trip_date"] - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    allk = pd.concat([hist[keys], d[keys]]).drop_duplicates()
    allk["_g"] = np.arange(len(allk))
    hg = hist[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    dg = d[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    B = 100000
    hp = hg.astype(np.int64) * B + day(hist)
    o = np.argsort(hp, kind="stable")
    hp = hp[o]
    y = hist[y_col].to_numpy()[o]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    dp = dg.astype(np.int64) * B + day(d)
    w_arr = d["train_n"].map(win_map).fillna(60).to_numpy().astype(np.int64)
    lo = np.searchsorted(hp, dp - w_arr, "left")
    hi = np.searchsorted(hp, dp + w_arr, "right")
    return cs[hi] - cs[lo], (hi - lo).astype(float)


def _trip_features(q, hist, origin, loo):
    """Build leak-free trip-level features for trip table q using history `hist` (<= origin)."""
    span = hist.groupby("train_n")["trip_date"].agg(lambda s: (s.max() - s.min()).days)
    win_map = np.clip((0.20 * span).round(), 9, 60).astype(int).to_dict()
    gmean = float(hist["level_norm"].mean())
    K = 4.0
    out = {}
    for name, keys in TRIP_LEVELS:
        g = hist.groupby(keys)["level_norm"].agg(["sum", "count"])
        m = q[keys].merge(g, left_on=keys, right_index=True, how="left")
        s = m["sum"].fillna(0.0).to_numpy()
        c = m["count"].fillna(0.0).to_numpy()
        if loo.any():
            s_w, c_w = _trip_window_sums(q, hist, keys, win_map)
            s = s - np.where(loo, s_w, 0.0)
            c = c - np.where(loo, c_w, 0.0)
        out[name + "_s"], out[name + "_c"] = s, c.astype(float)
    f = pd.DataFrame(index=q.index)
    f["t_mean"] = (out["t_s"] + K * gmean) / (out["t_c"] + K)
    f["td_mean"] = (out["td_s"] + K * f["t_mean"]) / (out["td_c"] + K)
    f["tm_mean"] = (out["tm_s"] + K * f["t_mean"]) / (out["tm_c"] + K)
    f["tr_mean"] = (out["tr_s"] + K * f["t_mean"]) / (out["tr_c"] + K)
    f["th_mean"] = (out["th_s"] + K * f["t_mean"]) / (out["th_c"] + K)
    f["t_n"] = out["t_c"]

    # Last year same day & +-7d window (trip level, regime-normalized)
    h_ly = hist[["train_n", "trip_date", "level_norm"]].drop_duplicates(["train_n", "trip_date"])
    ly = q[["train_n"]].copy()
    ly["trip_date"] = q["trip_date"] - pd.Timedelta(days=364)
    f["ly_same_day"] = ly.merge(h_ly, on=["train_n", "trip_date"], how="left")["level_norm"].to_numpy()
    acc = np.zeros(len(q))
    cnt = np.zeros(len(q))
    for off in range(-7, 8):
        qq = q[["train_n"]].copy()
        qq["trip_date"] = q["trip_date"] - pd.Timedelta(days=364 + off)
        v = qq.merge(h_ly, on=["train_n", "trip_date"], how="left")["level_norm"].to_numpy()
        ok = ~np.isnan(v)
        acc[ok] += v[ok]
        cnt[ok] += 1
    f["ly_win_mean"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    # Core YoY ratio & recent 56d level
    w56 = pd.Timedelta(days=56)
    cur = hist[hist["trip_date"] > origin - w56].groupby("train_n")["level_norm"].mean()
    prev = hist[
        (hist["trip_date"] > origin - w56 - pd.Timedelta(days=364))
        & (hist["trip_date"] <= origin - pd.Timedelta(days=364))
    ].groupby("train_n")["level_norm"].mean()
    ratio = (cur / prev).clip(0.5, 2.0)
    f["yoy_ratio"] = q["train_n"].map(ratio).to_numpy()
    f["recent_level"] = q["train_n"].map(cur).to_numpy()
    f["ly_yoy_anchor"] = f["ly_win_mean"] * f["yoy_ratio"].fillna(1.0)

    # Calendar, harmonics, and directional interactions
    f["train_n"] = q["train_n"].to_numpy()
    f["is_leisure"] = q["train_n"].isin([27, 28, 709, 710]).astype(int).to_numpy()
    f["is_outbound"] = q["train_n"].isin([710, 732, 734, 27, 72, 74, 736]).astype(int).to_numpy()
    f["daily_regime"] = (q["trip_date"] >= DAILY_START).astype(int).to_numpy()
    f["is_reduced"] = q["is_reduced"].to_numpy()
    f["is_dual_709_710"] = q["is_dual_709_710"].to_numpy()
    ang = 2.0 * np.pi * q["doy"].to_numpy(dtype=float) / 365.25
    f["sin_doy_1"], f["cos_doy_1"] = np.sin(ang), np.cos(ang)
    f["sin_doy_2"], f["cos_doy_2"] = np.sin(2.0 * ang), np.cos(2.0 * ang)
    f["horizon"] = (q["trip_date"] - origin).dt.days.clip(lower=0).to_numpy()
    for col in [
        "dow", "month", "doy", "is_weekend", "is_holiday", "is_offday",
        "is_novruz", "is_eid_fitr", "is_eid_adha", "is_ramadan", "ramadan_day",
        "is_summer_break", "is_winter_break", "is_school_break", "is_bridge",
        "is_pre_offblock", "is_post_offblock", "offblock_len", "offblock_pos",
        "offblock_rem", "offblock_rel_pos", "is_long_block_start", "is_long_block_end",
        "day_role", "days_to_eid_fitr",
    ]:
        f[col] = q[col].to_numpy()
    is_out = f["is_outbound"].to_numpy()
    f["dir_block_start"] = np.where(is_out == 1, f["is_long_block_start"], -f["is_long_block_start"])
    f["dir_block_end"] = np.where(is_out == 1, -f["is_long_block_end"], f["is_long_block_end"])
    f["dir_rel_block_pos"] = np.where(
        f["offblock_rel_pos"] >= 0,
        np.where(is_out == 1, 1.0 - f["offblock_rel_pos"], f["offblock_rel_pos"]),
        -1.0,
    )
    f["leisure_x_ramadan"] = f["is_leisure"] * f["is_ramadan"]
    return f


class TripLevelGBM:
    def __init__(self, seeds=SEEDS):
        self.seeds = list(seeds)

    def fit(self, train_df, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        df = train_df.copy()
        df["trip_date"] = pd.to_datetime(df["trip_date"])
        df = df[df["trip_date"] <= o].copy()
        # Fit CorridorTwoStage to get invariant-core segment shapes, zero-stop tying, and rho_709
        self.cts = CorridorTwoStage().fit(df, o)
        self.rho_709 = self.cts.rho_709

        trips = _enrich_trips(_core_trip_levels(df))
        trips["level_norm"] = np.where(
            trips["is_reduced"] == 1, trips["level"] / self.rho_709, trips["level"]
        )
        self.hist = trips
        X = _trip_features(trips, trips, o, loo=np.ones(len(trips), dtype=bool))
        X["train_n"] = pd.Categorical(X["train_n"].astype(str))
        self.train_cats = X["train_n"].cat.categories
        self.cols = list(X.columns)
        y = trips["level_norm"].to_numpy(dtype=float)

        self.models = []
        for sd in self.seeds:
            p = {**PARAMS, "random_state": sd}
            m = lgb.LGBMRegressor(**p)
            m.fit(X, y, categorical_feature=["train_n"])
            self.models.append(m)
        return self

    def predict(self, df):
        d = df.copy()
        d["trip_date"] = pd.to_datetime(d["trip_date"])
        d["seg_key"] = _seg_key(d)
        q = _enrich_trips(d[["train_n", "trip_date"]].drop_duplicates().reset_index(drop=True))
        X = _trip_features(q, self.hist, self.origin, loo=np.zeros(len(q), dtype=bool))[self.cols]
        X["train_n"] = pd.Categorical(X["train_n"].astype(str), categories=self.train_cats)
        lvl = sum(m.predict(X) for m in self.models) / len(self.models)
        lvl = np.where(q["is_reduced"].to_numpy() == 1, lvl * self.rho_709, lvl)
        q["lvl"] = np.maximum(lvl, 0.0)

        m = d[["train_n", "trip_date", "seg_key"]].merge(
            q[["train_n", "trip_date", "lvl", "is_offday", "dow"]], on=["train_n", "trip_date"], how="left"
        )
        a = m[["train_n", "seg_key"]].merge(self.cts.s1, how="left", left_on=["train_n", "seg_key"], right_index=True)
        s1 = ((a["wr"].fillna(0.0) + 1.0) / (a["w"].fillna(0.0) + 1.0)).to_numpy()
        b = m[["train_n", "seg_key", "is_offday"]].merge(self.cts.s2, how="left", left_on=["train_n", "seg_key", "is_offday"], right_index=True)
        s2 = ((b["wr"].fillna(0.0) + 3.0 * s1) / (b["w"].fillna(0.0) + 3.0)).to_numpy()
        c = m[["train_n", "seg_key", "dow"]].merge(self.cts.s3, how="left", left_on=["train_n", "seg_key", "dow"], right_index=True)
        s3 = ((c["wr"].fillna(0.0) + 4.0 * s2) / (c["w"].fillna(0.0) + 4.0)).to_numpy()
        pred = np.maximum(m["lvl"].to_numpy() * s3, 0.0)

        if self.cts.tied_pairs:
            tmp = pd.DataFrame({
                "train_n": d["train_n"].to_numpy(),
                "trip_date": d["trip_date"].to_numpy(),
                "seg_key": d["seg_key"].to_numpy(),
                "pred": pred,
            })
            for tn, k1, k2 in self.cts.tied_pairs:
                m1 = (tmp["train_n"] == tn) & (tmp["seg_key"] == k1)
                m2 = (tmp["train_n"] == tn) & (tmp["seg_key"] == k2)
                if m1.any() and m2.any():
                    s1_map = tmp.loc[m1].set_index("trip_date")["pred"]
                    s2_map = tmp.loc[m2].set_index("trip_date")["pred"]
                    avg = 0.5 * (s1_map + s2_map)
                    tmp.loc[m1, "pred"] = tmp.loc[m1, "trip_date"].map(avg).fillna(tmp.loc[m1, "pred"]).to_numpy()
                    tmp.loc[m2, "pred"] = tmp.loc[m2, "trip_date"].map(avg).fillna(tmp.loc[m2, "pred"]).to_numpy()
            pred = tmp["pred"].to_numpy()
        return pred


_M = None


def fit(train_df, origin, **kw):
    global _M
    _M = TripLevelGBM(**kw).fit(train_df, origin)
    return _M


def predict(df):
    return _M.predict(df)
