"""Corridor 1 (731-734, Baku-Gence-Qazax daily intercity, 60.5% of test weight).

Exploits the empirically verified Rank-2 Dual-Leg structure meeting at Gence (station 295):
- Trunk Leg: 8 segments (Gence <-> Baki), time-invariant across 2024-2026.
- West Leg: 4 core segments (Agstafa <-> Gence, excluding Gazakh 304), time-invariant across 2024-2026.
All 5 models (Dual-Leg Kernel+Ridge+Analog, Dual-Leg LGBM, Dual-Leg CatBoost, Dual-Leg XGBoost,
plus Amendment-2 Hybrid Segment-Level LGBM anchored on Dual-Leg predictions) strictly use
trip_date <= origin and enforce exact zero-stop pass-through tying.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from ..analog import EventAnalogModel
from ..calendar_az import calendar_indexed
from ..data import TRAINS_731
from ..features_trip import attach_calendar, build_trip_features
from ..spatial import LegShapeModel, apply_tied_groups

DAILY_START = pd.Timestamp("2024-06-14")
SEEDS = [42, 7, 123, 2024, 99]


def _leg_trips(df, is_west):
    """Aggregate invariant leg-level occupancy per (train_n, trip_date)."""
    sub = df[df["train_n"].isin(TRAINS_731) & (df["trip_date"] >= DAILY_START)].copy()
    if is_west:
        sub = sub[(sub["is_west"] == 1) & (sub["is_gazakh"] == 0)]
    else:
        sub = sub[sub["is_west"] == 0]
    g = sub.groupby(["train_n", "trip_date"], as_index=False)["occupancy"].mean().rename(columns={"occupancy": "level"})
    return attach_calendar(g)


def _design_731(t):
    X = {}
    doy = t["doy"].to_numpy(dtype=float)
    is_lb5 = (t["offblock_len"] >= 5).to_numpy(dtype=float)
    pos1 = is_lb5 * (t["offblock_pos"] == 1).to_numpy(dtype=float)
    pos2 = is_lb5 * (t["offblock_pos"] == 2).to_numpy(dtype=float)
    mid5 = is_lb5 * ((t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3)).to_numpy(dtype=float)
    end5 = is_lb5 * (t["offblock_rem"] <= 2).to_numpy(dtype=float)
    # Scale rare event dummies by 2.5 so Ridge(alpha=20) applies effective alpha=3.2 to them instead of 91% shrinkage
    S_RARE = 2.5
    for tn in TRAINS_731:
        m = (t["train_n"] == tn).to_numpy(dtype=float)
        X[f"t{tn}"] = m
        for d in range(7):
            X[f"t{tn}_d{d}"] = m * (t["dow"] == d).to_numpy(dtype=float)
        X[f"t{tn}_pre"] = S_RARE * m * t["is_pre_offblock"].to_numpy(dtype=float)
        X[f"t{tn}_pre_mega"] = S_RARE * m * t["is_pre_megablock"].to_numpy(dtype=float)
        X[f"t{tn}_post"] = S_RARE * m * t["is_post_offblock"].to_numpy(dtype=float)
        X[f"t{tn}_pos1"] = S_RARE * m * pos1
        X[f"t{tn}_pos2"] = S_RARE * m * pos2
        X[f"t{tn}_mid5"] = S_RARE * m * mid5
        X[f"t{tn}_end5"] = S_RARE * m * end5
        X[f"t{tn}_pm12"] = S_RARE * m * t["is_post_mega_wkd12"].to_numpy(dtype=float)
        X[f"t{tn}_uni"] = S_RARE * m * t["is_uni_june_rush"].to_numpy(dtype=float)
        X[f"t{tn}_hol"] = m * t["is_holiday"].to_numpy(dtype=float)
        X[f"t{tn}_nov"] = S_RARE * m * t["is_novruz"].to_numpy(dtype=float)
        X[f"t{tn}_ef"] = S_RARE * m * t["is_eid_fitr"].to_numpy(dtype=float)
        X[f"t{tn}_ea"] = S_RARE * m * t["is_eid_adha"].to_numpy(dtype=float)
        X[f"t{tn}_sum"] = m * t["is_summer_break"].to_numpy(dtype=float)
        X[f"t{tn}_win"] = m * t["is_winter_break"].to_numpy(dtype=float)
        for h in (1, 2):
            ang = 2.0 * np.pi * h * doy / 365.25
            X[f"t{tn}_s{h}"] = m * np.sin(ang)
            X[f"t{tn}_c{h}"] = m * np.cos(ang)
    for ep in range(1, 10):
        X[f"ep_{ep}"] = (t["event_phase"] == ep).to_numpy(dtype=float)
    X["bridge"] = S_RARE * t["is_bridge"].to_numpy(dtype=float)
    return np.column_stack(list(X.values()))


def _fit_ramadan_mult_731(hist):
    """Learn per-(train_n, is_offday) Ramadan multiplier strictly from hist (<= origin).

    Uses pre-origin weekday capacity slack (overflow elasticity: lower-baseline secondary trains
    absorb more of the Ramadan reduction) as the shrinkage prior, refined by empirical Ramadan
    ratios whenever >= 3 Ramadan trips exist in hist (Fold B, C, and Final 2026-02-28).
    """
    mult = {}
    is_ram_clean = (hist["is_deep_ramadan"] == 1) | (hist["is_early_ramadan"] == 1)
    is_nrm_clean = (hist["is_ramadan"] == 0) & (hist["offblock_len"] <= 2)
    wkd_means = {
        int(tn): float(hist[(hist["train_n"] == tn) & (hist["is_offday"] == 0) & is_nrm_clean]["level"].mean())
        for tn in TRAINS_731
    }
    b_max = max(max(wkd_means.values(), default=0.80), 0.10)
    for tn in TRAINS_731:
        b_tn = wkd_means.get(int(tn), b_max)
        slack = max(b_max - b_tn, 0.0) / b_max if np.isfinite(b_tn) else 0.0
        for off in (0, 1):
            slope = 1.15 if off == 0 else 0.65
            prior = float(np.clip(0.98 - slope * slack, 0.76, 0.98))
            g_nrm = hist[(hist["train_n"] == tn) & (hist["is_offday"] == off) & is_nrm_clean]["level"]
            g_ram = hist[(hist["train_n"] == tn) & (hist["is_offday"] == off) & is_ram_clean]["level"]
            if len(g_ram) >= 3 and len(g_nrm) >= 10:
                raw = float(np.clip(g_ram.mean() / max(g_nrm.mean(), 0.05), 0.65, 1.03))
                mult[(int(tn), int(off))] = (len(g_ram) * raw + 4.0 * prior) / (len(g_ram) + 4.0)
            else:
                mult[(int(tn), int(off))] = prior
    return mult


def _apply_ramadan_mult_731(df, arr, mult, inverse=False):
    out = np.asarray(arr, dtype=float).copy()
    is_ram = ((df["is_deep_ramadan"].to_numpy() == 1) | (df["is_early_ramadan"].to_numpy() == 1))
    if not is_ram.any():
        return out
    tns = df["train_n"].to_numpy()
    offs = df["is_offday"].to_numpy()
    factors = np.array([mult.get((int(t), int(o)), 1.0) for t, o in zip(tns, offs)], dtype=float)
    if inverse:
        out[is_ram] = out[is_ram] / np.maximum(factors[is_ram], 0.5)
    else:
        out[is_ram] = out[is_ram] * factors[is_ram]
    return out


def _fit_megablock_d12_mult_731(hist):
    """Learn per-(train_n, offblock_pos in {1,2}) multiplier on >=5d mega-blocks strictly from hist (<= origin).

    On Day 1-2 of >=5d holiday blocks (Novruz, New Year, Eid), outbound trains from Baku (732/734) stay full
    while inbound trains to Baku (731/733) drop sharply (~0.70-0.82x). Tree models with min_child_samples=8
    cannot split on 3-5 historical occurrences per train; this empirical Bayes multiplier captures it cleanly.
    """
    mult = {}
    is_nrm = hist["offblock_len"] <= 2
    for tn in TRAINS_731:
        base = float(hist[(hist["train_n"] == tn) & is_nrm]["level"].mean())
        prior = 0.78 if tn in (731, 733) else 1.00
        for pos in (1, 2):
            g = hist[(hist["train_n"] == tn) & (hist["offblock_len"] >= 5) & (hist["offblock_pos"] == pos)]["level"]
            if len(g) >= 2 and base > 0.05:
                raw = float(np.clip(g.mean() / base, 0.50, 1.10))
                mult[(int(tn), int(pos))] = (len(g) * raw + 2.0 * prior) / (len(g) + 2.0)
            else:
                mult[(int(tn), int(pos))] = prior
    return mult


def _apply_megablock_d12_mult_731(df, arr, mult):
    out = np.asarray(arr, dtype=float).copy()
    is_d12 = (df["offblock_len"].to_numpy() >= 5) & (df["offblock_pos"].to_numpy() <= 2)
    if not is_d12.any():
        return out
    tns = df["train_n"].to_numpy()
    pos = df["offblock_pos"].to_numpy()
    factors = np.array([mult.get((int(t), int(p)), 1.0) for t, p in zip(tns, pos)], dtype=float)
    # Apply 50% of the adjustment to statistical/tree predictions (which already capture ~50% via ep_5/ep_6)
    eff = 0.45 + 0.55 * factors
    out[is_d12] = out[is_d12] * eff[is_d12]
    return out


def _fit_post_mega_wkd12_mult_731(hist):
    """Learn per-train multiplier on the first 2 workdays after a >=5d holiday block (is_post_mega_wkd12 == 1).

    Across all 5 historical >=5d blocks (Jun 2024, Nov 2024, Jan 2025, Apr 2025, Jan 2026),
    733 (the secondary inbound train to Baku) jumps from 0.505-0.510 normal Tue/Wed average to 0.625-0.666
    (+20% return overflow from 731). Tree models with min_child_samples=8 cannot split on 2-4 per-train samples;
    this empirical Bayes multiplier captures the post-block return surge strictly from pre-origin history.
    """
    mult = {}
    is_nrm_wkd = (hist["is_offday"] == 0) & (hist["is_post_mega_wkd12"] == 0) & (hist["is_ramadan"] == 0)
    for tn in TRAINS_731:
        base = float(hist[(hist["train_n"] == tn) & is_nrm_wkd]["level"].mean())
        prior = 1.18 if tn == 733 else (1.03 if tn == 731 else 1.00)
        g = hist[(hist["train_n"] == tn) & (hist["is_post_mega_wkd12"] == 1)]["level"]
        if len(g) >= 2 and base > 0.05:
            raw = float(np.clip(g.mean() / base, 0.85, 1.35))
            mult[int(tn)] = (len(g) * raw + 2.0 * prior) / (len(g) + 2.0)
        else:
            mult[int(tn)] = prior
    return mult


def _apply_post_mega_wkd12_mult_731(df, arr, mult, weight=0.65):
    out = np.asarray(arr, dtype=float).copy()
    is_pm = df["is_post_mega_wkd12"].to_numpy() == 1
    if not is_pm.any():
        return out
    tns = df["train_n"].to_numpy()
    factors = np.array([mult.get(int(t), 1.0) for t in tns], dtype=float)
    eff = (1.0 - weight) + weight * factors
    out[is_pm] = out[is_pm] * eff[is_pm]
    return out


class _SingleLegStatistical:
    """Seasonal-kernel damped trend + Ridge + Event-Phase Analog for one leg (trunk or west)."""
    def __init__(self, alpha=20.0, hl=365.0):
        self.alpha = alpha
        self.hl = hl

    def fit(self, trips, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        self.hist = trips[trips["trip_date"] <= o].copy()
        self.ram_mult = _fit_ramadan_mult_731(self.hist)
        self.d12_mult = _fit_megablock_d12_mult_731(self.hist)
        self.pm12_mult = _fit_post_mega_wkd12_mult_731(self.hist)
        # De-bias Ramadan rows in history so Feb 18-28 Ramadan does not drag down post-Ramadan w_short / yoy_adj
        self.hist["level"] = _apply_ramadan_mult_731(self.hist, self.hist["level"].to_numpy(), self.ram_mult, inverse=True)
        self.glob = float(self.hist["level"].mean())
        w = 0.5 ** ((o - self.hist["trip_date"]).dt.days.to_numpy(dtype=float) / self.hl)
        self.ridge = Ridge(alpha=self.alpha, fit_intercept=True).fit(
            _design_731(self.hist), self.hist["level"].to_numpy(dtype=float), sample_weight=w
        )
        self.yoy_adj = {}
        recent = self.hist[self.hist["trip_date"] > o - pd.Timedelta(days=56)].copy()
        if len(recent) >= 10:
            recent["pr"] = self.ridge.predict(_design_731(recent))
            for tn, g in recent.groupby("train_n"):
                resid = float((g["level"] - g["pr"]).mean())
                self.yoy_adj[int(tn)] = float(np.clip(resid * (len(g) / (len(g) + 12.0)), -0.08, 0.08))
        self.analog = EventAnalogModel(k=2.0).fit(self.hist, o, target_col="level")
        return self

    def _kernel(self, q):
        h_df = self.hist
        age = (self.origin - h_df["trip_date"]).dt.days.to_numpy(dtype=float)
        doy_tr = h_df["doy"].to_numpy(dtype=float)
        tn_tr = h_df["train_n"].to_numpy()
        dow_tr = h_df["dow"].to_numpy()
        hol_tr = h_df["is_holiday"].to_numpy()
        y_tr = h_df["level"].to_numpy(dtype=float)
        w_short = 0.5 ** (age / 45.0)
        w_long = 0.5 ** (age / 720.0)
        h_days = (q["trip_date"] - self.origin).dt.days.clip(lower=0).to_numpy(dtype=float)
        out = np.empty(len(q), dtype=float)
        for i in range(len(q)):
            tn = int(q.iloc[i]["train_n"])
            dow = int(q.iloc[i]["dow"])
            doy = float(q.iloc[i]["doy"])
            hol = int(q.iloc[i]["is_holiday"])
            dist = np.abs(doy_tr - doy)
            dist = np.minimum(dist, 365.25 - dist)
            seas = 1.0 + 3.0 * np.exp(-0.5 * (dist / 21.0) ** 2)
            m_t = tn_tr == tn
            m_d = m_t & (dow_tr == dow)
            m_h = m_d & (hol_tr == hol)

            def est(bw):
                w = bw * seas
                wt = w[m_t]; yt = y_tr[m_t]
                p0 = float(np.dot(wt, yt) / max(wt.sum(), 1e-9)) if wt.sum() > 0 else self.glob
                wd = w[m_d]; yd = y_tr[m_d]
                p1 = (float(np.dot(wd, yd)) + 2.0 * p0) / (wd.sum() + 2.0)
                wh = w[m_h]; yh = y_tr[m_h]
                return (float(np.dot(wh, yh)) + 3.0 * p1) / (wh.sum() + 3.0)

            ls, ll = est(w_short), est(w_long)
            out[i] = ll + 0.55 * (0.95 ** (h_days[i] / 30.0)) * (ls - ll)
        # Apply gentle event-phase analog multiplier on >=5d holiday blocks
        mult = self.analog.multiplier(q)
        is_lb = (q["offblock_len"].to_numpy() >= 5)
        return np.where(is_lb, out * (0.5 + 0.5 * mult), out)

    def predict(self, q):
        p_ridge = self.ridge.predict(_design_731(q))
        h = (q["trip_date"] - self.origin).dt.days.clip(lower=0).to_numpy(dtype=float)
        yoy = q["train_n"].map(lambda x: self.yoy_adj.get(int(x), 0.0)).to_numpy(dtype=float)
        p_ridge = p_ridge + (0.85 ** (h / 30.0)) * yoy
        p_kern = self._kernel(q)
        is_d12 = ((q["offblock_len"] >= 5) & (q["offblock_pos"] <= 2)).to_numpy()
        w_r = np.where(is_d12, 0.70, 0.35)
        p = np.maximum(w_r * p_ridge + (1.0 - w_r) * p_kern, 0.0)
        p = _apply_post_mega_wkd12_mult_731(q, p, self.pm12_mult, weight=0.40)
        return np.maximum(_apply_ramadan_mult_731(q, p, self.ram_mult, inverse=False), 0.0)


class _SingleLegTree:
    """5-seed LightGBM, CatBoost, or XGBoost for one leg (trunk or west)."""
    def __init__(self, kind="lgbm", seeds=SEEDS):
        self.kind = kind
        self.seeds = list(seeds)

    def fit(self, trips, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        self.hist = trips[trips["trip_date"] <= o].copy()
        self.ram_mult = _fit_ramadan_mult_731(self.hist)
        self.d12_mult = _fit_megablock_d12_mult_731(self.hist)
        self.pm12_mult = _fit_post_mega_wkd12_mult_731(self.hist)
        self.hist["level"] = _apply_ramadan_mult_731(self.hist, self.hist["level"].to_numpy(), self.ram_mult, inverse=True)
        X = build_trip_features(self.hist, self.hist, o, y_col="level", loo=True, include_ramadan_cal=False)
        X["train_n"] = pd.Categorical(X["train_n"].astype(str))
        self.cats = X["train_n"].cat.categories
        self.cols = list(X.columns)
        y = self.hist["level"].to_numpy(dtype=float)
        self.models = []
        for sd in self.seeds:
            if self.kind == "lgbm":
                m = lgb.LGBMRegressor(
                    objective="regression", learning_rate=0.03, num_leaves=12, min_child_samples=8,
                    feature_fraction=0.75, bagging_fraction=0.80, bagging_freq=1, lambda_l2=15.0,
                    n_estimators=350, deterministic=True, force_row_wise=True, num_threads=2,
                    random_state=sd, verbose=-1,
                )
                m.fit(X, y, categorical_feature=["train_n"])
            elif self.kind == "xgb":
                m = xgb.XGBRegressor(
                    n_estimators=350, learning_rate=0.03, max_depth=4, min_child_weight=4,
                    subsample=0.80, colsample_bytree=0.75, reg_lambda=20.0, tree_method="hist",
                    enable_categorical=True, max_cat_to_onehot=4, n_jobs=2, random_state=sd, verbosity=0,
                )
                m.fit(X, y)
            else:
                Xc = X.copy()
                Xc["train_n"] = Xc["train_n"].astype(str)
                m = CatBoostRegressor(
                    iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
                    random_seed=sd, thread_count=2, verbose=0, allow_writing_files=False,
                )
                m.fit(Xc, y, cat_features=["train_n"])
            self.models.append(m)
        return self

    def predict(self, q):
        X = build_trip_features(q, self.hist, self.origin, y_col="level", loo=False, include_ramadan_cal=False)[self.cols]
        X["train_n"] = pd.Categorical(X["train_n"].astype(str), categories=self.cats)
        if self.kind == "cat":
            Xc = X.copy()
            Xc["train_n"] = Xc["train_n"].astype(object).where(Xc["train_n"].notna(), "NA").astype(str)
            p = sum(m.predict(Xc) for m in self.models) / len(self.models)
        else:
            p = sum(m.predict(X) for m in self.models) / len(self.models)
        p = np.maximum(p, 0.0)
        p = _apply_megablock_d12_mult_731(q, p, self.d12_mult)
        p = _apply_post_mega_wkd12_mult_731(q, p, self.pm12_mult, weight=0.70)
        return np.maximum(_apply_ramadan_mult_731(q, p, self.ram_mult, inverse=False), 0.0)


class Corridor731Suite:
    """Fits all 5 models for Corridor 731-734 (4 Dual-Leg models + 1 Hybrid Segment-Level LGBM)."""
    MODEL_NAMES = ["c731_dual_ts", "c731_dual_lgbm", "c731_dual_cat", "c731_dual_xgb", "c731_seg_lgbm"]

    def fit(self, train_df, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        cal = calendar_indexed()
        df = train_df[train_df["train_n"].isin(TRAINS_731) & (train_df["trip_date"] <= o)].copy()
        df_daily = df[df["trip_date"] >= DAILY_START].copy()

        self.tr_trips = _leg_trips(df_daily, is_west=False)
        self.we_trips = _leg_trips(df_daily, is_west=True)

        # Fit separate LegShapeModels for Trunk (8 segs) and West (5 segs incl. Gazakh)
        df_tr = df_daily[df_daily["is_west"] == 0].merge(
            self.tr_trips[["train_n", "trip_date", "level"]].rename(columns={"level": "leg_level"}),
            on=["train_n", "trip_date"], how="left",
        )
        df_we = df_daily[df_daily["is_west"] == 1].merge(
            self.we_trips[["train_n", "trip_date", "level"]].rename(columns={"level": "leg_level"}),
            on=["train_n", "trip_date"], how="left",
        )
        self.shape_tr = LegShapeModel(half_life=240.0, k_s1=0.05, k_s2=2.0, k_s3=3.0).fit(df_tr, o, cal_df=cal)
        self.shape_we = LegShapeModel(half_life=240.0, k_s1=0.05, k_s2=2.0, k_s3=3.0).fit(df_we, o, cal_df=cal)

        # 4 Dual-Leg models
        self.leg_models = {
            "c731_dual_ts": (_SingleLegStatistical().fit(self.tr_trips, o), _SingleLegStatistical().fit(self.we_trips, o)),
            "c731_dual_lgbm": (_SingleLegTree("lgbm").fit(self.tr_trips, o), _SingleLegTree("lgbm").fit(self.we_trips, o)),
            "c731_dual_cat": (_SingleLegTree("cat").fit(self.tr_trips, o), _SingleLegTree("cat").fit(self.we_trips, o)),
            "c731_dual_xgb": (_SingleLegTree("xgb").fit(self.tr_trips, o), _SingleLegTree("xgb").fit(self.we_trips, o)),
        }

        # Amendment 2: Hybrid Segment-Level LightGBM anchored on Dual-Leg statistical predictions
        self._fit_seg_lgbm(df_daily, o, cal)
        return self

    def _reconstruct_leg_model(self, df, m_tr, m_we, cal):
        q = attach_calendar(df[["train_n", "trip_date"]].drop_duplicates().reset_index(drop=True))
        q["p_tr"] = m_tr.predict(q)
        q["p_we"] = m_we.predict(q)
        m = df.merge(q[["train_n", "trip_date", "p_tr", "p_we"]], on=["train_n", "trip_date"], how="left")
        out = np.zeros(len(m), dtype=float)
        is_we = m["is_west"].to_numpy() == 1
        if (~is_we).any():
            out[~is_we] = self.shape_tr.reconstruct(m[~is_we], m.loc[~is_we, "p_tr"].to_numpy(), cal_df=cal)
        if is_we.any():
            out[is_we] = self.shape_we.reconstruct(m[is_we], m.loc[is_we, "p_we"].to_numpy(), cal_df=cal)
        return out, m["p_tr"].to_numpy(), m["p_we"].to_numpy()

    def _seg_features(self, df, p_anchor, p_tr, p_we, cal):
        c = cal.reindex(df["trip_date"])
        X = pd.DataFrame(index=range(len(df)))
        X["p_anchor"] = p_anchor
        X["p_tr"] = p_tr
        X["p_we"] = p_we
        X["train_n"] = pd.Categorical(df["train_n"].astype(str), categories=self.seg_tn_cats)
        X["seg_key"] = pd.Categorical(df["seg_key"].astype(str), categories=self.seg_sk_cats)
        X["is_west"] = df["is_west"].to_numpy()
        X["is_gazakh"] = df["is_gazakh"].to_numpy()
        X["segment_order"] = df["segment_order"].to_numpy()
        for col in [
            "dow", "month", "doy", "is_weekend", "is_holiday", "is_offday",
            "is_pre_offblock", "is_post_offblock", "offblock_len", "offblock_pos",
            "offblock_rem", "event_phase", "is_summer_break", "is_school_break",
        ]:
            X[col] = c[col].to_numpy()
        ang = 2.0 * np.pi * X["doy"].to_numpy(dtype=float) / 365.25
        X["sin_doy_1"], X["cos_doy_1"] = np.sin(ang), np.cos(ang)
        return X

    def _fit_seg_lgbm(self, df_daily, origin, cal):
        self.seg_tn_cats = pd.Categorical(df_daily["train_n"].astype(str)).categories
        self.seg_sk_cats = pd.Categorical(df_daily["seg_key"].astype(str)).categories
        m_tr, m_we = self.leg_models["c731_dual_ts"]
        p_anc, p_tr, p_we = self._reconstruct_leg_model(df_daily, m_tr, m_we, cal)
        X = self._seg_features(df_daily, p_anc, p_tr, p_we, cal)
        # Predict residual y - p_anchor with strong regularization so anchor carries macro level
        y_res = df_daily["occupancy"].to_numpy(dtype=float) - p_anc
        w = 1.0 / df_daily["n_segments"].to_numpy(dtype=float)
        self.seg_models = []
        for sd in SEEDS:
            m = lgb.LGBMRegressor(
                objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=40,
                feature_fraction=0.75, bagging_fraction=0.80, bagging_freq=1, lambda_l2=25.0,
                n_estimators=250, deterministic=True, force_row_wise=True, num_threads=2,
                random_state=sd, verbose=-1,
            )
            m.fit(X, y_res, sample_weight=w, categorical_feature=["train_n", "seg_key"])
            self.seg_models.append(m)

    def predict_all(self, df):
        """Return dict {model_name: np.ndarray} aligned to df rows (for 731-734 rows)."""
        cal = calendar_indexed()
        out = {}
        p_anc = p_tr = p_we = None
        for name, (m_tr, m_we) in self.leg_models.items():
            pred, tr_l, we_l = self._reconstruct_leg_model(df, m_tr, m_we, cal)
            out[name] = pred
            if name == "c731_dual_ts":
                p_anc, p_tr, p_we = pred, tr_l, we_l
        Xs = self._seg_features(df, p_anc, p_tr, p_we, cal)
        res_pred = sum(m.predict(Xs) for m in self.seg_models) / len(self.seg_models)
        seg_pred = np.maximum(p_anc + res_pred, 0.0)
        # Apply exact zero-stop pass-through tying to the segment model too
        tied = self.shape_tr.tied + self.shape_we.tied
        out["c731_seg_lgbm"] = apply_tied_groups(df, seg_pred, tied)
        return out
