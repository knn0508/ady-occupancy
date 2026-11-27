"""Corridor 2 (709/710, Baku-Qabala weekend/holiday leisure, 9.3% of test weight).

Exploits exact 3-Zone collapse (Rank-3 SVD error = 0.0000), pre-origin reduced-stock normalization
(2025-04-01..2025-11-30), decoupled Deep-Ramadan (day >= 7) & Early-April Post-Mega-Block exhaustion
multipliers, and deterministic single-row dual-run schedule flag.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from ..analog import EventAnalogModel
from ..calendar_az import calendar_indexed
from ..features_trip import attach_calendar, build_trip_features
from ..spatial import LegShapeModel

REDUCED_START = pd.Timestamp("2025-04-01")
REDUCED_END = pd.Timestamp("2025-12-29")
SEEDS = [42, 7, 123, 2024, 99]


def _enrich_709(trips):
    t = attach_calendar(trips)
    t["is_reduced"] = (
        (t["trip_date"] >= REDUCED_START) & (t["trip_date"] <= REDUCED_END)
    ).astype(int)
    # Official ADY pre-cutoff schedule rule (ady_events_pre_cutoff.csv):
    # Both directions run on Sat & Sun during May 31 - Oct 10 (is_qabala_summer_dual),
    # announced holiday windows (is_ady_extra_qabala), and non-Ramadan >=3d holiday blocks.
    t["is_dual"] = (
        (t["is_qabala_summer_dual"] == 1)
        | (t["is_ady_extra_qabala"] == 1)
        | ((t["offblock_len"] >= 3) & (t["is_ramadan"] == 0))
        | (t["dow"] < 5)
        | ((t["train_n"] == 709) & (t["dow"] == 5))
        | ((t["train_n"] == 710) & (t["dow"] == 6))
    ).astype(int)
    return t


def _design_709(t):
    X = {}
    doy = t["doy"].to_numpy(dtype=float)
    rel = np.where(t["offblock_rel_pos"] >= 0, t["offblock_rel_pos"] - 0.5, 0.0)
    is_major = ((t["offblock_len"] >= 4) | ((t["offblock_len"] == 3) & (t["is_dual"] == 1) & (t["is_ramadan"] == 0))).to_numpy(dtype=float)
    is_mega_wkd = t["is_mega_mid_wkd"].to_numpy(dtype=float)
    is_mega_sat = ((t["offblock_len"] >= 5) & (t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3) & (t["dow"] == 5)).to_numpy(dtype=float)
    is_mega_sun = ((t["offblock_len"] >= 5) & (t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3) & (t["dow"] == 6)).to_numpy(dtype=float)
    S_RARE = 2.5
    for tn in (709, 710):
        m = (t["train_n"] == tn).to_numpy(dtype=float)
        X[f"t{tn}"] = m
        X[f"t{tn}_sat"] = m * (t["dow"] == 5).to_numpy(dtype=float)
        X[f"t{tn}_sun"] = m * (t["dow"] == 6).to_numpy(dtype=float)
        X[f"t{tn}_wkd"] = m * (t["dow"] < 5).to_numpy(dtype=float)
        X[f"t{tn}_dual"] = m * t["is_dual"].to_numpy(dtype=float)
        X[f"t{tn}_dual_sat"] = m * (t["is_dual"] * (t["dow"] == 5)).to_numpy(dtype=float)
        X[f"t{tn}_dual_sun"] = m * (t["is_dual"] * (t["dow"] == 6)).to_numpy(dtype=float)
        X[f"t{tn}_lb_start"] = S_RARE * m * is_major * (t["offblock_pos"] <= 2).to_numpy(dtype=float)
        X[f"t{tn}_lb_end"] = S_RARE * m * is_major * (t["offblock_rem"] <= 2).to_numpy(dtype=float)
        X[f"t{tn}_rel_pos"] = S_RARE * m * is_major * rel
        X[f"t{tn}_pos1"] = S_RARE * m * is_major * (t["offblock_pos"] == 1).to_numpy(dtype=float)
        X[f"t{tn}_pos2"] = S_RARE * m * is_major * (t["offblock_pos"] == 2).to_numpy(dtype=float)
        X[f"t{tn}_rem1"] = S_RARE * m * is_major * (t["offblock_rem"] == 1).to_numpy(dtype=float)
        X[f"t{tn}_rem2"] = S_RARE * m * is_major * (t["offblock_rem"] == 2).to_numpy(dtype=float)
        X[f"t{tn}_mega_wkd"] = S_RARE * m * is_mega_wkd
        X[f"t{tn}_mega_sat"] = S_RARE * m * is_mega_sat
        X[f"t{tn}_mega_sun"] = S_RARE * m * is_mega_sun
        X[f"t{tn}_nov"] = m * t["is_novruz"].to_numpy(dtype=float)
        X[f"t{tn}_ef"] = m * t["is_eid_fitr"].to_numpy(dtype=float)
        X[f"t{tn}_ea"] = m * t["is_eid_adha"].to_numpy(dtype=float)
        X[f"t{tn}_sch"] = m * t["is_school_break"].to_numpy(dtype=float)
        for h in (1, 2):
            ang = 2.0 * np.pi * h * doy / 365.25
            X[f"t{tn}_s{h}"] = m * np.sin(ang)
            X[f"t{tn}_c{h}"] = m * np.cos(ang)
    X["hol_shared"] = t["is_holiday"].to_numpy(dtype=float)
    return np.column_stack(list(X.values()))


class Corridor709Suite:
    """Fits 4 diverse trip-level models on 709/710 and reconstructs via exact 3-Zone tying."""
    MODEL_NAMES = ["c709_analog_ridge", "c709_huber", "c709_lgbm", "c709_cat"]

    def fit(self, train_df, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        cal = calendar_indexed()
        df = train_df[train_df["train_n"].isin([709, 710]) & (train_df["trip_date"] <= o)].copy()
        trips = df.groupby(["train_n", "trip_date"], as_index=False)["occupancy"].mean().rename(columns={"occupancy": "level"})
        t = _enrich_709(trips)

        # Pre-origin reduced-stock multiplier: blend 50% season-matched ratio + 50% full-period ratio
        m_red = t["is_reduced"] == 1
        m_nrm = t["is_reduced"] == 0
        self.rho = 1.0
        if m_red.sum() >= 8 and m_nrm.sum() >= 15:
            rho_all = float(np.clip(t.loc[m_red, "level"].mean() / max(t.loc[m_nrm, "level"].mean(), 1e-6), 0.45, 1.05))
            red_clean = t[m_red & (t["is_ramadan"] == 0)]
            red_months = set(red_clean["month"].unique())
            nrm_same_m = t[m_nrm & (t["is_ramadan"] == 0) & t["month"].isin(red_months)]
            if len(red_clean) >= 6 and len(nrm_same_m) >= 8:
                rho_seas = float(np.clip(red_clean["level"].mean() / max(nrm_same_m["level"].mean(), 1e-6), 0.45, 1.05))
                self.rho = 0.50 * rho_all + 0.50 * rho_seas
            else:
                self.rho = rho_all
        t["level_norm"] = np.where(m_red, t["level"] / self.rho, t["level"])

        # Deep Ramadan & Early-April Post-Mega-Block exhaustion multipliers (strictly pre-origin)
        nonram = t[(t["is_ramadan"] == 0) & (t["days_since_megablock"] > 16)]["level_norm"]
        base_ref = float(nonram.mean()) if len(nonram) >= 10 else 0.62

        drm = t[t["is_deep_ramadan"] == 1]["level_norm"]
        if len(drm) >= 2:
            raw_drm = float(np.clip(drm.mean() / max(base_ref, 1e-6), 0.35, 0.75))
            self.deep_ram_mult = (len(drm) * raw_drm + 2.0 * 0.46) / (len(drm) + 2.0)
        else:
            self.deep_ram_mult = 0.48
        self.early_ram_mult = 0.78

        pm = t[(t["days_since_megablock"] <= 16) & (t["is_offday"] == 1) & (t["offblock_len"] <= 2)]["level"]
        if len(pm) >= 2:
            raw_pm = float(np.clip(pm.mean() / max(base_ref, 1e-6), 0.38, 0.85))
            self.post_mega_mult = (len(pm) * raw_pm + 2.0 * 0.52) / (len(pm) + 2.0)
        else:
            self.post_mega_mult = 0.55

        # Pre-origin counter-flow boundary collapse on >=4d holiday blocks:
        # 709 (Qabala->Baku inbound) is near-empty on Day 1 (and Day 2 of >=7d mega-blocks);
        # 710 (Baku->Qabala outbound) is near-empty on the final day (offblock_rem == 1).
        c709_cf = t[(t["train_n"] == 709) & ((t["offblock_len"] >= 4) & ((t["offblock_pos"] == 1) | ((t["offblock_len"] >= 7) & (t["offblock_pos"] == 2))))]["level_norm"]
        if len(c709_cf) >= 2:
            raw_709_cf = float(np.clip(c709_cf.mean() / max(base_ref, 1e-6), 0.15, 0.55))
            self.cf_709_start = (len(c709_cf) * raw_709_cf + 2.0 * 0.25) / (len(c709_cf) + 2.0)
        else:
            self.cf_709_start = 0.25

        c710_cf = t[(t["train_n"] == 710) & (t["offblock_len"] >= 4) & (t["offblock_rem"] == 1)]["level_norm"]
        if len(c710_cf) >= 2:
            raw_710_cf = float(np.clip(c710_cf.mean() / max(base_ref, 1e-6), 0.18, 0.60))
            self.cf_710_end = (len(c710_cf) * raw_710_cf + 2.0 * 0.32) / (len(c710_cf) + 2.0)
        else:
            self.cf_710_end = 0.32

        is_pm_tr = (t["days_since_megablock"] <= 16) & (t["offblock_len"] <= 2) & (t["is_deep_ramadan"] == 0)
        lvl_clean = np.where(
            t["is_deep_ramadan"] == 1, t["level_norm"] / self.deep_ram_mult,
            np.where(t["is_early_ramadan"] == 1, t["level_norm"] / self.early_ram_mult, t["level_norm"]),
        )
        t["level_clean"] = np.where(is_pm_tr, lvl_clean / self.post_mega_mult, lvl_clean)
        self.hist = t

        # 1. Analog-adjusted Ridge on regime-cleaned design matrix
        X_lin = _design_709(t)
        w = 0.5 ** ((o - t["trip_date"]).dt.days.to_numpy(dtype=float) / 450.0)
        w = np.where(t["is_reduced"] == 1, w * 0.65, w)
        y_clean = t["level_clean"].to_numpy(dtype=float)
        self.ridge = Ridge(alpha=10.0, fit_intercept=True).fit(X_lin, y_clean, sample_weight=w)
        self.analog = EventAnalogModel(k=2.5).fit(t, o, target_col="level_clean")

        # 2. Trip-Level XGBoost (replaces Huber which under-predicted Fold A holiday peaks), 3. LGBM, 4. CatBoost
        X_tr = build_trip_features(t, t, o, y_col="level_clean", loo=True, include_ramadan_cal=False)
        X_tr["is_dual"] = t["is_dual"].to_numpy()
        X_tr["train_n"] = pd.Categorical(X_tr["train_n"].astype(str))
        self.cats = X_tr["train_n"].cat.categories
        self.tree_cols = list(X_tr.columns)

        self.xgbs, self.lgbms, self.cats_m = [], [], []
        for sd in SEEDS:
            mx = xgb.XGBRegressor(
                n_estimators=280, learning_rate=0.03, max_depth=3, min_child_weight=6,
                subsample=0.80, colsample_bytree=0.75, reg_lambda=20.0, tree_method="hist",
                enable_categorical=True, max_cat_to_onehot=4, n_jobs=2, random_state=sd, verbosity=0,
            )
            mx.fit(X_tr, y_clean, sample_weight=w)
            self.xgbs.append(mx)

            ml = lgb.LGBMRegressor(
                objective="regression", learning_rate=0.03, num_leaves=8, min_child_samples=10,
                feature_fraction=0.75, bagging_fraction=0.80, bagging_freq=1, lambda_l2=15.0,
                n_estimators=300, deterministic=True, force_row_wise=True, num_threads=2,
                random_state=sd, verbose=-1,
            )
            ml.fit(X_tr, y_clean, sample_weight=w, categorical_feature=["train_n"])
            self.lgbms.append(ml)

            Xc = X_tr.copy()
            Xc["train_n"] = Xc["train_n"].astype(str)
            mc = CatBoostRegressor(
                iterations=350, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
                random_seed=sd, thread_count=2, verbose=0, allow_writing_files=False,
            )
            mc.fit(Xc, y_clean, sample_weight=w, cat_features=["train_n"])
            self.cats_m.append(mc)

        # Exact 3-Zone segment shape + zero-stop tying (Rank-3 = 0.0000!)
        df_m = df.merge(trips[["train_n", "trip_date", "level"]].rename(columns={"level": "leg_level"}), on=["train_n", "trip_date"], how="left")
        self.shape = LegShapeModel(half_life=365.0, k_s1=0.1, k_s2=2.0, k_s3=3.0).fit(df_m, o, cal_df=cal)
        return self

    def _apply_multipliers(self, p, q):
        p = np.where(
            q["is_deep_ramadan"].to_numpy() == 1, p * self.deep_ram_mult,
            np.where(q["is_early_ramadan"].to_numpy() == 1, p * self.early_ram_mult, p),
        )
        is_pm = (q["days_since_megablock"].to_numpy() <= 16) & (q["offblock_len"].to_numpy() <= 2) & (q["is_deep_ramadan"].to_numpy() == 0)
        p = np.where(is_pm, p * self.post_mega_mult, p)
        # Apply counter-flow boundary cap/blend on >=4d holiday blocks
        tn = q["train_n"].to_numpy()
        L = q["offblock_len"].to_numpy()
        P = q["offblock_pos"].to_numpy()
        R = q["offblock_rem"].to_numpy()
        is_709_cf = (tn == 709) & (L >= 4) & ((P == 1) | ((L >= 7) & (P == 2)))
        is_710_cf = (tn == 710) & (L >= 4) & (R == 1)
        p = np.where(is_709_cf, np.minimum(p, 0.5 * p + 0.5 * (0.62 * self.cf_709_start)), p)
        p = np.where(is_710_cf, np.minimum(p, 0.5 * p + 0.5 * (0.62 * self.cf_710_end)), p)
        p = np.where(q["is_reduced"].to_numpy() == 1, p * self.rho, p)
        return np.maximum(p, 0.0)

    def predict_all(self, df):
        cal = calendar_indexed()
        q = _enrich_709(df[["train_n", "trip_date"]].drop_duplicates().reset_index(drop=True))
        X_lin = _design_709(q)
        p_r = self.ridge.predict(X_lin)
        am = self.analog.multiplier(q)
        p_r = np.where(q["offblock_len"].to_numpy() >= 4, p_r * (0.70 + 0.30 * am), p_r)

        X_tr = build_trip_features(q, self.hist, self.origin, y_col="level_clean", loo=False, include_ramadan_cal=False)
        X_tr["is_dual"] = q["is_dual"].to_numpy()
        X_tr = X_tr[self.tree_cols]
        X_tr["train_n"] = pd.Categorical(X_tr["train_n"].astype(str), categories=self.cats)
        p_xgb = sum(m.predict(X_tr) for m in self.xgbs) / len(self.xgbs)
        p_lgb = sum(m.predict(X_tr) for m in self.lgbms) / len(self.lgbms)
        Xc = X_tr.copy()
        Xc["train_n"] = Xc["train_n"].astype(object).where(Xc["train_n"].notna(), "NA").astype(str)
        p_cat = sum(m.predict(Xc) for m in self.cats_m) / len(self.cats_m)
        lvl = {
            "c709_analog_ridge": self._apply_multipliers(p_r, q),
            "c709_huber": self._apply_multipliers(p_xgb, q),
            "c709_lgbm": self._apply_multipliers(p_lgb, q),
            "c709_cat": self._apply_multipliers(p_cat, q),
        }

        out = {}
        for name, lpred in lvl.items():
            q_tmp = q[["train_n", "trip_date"]].assign(p=lpred)
            m = df.merge(q_tmp, on=["train_n", "trip_date"], how="left")
            out[name] = self.shape.reconstruct(m, m["p"].to_numpy(), cal_df=cal)
        return out
