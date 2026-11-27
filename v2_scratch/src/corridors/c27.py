"""Corridor 3 (27/28, Ganja-Qabala leisure, 30.2% of test weight, 48 trips of history).

Strictly zero contamination from 731-734 (Pitfall 4) and no unvalidated spring/summer upward
multiplier (Amendment 3). Three diverse warm-start models:
1. c27_steady: Recency-weighted (hl=16d), spike-trimmed steady-state estimator by day-type & Ramadan
   with directional holiday-block tilt (+-25% across offblock_rel_pos) and early-April damping.
2. c27_bayes_ridge: Recency-weighted log-linear Ridge on 27/28 with Qabala 709/710 slope transfer.
3. c27_cat: Shallow 5-seed Qabala-only (27/28 + 709/710) CatBoost trained on train-normalized
   occupancy (y / train_base_level) so 709/710 teaches holiday/Ramadan ratios without lifting 27/28's base.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge

from ..calendar_az import calendar_indexed
from ..features_trip import attach_calendar
from ..spatial import LegShapeModel

SEEDS = [42, 7, 123, 2024, 99]
REDUCED_START = pd.Timestamp("2025-04-01")
REDUCED_END = pd.Timestamp("2025-12-29")


def _design_c27_log(t):
    X = {}
    for tn in (27, 28):
        m = (t["train_n"] == tn).to_numpy(dtype=float)
        X[f"t{tn}"] = m
        X[f"t{tn}_sat"] = m * (t["dow"] == 5).to_numpy(dtype=float)
        X[f"t{tn}_sun"] = m * (t["dow"] == 6).to_numpy(dtype=float)
        X[f"t{tn}_holwkd"] = m * ((t["dow"] < 5) & (t["is_offday"] == 1)).to_numpy(dtype=float)
        rel = np.where(t["offblock_rel_pos"] >= 0, t["offblock_rel_pos"] - 0.5, 0.0)
        X[f"t{tn}_blk_tilt"] = m * ((t["offblock_len"] >= 4) & (t["is_offday"] == 1)).to_numpy(dtype=float) * rel
    X["is_ram"] = ((t["is_deep_ramadan"] == 1) | (t["is_early_ramadan"] == 1)).to_numpy(dtype=float)
    X["is_deep_ram"] = t["is_deep_ramadan"].to_numpy(dtype=float)
    X["is_wb"] = t["is_winter_break_ext"].to_numpy(dtype=float)
    X["is_val"] = t["is_valentine_day"].to_numpy(dtype=float)
    return np.column_stack(list(X.values()))


def _qabala_cat_features(t):
    X = pd.DataFrame(index=range(len(t)))
    X["train_n"] = t["train_n"].astype(str).to_numpy()
    X["is_outbound"] = t["train_n"].isin([27, 710]).astype(int).to_numpy()
    for col in [
        "dow", "is_weekend", "is_holiday", "is_offday", "is_novruz", "is_eid_fitr",
        "is_eid_adha", "is_ramadan", "is_deep_ramadan", "is_early_ramadan",
        "offblock_len", "offblock_pos", "offblock_rem", "offblock_rel_pos",
        "event_phase", "is_mega_mid_wkd", "days_since_megablock", "is_winter_break_ext",
    ]:
        X[col] = t[col].to_numpy()
    is_out = X["is_outbound"].to_numpy()
    X["dir_rel_pos"] = np.where(
        X["offblock_rel_pos"] >= 0,
        np.where(is_out == 1, 1.0 - X["offblock_rel_pos"], X["offblock_rel_pos"]),
        -1.0,
    )
    return X


class Corridor27Suite:
    MODEL_NAMES = ["c27_steady", "c27_bayes_ridge", "c27_cat"]

    def fit(self, train_df, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        cal = calendar_indexed()
        df_all = train_df[train_df["trip_date"] <= o].copy()
        self.glob_level = float(df_all.groupby(["train_n", "trip_date"])["occupancy"].mean().mean())
        self.ref_cap = float(df_all.groupby("train_n")["capacity"].first().median())

        df27 = df_all[df_all["train_n"].isin([27, 28])].copy()
        trips27 = df27.groupby(["train_n", "trip_date"], as_index=False)["occupancy"].mean().rename(columns={"occupancy": "level"})
        self.has_history = len(trips27) >= 6
        if not self.has_history:
            return self

        t27 = attach_calendar(trips27)
        age = (o - t27["trip_date"]).dt.days.to_numpy(dtype=float)
        # Once >=1 week of post-Valentine mid-Feb steady state is in history (>= Feb 20, i.e. W4 & Final),
        # use faster 10d half-life and trim pre-Feb-2 launch window
        hl_27 = 10.0 if o >= pd.Timestamp("2026-02-20") else 16.0
        rec_w = 0.5 ** (age / hl_27)
        is_out = (t27["is_winter_break_ext"] == 1) | (t27["is_valentine_day"] == 1) | (t27["level"] > 0.75)
        is_launch = (t27["trip_date"] <= pd.Timestamp("2026-02-01")) if o >= pd.Timestamp("2026-02-20") else pd.Series(False, index=t27.index)
        base_w = rec_w * np.where(is_out, 0.06, np.where(is_launch, 0.20, 1.0))

        # --- 1. c27_steady ---
        self.params = {}
        self.train_base = {}
        for tn in (27, 28):
            g = t27[t27["train_n"] == tn].copy()
            gw = base_w[t27["train_n"].to_numpy() == tn]

            def wmean(mask, fallback):
                sub = g[mask]
                ws = gw[mask.to_numpy()]
                return float(np.average(sub["level"], weights=ws)) if len(sub) > 0 and ws.sum() > 0 else fallback

            overall = wmean(pd.Series(True, index=g.index), float(g["level"].mean()))
            self.train_base[tn] = max(overall, 0.05)
            wkd_all = wmean((g["dow"] < 5) & (g["is_offday"] == 0), overall * 0.4)
            wkd_nr = wmean((g["dow"] < 5) & (g["is_offday"] == 0) & (g["is_ramadan"] == 0), wkd_all * 1.3)
            wkd_ram = wmean((g["dow"] < 5) & (g["is_offday"] == 0) & (g["is_ramadan"] == 1), wkd_all * 0.75)
            sat_all = wmean(g["dow"] == 5, overall)
            sat_ram = wmean((g["dow"] == 5) & (g["is_ramadan"] == 1), sat_all * 0.75)
            sun_all = wmean(g["dow"] == 6, overall * 1.4)
            sun_ram = wmean((g["dow"] == 6) & (g["is_ramadan"] == 1), sun_all * 0.75)

            wkd_steady = 0.65 * wkd_all + 0.35 * wkd_nr
            sat_steady = 0.60 * sat_all + 0.40 * wmean((g["dow"] == 5) & (g["is_ramadan"] == 0), sat_all)
            sun_steady = 0.60 * sun_all + 0.40 * wmean((g["dow"] == 6) & (g["is_ramadan"] == 0), sun_all)
            hol_wkd = 0.45 * wkd_steady + 0.55 * (0.5 * (sat_steady + sun_steady))
            self.params[tn] = dict(
                wkd=wkd_steady, sat=sat_steady, sun=sun_steady, hol_wkd=hol_wkd,
                wkd_ram=wkd_ram, sat_ram=sat_ram, sun_ram=sun_ram,
            )

        # --- 2. c27_bayes_ridge (recency-weighted linear Ridge; avoids log-Jensen downward bias) ---
        y_lin = t27["level"].to_numpy(dtype=float)
        self.lin_ridge = Ridge(alpha=6.0, fit_intercept=True).fit(_design_c27_log(t27), y_lin, sample_weight=base_w)

        # --- 3. c27_cat (Qabala-family-only normalized-ratio CatBoost: 27/28 + 709/710) ---
        df709 = df_all[df_all["train_n"].isin([709, 710])].copy()
        t709 = attach_calendar(df709.groupby(["train_n", "trip_date"], as_index=False)["occupancy"].mean().rename(columns={"occupancy": "level"}))
        is_red = (t709["trip_date"] >= REDUCED_START) & (t709["trip_date"] <= REDUCED_END)
        rho = float(np.clip(t709.loc[is_red, "level"].mean() / max(t709.loc[~is_red, "level"].mean(), 1e-6), 0.45, 1.05)) if is_red.sum() >= 8 else 1.0
        t709["level"] = np.where(is_red, t709["level"] / rho, t709["level"])
        for tn in (709, 710):
            self.train_base[tn] = float(t709.loc[t709["train_n"] == tn, "level"].mean())

        qab = pd.concat([t27, t709], ignore_index=True)
        qab["ratio_y"] = qab["level"] / qab["train_n"].map(self.train_base)
        # Keep 27/28 as primary signal; cap total 709/710 transfer weight to 0.4x of 27/28 total weight
        w709_raw = 0.5 ** ((o - t709["trip_date"]).dt.days.to_numpy(dtype=float) / 450.0)
        w709 = w709_raw * (0.40 * base_w.sum() / max(w709_raw.sum(), 1e-9))
        w_qab = np.concatenate([base_w, w709])
        X_qab = _qabala_cat_features(qab)
        self.cat_models = []
        for sd in SEEDS:
            mc = CatBoostRegressor(
                iterations=250, learning_rate=0.03, depth=3, l2_leaf_reg=15.0,
                random_seed=sd, thread_count=2, verbose=0, allow_writing_files=False,
            )
            mc.fit(X_qab, qab["ratio_y"].to_numpy(dtype=float), sample_weight=w_qab, cat_features=["train_n"])
            self.cat_models.append(mc)

        # Segment shape for 27/28 (recency hl=30d, day-type conditioned)
        df27_m = df27.merge(trips27[["train_n", "trip_date", "level"]].rename(columns={"level": "leg_level"}), on=["train_n", "trip_date"], how="left")
        self.shape = LegShapeModel(half_life=30.0, k_s1=0.2, k_s2=2.0, k_s3=3.0).fit(df27_m, o, cal_df=cal)
        return self

    def _cold_start(self, df):
        cal = calendar_indexed()
        c = cal.reindex(df["trip_date"])
        cap = df["capacity"].to_numpy(dtype=float) if "capacity" in df.columns else np.full(len(df), 123.0)
        scale = np.clip((cap / self.ref_cap) ** 1.3, 0.20, 1.20)
        day_mult = np.where(c["is_offday"].to_numpy() == 1, 1.35, 0.45)
        return np.maximum(self.glob_level * scale * day_mult, 0.0)

    def _predict_steady(self, q):
        out = np.zeros(len(q), dtype=float)
        for i in range(len(q)):
            row = q.iloc[i]
            tn = int(row["train_n"])
            pr = self.params[tn]
            dow = int(row["dow"])
            off = int(row["is_offday"])
            blk = int(row["offblock_len"])
            is_ram = (int(row["is_deep_ramadan"]) == 1) or (int(row["is_early_ramadan"]) == 1)
            if is_ram:
                if dow == 5:
                    base = pr["sat_ram"]
                elif dow == 6:
                    base = pr["sun_ram"]
                elif off == 1:
                    base = 0.5 * (pr["wkd_ram"] + 0.5 * (pr["sat_ram"] + pr["sun_ram"]))
                else:
                    base = pr["wkd_ram"]
            elif blk >= 4 and off == 1:
                we_avg = 0.5 * (pr["sat"] + pr["sun"])
                if dow == 5:
                    base = max(pr["sat"], we_avg)
                elif dow == 6:
                    base = max(pr["sun"], we_avg)
                else:
                    base = pr["hol_wkd"]
                rel = float(row["offblock_rel_pos"]) - 0.5
                tilt = (-0.25 * rel) if tn == 27 else (0.25 * rel)
                base = base * (1.0 + tilt)
            elif dow == 5:
                base = pr["sat"]
            elif dow == 6:
                base = pr["sun"]
            elif off == 1:
                base = pr["hol_wkd"]
            else:
                base = pr["wkd"]
            if (not is_ram) and int(row["days_since_megablock"]) <= 16 and blk <= 2 and off == 1:
                base = base * 0.78
            out[i] = max(base, 0.0)
        return out

    def predict_all(self, df):
        if not self.has_history:
            p = self._cold_start(df)
            return {name: p.copy() for name in self.MODEL_NAMES}
        cal = calendar_indexed()
        q = attach_calendar(df[["train_n", "trip_date"]].drop_duplicates().reset_index(drop=True))
        p_steady = self._predict_steady(q)
        p_ridge = np.maximum(self.lin_ridge.predict(_design_c27_log(q)), 0.0)
        # Transfer directional long-block holiday lift & post-mega damping onto log-ridge
        is_blk = (q["offblock_len"].to_numpy() >= 4) & (q["is_offday"].to_numpy() == 1) & ~((q["is_ramadan"].to_numpy() == 1) & (q["is_novruz"].to_numpy() == 0))
        rel = np.where(q["offblock_rel_pos"].to_numpy() >= 0, q["offblock_rel_pos"].to_numpy() - 0.5, 0.0)
        tilt = np.where(q["train_n"].to_numpy() == 27, -0.25 * rel, 0.25 * rel)
        p_ridge = np.where(is_blk, np.maximum(p_ridge, 0.75 * p_steady) * (1.0 + 0.5 * tilt), p_ridge)
        is_pm = (q["days_since_megablock"].to_numpy() <= 16) & (q["offblock_len"].to_numpy() <= 2) & (q["is_offday"].to_numpy() == 1) & (q["is_ramadan"].to_numpy() == 0)
        p_ridge = np.where(is_pm, p_ridge * 0.78, p_ridge)
        lvl = {
            "c27_steady": p_steady,
            "c27_bayes_ridge": np.maximum(p_ridge, 0.0),
        }
        Xq = _qabala_cat_features(q)
        ratio_p = sum(m.predict(Xq) for m in self.cat_models) / len(self.cat_models)
        lvl["c27_cat"] = np.maximum(ratio_p * q["train_n"].map(self.train_base).to_numpy(dtype=float), 0.0)

        out = {}
        for name, lpred in lvl.items():
            q_tmp = q[["train_n", "trip_date"]].assign(p=lpred)
            m = df.merge(q_tmp, on=["train_n", "trip_date"], how="left")
            out[name] = self.shape.reconstruct(m, m["p"].to_numpy(), cal_df=cal)
        return out
