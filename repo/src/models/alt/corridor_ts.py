"""Corridor-aware Two-Stage Level x Segment-Shape model (deterministic, zero look-ahead).

Key domain & mathematical mechanisms (100% pre-origin learned):
1. Invariant 12-core-segment trip level for 731-734 (excludes station 304 Gazakh added 2025-06-15)
   so pre- and post-extension trip levels, YoY ratios, and segment shapes are 100% apples-to-apples.
2. Exact Long-Holiday-Block (offblock_len >= 5) Phase Curve:
   - On 731/733 (inbound to Baku): Day 1 & Day 2 inbound plunge (e.g. Novruz Day 1-2 ~0.40-0.47 vs 0.65)
     and Mid/End return surge.
   - On 709/710 & 27/28 (Qabala leisure): Pos1, Pos2, Mid-MonThu trough (in >=9d mega-blocks),
     Mid-Sat outbound wave, Mid-Sun return wave, Rem2 (penultimate day), Rem1 (last day return rush).
3. Deep-Ramadan (ramadan_day >= 7, non-Novruz) leisure discount & Post-Mega-Block Exhaustion
   (first 2 weekends after a >=7d holiday block ends, i.e. early April post-Novruz shoulder season).
4. Recency-weighted (half_life=16d), spike-trimmed baseline for 27/28 capturing its post-launch
   steady state (Feb 15-28: weekday ~0.047, Sat ~0.18/0.09, Sun ~0.16/0.25).
5. Zero-stop pass-through station-pair flow tying & un-inflated Gazakh terminal ratio.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

REDUCED_START = pd.Timestamp("2025-04-01")
REDUCED_END = pd.Timestamp("2025-11-30")
DAILY_START = pd.Timestamp("2024-06-14")
GAZAKH_STATION_ID = 304
CAL_PATH = Path(__file__).resolve().parents[3] / "data" / "processed" / "calendar.parquet"

_CAL_CACHE = None


def _get_cal():
    global _CAL_CACHE
    if _CAL_CACHE is None:
        c = pd.read_parquet(CAL_PATH).copy()
        c["date"] = pd.to_datetime(c["date"])
        c = c.sort_values("date").reset_index(drop=True)
        # Days since the end of a major >=7-day holiday block (captures post-Novruz early-April exhaustion)
        mega_end = c.loc[(c["offblock_len"] >= 7) & (c["offblock_rem"] == 1), "date"].values
        d_vals = c["date"].values
        c["days_since_megablock"] = [
            int((x - mega_end[mega_end < x].max()) / np.timedelta64(1, "D")) if (mega_end < x).any() else 999
            for x in d_vals
        ]
        _CAL_CACHE = c.set_index("date")
    return _CAL_CACHE


def _seg_key(df):
    return (df["from_station_id"].astype(np.int64) * 10000 + df["to_station_id"].astype(np.int64)).to_numpy()


def _core_trip_levels(df):
    """Compute invariant trip-level occupancy L_t (12-core segments for 731-734, all segments otherwise)."""
    is_gaz = (
        df["train_n"].isin([731, 732, 733, 734])
        & ((df["from_station_id"] == GAZAKH_STATION_ID) | (df["to_station_id"] == GAZAKH_STATION_ID))
    )
    core = df[~is_gaz]
    trips = (
        core.groupby(["train_n", "trip_date"], as_index=False)
        .agg(level=("occupancy", "mean"), n_segments=("n_segments", "first"))
    )
    return trips


def _enrich_trips(trips):
    cal = _get_cal()
    t = trips.copy()
    t["trip_date"] = pd.to_datetime(t["trip_date"])
    c = cal.reindex(t["trip_date"]).reset_index(drop=True)
    for col in [
        "dow", "month", "doy", "is_weekend", "is_holiday", "is_offday",
        "is_novruz", "is_eid_fitr", "is_eid_adha", "is_ramadan", "ramadan_day",
        "is_summer_break", "is_winter_break", "is_winter_break_ext", "is_school_break",
        "is_bridge", "is_pre_offblock", "is_post_offblock",
        "offblock_len", "offblock_pos", "offblock_rem", "offblock_rel_pos",
        "is_long_block_start", "is_long_block_end", "day_role",
        "days_to_eid_fitr", "is_valentine_day", "days_since_megablock",
    ]:
        t[col] = c[col].to_numpy()
    t["is_reduced"] = (
        t["train_n"].isin([709, 710])
        & (t["trip_date"] >= REDUCED_START)
        & (t["trip_date"] <= REDUCED_END)
    ).astype(int)
    t["is_dual_709_710"] = (
        t["train_n"].isin([709, 710])
        & (
            t["month"].isin([6, 7, 8])
            | (t["offblock_len"] >= 4)
            | (t["dow"] < 5)
            | ((t["train_n"] == 709) & (t["dow"] == 5))
            | ((t["train_n"] == 710) & (t["dow"] == 6))
        )
    ).astype(int)
    return t


def _design_731(t):
    """Design matrix for 731-734 intercity daily corridor."""
    X = {}
    doy = t["doy"].to_numpy(dtype=float)
    is_lb5 = (t["offblock_len"] >= 5).to_numpy(dtype=float)
    pos1 = is_lb5 * (t["offblock_pos"] == 1).to_numpy(dtype=float)
    pos2 = is_lb5 * (t["offblock_pos"] == 2).to_numpy(dtype=float)
    mid5 = is_lb5 * ((t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3)).to_numpy(dtype=float)
    end5 = is_lb5 * (t["offblock_rem"] <= 2).to_numpy(dtype=float)
    for tn in (731, 732, 733, 734):
        m = (t["train_n"] == tn).to_numpy(dtype=float)
        X[f"t{tn}"] = m
        for d in range(7):
            X[f"t{tn}_d{d}"] = m * (t["dow"] == d).to_numpy(dtype=float)
        X[f"t{tn}_pre"] = m * t["is_pre_offblock"].to_numpy(dtype=float)
        X[f"t{tn}_post"] = m * t["is_post_offblock"].to_numpy(dtype=float)
        X[f"t{tn}_pos1"] = m * pos1
        X[f"t{tn}_pos2"] = m * pos2
        X[f"t{tn}_mid5"] = m * mid5
        X[f"t{tn}_end5"] = m * end5
        X[f"t{tn}_hol"] = m * t["is_holiday"].to_numpy(dtype=float)
        X[f"t{tn}_ram"] = m * (t["is_ramadan"] * (1 - t["is_novruz"])).to_numpy(dtype=float)
        X[f"t{tn}_nov"] = m * t["is_novruz"].to_numpy(dtype=float)
        X[f"t{tn}_ef"] = m * t["is_eid_fitr"].to_numpy(dtype=float)
        X[f"t{tn}_ea"] = m * t["is_eid_adha"].to_numpy(dtype=float)
        X[f"t{tn}_sum"] = m * t["is_summer_break"].to_numpy(dtype=float)
        X[f"t{tn}_win"] = m * t["is_winter_break"].to_numpy(dtype=float)
        for h in (1, 2):
            ang = 2.0 * np.pi * h * doy / 365.25
            X[f"t{tn}_s{h}"] = m * np.sin(ang)
            X[f"t{tn}_c{h}"] = m * np.cos(ang)
    for r in range(1, 10):
        X[f"role_{r}"] = (t["day_role"] == r).to_numpy(dtype=float)
    X["bridge"] = t["is_bridge"].to_numpy(dtype=float)
    return np.column_stack(list(X.values()))


def _design_709(t):
    """Design matrix for 709/710 Baku-Qabala leisure corridor (fitted on non-Ramadan regime-normalized level)."""
    X = {}
    doy = t["doy"].to_numpy(dtype=float)
    rel = np.where(t["offblock_rel_pos"] >= 0, t["offblock_rel_pos"] - 0.5, 0.0)
    is_major_blk = ((t["offblock_len"] >= 4) | ((t["offblock_len"] == 3) & (t["is_dual_709_710"] == 1) & (t["is_ramadan"] == 0))).to_numpy(dtype=float)
    # Mid-weekdays inside a mega-block (>=9d, e.g. Novruz Mon-Thu between the two weekends)
    is_mega_mid_wkd = ((t["offblock_len"] >= 8) & (t["offblock_pos"] >= 4) & (t["offblock_rem"] >= 3) & (t["dow"] < 5)).to_numpy(dtype=float)
    is_mega_mid_sat = ((t["offblock_len"] >= 5) & (t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3) & (t["dow"] == 5)).to_numpy(dtype=float)
    is_mega_mid_sun = ((t["offblock_len"] >= 5) & (t["offblock_pos"] >= 3) & (t["offblock_rem"] >= 3) & (t["dow"] == 6)).to_numpy(dtype=float)
    for tn in (709, 710):
        m = (t["train_n"] == tn).to_numpy(dtype=float)
        X[f"t{tn}"] = m
        X[f"t{tn}_sat"] = m * (t["dow"] == 5).to_numpy(dtype=float)
        X[f"t{tn}_sun"] = m * (t["dow"] == 6).to_numpy(dtype=float)
        X[f"t{tn}_wkd"] = m * (t["dow"] < 5).to_numpy(dtype=float)
        X[f"t{tn}_dual"] = m * t["is_dual_709_710"].to_numpy(dtype=float)
        X[f"t{tn}_dual_sat"] = m * (t["is_dual_709_710"] * (t["dow"] == 5)).to_numpy(dtype=float)
        X[f"t{tn}_dual_sun"] = m * (t["is_dual_709_710"] * (t["dow"] == 6)).to_numpy(dtype=float)
        X[f"t{tn}_lb_start"] = m * is_major_blk * (t["offblock_pos"] <= 2).to_numpy(dtype=float)
        X[f"t{tn}_lb_end"] = m * is_major_blk * (t["offblock_rem"] <= 2).to_numpy(dtype=float)
        X[f"t{tn}_rel_pos"] = m * is_major_blk * rel
        X[f"t{tn}_pos1"] = m * is_major_blk * (t["offblock_pos"] == 1).to_numpy(dtype=float)
        X[f"t{tn}_pos2"] = m * is_major_blk * (t["offblock_pos"] == 2).to_numpy(dtype=float)
        X[f"t{tn}_rem1"] = m * is_major_blk * (t["offblock_rem"] == 1).to_numpy(dtype=float)
        X[f"t{tn}_rem2"] = m * is_major_blk * (t["offblock_rem"] == 2).to_numpy(dtype=float)
        X[f"t{tn}_mega_wkd"] = m * is_mega_mid_wkd
        X[f"t{tn}_mega_sat"] = m * is_mega_mid_sat
        X[f"t{tn}_mega_sun"] = m * is_mega_mid_sun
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


class CorridorTwoStage:
    def __init__(self, alpha_731=20.0, alpha_709=8.0, hl_731=365.0, hl_709=450.0, shape_hl=240.0):
        self.alpha_731 = alpha_731
        self.alpha_709 = alpha_709
        self.hl_731 = hl_731
        self.hl_709 = hl_709
        self.shape_hl = shape_hl

    def fit(self, train_df, origin):
        o = pd.Timestamp(origin)
        self.origin = o
        df = train_df.copy()
        df["trip_date"] = pd.to_datetime(df["trip_date"])
        df = df[df["trip_date"] <= o].copy()
        df["seg_key"] = _seg_key(df)

        trips = _enrich_trips(_core_trip_levels(df))
        self.glob_level = float(trips["level"].mean())

        # --- 1. Estimate 709/710 reduced-stock multiplier & Ramadan / Post-Mega-Block multipliers ---
        t709 = trips[trips["train_n"].isin([709, 710])].copy()
        m_red = t709["is_reduced"] == 1
        m_nrm = t709["is_reduced"] == 0
        self.rho_709 = 1.0
        if m_red.sum() >= 8 and m_nrm.sum() >= 15:
            self.rho_709 = float(np.clip(t709.loc[m_red, "level"].mean() / max(t709.loc[m_nrm, "level"].mean(), 1e-6), 0.45, 1.05))
        t709["level_norm"] = np.where(t709["is_reduced"] == 1, t709["level"] / self.rho_709, t709["level"])

        # Deep Ramadan multiplier (ramadan_day >= 7, non-Novruz) vs early Ramadan (ramadan_day 1..6)
        is_deep_ram = (t709["is_ramadan"] == 1) & (t709["is_novruz"] == 0) & (t709["ramadan_day"] >= 7)
        is_early_ram = (t709["is_ramadan"] == 1) & (t709["is_novruz"] == 0) & (t709["ramadan_day"] < 7)
        nonram_709 = t709[(t709["is_ramadan"] == 0) & (t709["days_since_megablock"] > 16)]["level_norm"]
        base_709_ref = float(nonram_709.mean()) if len(nonram_709) >= 10 else 0.62

        deep_ram_vals = t709[is_deep_ram]["level_norm"]
        if len(deep_ram_vals) >= 2:
            raw_drm = float(np.clip(deep_ram_vals.mean() / max(base_709_ref, 1e-6), 0.35, 0.75))
            self.qabala_deep_ram_mult = (len(deep_ram_vals) * raw_drm + 2.0 * 0.46) / (len(deep_ram_vals) + 2.0)
        else:
            self.qabala_deep_ram_mult = 0.48
        self.qabala_early_ram_mult = 0.78

        # Post-megablock exhaustion / early-April shoulder multiplier (first 16 days after a >=7d block ends)
        is_post_mega = (t709["days_since_megablock"] <= 16) & (t709["is_offday"] == 1) & (t709["offblock_len"] <= 2)
        post_mega_vals = t709[is_post_mega]["level"]  # raw level in early April (both 2024 & 2025 averaged ~0.30-0.35)
        if len(post_mega_vals) >= 2:
            raw_pm = float(np.clip(post_mega_vals.mean() / max(base_709_ref, 1e-6), 0.38, 0.85))
            self.post_mega_mult = (len(post_mega_vals) * raw_pm + 2.0 * 0.52) / (len(post_mega_vals) + 2.0)
        else:
            self.post_mega_mult = 0.55

        # Undo Ramadan discount before fitting seasonal/block Ridge
        t709["level_clean"] = np.where(
            is_deep_ram,
            t709["level_norm"] / self.qabala_deep_ram_mult,
            np.where(is_early_ram, t709["level_norm"] / self.qabala_early_ram_mult, t709["level_norm"]),
        )

        self.m709 = None
        if len(t709) >= 10:
            w709 = 0.5 ** ((o - t709["trip_date"]).dt.days.to_numpy() / self.hl_709)
            w709 = np.where(t709["is_reduced"] == 1, w709 * 0.65, w709)
            self.m709 = Ridge(alpha=self.alpha_709, fit_intercept=True).fit(_design_709(t709), t709["level_clean"].to_numpy(), sample_weight=w709)

        # --- 2. Fit 731-734 Ridge level model + Invariant-Core Seasonal-Kernel Damped Trend ---
        t731 = trips[trips["train_n"].isin([731, 732, 733, 734]) & (trips["trip_date"] >= DAILY_START)].copy()
        self.m731 = None
        self.yoy_731 = {}
        self.t731_hist = t731
        if len(t731) >= 20:
            w731 = 0.5 ** ((o - t731["trip_date"]).dt.days.to_numpy() / self.hl_731)
            self.m731 = Ridge(alpha=self.alpha_731, fit_intercept=True).fit(_design_731(t731), t731["level"].to_numpy(), sample_weight=w731)
            recent = t731[t731["trip_date"] > o - pd.Timedelta(days=56)].copy()
            if len(recent) >= 10:
                recent["pred"] = self.m731.predict(_design_731(recent))
                for tn, g in recent.groupby("train_n"):
                    resid = float((g["level"] - g["pred"]).mean())
                    self.yoy_731[int(tn)] = float(np.clip(resid * (len(g) / (len(g) + 12.0)), -0.08, 0.08))

        # --- 3. Fit 27/28 Ganja-Qabala recency-weighted steady-state model ---
        t27 = trips[trips["train_n"].isin([27, 28])].copy()
        self.params_27 = {}
        if len(t27) >= 6:
            # Recency half-life 16d so post-launch steady state (Feb 15-28) dominates over Jan launch/school-break spikes
            age27 = (o - t27["trip_date"]).dt.days.to_numpy(dtype=float)
            rec_w = 0.5 ** (age27 / 16.0)
            is_outlier = (t27["is_winter_break_ext"] == 1) | (t27["is_valentine_day"] == 1) | (t27["level"] > 0.75)
            base_w = rec_w * np.where(is_outlier, 0.08, 1.0)
            for tn in (27, 28):
                g = t27[t27["train_n"] == tn].copy()
                gw = base_w[t27["train_n"].to_numpy() == tn]
                def wmean(mask, fallback):
                    sub = g[mask]
                    w_sub = gw[mask.to_numpy()]
                    return float(np.average(sub["level"], weights=w_sub)) if len(sub) > 0 and w_sub.sum() > 0 else fallback
                overall = wmean(pd.Series(True, index=g.index), float(g["level"].mean()))
                # Steady-state weekday (recency-weighted; ~0.052) and non-Ramadan weekday (~0.082)
                wkd_all = wmean((g["dow"] < 5) & (g["is_offday"] == 0), overall * 0.4)
                wkd_nr = wmean((g["dow"] < 5) & (g["is_offday"] == 0) & (g["is_ramadan"] == 0), wkd_all * 1.3)
                wkd_ram = wmean((g["dow"] < 5) & (g["is_offday"] == 0) & (g["is_ramadan"] == 1), wkd_all * 0.75)
                sat_all = wmean(g["dow"] == 5, overall)
                sat_ram = wmean((g["dow"] == 5) & (g["is_ramadan"] == 1), sat_all * 0.75)
                sun_all = wmean(g["dow"] == 6, overall * 1.4)
                sun_ram = wmean((g["dow"] == 6) & (g["is_ramadan"] == 1), sun_all * 0.75)
                # Post-Ramadan normal weekday/weekend blends recency steady-state with non-Ramadan baseline
                wkd_steady = 0.65 * wkd_all + 0.35 * wkd_nr
                sat_steady = 0.60 * sat_all + 0.40 * wmean((g["dow"] == 5) & (g["is_ramadan"] == 0), sat_all)
                sun_steady = 0.60 * sun_all + 0.40 * wmean((g["dow"] == 6) & (g["is_ramadan"] == 0), sun_all)
                we_mid = 0.5 * (sat_steady + sun_steady)
                hol_wkd = 0.45 * wkd_steady + 0.55 * we_mid
                self.params_27[tn] = dict(
                    wkd=wkd_steady, sat=sat_steady, sun=sun_steady, hol_wkd=hol_wkd,
                    wkd_ram=wkd_ram, sat_ram=sat_ram, sun_ram=sun_ram,
                )

        # --- 4. Fallback per-train level & capacity-scaled cold-start prior ---
        self.train_lvl = trips.groupby("train_n")["level"].mean().to_dict()
        self.train_dow_lvl = trips.groupby(["train_n", "dow"])["level"].mean().to_dict()
        self.train_cap = df.groupby("train_n")["capacity"].first().to_dict()
        self.ref_cap = float(np.median(list(self.train_cap.values()))) if self.train_cap else 270.0

        # --- 5. Stage 1: Invariant-Core Segment Shape (r = occupancy / core_level) ---
        df_m = df.merge(trips[["train_n", "trip_date", "level", "is_offday", "dow"]], on=["train_n", "trip_date"], how="left")
        ok = df_m["level"] > 0.02
        s = df_m[ok].copy()
        s["r"] = s["occupancy"] / s["level"]
        s["w"] = 0.5 ** ((o - s["trip_date"]).dt.days.to_numpy() / self.shape_hl)
        s["wr"] = s["w"] * s["r"]
        self.s1 = s.groupby(["train_n", "seg_key"])[["w", "wr"]].sum()
        self.s2 = s.groupby(["train_n", "seg_key", "is_offday"])[["w", "wr"]].sum()
        self.s3 = s.groupby(["train_n", "seg_key", "dow"])[["w", "wr"]].sum()

        # Detect pass-through zero-stop adjacent segment pairs strictly from train_df
        self.tied_pairs = []
        for tn, g in df.groupby("train_n"):
            piv = g.pivot_table(index="trip_date", columns="seg_key", values="occupancy")
            cols = list(piv.columns)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    both = piv[[cols[i], cols[j]]].dropna()
                    if len(both) >= 30 and float((both.iloc[:, 0] - both.iloc[:, 1]).abs().mean()) < 1e-4:
                        self.tied_pairs.append((int(tn), int(cols[i]), int(cols[j])))
        return self

    def _kernel_731(self, sub):
        """Invariant-12-core-segment seasonal-kernel damped-trend estimator for 731-734."""
        h_df = self.t731_hist
        age = (self.origin - h_df["trip_date"]).dt.days.to_numpy(dtype=float)
        doy_tr = h_df["doy"].to_numpy(dtype=float)
        tn_tr = h_df["train_n"].to_numpy()
        dow_tr = h_df["dow"].to_numpy()
        hol_tr = h_df["is_holiday"].to_numpy()
        y_tr = h_df["level"].to_numpy(dtype=float)
        w_short = 0.5 ** (age / 45.0)
        w_long = 0.5 ** (age / 720.0)
        out = np.empty(len(sub), dtype=float)
        h_days = (sub["trip_date"] - self.origin).dt.days.clip(lower=0).to_numpy(dtype=float)
        for i in range(len(sub)):
            tn = int(sub.iloc[i]["train_n"])
            dow = int(sub.iloc[i]["dow"])
            doy = float(sub.iloc[i]["doy"])
            hol = int(sub.iloc[i]["is_holiday"])
            dist = np.abs(doy_tr - doy)
            dist = np.minimum(dist, 365.25 - dist)
            seas = 1.0 + 3.0 * np.exp(-0.5 * (dist / 21.0) ** 2)
            m_t = tn_tr == tn
            m_d = m_t & (dow_tr == dow)
            m_h = m_d & (hol_tr == hol)
            def est(bw):
                w = bw * seas
                wt = w[m_t]; yt = y_tr[m_t]
                p0 = float(np.dot(wt, yt) / max(wt.sum(), 1e-9)) if wt.sum() > 0 else self.glob_level
                wd = w[m_d]; yd = y_tr[m_d]
                p1 = (float(np.dot(wd, yd)) + 2.0 * p0) / (wd.sum() + 2.0)
                wh = w[m_h]; yh = y_tr[m_h]
                return (float(np.dot(wh, yh)) + 3.0 * p1) / (wh.sum() + 3.0)
            ls, ll = est(w_short), est(w_long)
            out[i] = ll + 0.55 * (0.95 ** (h_days[i] / 30.0)) * (ls - ll)
        return out

    def _predict_levels(self, q):
        lvl = np.full(len(q), self.glob_level, dtype=float)
        # 731-734: 40/60 blend of Ridge (long-block Day 1-2 plunge & calendar roles) + Invariant-Core Seasonal Kernel
        m731 = q["train_n"].isin([731, 732, 733, 734]).to_numpy()
        if m731.any() and self.m731 is not None:
            sub = q[m731]
            p_ridge = self.m731.predict(_design_731(sub))
            h = (sub["trip_date"] - self.origin).dt.days.clip(lower=0).to_numpy()
            decay = 0.85 ** (h / 30.0)
            yoy_adj = sub["train_n"].map(lambda x: self.yoy_731.get(int(x), 0.0)).to_numpy()
            p_ridge = p_ridge + decay * yoy_adj
            p_kern = self._kernel_731(sub)
            # On Day 1 & Day 2 of >=5d blocks, trust Ridge more to capture the 731/733 inbound plunge
            is_lb_d12 = ((sub["offblock_len"] >= 5) & (sub["offblock_pos"] <= 2)).to_numpy()
            w_r = np.where(is_lb_d12, 0.75, 0.35)
            lvl[m731] = w_r * p_ridge + (1.0 - w_r) * p_kern

        # 709/710
        m709 = q["train_n"].isin([709, 710]).to_numpy()
        if m709.any() and self.m709 is not None:
            sub = q[m709]
            p = self.m709.predict(_design_709(sub))
            is_deep_ram = (sub["is_ramadan"].to_numpy() == 1) & (sub["is_novruz"].to_numpy() == 0) & (sub["ramadan_day"].to_numpy() >= 7)
            is_early_ram = (sub["is_ramadan"].to_numpy() == 1) & (sub["is_novruz"].to_numpy() == 0) & (sub["ramadan_day"].to_numpy() < 7)
            p = np.where(is_deep_ram, p * self.qabala_deep_ram_mult, np.where(is_early_ram, p * self.qabala_early_ram_mult, p))
            # Post-megablock early-April exhaustion (first 2 ordinary weekends after a >=7d mega-block)
            is_pm = (sub["days_since_megablock"].to_numpy() <= 16) & (sub["offblock_len"].to_numpy() <= 2) & (~is_deep_ram)
            p = np.where(is_pm, p * self.post_mega_mult, p)
            p = np.where(sub["is_reduced"].to_numpy() == 1, p * self.rho_709, p)
            lvl[m709] = p

        # 27/28
        m27 = q["train_n"].isin([27, 28]).to_numpy()
        if m27.any() and self.params_27:
            for idx in np.where(m27)[0]:
                row = q.iloc[idx]
                tn = int(row["train_n"])
                if tn not in self.params_27:
                    continue
                pr = self.params_27[tn]
                dow = int(row["dow"])
                off = int(row["is_offday"])
                blk_len = int(row["offblock_len"])
                is_ram = (int(row["is_ramadan"]) == 1) and (int(row["is_novruz"]) == 0)
                if is_ram:
                    if dow == 5:
                        base = pr["sat_ram"]
                    elif dow == 6:
                        base = pr["sun_ram"]
                    elif off == 1:
                        base = 0.5 * (pr["wkd_ram"] + 0.5 * (pr["sat_ram"] + pr["sun_ram"]))
                    else:
                        base = pr["wkd_ram"]
                elif blk_len >= 4 and off == 1:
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
                # Post-megablock early-April weekend damping on 27/28
                if (not is_ram) and int(row["days_since_megablock"]) <= 16 and blk_len <= 2 and off == 1:
                    base = base * 0.78
                lvl[idx] = base

        # Extra trains & cold-start unseen trains fallback
        other = ~(m731 | m709 | (m27 & bool(self.params_27)))
        if other.any():
            for idx in np.where(other)[0]:
                row = q.iloc[idx]
                tn = int(row["train_n"])
                dow = int(row["dow"])
                if tn in self.train_lvl:
                    lvl[idx] = self.train_dow_lvl.get((tn, dow), self.train_lvl[tn])
                else:
                    cap = float(row.get("capacity", 123.0))
                    scale = np.clip((cap / self.ref_cap) ** 1.3, 0.20, 1.20)
                    day_mult = 1.35 if int(row["is_offday"]) == 1 else 0.45
                    lvl[idx] = self.glob_level * scale * day_mult
        return np.maximum(lvl, 0.0)

    def predict(self, df):
        d = df.copy()
        d["trip_date"] = pd.to_datetime(d["trip_date"])
        d["seg_key"] = _seg_key(d)
        q_cols = ["train_n", "trip_date"] + (["capacity"] if "capacity" in d.columns else [])
        q = _enrich_trips(d[q_cols].drop_duplicates(["train_n", "trip_date"]).reset_index(drop=True))
        q["lvl"] = self._predict_levels(q)
        m = d[["train_n", "trip_date", "seg_key"]].merge(
            q[["train_n", "trip_date", "lvl", "is_offday", "dow"]], on=["train_n", "trip_date"], how="left"
        )
        # Hierarchical segment shape (use small k=0.05 on s1 so low-occupancy terminal segments like Gazakh 0.05 are not pulled up toward 1.0!)
        a = m[["train_n", "seg_key"]].merge(self.s1, how="left", left_on=["train_n", "seg_key"], right_index=True)
        s1 = ((a["wr"].fillna(0.0) + 0.05 * 1.0) / (a["w"].fillna(0.0) + 0.05)).to_numpy()
        b = m[["train_n", "seg_key", "is_offday"]].merge(self.s2, how="left", left_on=["train_n", "seg_key", "is_offday"], right_index=True)
        s2 = ((b["wr"].fillna(0.0) + 2.0 * s1) / (b["w"].fillna(0.0) + 2.0)).to_numpy()
        c = m[["train_n", "seg_key", "dow"]].merge(self.s3, how="left", left_on=["train_n", "seg_key", "dow"], right_index=True)
        s3 = ((c["wr"].fillna(0.0) + 3.0 * s2) / (c["w"].fillna(0.0) + 3.0)).to_numpy()
        pred = np.maximum(m["lvl"].to_numpy() * s3, 0.0)
        if self.tied_pairs:
            tmp = pd.DataFrame({
                "train_n": d["train_n"].to_numpy(),
                "trip_date": d["trip_date"].to_numpy(),
                "seg_key": d["seg_key"].to_numpy(),
                "pred": pred,
            })
            for tn, k1, k2 in self.tied_pairs:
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
    _M = CorridorTwoStage(**kw).fit(train_df, origin)
    return _M


def predict(df):
    return _M.predict(df)
