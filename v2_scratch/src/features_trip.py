"""Leak-free trip/leg-level feature builder (strictly trip_date <= origin).

Uses duration-adaptive leave-window-out (LWO) on history rows so training encodings never see
the row's own trip or adjacent days, while short-history trains keep real encodings.
"""
import numpy as np
import pandas as pd

from .calendar_az import calendar_indexed

TRIP_PROFILE_LEVELS = [
    ("t", ["train_n"]),
    ("td", ["train_n", "dow"]),
    ("tm", ["train_n", "month"]),
    ("tep", ["train_n", "event_phase"]),
    ("th", ["train_n", "is_holiday", "is_offday"]),
]

CAL_KEEP = [
    "dow", "month", "doy", "is_weekend", "is_holiday", "is_offday",
    "is_novruz", "is_eid_fitr", "is_eid_adha", "is_ramadan", "ramadan_day",
    "is_deep_ramadan", "is_early_ramadan", "is_summer_break", "is_winter_break",
    "is_winter_break_ext", "is_school_break", "is_bridge", "is_pre_offblock", "is_pre_megablock",
    "is_post_offblock", "offblock_len", "offblock_pos", "offblock_rem",
    "offblock_rel_pos", "is_long_block_start", "is_long_block_end",
    "day_role", "event_phase", "is_mega_mid_wkd", "days_to_holiday",
    "days_from_holiday", "days_to_eid_fitr", "days_since_megablock", "days_since_block5",
    "is_valentine_day", "is_uni_june_rush", "is_post_mega_wkd12", "is_ram_mega_mid_wkd",
    "is_primary_spring_break", "is_qabala_summer_dual", "is_ady_extra_qabala", "is_ady_extra_agstafa",
]


def attach_calendar(trips):
    cal = calendar_indexed()
    t = trips.copy()
    t["trip_date"] = pd.to_datetime(t["trip_date"])
    c = cal.reindex(t["trip_date"])
    for col in CAL_KEEP:
        t[col] = c[col].to_numpy()
    return t


def _lwo_sums(q, hist, keys, win_map, y_col):
    day = lambda x: (x["trip_date"] - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    allk = pd.concat([hist[keys], q[keys]]).drop_duplicates()
    allk["_g"] = np.arange(len(allk))
    hg = hist[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    qg = q[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    B = 100000
    hp = hg.astype(np.int64) * B + day(hist)
    o = np.argsort(hp, kind="stable")
    hp = hp[o]
    y = hist[y_col].to_numpy(dtype=float)[o]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    qp = qg.astype(np.int64) * B + day(q)
    w_arr = q["train_n"].map(win_map).fillna(45).to_numpy().astype(np.int64)
    lo = np.searchsorted(hp, qp - w_arr, "left")
    hi = np.searchsorted(hp, qp + w_arr, "right")
    return cs[hi] - cs[lo], (hi - lo).astype(float)


def build_trip_features(q, hist, origin, y_col="level", loo=False, include_ramadan_cal=True):
    """Build numeric + categorical trip features for query table q using history hist (<= origin)."""
    o = pd.Timestamp(origin)
    h = hist[hist["trip_date"] <= o].copy()
    span = h.groupby("train_n")["trip_date"].agg(lambda s: (s.max() - s.min()).days)
    win_map = np.clip((0.20 * span).round(), 9, 45).astype(int).to_dict()
    gmean = float(h[y_col].mean())
    K = 4.0

    out = {}
    for name, keys in TRIP_PROFILE_LEVELS:
        g = h.groupby(keys)[y_col].agg(["sum", "count"])
        m = q[keys].merge(g, left_on=keys, right_index=True, how="left")
        s = m["sum"].fillna(0.0).to_numpy(dtype=float)
        c = m["count"].fillna(0.0).to_numpy(dtype=float)
        if loo:
            sw, cw = _lwo_sums(q, h, keys, win_map, y_col)
            s = s - sw
            c = c - cw
        out[name + "_s"], out[name + "_c"] = s, c

    f = pd.DataFrame(index=q.index)
    f["t_mean"] = (out["t_s"] + K * gmean) / (out["t_c"] + K)
    f["td_mean"] = (out["td_s"] + K * f["t_mean"]) / (out["td_c"] + K)
    f["tm_mean"] = (out["tm_s"] + K * f["t_mean"]) / (out["tm_c"] + K)
    f["tep_mean"] = (out["tep_s"] + K * f["t_mean"]) / (out["tep_c"] + K)
    f["th_mean"] = (out["th_s"] + K * f["t_mean"]) / (out["th_c"] + K)

    # Last year same day & +-7d window (strictly <= origin)
    h_ly = h[["train_n", "trip_date", y_col]].drop_duplicates(["train_n", "trip_date"])
    ly = q[["train_n"]].copy()
    ly["trip_date"] = q["trip_date"] - pd.Timedelta(days=364)
    f["ly_same_day"] = ly.merge(h_ly, on=["train_n", "trip_date"], how="left")[y_col].to_numpy()
    acc = np.zeros(len(q))
    cnt = np.zeros(len(q))
    for off in range(-7, 8):
        qq = q[["train_n"]].copy()
        qq["trip_date"] = q["trip_date"] - pd.Timedelta(days=364 + off)
        v = qq.merge(h_ly, on=["train_n", "trip_date"], how="left")[y_col].to_numpy()
        ok = ~np.isnan(v)
        acc[ok] += v[ok]
        cnt[ok] += 1
    f["ly_win_mean"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    # YoY growth & recent 56d level (strictly <= origin)
    w56 = pd.Timedelta(days=56)
    cur = h[h["trip_date"] > o - w56].groupby("train_n")[y_col].mean()
    prev = h[
        (h["trip_date"] > o - w56 - pd.Timedelta(days=364))
        & (h["trip_date"] <= o - pd.Timedelta(days=364))
    ].groupby("train_n")[y_col].mean()
    ratio = (cur / prev).clip(0.6, 1.8)
    f["yoy_ratio"] = q["train_n"].map(ratio).to_numpy()
    f["recent_level"] = q["train_n"].map(cur).to_numpy()
    f["ly_yoy_anchor"] = f["ly_win_mean"] * f["yoy_ratio"].fillna(1.0)

    # Smooth Fourier annual harmonics & horizon
    doy = q["doy"].to_numpy(dtype=float)
    for k_h in (1, 2, 3):
        ang = 2.0 * np.pi * k_h * doy / 365.25
        f[f"sin_doy_{k_h}"], f[f"cos_doy_{k_h}"] = np.sin(ang), np.cos(ang)
    f["horizon"] = (q["trip_date"] - o).dt.days.clip(lower=0).to_numpy()
    f["train_n"] = q["train_n"].to_numpy()
    f["is_outbound"] = q["train_n"].isin([710, 732, 734, 27]).astype(int).to_numpy()

    cal_cols = [
        "dow", "month", "doy", "is_weekend", "is_holiday", "is_offday",
        "is_novruz", "is_eid_fitr", "is_eid_adha", "is_summer_break",
        "is_winter_break", "is_school_break", "is_bridge", "is_pre_offblock", "is_pre_megablock",
        "is_post_offblock", "offblock_len", "offblock_pos", "offblock_rem",
        "offblock_rel_pos", "is_long_block_start", "is_long_block_end",
        "day_role", "event_phase", "is_mega_mid_wkd", "days_to_holiday",
        "days_from_holiday", "days_since_megablock", "days_since_block5",
        "is_uni_june_rush", "is_post_mega_wkd12", "is_ram_mega_mid_wkd",
        "is_primary_spring_break", "is_ady_extra_agstafa",
    ]
    if include_ramadan_cal:
        cal_cols += ["is_ramadan", "ramadan_day", "is_deep_ramadan", "is_early_ramadan", "days_to_eid_fitr"]
    for col in cal_cols:
        f[col] = q[col].to_numpy()

    is_out = f["is_outbound"].to_numpy()
    f["dir_block_start"] = np.where(is_out == 1, f["is_long_block_start"], -f["is_long_block_start"])
    f["dir_block_end"] = np.where(is_out == 1, -f["is_long_block_end"], f["is_long_block_end"])
    f["dir_rel_block_pos"] = np.where(
        f["offblock_rel_pos"] >= 0,
        np.where(is_out == 1, 1.0 - f["offblock_rel_pos"], f["offblock_rel_pos"]),
        -1.0,
    )
    return f
