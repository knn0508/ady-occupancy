"""build_features(df, origin): leak-free features indexed by id.

df holds history AND rows to predict (train and/or test rows, `occupancy` may be NaN/absent
for rows to predict). Only rows with trip_date <= origin and a known occupancy are used as
history. Rows with trip_date <= origin get duration-adaptive leave-window-out profile encodings
so their own target never enters their features (and short-history trains like 27/28 retain
history instead of being wiped out by +-60d); rows after origin see the whole history.
"""
from pathlib import Path

import numpy as np
import pandas as pd

MAX_WINDOW = 60       # max half-window left out around a history row's date
MIN_WINDOW = 9        # min half-window (used for short-history trains like 27/28)
REDUCED_START, REDUCED_END = pd.Timestamp("2025-04-01"), pd.Timestamp("2025-11-30")
K_SHRINK = 5.0        # empirical-Bayes prior strength (pseudo-observations)
DAILY_START = pd.Timestamp("2024-06-14")   # daily service starts (weekend-only before)
GAZAKH_STATION_ID = 304  # added 2025-06-15 on 731-734; excluded from invariant 12-seg core means

# profile levels, coarse -> fine; keyed by physical station pair `seg_key`
LEVELS = [
    ("t", ["train_n"]),
    ("ts", ["train_n", "seg_key"]),
    ("tsd", ["train_n", "seg_key", "dow"]),
    ("tsm", ["train_n", "seg_key", "month"]),
    ("tsdm", ["train_n", "seg_key", "dow", "month"]),
    ("td", ["train_n", "dow"]),
    ("tsh", ["train_n", "seg_key", "is_holiday", "is_offday"]),
    ("tsr", ["train_n", "seg_key", "day_role"]),
]

CAL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "calendar.parquet"
CAL_DROP = ["date", "dow", "month", "day", "doy", "is_weekend", "holiday_name"]


def _calendar(d):
    """Date-only calendar joined on trip_date (no test-batch information)."""
    c = pd.read_parquet(CAL_PATH).drop(columns=CAL_DROP[1:]).set_index("date")
    return c.reindex(d["trip_date"]).set_index(d.index).add_prefix("cal_")


def _static(d, cal):
    f = pd.DataFrame(index=d.index)
    dt = d["trip_date"]
    f["train_n"] = d["train_n"]
    f["route"] = d["route"].map(
        {"Bakı-Qəbələ-Bakı": 0, "Bakı-Qazax-Bakı": 1, "Gəncə-Qəbələ-Gəncə": 2}).fillna(-1)
    f["direction"] = d["direction"].map(
        {"Bakı-Qəbələ": 0, "Qəbələ-Bakı": 1, "Bakı-Qazax": 2, "Qazax-Bakı": 3,
         "Gəncə-Qəbələ": 4, "Qəbələ-Gəncə": 5}).fillna(-1)
    f["segment_order"] = d["segment_order"]
    f["n_segments"] = d["n_segments"]
    f["rel_pos"] = (d["segment_order"] - 1) / (d["n_segments"] - 1).clip(lower=1)
    f["from_station_id"] = d["from_station_id"]
    f["to_station_id"] = d["to_station_id"]
    f["seg_key"] = d["seg_key"]
    f["is_gazakh_seg"] = (
        (d["from_station_id"] == GAZAKH_STATION_ID) | (d["to_station_id"] == GAZAKH_STATION_ID)
    ).astype(int)
    t = d["departure_time"].str.split(":", expand=True).astype(float)
    f["dep_hour"] = t[0] + t[1] / 60.0
    f["capacity"] = d["capacity"]
    f["dow"] = d["dow"]
    f["month"] = d["month"]
    f["doy"] = dt.dt.dayofyear
    f["is_weekend"] = (d["dow"] >= 5).astype(int)
    # Smooth annual Fourier harmonics
    ang = 2.0 * np.pi * f["doy"] / 365.25
    f["sin_doy_1"], f["cos_doy_1"] = np.sin(ang), np.cos(ang)
    f["sin_doy_2"], f["cos_doy_2"] = np.sin(2.0 * ang), np.cos(2.0 * ang)
    # Regime flags
    f["reduced_stock"] = (d["train_n"].isin([709, 710]) & (dt >= REDUCED_START) & (dt <= REDUCED_END)).astype(int)
    f["daily_regime"] = (dt >= DAILY_START).astype(int)
    # Domain directional & single-row schedule features
    is_out = d["direction"].isin(["Bakı-Qəbələ", "Bakı-Qazax", "Gəncə-Qəbələ"]).astype(int).to_numpy()
    is_leis = d["train_n"].isin([27, 28, 709, 710]).astype(int).to_numpy()
    f["is_outbound"] = is_out
    f["is_leisure"] = is_leis
    off_len = cal["cal_offblock_len"].to_numpy()
    off_rel = cal["cal_offblock_rel_pos"].to_numpy()
    lb_start = cal["cal_is_long_block_start"].to_numpy()
    lb_end = cal["cal_is_long_block_end"].to_numpy()
    is_ram = cal["cal_is_ramadan"].to_numpy()
    # Deterministic single-row dual-run timetable flag for 709/710 (summer Jun-Aug, major >=4d blocks, weekday holidays, or reverse-day run)
    f["is_dual_709_710"] = (
        d["train_n"].isin([709, 710]).to_numpy()
        & (
            d["month"].isin([6, 7, 8]).to_numpy()
            | (off_len >= 4)
            | (d["dow"].to_numpy() < 5)
            | ((d["train_n"].to_numpy() == 709) & (d["dow"].to_numpy() == 5))
            | ((d["train_n"].to_numpy() == 710) & (d["dow"].to_numpy() == 6))
        )
    ).astype(int)
    # Directional x holiday-block tidal wave interactions
    f["dir_block_start"] = np.where(is_out == 1, lb_start, -lb_start)
    f["dir_block_end"] = np.where(is_out == 1, -lb_end, lb_end)
    f["dir_rel_block_pos"] = np.where(
        off_rel >= 0,
        np.where(is_out == 1, 1.0 - off_rel, off_rel),
        -1.0,
    )
    f["leisure_x_ramadan"] = is_leis * is_ram
    f["outbound_x_sat"] = is_out * (d["dow"].to_numpy() == 5)
    f["inbound_x_sun"] = (1 - is_out) * (d["dow"].to_numpy() == 6)
    return f


def _train_windows(hist):
    """Per-train leave-out half-window: adaptive to history span so 48-day trains (27/28) keep ~30+ trips."""
    span = hist.groupby("train_n")["trip_date"].agg(lambda s: (s.max() - s.min()).days)
    win = np.clip((0.20 * span).round(), MIN_WINDOW, MAX_WINDOW).astype(int)
    return win.to_dict()


def _window_sums(d, hist, keys, win_map, y_col="y_norm"):
    """Sum/count of hist y_col in the same group within +-W(train_n) days of each d row's date."""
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
    w_arr = d["train_n"].map(win_map).fillna(MAX_WINDOW).to_numpy().astype(np.int64)
    lo = np.searchsorted(hp, dp - w_arr, "left")
    hi = np.searchsorted(hp, dp + w_arr, "right")
    return cs[hi] - cs[lo], (hi - lo).astype(float)


def _normalize_hist_targets(hist):
    """Return copy of hist with y_norm = regime-adjusted occupancy (normalizes 709/710 reduced stock to normal)."""
    h = hist.copy()
    dt = h["trip_date"]
    m_709 = h["train_n"].isin([709, 710])
    m_red = m_709 & (dt >= REDUCED_START) & (dt <= REDUCED_END)
    m_nrm = m_709 & (~m_red)
    rho = 1.0
    if m_red.sum() >= 30 and m_nrm.sum() >= 30:
        rho = float(np.clip(h.loc[m_red, "occupancy"].mean() / max(h.loc[m_nrm, "occupancy"].mean(), 1e-6), 0.45, 1.05))
    h["y_norm"] = np.where(m_red, h["occupancy"] / rho, h["occupancy"])
    return h, rho


def _profiles(d, hist, loo):
    """Shrunk target encodings on regime-normalized history with adaptive leave-window-out."""
    h_norm, rho = _normalize_hist_targets(hist)
    win_map = _train_windows(h_norm)
    out = {}
    gmean = float(h_norm["y_norm"].mean())
    for name, keys in LEVELS:
        g = h_norm.groupby(keys)["y_norm"].agg(["sum", "count"])
        m = d[keys].merge(g, left_on=keys, right_index=True, how="left")
        s = m["sum"].fillna(0.0).to_numpy()
        c = m["count"].fillna(0.0).to_numpy()
        s_w, c_w = _window_sums(d, h_norm, keys, win_map, y_col="y_norm")
        s = s - np.where(loo, s_w, 0.0)
        c = c - np.where(loo, c_w, 0.0)
        c = c.astype(float)
        out[name + "_n"] = c
        out[name + "_s"], out[name + "_c"] = s, c
    f = pd.DataFrame(out, index=d.index)
    # Hierarchical shrinkage: global -> t -> ts -> tsd / tsm / tsh / tsr -> tsdm
    f["t_mean"] = (f["t_s"] + K_SHRINK * gmean) / (f["t_c"] + K_SHRINK)
    f["ts_mean"] = (f["ts_s"] + K_SHRINK * f["t_mean"]) / (f["ts_c"] + K_SHRINK)
    f["tsd_mean"] = (f["tsd_s"] + K_SHRINK * f["ts_mean"]) / (f["tsd_c"] + K_SHRINK)
    f["tsm_mean"] = (f["tsm_s"] + K_SHRINK * f["ts_mean"]) / (f["tsm_c"] + K_SHRINK)
    f["tsdm_mean"] = (f["tsdm_s"] + K_SHRINK * f["tsd_mean"]) / (f["tsdm_c"] + K_SHRINK)
    f["tsh_mean"] = (f["tsh_s"] + K_SHRINK * f["ts_mean"]) / (f["tsh_c"] + K_SHRINK)
    f["tsr_mean"] = (f["tsr_s"] + K_SHRINK * f["ts_mean"]) / (f["tsr_c"] + K_SHRINK)
    f["td_mean"] = (f["td_s"] + K_SHRINK * f["t_mean"]) / (f["td_c"] + K_SHRINK)
    # Apply estimated reduced-stock factor back to reduced_stock rows so profile matches target scale
    dt = d["trip_date"]
    is_red = (d["train_n"].isin([709, 710]) & (dt >= REDUCED_START) & (dt <= REDUCED_END)).to_numpy()
    if rho != 1.0 and is_red.any():
        for col in [c for c in f.columns if c.endswith("_mean")]:
            f[col] = np.where(is_red, f[col] * rho, f[col])
    keep = [c for c in f.columns if c.endswith("_mean") or c.endswith("_n")]
    return f[keep]


def _last_year(d, hist):
    """Same train/physical-station-pair 364 days earlier (same DOW) and +-7 day window mean."""
    h_norm, _ = _normalize_hist_targets(hist)
    f = pd.DataFrame(index=d.index)
    key = ["train_n", "seg_key"]
    h = h_norm[key + ["trip_date", "y_norm"]].drop_duplicates(key + ["trip_date"])
    ly = d[key].copy()
    ly["trip_date"] = d["trip_date"] - pd.Timedelta(days=364)
    m = ly.merge(h, on=key + ["trip_date"], how="left")
    f["ly_same_day"] = m["y_norm"].to_numpy()
    acc = np.zeros(len(d))
    cnt = np.zeros(len(d))
    for off in range(-7, 8):
        q = d[key].copy()
        q["trip_date"] = d["trip_date"] - pd.Timedelta(days=364 + off)
        mm = q.merge(h, on=key + ["trip_date"], how="left")
        v = mm["y_norm"].to_numpy()
        ok = ~np.isnan(v)
        acc[ok] += v[ok]
        cnt[ok] += 1
    f["ly_win_mean"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return f


def _yoy(d, hist, origin):
    """Per-train YoY growth computed on INVARIANT CORE SEGMENTS (excluding Gazakh 304 on 731-734)."""
    h_norm, _ = _normalize_hist_targets(hist)
    # Exclude Gazakh segment (added 2025-06-15) so 13-seg recent vs 12-seg prior year are apples-to-apples!
    core = h_norm[
        ~(
            h_norm["train_n"].isin([731, 732, 733, 734])
            & ((h_norm["from_station_id"] == GAZAKH_STATION_ID) | (h_norm["to_station_id"] == GAZAKH_STATION_ID))
        )
    ]
    w56 = pd.Timedelta(days=56)
    cur = core[core["trip_date"] > origin - w56].groupby("train_n")["y_norm"].mean()
    prev = core[
        (core["trip_date"] > origin - w56 - pd.Timedelta(days=364))
        & (core["trip_date"] <= origin - pd.Timedelta(days=364))
    ].groupby("train_n")["y_norm"].mean()
    ratio = (cur / prev).clip(0.5, 2.0)
    f = pd.DataFrame(index=d.index)
    f["yoy_ratio"] = d["train_n"].map(ratio).to_numpy()
    f["recent_level"] = d["train_n"].map(cur).to_numpy()
    return f


def build_features(df, origin, dep=True):
    """dep=False drops the timetable-era columns (dep_hour, dep_hour_last): the *_nodep variant."""
    origin = pd.Timestamp(origin)
    d = df.copy()
    d["trip_date"] = pd.to_datetime(d["trip_date"])
    if "occupancy" not in d:
        d["occupancy"] = np.nan
    # Hide every target after origin so nothing downstream can see it
    d.loc[d["trip_date"] > origin, "occupancy"] = np.nan
    d["dow"] = d["trip_date"].dt.dayofweek
    d["month"] = d["trip_date"].dt.month
    d["seg_key"] = d["from_station_id"].astype(np.int64) * 10000 + d["to_station_id"].astype(np.int64)
    d = d.set_index("id", drop=False)
    cal = _calendar(d)
    d["is_holiday"] = cal["cal_is_holiday"].to_numpy()
    d["is_offday"] = cal["cal_is_offday"].to_numpy()
    d["day_role"] = cal["cal_day_role"].to_numpy()
    d["is_ramadan"] = cal["cal_is_ramadan"].to_numpy()
    hist = d[d["occupancy"].notna()]
    loo = (d["occupancy"].notna()).to_numpy()
    feats = [_static(d, cal), _profiles(d, hist, loo), _last_year(d, hist), _yoy(d, hist, origin)]
    f = pd.concat(feats, axis=1)
    f["ly_yoy_anchor"] = f["ly_win_mean"] * f["yoy_ratio"].fillna(1.0)
    f["horizon"] = (d["trip_date"] - origin).dt.days.clip(lower=0)
    f = pd.concat([f, cal], axis=1)
    # Per-train modal and last departure hour from history
    mode = hist.assign(h=f.loc[hist.index, "dep_hour"].round(2)).groupby("train_n")["h"].agg(
        lambda x: x.mode().iloc[0]
    )
    f["dep_hour_mode"] = d["train_n"].map(mode).fillna(f["dep_hour"]).to_numpy()
    last = hist.assign(h=f.loc[hist.index, "dep_hour"]).sort_values("trip_date").groupby("train_n")["h"].last()
    f["dep_hour_last"] = d["train_n"].map(last).fillna(f["dep_hour"]).to_numpy()
    if not dep:
        f = f.drop(columns=["dep_hour", "dep_hour_last"])
    return f


FEATURE_COLS = None  # all columns returned by build_features are model inputs
