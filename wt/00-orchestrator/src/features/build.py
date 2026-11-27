"""build_features(df, origin): leak-free features indexed by id.

df holds history AND rows to predict (train and/or test rows, `occupancy` may be NaN/absent
for rows to predict). Only rows with trip_date <= origin and a known occupancy are used as
history. Rows with trip_date <= origin get leave-one-trip-out profile encodings so their own
target never enters their features; rows after origin see the whole history.
"""
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 60           # days left out around a history row's date when encoding it
REDUCED_START, REDUCED_END = pd.Timestamp("2025-04-01"), pd.Timestamp("2025-11-30")
K_SHRINK = 5.0          # empirical-Bayes prior strength (pseudo-observations)
DAILY_START = pd.Timestamp("2024-06-14")   # daily service starts (weekend-only before)

# profile levels, coarse -> fine; each is shrunk towards its parent
LEVELS = [
    ("ts", ["train_n", "segment_order"]),
    ("tsd", ["train_n", "segment_order", "dow"]),
    ("tsm", ["train_n", "segment_order", "month"]),
    ("tsdm", ["train_n", "segment_order", "dow", "month"]),
    ("td", ["train_n", "dow"]),
    # holiday-type profile (CV TT .1174 -> .1136); a pooled station-pair profile hurt and was dropped
    ("tsh", ["train_n", "segment_order", "is_holiday", "is_offday"]),
]


def _static(d):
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
    t = d["departure_time"].str.split(":", expand=True).astype(float)
    f["dep_hour"] = t[0] + t[1] / 60.0   # row value: noisy in train, constant per train in test
    f["capacity"] = d["capacity"]
    f["dow"] = d["dow"]
    f["month"] = d["month"]
    f["doy"] = dt.dt.dayofyear
    f["is_weekend"] = (d["dow"] >= 5).astype(int)
    # 709/710 ran with fewer local cars 2025-04-01..2025-11-30 (organiser note); 0 for test months
    f["reduced_stock"] = (d["train_n"].isin([709, 710]) & (dt >= REDUCED_START) & (dt <= REDUCED_END)).astype(int)
    f["daily_regime"] = (dt >= DAILY_START).astype(int)
    return f


def _window_sums(d, hist, keys):
    """Sum/count of hist occupancy in the same group within +-WINDOW days of each d row's date."""
    day = lambda x: (x["trip_date"] - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    allk = pd.concat([hist[keys], d[keys]]).drop_duplicates()
    allk["_g"] = np.arange(len(allk))
    hg = hist[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    dg = d[keys].merge(allk, on=keys, how="left")["_g"].to_numpy()
    B = 100000
    hp = hg.astype(np.int64) * B + day(hist)
    o = np.argsort(hp, kind="stable")
    hp = hp[o]
    y = hist["occupancy"].to_numpy()[o]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    dp = dg.astype(np.int64) * B + day(d)
    lo = np.searchsorted(hp, dp - WINDOW, "left")
    hi = np.searchsorted(hp, dp + WINDOW, "right")
    return cs[hi] - cs[lo], (hi - lo).astype(float)


def _profiles(d, hist, loo):
    """Shrunk target encodings. loo: mask of rows in d that are history; their whole trip is left out."""
    out = {}
    gmean = hist["occupancy"].mean()
    for name, keys in LEVELS:
        g = hist.groupby(keys)["occupancy"].agg(["sum", "count"])
        m = d[keys].merge(g, left_on=keys, right_index=True, how="left")
        s = m["sum"].fillna(0.0).to_numpy()
        c = m["count"].fillna(0.0).to_numpy()
        # leave-window-out: for history rows drop all group rows within +-WINDOW days of the
        # row's date (includes its own trip), so train features look like val features
        # (nearest known day is ~horizon days away).
        s_w, c_w = _window_sums(d, hist, keys)
        s = s - np.where(loo, s_w, 0.0)
        c = c - np.where(loo, c_w, 0.0)
        c = c.astype(float)
        out[name + "_n"] = c
        out[name + "_raw"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        out[name + "_s"], out[name + "_c"] = s, c
    f = pd.DataFrame(out, index=d.index)
    # hierarchical shrinkage: global -> ts -> tsd / tsm -> tsdm
    parent = pd.Series(gmean, index=d.index)
    for name in ["ts", "tsd", "tsm"]:
        f[name + "_mean"] = (f[name + "_s"] + K_SHRINK * parent) / (f[name + "_c"] + K_SHRINK)
        if name == "ts":
            parent = f["ts_mean"]
    f["tsdm_mean"] = (f["tsdm_s"] + K_SHRINK * f["tsd_mean"]) / (f["tsdm_c"] + K_SHRINK)
    f["tsh_mean"] = (f["tsh_s"] + K_SHRINK * f["ts_mean"]) / (f["tsh_c"] + K_SHRINK)
    f["td_mean"] = (f["td_s"] + K_SHRINK * gmean) / (f["td_c"] + K_SHRINK)
    keep = [c for c in f.columns if c.endswith("_mean") or c.endswith("_n")]
    return f[keep]


def _last_year(d, hist):
    """Same train/segment 364 days earlier (same DOW) and +-7 day window mean 364 days earlier."""
    f = pd.DataFrame(index=d.index)
    key = ["train_n", "segment_order"]
    h = hist[key + ["trip_date", "occupancy"]]
    ly = d[key].copy()
    ly["trip_date"] = d["trip_date"] - pd.Timedelta(days=364)
    m = ly.merge(h.drop_duplicates(key + ["trip_date"]), on=key + ["trip_date"], how="left")
    f["ly_same_day"] = m["occupancy"].to_numpy()
    # +-7 day window: join on week offsets
    acc = np.zeros(len(d)); cnt = np.zeros(len(d))
    for off in range(-7, 8):
        q = d[key].copy()
        q["trip_date"] = d["trip_date"] - pd.Timedelta(days=364 + off)
        mm = q.merge(h.drop_duplicates(key + ["trip_date"]), on=key + ["trip_date"], how="left")
        v = mm["occupancy"].to_numpy()
        ok = ~np.isnan(v)
        acc[ok] += v[ok]; cnt[ok] += 1
    f["ly_win_mean"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return f


def _yoy(d, hist, origin):
    """Per-train YoY growth: last 56 days up to origin vs same window a year earlier."""
    w = pd.Timedelta(days=56)
    cur = hist[hist["trip_date"] > origin - w].groupby("train_n")["occupancy"].mean()
    prev = hist[(hist["trip_date"] > origin - w - pd.Timedelta(days=364)) &
                (hist["trip_date"] <= origin - pd.Timedelta(days=364))].groupby("train_n")["occupancy"].mean()
    ratio = (cur / prev).clip(0.3, 3.0)
    f = pd.DataFrame(index=d.index)
    f["yoy_ratio"] = d["train_n"].map(ratio).to_numpy()
    f["recent_level"] = d["train_n"].map(cur).to_numpy()
    return f


CAL_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "calendar.parquet"
CAL_DROP = ["date", "dow", "month", "day", "doy", "is_weekend", "holiday_name"]


def _calendar(d):
    """Agent 01's date-only calendar joined on trip_date (no test-batch information)."""
    c = pd.read_parquet(CAL_PATH).drop(columns=CAL_DROP[1:]).set_index("date")
    return c.reindex(d["trip_date"]).set_index(d.index).add_prefix("cal_")


def build_features(df, origin, dep=True):
    """dep=False drops the timetable-era columns (dep_hour, dep_hour_last): the *_nodep variant."""
    origin = pd.Timestamp(origin)
    d = df.copy()
    d["trip_date"] = pd.to_datetime(d["trip_date"])
    if "occupancy" not in d:
        d["occupancy"] = np.nan
    # hide every target after origin so nothing downstream can see it
    d.loc[d["trip_date"] > origin, "occupancy"] = np.nan
    d["dow"] = d["trip_date"].dt.dayofweek
    d["month"] = d["trip_date"].dt.month
    d = d.set_index("id", drop=False)
    cal = _calendar(d)
    d["is_holiday"], d["is_offday"] = cal["cal_is_holiday"].to_numpy(), cal["cal_is_offday"].to_numpy()
    hist = d[d["occupancy"].notna()]
    d["_y"] = d["occupancy"].fillna(0.0)
    loo = (d["occupancy"].notna()).to_numpy()
    feats = [_static(d), _profiles(d, hist, loo), _last_year(d, hist), _yoy(d, hist, origin)]
    f = pd.concat(feats, axis=1)
    f["horizon"] = (d["trip_date"] - origin).dt.days.clip(lower=0)
    f = pd.concat([f, _calendar(d)], axis=1)
    # per-train modal departure hour from history (same for train and test rows)
    mode = hist.assign(h=f.loc[hist.index, "dep_hour"].round(2)).groupby("train_n")["h"].agg(
        lambda x: x.mode().iloc[0])
    f["dep_hour_mode"] = d["train_n"].map(mode).fillna(f["dep_hour"]).to_numpy()
    last = hist.assign(h=f.loc[hist.index, "dep_hour"]).sort_values("trip_date").groupby("train_n")["h"].last()
    f["dep_hour_last"] = d["train_n"].map(last).fillna(f["dep_hour"]).to_numpy()
    if not dep:
        f = f.drop(columns=["dep_hour", "dep_hour_last"])
    return f


FEATURE_COLS = None  # all columns returned by build_features are model inputs
