"""Statistical baseline: hierarchical shrunk historical mean with recency/season weights.

fit(train_df, origin) uses only rows with trip_date <= origin. predict(df) needs no labels.
Cells are shrunk from coarse to fine: pred = (sum_w*y + k*parent) / (sum_w + k).
"""
import numpy as np
import pandas as pd

CFG = dict(half_life=240.0, season_bonus=3.0, season_win=21, k=3.0, hol=True, regime=False)

# organisers: trains 709/710 ran with fewer local cars Apr-Nov 2025 (occupancy denominator unchanged)
REDUCED = ("2025-04-01", "2025-11-30")

# coarse -> fine
LEVELS = [
    ["train_n", "reg"],
    ["train_n", "reg", "dow"],
    ["train_n", "reg", "seg", "dow"],
    ["train_n", "reg", "seg", "dow", "hol"],
]


def _holiday_flag(dates):
    import holidays
    yrs = range(dates.dt.year.min(), dates.dt.year.max() + 2)
    h = holidays.country_holidays("AZ", years=yrs)
    d = dates.dt.date
    flag = d.map(lambda x: x in h)
    # day adjacent to a holiday behaves like a holiday-eve/return day
    near = d.map(lambda x: (x + pd.Timedelta(days=1)) in h or (x - pd.Timedelta(days=1)) in h)
    return flag.astype(int) * 2 + (near & ~flag).astype(int)


_CAL = None


def _cal_flag(dates, cols):
    """Calendar-based day type (label-free): bit per column in `cols` of data/processed/calendar.parquet."""
    global _CAL
    if _CAL is None:
        c = pd.read_parquet("data/processed/calendar.parquet")
        _CAL = c.assign(k=c["date"].astype(str).str[:10]).set_index("k")
    r = _CAL.reindex(pd.to_datetime(dates).dt.strftime("%Y-%m-%d"))
    out = np.zeros(len(r), dtype=int)
    for i, c in enumerate(cols):
        out += (r[c].fillna(False).astype(bool).to_numpy().astype(int)) << i
    return out


def _prep(df, cfg):
    d = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df["trip_date"])
    d["train_n"] = df["train_n"].to_numpy()
    d["seg"] = df["from_station_id"].astype(str).to_numpy() + "_" + df["to_station_id"].astype(str).to_numpy()
    d["dow"] = dt.dt.dayofweek.to_numpy()
    if cfg["hol"] == "cal":
        d["hol"] = _cal_flag(dt, cfg.get("hol_cols", ["is_holiday"]))
    else:
        d["hol"] = _holiday_flag(dt).to_numpy() if cfg["hol"] else 0
    d["date"] = dt
    d["reg"] = 0
    if cfg.get("regime"):
        m = df["train_n"].isin([709, 710]).to_numpy() & (dt >= REDUCED[0]).to_numpy() & (dt <= REDUCED[1]).to_numpy()
        d["reg"] = m.astype(int)
    return d


class StatMean:
    def __init__(self, **kw):
        self.cfg = {**CFG, **kw}

    def fit(self, train_df, origin):
        c = self.cfg
        o = pd.Timestamp(origin)
        train_df = train_df[pd.to_datetime(train_df["trip_date"]) <= o]
        d = _prep(train_df, c)
        age = (o - d["date"]).dt.days.to_numpy()
        w = 0.5 ** (age / c["half_life"])
        self.origin = o
        self.d = d
        self.y = train_df["occupancy"].to_numpy()
        self.base_w = w
        self.glob = float(np.average(self.y, weights=w))
        return self

    def _tables(self, target_dates):
        """Weights depend on the target's season (day-of-year distance); built per distinct season anchor."""
        raise NotImplementedError

    def predict(self, df):
        c = self.cfg
        q = _prep(df, c)
        out = np.empty(len(df))
        doy_tr = self.d["date"].dt.dayofyear.to_numpy()
        # season weight depends on query month-window; group queries by week of year to keep it cheap
        qdoy = q["date"].dt.dayofyear.to_numpy()
        keys = qdoy // 7
        pos = pd.Series(np.arange(len(df)))
        for kk, idx in pos.groupby(keys).groups.items():
            idx = np.asarray(idx)
            centre = kk * 7 + 3
            dist = np.abs(doy_tr - centre)
            dist = np.minimum(dist, 365 - dist)
            w = self.base_w * (1 + c["season_bonus"] * (dist <= c["season_win"]))
            tmp = self.d.assign(w=w, wy=w * self.y)
            parent = pd.Series(self.glob, index=q.index[idx])
            for lv in LEVELS:
                g = tmp.groupby(lv, sort=False)[["w", "wy"]].sum()
                qq = q.iloc[idx][lv]
                m = qq.merge(g, how="left", left_on=lv, right_index=True)
                sw = m["w"].fillna(0).to_numpy()
                swy = m["wy"].fillna(0).to_numpy()
                parent = pd.Series((swy + c["k"] * parent.to_numpy()) / (sw + c["k"]), index=parent.index)
            out[idx] = parent.to_numpy()
        return np.maximum(out, 0.0)


_M = None


def fit(train_df, origin, **kw):
    global _M
    _M = StatMean(**kw).fit(train_df, origin)
    return _M


def predict(df):
    return _M.predict(df)
