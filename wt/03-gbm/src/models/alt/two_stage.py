"""Two-stage alt model: trip-level demand x segment shape (shrunk).

Stage 1: trip mean occupancy via StatMean on a trip-level frame, times a pooled holiday multiplier.
Stage 2: per (train_n, segment[, weekend]) ratio y / trip_mean, recency weighted, shrunk toward 1.
Uses only rows with trip_date <= origin.
"""
import numpy as np
import pandas as pd

from .stat_mean import StatMean, _holiday_flag

CFG = dict(half_life=240.0, season_bonus=3.0, k=3.0, k_shape=5.0, shape_hl=365.0, hol_mult=True, hol_k=30.0, regime=False,
           damp=False, hl_long=720.0, hl_short=45.0, alpha=1.0, phi=0.8,
           lvl_hol=False, hol_cols=["is_holiday"],
           offday=False, off_k=3.0, off_gap=0.1, off_min=5)


def _trips(df):
    g = df.assign(from_station_id=0, to_station_id=0).groupby(["train_n", "trip_date"], as_index=False)
    return g.agg(occupancy=("occupancy", "mean"), n_segments=("n_segments", "first"),
                 from_station_id=("from_station_id", "first"), to_station_id=("to_station_id", "first"))


def _qtrips(df):
    return (df[["train_n", "trip_date"]].drop_duplicates().assign(from_station_id=0, to_station_id=0))


_CAL = None


def _offwd(dates):
    """True for public-holiday/day-off weekdays (calendar.parquet), False otherwise."""
    global _CAL
    if _CAL is None:
        c = pd.read_parquet("data/processed/calendar.parquet")
        _CAL = c.assign(k=c["date"].astype(str).str[:10]).set_index("k")
    k = pd.to_datetime(dates).dt.strftime("%Y-%m-%d")
    r = _CAL.reindex(k)
    return (r["is_offday"].fillna(False).astype(bool) & ~r["is_weekend"].fillna(False).astype(bool)).to_numpy()


class TwoStage:
    def __init__(self, **kw):
        self.cfg = {**CFG, **kw}

    def fit(self, train_df, origin):
        c = self.cfg
        o = pd.Timestamp(origin)
        df = train_df[pd.to_datetime(train_df["trip_date"]) <= o].copy()
        self.o = o
        tr = _trips(df)
        self.lvl = StatMean(half_life=c["half_life"], season_bonus=c["season_bonus"], k=c["k"], hol=c["lvl_hol"], hol_cols=c["hol_cols"], regime=c["regime"]).fit(tr, origin)
        self.lvl_s = self.lvl_l = None
        if c["damp"]:
            kw = dict(season_bonus=c["season_bonus"], k=c["k"], hol=c["lvl_hol"], hol_cols=c["hol_cols"], regime=c["regime"])
            self.lvl_s = StatMean(half_life=c["hl_short"], **kw).fit(tr, origin)
            self.lvl_l = StatMean(half_life=c["hl_long"], **kw).fit(tr, origin)
        # holiday-weekday -> weekend pull (lambda per train, shrunk to pooled)
        self.lam, self.lam0 = {}, 0.0
        if c["offday"]:
            t = tr[pd.to_datetime(tr["trip_date"]) >= "2024-06-14"].copy()
            t["off"] = _offwd(t["trip_date"])
            t["we"] = (pd.to_datetime(t["trip_date"]).dt.dayofweek >= 5).to_numpy()
            rows = []
            for n, g in t.groupby("train_n"):
                wk, we, of = g[~g.off & ~g.we], g[g.we], g[g.off]
                if len(wk) >= c["off_min"] and len(we) >= c["off_min"] and we.occupancy.mean() - wk.occupancy.mean() > c["off_gap"] and len(of):
                    lam = np.clip((of.occupancy.mean() - wk.occupancy.mean()) / (we.occupancy.mean() - wk.occupancy.mean()), 0, 1)
                    rows.append((n, lam, len(of)))
            if rows:
                big = [r for r in rows if r[2] >= 3]
                if big:
                    self.lam0 = sum(r[1] * r[2] for r in big) / sum(r[2] for r in big)
                for n, lam, k in rows:
                    self.lam[n] = (k * lam + c["off_k"] * self.lam0) / (k + c["off_k"])
        # pooled holiday multiplier from in-sample trip ratios
        self.hm = {0: 1.0, 1: 1.0, 2: 1.0}
        if c["hol_mult"]:
            base = self.lvl.predict(tr)
            f = _holiday_flag(pd.to_datetime(tr["trip_date"])).to_numpy()
            y = tr["occupancy"].to_numpy()
            for h in (1, 2):
                m = f == h
                n = m.sum()
                r = y[m].sum() / max(base[m].sum(), 1e-9) if n else 1.0
                self.hm[h] = (n * r + c["hol_k"]) / (n + c["hol_k"])
        # shape
        tm = df.groupby(["train_n", "trip_date"])["occupancy"].transform("mean")
        ok = (tm > 0.02).to_numpy()
        d = pd.DataFrame({
            "train_n": df["train_n"].to_numpy(),
            "seg": (df["from_station_id"].astype(str) + "_" + df["to_station_id"].astype(str)).to_numpy(),
            "we": (pd.to_datetime(df["trip_date"]).dt.dayofweek >= 4).astype(int).to_numpy(),
            "r": (df["occupancy"] / tm.where(tm > 0.02, np.nan)).to_numpy(),
            "w": 0.5 ** ((o - pd.to_datetime(df["trip_date"])).dt.days.to_numpy() / c["shape_hl"]),
        })[ok]
        d["wr"] = d["w"] * d["r"]
        self.s1 = d.groupby(["train_n", "seg"])[["w", "wr"]].sum()
        self.s2 = d.groupby(["train_n", "seg", "we"])[["w", "wr"]].sum()
        return self

    def _level(self, q):
        c = self.cfg
        if not c["damp"]:
            return self.lvl.predict(q)
        h = (pd.to_datetime(q["trip_date"]) - self.o).dt.days.clip(lower=0).to_numpy()
        ls, ll = self.lvl_s.predict(q), self.lvl_l.predict(q)
        return ll + c["alpha"] * c["phi"] ** (h / 30.0) * (ls - ll)

    def predict(self, df):
        c = self.cfg
        q = _qtrips(df)
        q["lvl"] = self._level(q)
        if c["offday"] and self.lam:
            off = _offwd(q["trip_date"])
            lam = q["train_n"].map(self.lam).fillna(0.0).to_numpy()
            m = off & (lam > 0)
            if m.any():
                qs = q[m]
                dt = pd.to_datetime(qs["trip_date"])
                sat = qs.assign(trip_date=(dt + pd.to_timedelta(5 - dt.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d"))
                sun = qs.assign(trip_date=(dt + pd.to_timedelta(6 - dt.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d"))
                we = 0.5 * (self._level(sat) + self._level(sun))
                cur = q.loc[m, "lvl"].to_numpy()
                q.loc[m, "lvl"] = cur + lam[m] * (we - cur)
        dt = pd.to_datetime(q["trip_date"])
        hf = _holiday_flag(dt).to_numpy()
        q["lvl"] = q["lvl"].to_numpy() * np.array([self.hm[h] for h in hf])
        m = df[["train_n", "trip_date"]].merge(q[["train_n", "trip_date", "lvl"]], how="left", on=["train_n", "trip_date"])
        key = pd.DataFrame({
            "train_n": df["train_n"].to_numpy(),
            "seg": (df["from_station_id"].astype(str) + "_" + df["to_station_id"].astype(str)).to_numpy(),
            "we": (pd.to_datetime(df["trip_date"]).dt.dayofweek >= 4).astype(int).to_numpy(),
        })
        a = key.merge(self.s1, how="left", left_on=["train_n", "seg"], right_index=True)
        s1 = ((a["wr"].fillna(0) + c["k_shape"] * 1.0) / (a["w"].fillna(0) + c["k_shape"])).to_numpy()
        b = key.merge(self.s2, how="left", left_on=["train_n", "seg", "we"], right_index=True)
        s2 = ((b["wr"].fillna(0) + c["k_shape"] * s1) / (b["w"].fillna(0) + c["k_shape"])).to_numpy()
        return np.maximum(m["lvl"].to_numpy() * s2, 0.0)


_M = None


def fit(train_df, origin, **kw):
    global _M
    _M = TwoStage(**kw).fit(train_df, origin)
    return _M


def predict(df):
    return _M.predict(df)
