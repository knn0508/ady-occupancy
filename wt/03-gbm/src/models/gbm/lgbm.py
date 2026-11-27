"""LightGBM v1. Interface: fit(train_df, origin) / predict(df). Seeds + threads fixed."""
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.common.metric import sample_weight

SEED = 42
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              n_estimators=600, deterministic=True, force_row_wise=True, num_threads=2,
              random_state=SEED, verbose=-1)
TARGET = "raw"  # raw | sqrt | log1p (back-transformed in predict; clipped at >=0 only)
HALF_LIFE = None  # days; recency weight 0.5**(age/HALF_LIFE), age = origin - trip_date (>=0), None = off
DEP = True  # False => *_nodep variant: build_features(..., dep=False)
_CACHE = {}  # per-process feature cache (features depend only on df ids, origin, history)
DROP = []  # feature names to exclude (ablations)
CATS = ["route", "direction", "from_station_id", "to_station_id", "train_n"]


def _features(df, origin):
    key = (DEP, str(origin), len(df), int(pd.util.hash_pandas_object(df['id']).sum() % (1 << 62)),
           None if getattr(_features, 'hist', None) is None else len(_features.hist))
    if key not in _CACHE:
        _CACHE[key] = _features_raw(df, origin)
    return _CACHE[key].copy()


def _features_raw(df, origin):
    """Fallback features: static + calendar only (no target use => no look-ahead).
    Replaced by src.features.build_features once Agent 02 delivers it."""
    try:
        from src.features import build_features  # Agent 02
        hist = getattr(_features, "hist", None)
        if hist is not None:  # predict: history (<= origin) + rows to predict
            df2 = pd.concat([hist, df[~df["id"].isin(hist["id"])]], ignore_index=True)
        else:
            df2 = df
        kw = {} if DEP else {"dep": False}
        return build_features(df2, origin, **kw).loc[df["id"]].reset_index(drop=True)
    except (ImportError, AttributeError):
        pass
    d = pd.to_datetime(df["trip_date"])
    X = pd.DataFrame(index=range(len(df)))
    X["dow"], X["month"], X["doy"] = d.dt.dayofweek.values, d.dt.month.values, d.dt.dayofyear.values
    X["dom"], X["woy"] = d.dt.day.values, d.dt.isocalendar().week.astype(int).values
    X["t"] = (d - pd.Timestamp("2024-01-01")).dt.days.values
    X["hour"] = pd.to_datetime(df["departure_time"], format="%H:%M").dt.hour.values
    for c in ["segment_order", "n_segments", "capacity"]:
        X[c] = df[c].values
    X["seg_frac"] = df["segment_order"].values / df["n_segments"].values
    for c in CATS:
        X[c] = df[c].values
    return X


def _fwd(y):
    y = np.maximum(y, 0.0)
    return np.sqrt(y) if TARGET == "sqrt" else np.log1p(y) if TARGET == "log1p" else y


def _inv(z):
    return np.square(np.maximum(z, 0.0)) if TARGET == "sqrt" else np.expm1(z) if TARGET == "log1p" else z


def _recency(df, origin):
    if not HALF_LIFE:
        return 1.0
    age = (pd.Timestamp(origin) - pd.to_datetime(df["trip_date"])).dt.days.clip(lower=0).to_numpy()
    return 0.5 ** (age / HALF_LIFE)


class GBMBase:
    def fit(self, train_df, origin):
        train_df = train_df[pd.to_datetime(train_df["trip_date"]) <= pd.Timestamp(origin)]
        self.origin = origin
        _features.hist = None
        X = _features(train_df, origin)
        self.hist = train_df
        self.cats = [c for c in CATS if c in X.columns]
        for c in self.cats:
            X[c] = pd.Categorical(X[c].astype(str))
        self.levels = {c: X[c].cat.categories for c in self.cats}
        X = X.drop(columns=[c for c in DROP if c in X.columns])
        self.cols = list(X.columns)
        self._fit_model(X, _fwd(train_df["occupancy"].values), sample_weight(train_df["n_segments"]) * _recency(train_df, origin))
        return self

    def predict(self, df):
        _features.hist = self.hist
        try:
            X = _features(df, self.origin)[self.cols]
        finally:
            _features.hist = None
        for c in self.cats:
            X[c] = pd.Categorical(X[c].astype(str), categories=self.levels[c])
        return np.maximum(_inv(self._predict_model(X)), 0.0)


class LGBMModel(GBMBase):
    def _fit_model(self, X, y, w):
        self.m = lgb.LGBMRegressor(**PARAMS)
        self.m.fit(X, y, sample_weight=w, categorical_feature=self.cats)

    def _predict_model(self, X):
        return self.m.predict(X)


_model = None
def fit(train_df, origin):
    global _model
    _model = LGBMModel().fit(train_df, origin)
    return _model
def predict(df):
    return _model.predict(df)
