"""Routed alt model: damped-trend two-stage for all trains; regime-aware long-memory config for 709/710."""
import numpy as np
from .two_stage import TwoStage

OFFDAY = False
GENERAL = dict(hol_mult=False, half_life=150, k_shape=1, regime=True, damp=True, phi=0.95, alpha=0.5, offday=OFFDAY, lvl_hol="cal", hol_cols=["is_holiday", "is_school_break"])
SPECIAL = dict(hol_mult=False, half_life=400, season_bonus=8, k_shape=1, regime=True, damp=False, lvl_hol="cal", hol_cols=["is_holiday", "is_school_break"])
SPECIAL_TRAINS = (709, 710)
_G = _S = None


def fit(train_df, origin, **kw):
    global _G, _S
    _G = TwoStage(**{**GENERAL, **kw}).fit(train_df, origin)
    _S = TwoStage(**SPECIAL).fit(train_df[train_df["train_n"].isin(SPECIAL_TRAINS)], origin)
    return _G


def predict(df):
    p = _G.predict(df)
    m = df["train_n"].isin(SPECIAL_TRAINS).to_numpy()
    if m.any():
        p[m] = _S.predict(df[m])
    return p
