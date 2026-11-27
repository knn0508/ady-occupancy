"""Strict no-look-ahead leakage tests across all feature builders and corridor suites.

For every component, predictions at origin O must be bit-for-bit identical (atol=1e-12) whether:
1. Full train_df is passed as-is,
2. All rows with trip_date > O have occupancy scrambled to 99.0, or
3. All rows with trip_date > O are dropped completely.
"""
import numpy as np
import pandas as pd

from src.analog import EventAnalogModel
from src.calendar_az import calendar_indexed
from src.corridors.c27 import Corridor27Suite
from src.corridors.c709 import Corridor709Suite
from src.corridors.c731 import Corridor731Suite
from src.data import load_raw
from src.features_trip import attach_calendar, build_trip_features
from src.spatial import LegShapeModel


def _three_views(train_df, origin):
    o = pd.Timestamp(origin)
    full = train_df.copy()
    scrambled = train_df.copy()
    scrambled.loc[scrambled["trip_date"] > o, "occupancy"] = 99.0
    dropped = train_df[train_df["trip_date"] <= o].copy()
    return full, scrambled, dropped


def test_trip_features_and_analog_no_leakage():
    train, _, _ = load_raw()
    origin = "2025-02-28"
    o = pd.Timestamp(origin)
    trips = train[train["train_n"] == 731].groupby(["train_n", "trip_date"], as_index=False)["occupancy"].mean()
    trips = attach_calendar(trips.rename(columns={"occupancy": "level"}))
    q = trips[(trips["trip_date"] > o) & (trips["trip_date"] <= pd.Timestamp("2025-03-31"))].copy()

    t_scram = trips.copy()
    t_scram.loc[t_scram["trip_date"] > o, "level"] = 99.0
    t_drop = trips[trips["trip_date"] <= o].copy()

    f1 = build_trip_features(q, trips, origin, y_col="level", loo=False)
    f2 = build_trip_features(q, t_scram, origin, y_col="level", loo=False)
    f3 = build_trip_features(q, t_drop, origin, y_col="level", loo=False)
    pd.testing.assert_frame_equal(f1, f2, check_exact=False, atol=1e-12)
    pd.testing.assert_frame_equal(f1, f3, check_exact=False, atol=1e-12)

    m1 = EventAnalogModel().fit(trips, origin).multiplier(q)
    m2 = EventAnalogModel().fit(t_scram, origin).multiplier(q)
    m3 = EventAnalogModel().fit(t_drop, origin).multiplier(q)
    assert np.allclose(m1, m2, atol=1e-12)
    assert np.allclose(m1, m3, atol=1e-12)


def test_leg_shape_no_leakage():
    train, _, _ = load_raw()
    origin = "2025-02-28"
    o = pd.Timestamp(origin)
    cal = calendar_indexed()
    sub = train[train["train_n"].isin((709, 710))].copy()
    lv = sub.groupby(["train_n", "trip_date"])["occupancy"].transform("mean")
    sub["leg_level"] = lv
    q = sub[(sub["trip_date"] > o) & (sub["trip_date"] <= pd.Timestamp("2025-03-31"))].copy()
    ones = np.ones(len(q))

    s_scram = sub.copy()
    s_scram.loc[s_scram["trip_date"] > o, ["occupancy", "leg_level"]] = 99.0
    s_drop = sub[sub["trip_date"] <= o].copy()

    p1 = LegShapeModel().fit(sub, origin, cal_df=cal).reconstruct(q, ones, cal_df=cal)
    p2 = LegShapeModel().fit(s_scram, origin, cal_df=cal).reconstruct(q, ones, cal_df=cal)
    p3 = LegShapeModel().fit(s_drop, origin, cal_df=cal).reconstruct(q, ones, cal_df=cal)
    assert np.allclose(p1, p2, atol=1e-12)
    assert np.allclose(p1, p3, atol=1e-12)


def test_corridor_731_no_leakage():
    train, _, _ = load_raw()
    origin = "2025-02-28"
    o = pd.Timestamp(origin)
    q = train[(train["train_n"].isin((731, 732, 733, 734))) & (train["trip_date"] > o) & (train["trip_date"] <= pd.Timestamp("2025-03-10"))].copy()
    full, scram, drop = _three_views(train, origin)
    p1 = Corridor731Suite().fit(full, origin).predict_all(q)
    p2 = Corridor731Suite().fit(scram, origin).predict_all(q)
    p3 = Corridor731Suite().fit(drop, origin).predict_all(q)
    for nm in Corridor731Suite.MODEL_NAMES:
        assert np.allclose(p1[nm], p2[nm], atol=1e-12), f"Leakage (scramble) in {nm}"
        assert np.allclose(p1[nm], p3[nm], atol=1e-12), f"Leakage (drop) in {nm}"


def test_corridor_709_no_leakage():
    train, _, _ = load_raw()
    origin = "2025-02-28"
    o = pd.Timestamp(origin)
    q = train[(train["train_n"].isin((709, 710))) & (train["trip_date"] > o) & (train["trip_date"] <= pd.Timestamp("2025-03-31"))].copy()
    full, scram, drop = _three_views(train, origin)
    p1 = Corridor709Suite().fit(full, origin).predict_all(q)
    p2 = Corridor709Suite().fit(scram, origin).predict_all(q)
    p3 = Corridor709Suite().fit(drop, origin).predict_all(q)
    for nm in Corridor709Suite.MODEL_NAMES:
        assert np.allclose(p1[nm], p2[nm], atol=1e-12), f"Leakage (scramble) in {nm}"
        assert np.allclose(p1[nm], p3[nm], atol=1e-12), f"Leakage (drop) in {nm}"


def test_corridor_27_no_leakage():
    train, _, _ = load_raw()
    origin = "2026-02-14"
    o = pd.Timestamp(origin)
    q = train[(train["train_n"].isin((27, 28))) & (train["trip_date"] > o) & (train["trip_date"] <= pd.Timestamp("2026-02-21"))].copy()
    full, scram, drop = _three_views(train, origin)
    p1 = Corridor27Suite().fit(full, origin).predict_all(q)
    p2 = Corridor27Suite().fit(scram, origin).predict_all(q)
    p3 = Corridor27Suite().fit(drop, origin).predict_all(q)
    for nm in Corridor27Suite.MODEL_NAMES:
        assert np.allclose(p1[nm], p2[nm], atol=1e-12), f"Leakage (scramble) in {nm}"
        assert np.allclose(p1[nm], p3[nm], atol=1e-12), f"Leakage (drop) in {nm}"
