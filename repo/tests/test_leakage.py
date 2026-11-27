"""No-look-ahead tests. A model/feature builder at origin O must be unchanged when all rows after O
are removed (and when their labels are scrambled)."""
import importlib
import numpy as np
import pandas as pd
import pytest

from src.common import baseline

ORIGIN = "2025-02-28"


def _toy():
    rng = np.random.default_rng(0)
    d = pd.date_range("2024-12-01", "2025-04-30")
    rows = [dict(id=f"{t}_{x.date()}_{s}", train_n=t, trip_date=str(x.date()), segment_order=s,
                 n_segments=3, occupancy=rng.random())
            for x in d for t in (1, 2) for s in (1, 2, 3)]
    return pd.DataFrame(rows)


def test_baseline_ignores_future():
    df = _toy()
    past = df[pd.to_datetime(df.trip_date) <= ORIGIN]
    fut = df[pd.to_datetime(df.trip_date) > ORIGIN]
    p1 = baseline.predict(baseline.fit(df, ORIGIN), fut)
    scr = df.copy()
    scr.loc[pd.to_datetime(scr.trip_date) > ORIGIN, "occupancy"] = 99.0
    p2 = baseline.predict(baseline.fit(past, ORIGIN), fut)
    p3 = baseline.predict(baseline.fit(scr, ORIGIN), fut)
    assert np.allclose(p1, p2) and np.allclose(p1, p3)


def test_build_features_scrambled_future_labels():
    """Orchestrator-level check on real data, also with rows after origin removed."""
    import os
    if not os.path.exists("data/raw/train.csv"):
        pytest.skip("no data")
    from src.features import build_features
    df = pd.read_csv("data/raw/train.csv")
    full = build_features(df, ORIGIN)
    cut = build_features(df[pd.to_datetime(df.trip_date) <= ORIGIN], ORIGIN)
    pd.testing.assert_frame_equal(full.loc[cut.index], cut, check_dtype=False)


@pytest.mark.parametrize("mod", ["stat_mean", "two_stage", "routed", "corridor_ts", "trip_gbm"])
def test_alt_models_ignore_future(mod):
    import importlib, os
    if not os.path.exists("data/raw/train.csv"):
        pytest.skip("no data")
    m = importlib.import_module(f"src.models.alt.{mod}")
    df = pd.read_csv("data/raw/train.csv")
    d = pd.to_datetime(df.trip_date)
    fut = df[(d > ORIGIN) & (d <= "2025-06-30")]
    m.fit(df[d <= ORIGIN], ORIGIN)
    p_cut = m.predict(fut)
    scr = df.copy(); scr.loc[d > ORIGIN, "occupancy"] = 9.0
    m.fit(scr, ORIGIN)
    assert np.allclose(p_cut, m.predict(fut))
