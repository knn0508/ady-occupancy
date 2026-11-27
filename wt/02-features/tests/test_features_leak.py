import os
import numpy as np
import pandas as pd
import pytest

from src.features import build_features

RAW = "data/raw/train.csv"


@pytest.mark.skipif(not os.path.exists(RAW), reason="no data")
def test_no_lookahead():
    d = pd.read_csv(RAW)
    o = "2025-02-28"
    a = build_features(d, o)
    d2 = d.copy()
    m = pd.to_datetime(d2.trip_date) > o
    d2.loc[m, "occupancy"] = np.random.default_rng(0).random(m.sum()) * 3
    b = build_features(d2, o)
    pd.testing.assert_frame_equal(a, b)
