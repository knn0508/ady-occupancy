"""Unit tests for metric, data keys, and pinned Azerbaijan calendar."""
import convertdate
import holidays
import numpy as np
import pandas as pd

from src.calendar_az import build_calendar, calendar_indexed
from src.data import WEST_731, add_keys, load_raw
from src.metric import wrmse


def test_wrmse_clips_negative_not_above_one():
    y = np.array([0.0, 1.2])
    p = np.array([-0.5, 1.2])
    n = np.array([10.0, 10.0])
    assert wrmse(y, p, n) == 0.0


def test_wrmse_weighting():
    y = np.array([0.0, 0.0])
    p = np.array([1.0, 0.0])
    n = np.array([1.0, 3.0])
    # weights = [1.0, 1/3], sum = 4/3 -> sqrt(1 / (4/3)) = sqrt(0.75)
    assert np.isclose(wrmse(y, p, n), np.sqrt(0.75), atol=1e-12)


def test_pinned_external_packages():
    assert holidays.__version__ == "0.91"
    assert convertdate.__version__ == "2.4.1"


def test_calendar_invariants():
    cal = build_calendar()
    assert len(cal) >= 970
    assert cal["event_phase"].between(0, 9).all()
    c = calendar_indexed()
    # Novruz 2026-03-20..24
    assert c.loc[pd.Timestamp("2026-03-20"), "is_novruz"] == 1
    assert c.loc[pd.Timestamp("2026-03-20"), "offblock_len"] >= 7
    # Deep Ramadan on 2026-03-07 (Ramadan 2026 starts ~Feb 18)
    assert c.loc[pd.Timestamp("2026-03-07"), "is_deep_ramadan"] == 1
    assert c.loc[pd.Timestamp("2026-03-20"), "is_deep_ramadan"] == 0


def test_add_keys_and_raw_shapes():
    train, test, sample = load_raw()
    assert len(test) == len(sample) == 8014
    assert {"seg_key", "is_gazakh", "is_west"}.issubset(train.columns)
    # Gence (295) to Agstafa (303) on 731 is west, non-Gazakh
    row = pd.DataFrame([{"train_n": 731, "trip_date": "2025-07-01", "from_station_id": 303, "to_station_id": 295}])
    k = add_keys(row)
    assert int(k["is_west"].iloc[0]) == 1
    assert int(k["is_gazakh"].iloc[0]) == 0
    assert 295 in WEST_731
