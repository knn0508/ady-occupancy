import os
import pandas as pd
import pytest

from src.data import calendar as cal
from src.data.load import EXTRA_TRAINS, _clean

RAW = "data/raw/train.csv"


def test_calendar_invariants():
    c = cal.build()
    assert c.date.min() == pd.Timestamp("2024-01-01") and c.date.max() == pd.Timestamp("2026-06-30")
    assert c.date.is_unique and not c.isna().any().any()
    assert set(c[["is_holiday", "is_offday", "is_bridge", "is_ramadan"]].stack().unique()) <= {0, 1}
    d = c.set_index("date")
    assert d.loc["2025-01-01", "is_holiday"] == 1          # New Year
    assert d.loc["2025-03-01", "is_ramadan"] == 1          # 1 Ramadan 1446
    assert d.loc["2025-03-31", "is_ramadan"] == 0
    assert (c.loc[c.is_holiday == 1, "is_offday"] == 1).all()


def test_calendar_parquet_matches_pinned_build():
    if not os.path.exists(cal.OUT):
        pytest.skip("no calendar.parquet")
    old = pd.read_parquet(cal.OUT)
    new = cal.build()
    pd.testing.assert_frame_equal(old.drop(columns="holiday_name"), new.drop(columns="holiday_name"),
                                  check_dtype=False)


@pytest.mark.skipif(not os.path.exists(RAW), reason="no data")
def test_clean_loader():
    df = _clean(pd.read_csv(RAW))
    assert df.id.is_unique and df.trip_date.dtype.kind == "M"
    assert (df.trip_id == df.train_n.astype(str) + "_" + df.trip_date.dt.strftime("%Y-%m-%d")).all()
    assert df.loc[df.is_extra, "train_n"].isin(EXTRA_TRAINS).all()
    assert df.groupby("trip_id").n_segments.nunique().max() == 1
