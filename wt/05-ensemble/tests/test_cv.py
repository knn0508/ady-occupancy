import pandas as pd
from src.common.cv import FOLDS, split


def test_no_overlap_and_no_future_in_train():
    df = pd.DataFrame({"trip_date": pd.date_range("2024-01-01", "2026-02-28").astype(str)})
    for k, f in FOLDS.items():
        tr, va = split(df, k)
        assert pd.to_datetime(tr["trip_date"]).max() <= pd.Timestamp(f["origin"])
        assert pd.to_datetime(va["trip_date"]).min() > pd.Timestamp(f["origin"])
        assert len(tr) and len(va)


def test_fold_scores_tt_filters_extra_trains():
    import numpy as np
    from src.common import cv
    v = pd.DataFrame({"train_n": [709, 74], "trip_date": ["2025-03-05"] * 2,
                      "occupancy": [0.5, 0.5], "n_segments": [1, 1]})
    s = cv.fold_scores_tt(v, np.array([0.5, 5.0]), "A")
    assert s["all"] == 0.0
