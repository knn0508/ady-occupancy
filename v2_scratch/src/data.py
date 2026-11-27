"""Raw data loader. Reads ../shared/data/raw (override with env ADY_DATA_DIR). Never writes data anywhere."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ADY_DATA_DIR", ROOT.parent / "shared" / "data" / "raw"))

GAZAKH = 304
WEST_731 = frozenset({304, 303, 301, 300, 298, 295})   # Qazax .. Gence (Gence = 295 is the leg junction)
TRAINS_731 = (731, 732, 733, 734)
TRAINS_QABALA = (27, 28, 709, 710)
TEST_TRAINS = (27, 28, 709, 710, 731, 732, 733, 734)


def add_keys(df):
    d = df.copy()
    d["trip_date"] = pd.to_datetime(d["trip_date"])
    d["seg_key"] = d["from_station_id"].astype(np.int64) * 10000 + d["to_station_id"].astype(np.int64)
    d["is_gazakh"] = ((d["from_station_id"] == GAZAKH) | (d["to_station_id"] == GAZAKH)).astype(int)
    d["is_west"] = (
        d["train_n"].isin(TRAINS_731)
        & d["from_station_id"].isin(WEST_731)
        & d["to_station_id"].isin(WEST_731)
    ).astype(int)
    return d


def load_raw(data_dir=None):
    p = Path(data_dir) if data_dir else DATA_DIR
    train = add_keys(pd.read_csv(p / "train.csv"))
    test = add_keys(pd.read_csv(p / "test.csv"))
    sample = pd.read_csv(p / "sample_submission.csv")
    return train, test, sample
