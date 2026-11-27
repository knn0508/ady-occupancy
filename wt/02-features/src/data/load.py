"""Clean loaders for train/test. Everyone uses these (never read raw CSV directly).

load_train() / load_test() -> DataFrame with typed columns plus:
  trip_id   : "<train_n>_<trip_date>"
  is_extra  : train_n in EXTRA_TRAINS (demand-peak trains, train only)
Build parquet cache with: python -m src.data.load
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
EXTRA_TRAINS = (71, 72, 73, 74, 735, 736)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trip_date"] = pd.to_datetime(df["trip_date"])
    for c in ("route", "direction", "from_station_name", "to_station_name", "departure_time"):
        df[c] = df[c].astype(str)
    df["trip_id"] = df["train_n"].astype(str) + "_" + df["trip_date"].dt.strftime("%Y-%m-%d")
    df["is_extra"] = df["train_n"].isin(EXTRA_TRAINS)
    return df.sort_values(["trip_date", "train_n", "segment_order"]).reset_index(drop=True)


def _load(name: str) -> pd.DataFrame:
    p = INTERIM / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return _clean(pd.read_csv(RAW / f"{name}.csv"))


def load_train() -> pd.DataFrame:
    return _load("train")


def load_test() -> pd.DataFrame:
    return _load("test")


def build_interim() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    for n in ("train", "test"):
        _clean(pd.read_csv(RAW / f"{n}.csv")).to_parquet(INTERIM / f"{n}.parquet", index=False)


if __name__ == "__main__":
    build_interim()
    print(load_train().shape, load_test().shape)
