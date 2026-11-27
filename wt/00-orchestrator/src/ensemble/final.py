"""Final blend: mean(base GBMs) mixed with the alt model by per-train fixed weights.
Reads artifacts/test/*.parquet + data/raw/test.csv, writes artifacts/submissions/submission.csv.
Usage: python -m src.ensemble.final [--out PATH]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    cfg = json.loads((Path(__file__).parent / "final_config.json").read_text())
    names = cfg["base_models"] + [cfg["alt_model"]]
    X = pd.DataFrame({m: pd.read_parquet(ROOT / f"artifacts/test/{m}.parquet").set_index("id").pred
                      for m in names})
    t = pd.read_csv(ROOT / "data/raw/test.csv", usecols=["id", "train_n"]).set_index("id")
    sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    X = X.reindex(t.index)
    assert X.notna().all().all(), "missing test predictions"
    w = t.train_n.map(lambda x: cfg["w_alt_by_train"].get(str(x), cfg["w_alt_default"])).to_numpy()
    td = pd.read_csv(ROOT / "data/raw/test.csv", usecols=["id", "trip_date"]).set_index("id").reindex(t.index)
    dates = pd.to_datetime(td.trip_date)
    dow = dates.dt.day_of_week.to_numpy()
    cal = pd.read_parquet(ROOT / "data/processed/calendar.parquet").assign(date=lambda c: pd.to_datetime(c["date"]))
    off = dates.map(cal.set_index("date")["is_offday"]).fillna(0).to_numpy() == 1  # label-free calendar flag
    for tn, dt in cfg.get("w_alt_daytype", {}).items():  # Sat/Sun; Mon-Fri off-days (holidays); plain Mon-Fri
        m = (t.train_n == int(tn)).to_numpy()
        wk = dt.get("weekday_offday", dt["weekday"])
        w = np.where(m & (dow >= 5), dt["weekend"], np.where(m & off, wk, np.where(m, dt["weekday"], w)))
    p = (1 - w) * X[cfg["base_models"]].mean(axis=1).to_numpy() + w * X[cfg["alt_model"]].to_numpy()
    p = pd.Series(np.maximum(p, 0.0), index=t.index).reindex(sub["id"])  # clip >= 0 only
    assert p.notna().all() and len(p) == len(sub)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": sub["id"], "occupancy": p.to_numpy()}).to_csv(out, index=False)
    print(f"wrote {out} rows={len(p)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts/submissions/submission.csv"))
    main(ap.parse_args().out)
