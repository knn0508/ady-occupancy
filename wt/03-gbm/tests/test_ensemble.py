import json

import numpy as np
from pathlib import Path

import pandas as pd
import pytest

from src.ensemble import final

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "src/ensemble/final_config.json"


def test_weights_in_unit_interval():
    cfg = json.loads(CFG.read_text())
    ws = list(cfg["w_alt_by_train"].values()) + [cfg["w_alt_default"]]
    assert all(0.0 <= w <= 1.0 for w in ws)


def test_output_ids_match_sample_submission(tmp_path):
    cfg = json.loads(CFG.read_text())
    need = [ROOT / "data/raw/sample_submission.csv", ROOT / "data/raw/test.csv"] + [
        ROOT / f"artifacts/test/{m}.parquet" for m in cfg["base_models"] + [cfg["alt_model"]]]
    if not all(p.exists() for p in need):
        pytest.skip("data/test artifacts not available")
    out = tmp_path / "sub.csv"
    final.main(str(out))
    sub, ref = pd.read_csv(out), pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    assert sub["id"].tolist() == ref["id"].tolist()
    assert (sub["occupancy"] >= 0).all() and sub["occupancy"].notna().all()


def test_daytype_weights_valid_and_applied(tmp_path):
    cfg = json.loads(CFG.read_text())
    dt = cfg.get("w_alt_daytype", {})
    assert all(0.0 <= v <= 1.0 for d in dt.values() for v in d.values())
    need = [ROOT / "data/raw/test.csv"] + [
        ROOT / f"artifacts/test/{m}.parquet" for m in cfg["base_models"] + [cfg["alt_model"]]]
    if not dt or not all(p.exists() for p in need):
        pytest.skip("data/test artifacts not available")
    out = tmp_path / "sub.csv"
    final.main(str(out))
    sub = pd.read_csv(out).set_index("id")
    t = pd.read_csv(ROOT / "data/raw/test.csv", usecols=["id", "train_n", "trip_date"]).set_index("id")
    base = pd.DataFrame({m: pd.read_parquet(ROOT / f"artifacts/test/{m}.parquet").set_index("id").pred
                         for m in cfg["base_models"] + [cfg["alt_model"]]}).loc[t.index]
    cal = pd.read_parquet(ROOT / "data/processed/calendar.parquet").assign(date=lambda c: pd.to_datetime(c["date"])).set_index("date")
    tn, d = next(iter(dt.items()))
    dates = pd.to_datetime(t.trip_date)
    dow, off = dates.dt.day_of_week, dates.map(cal["is_offday"]).fillna(0) == 1
    masks = {"weekend": dow >= 5, "weekday_offday": (dow < 5) & off, "weekday": (dow < 5) & ~off}
    for name, dm in masks.items():
        m = (t.train_n == int(tn)) & dm
        if not m.any():
            continue
        w = d[name]
        exp = ((1 - w) * base.loc[m, cfg["base_models"]].mean(axis=1) + w * base.loc[m, cfg["alt_model"]]).clip(lower=0)
        assert np.allclose(sub.loc[m[m].index, "occupancy"], exp)
