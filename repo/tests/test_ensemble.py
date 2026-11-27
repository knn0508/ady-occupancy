import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ensemble import final

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "src/ensemble/final_config.json"


def test_corridor_weights_valid_simplex():
    cfg = json.loads(CFG.read_text())
    models = set(cfg["models"])
    for cname, wmap in list(cfg["corridor_weights"].items()) + [("default", cfg["default_weights"])]:
        assert set(wmap.keys()) <= models, f"unknown model in {cname}"
        assert all(0.0 <= float(w) <= 1.0 for w in wmap.values()), f"weight out of [0,1] in {cname}"
        assert np.isclose(sum(wmap.values()), 1.0, atol=1e-6), f"weights do not sum to 1 in {cname}"


def test_output_ids_match_sample_submission(tmp_path):
    cfg = json.loads(CFG.read_text())
    need = [ROOT / "data/raw/sample_submission.csv", ROOT / "data/raw/test.csv"] + [
        ROOT / f"artifacts/test/{m}.parquet" for m in cfg["models"]
    ]
    if not all(p.exists() for p in need):
        pytest.skip("data/test artifacts not available")
    out = tmp_path / "sub.csv"
    final.main(str(out))
    sub = pd.read_csv(out)
    ref = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    assert sub["id"].tolist() == ref["id"].tolist()
    assert (sub["occupancy"] >= 0).all() and sub["occupancy"].notna().all()


def test_corridor_blend_matches_config_without_tying():
    cfg = json.loads(CFG.read_text())
    need = [ROOT / "data/raw/test.csv"] + [ROOT / f"artifacts/test/{m}.parquet" for m in cfg["models"]]
    if not all(p.exists() for p in need):
        pytest.skip("data/test artifacts not available")
    meta = pd.read_csv(
        ROOT / "data/raw/test.csv",
        usecols=["id", "train_n", "trip_date", "from_station_id", "to_station_id"],
    ).set_index("id")
    X = pd.DataFrame({
        m: pd.read_parquet(ROOT / f"artifacts/test/{m}.parquet").set_index("id").pred
        for m in cfg["models"]
    }).loc[meta.index]
    p = pd.Series(final.apply_blend(X, meta, cfg, tied_pairs=None, use_daytype=False), index=meta.index)
    for cname, tns in cfg["corridor_trains"].items():
        m = meta["train_n"].isin(tns)
        exp = sum(w * X.loc[m, mod] for mod, w in cfg["corridor_weights"][cname].items()).clip(lower=0)
        assert np.allclose(p.loc[m], exp)
