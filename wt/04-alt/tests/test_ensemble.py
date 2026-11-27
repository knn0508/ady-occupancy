import json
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
