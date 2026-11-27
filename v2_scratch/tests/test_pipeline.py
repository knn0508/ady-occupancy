"""End-to-end submission, ensemble config, and spatial-invariant verification tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cv import FINAL_ORIGIN
from src.data import ROOT, load_raw
from src.spatial import learn_tied_groups


def test_submission_and_invariants():
    sub_path = ROOT / "artifacts" / "submissions" / "submission_v2.csv"
    cfg_path = ROOT / "configs" / "ensemble.json"
    if not sub_path.exists():
        pytest.skip("Run `python -m src.run_all` first to generate submission_v2.csv")

    train, test, sample = load_raw()
    sub = pd.read_csv(sub_path)
    assert list(sub.columns) == ["id", "occupancy"]
    assert len(sub) == len(sample) == 8014
    assert (sub["id"].to_numpy() == sample["id"].to_numpy()).all()
    vals = sub["occupancy"].to_numpy(dtype=float)
    assert np.isfinite(vals).all()
    assert (vals >= 0.0).all()

    # Check simplex weights in configs/ensemble.json
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for cname in ("c731", "c709", "c27"):
        w = np.array(list(cfg["final_weights"][cname].values()), dtype=float)
        assert (w >= -1e-9).all()
        assert np.isclose(w.sum(), 1.0, atol=1e-6)

    # Check exact zero-stop pass-through equality on test predictions (incl. 709/710 3-zone collapse)
    tr_hist = train[train["trip_date"] <= pd.Timestamp(FINAL_ORIGIN)]
    tied = learn_tied_groups(tr_hist)
    te = test.merge(sub, on="id", how="left")
    for tn, members in tied:
        sub_t = te[(te["train_n"] == tn) & te["seg_key"].isin(members)]
        if len(sub_t) == 0:
            continue
        spread = sub_t.groupby("trip_date")["occupancy"].agg(lambda s: float(s.max() - s.min()))
        assert (spread <= 1e-9).all(), f"Tied group broken for train {tn} members {members}"
