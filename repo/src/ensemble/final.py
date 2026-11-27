"""Final corridor-specialized convex blend + learned zero-stop station tying.
Reads artifacts/test/*.parquet + data/raw/test.csv, writes artifacts/submissions/submission.csv.
Usage: python -m src.ensemble.final [--out PATH]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAL_PATH = ROOT / "data/processed/calendar.parquet"


def _learn_tied_pairs(train_csv_path):
    """Detect zero-stop pass-through segment pairs (mean |occ_i - occ_j| < 1e-4) strictly from train.csv."""
    tr = pd.read_csv(
        train_csv_path,
        usecols=["train_n", "trip_date", "from_station_id", "to_station_id", "occupancy"],
    )
    tr["seg_key"] = tr["from_station_id"].astype(np.int64) * 10000 + tr["to_station_id"].astype(np.int64)
    pairs = []
    for tn, g in tr.groupby("train_n"):
        piv = g.pivot_table(index="trip_date", columns="seg_key", values="occupancy")
        cols = list(piv.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                both = piv[[cols[i], cols[j]]].dropna()
                if len(both) >= 30 and float((both.iloc[:, 0] - both.iloc[:, 1]).abs().mean()) < 1e-4:
                    pairs.append((int(tn), int(cols[i]), int(cols[j])))
    return pairs


def apply_blend(X, meta, cfg, tied_pairs=None, use_daytype=True):
    """Apply corridor-wise convex weights from cfg to prediction frame X (indexed by id)."""
    train_to_corr = {}
    for cname, tns in cfg["corridor_trains"].items():
        for tn in tns:
            train_to_corr[int(tn)] = cname

    pred = np.zeros(len(meta), dtype=float)
    tns = meta["train_n"].to_numpy(dtype=int)
    for cname, wmap in cfg["corridor_weights"].items():
        mask = np.array([train_to_corr.get(int(x)) == cname for x in tns], dtype=bool)
        if not mask.any():
            continue
        p = np.zeros(mask.sum(), dtype=float)
        for m, w in wmap.items():
            p += float(w) * X.loc[meta.index[mask], m].to_numpy(dtype=float)
        pred[mask] = p

    # Optional day-type regime refinement per corridor (label-free from calendar.parquet)
    dt_cfg = cfg.get("corridor_daytype_weights", {})
    if use_daytype and dt_cfg and "trip_date" in meta.columns and CAL_PATH.exists():
        cal = pd.read_parquet(CAL_PATH).assign(date=lambda c: pd.to_datetime(c["date"])).set_index("date")
        dates = pd.to_datetime(meta["trip_date"])
        is_off = dates.map(cal["is_offday"]).fillna(0).to_numpy(dtype=int) == 1
        is_ram = dates.map(cal["is_ramadan"]).fillna(0).to_numpy(dtype=int) == 1
        is_nov = dates.map(cal["is_novruz"]).fillna(0).to_numpy(dtype=int) == 1
        is_nr_off = is_off & (~is_ram | is_nov)
        for cname, regimes in dt_cfg.items():
            cmask = np.array([train_to_corr.get(int(x)) == cname for x in tns], dtype=bool)
            if not cmask.any():
                continue
            for rname, rmask in [("weekday_or_ramadan", cmask & (~is_nr_off)), ("non_ramadan_offday", cmask & is_nr_off)]:
                if rname in regimes and rmask.any():
                    p = np.zeros(rmask.sum(), dtype=float)
                    for m, w in regimes[rname].items():
                        p += float(w) * X.loc[meta.index[rmask], m].to_numpy(dtype=float)
                    pred[rmask] = p

    known = np.array([int(x) in train_to_corr for x in tns], dtype=bool)
    if (~known).any():
        p = np.zeros((~known).sum(), dtype=float)
        for m, w in cfg["default_weights"].items():
            p += float(w) * X.loc[meta.index[~known], m].to_numpy(dtype=float)
        pred[~known] = p

    pred = np.maximum(pred, 0.0)

    if tied_pairs and "from_station_id" in meta.columns and "to_station_id" in meta.columns:
        seg_key = meta["from_station_id"].astype(np.int64).to_numpy() * 10000 + meta["to_station_id"].astype(np.int64).to_numpy()
        tmp = pd.DataFrame({
            "train_n": tns,
            "trip_date": meta["trip_date"].astype(str).to_numpy(),
            "seg_key": seg_key,
            "pred": pred,
        })
        for tn, k1, k2 in tied_pairs:
            m1 = (tmp["train_n"] == tn) & (tmp["seg_key"] == k1)
            m2 = (tmp["train_n"] == tn) & (tmp["seg_key"] == k2)
            if m1.any() and m2.any():
                s1 = tmp.loc[m1].set_index("trip_date")["pred"]
                s2 = tmp.loc[m2].set_index("trip_date")["pred"]
                avg = 0.5 * (s1 + s2)
                tmp.loc[m1, "pred"] = tmp.loc[m1, "trip_date"].map(avg).fillna(tmp.loc[m1, "pred"]).to_numpy()
                tmp.loc[m2, "pred"] = tmp.loc[m2, "trip_date"].map(avg).fillna(tmp.loc[m2, "pred"]).to_numpy()
        pred = np.maximum(tmp["pred"].to_numpy(), 0.0)
    return pred


def main(out):
    cfg = json.loads((Path(__file__).parent / "final_config.json").read_text())
    names = cfg["models"]
    X = pd.DataFrame({
        m: pd.read_parquet(ROOT / f"artifacts/test/{m}.parquet").set_index("id").pred
        for m in names
    })
    meta = pd.read_csv(
        ROOT / "data/raw/test.csv",
        usecols=["id", "train_n", "trip_date", "from_station_id", "to_station_id"],
    ).set_index("id")
    sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    X = X.reindex(meta.index)
    assert X.notna().all().all(), "missing test predictions"
    tied = _learn_tied_pairs(ROOT / "data/raw/train.csv") if cfg.get("tie_zero_stop_pairs", False) else None
    p = pd.Series(apply_blend(X, meta, cfg, tied_pairs=tied, use_daytype=True), index=meta.index).reindex(sub["id"])
    assert p.notna().all() and len(p) == len(sub)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": sub["id"], "occupancy": p.to_numpy()}).to_csv(out, index=False)
    print(f"wrote {out} rows={len(p)} mean={p.mean():.4f} min={p.min():.4f} max={p.max():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts/submissions/submission.csv"))
    main(ap.parse_args().out)
