#!/usr/bin/env python
"""Check a submission file against test.csv before uploading.

Usage: python scripts/validate_submission.py --test data/raw/test.csv --sub submission.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--sub", required=True)
    a = ap.parse_args()

    test = pd.read_csv(a.test, usecols=["id"])
    sub = pd.read_csv(a.sub)
    errs = []
    if list(sub.columns) != ["id", "occupancy"]:
        errs.append(f"columns must be exactly ['id','occupancy'], got {list(sub.columns)}")
    else:
        if sub["id"].duplicated().any():
            errs.append(f"{int(sub['id'].duplicated().sum())} duplicate ids")
        missing = set(test["id"]) - set(sub["id"])
        extra = set(sub["id"]) - set(test["id"])
        if missing:
            errs.append(f"{len(missing)} test ids missing")
        if extra:
            errs.append(f"{len(extra)} unknown ids")
        occ = pd.to_numeric(sub["occupancy"], errors="coerce")
        if occ.isna().any():
            errs.append(f"{int(occ.isna().sum())} non-numeric/NaN occupancy values")
        elif not np.isfinite(occ).all():
            errs.append("non-finite occupancy values")
        else:
            print(f"rows={len(sub)} min={occ.min():.4f} mean={occ.mean():.4f} max={occ.max():.4f}")
            if (occ < 0).any():
                print(f"note: {int((occ < 0).sum())} negative values (treated as 0 by the scorer)")
    if errs:
        print("INVALID:\n- " + "\n- ".join(errs))
        sys.exit(1)
    print("OK: submission is valid")


if __name__ == "__main__":
    main()
