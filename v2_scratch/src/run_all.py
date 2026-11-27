"""End-to-end deterministic training, validation, ensembling, and submission runner.

Usage:
    python -m src.run_all
    python -m src.run_all --seedcheck
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import pandas as pd

from .calendar_az import calendar_indexed
from .corridors.c27 import Corridor27Suite
from .corridors.c709 import Corridor709Suite
from .corridors.c731 import Corridor731Suite
from .cv import FINAL_ORIGIN, FOLDS, horizon_scores, rolling_27_28, split, summary
from .data import ROOT, TEST_TRAINS, TRAINS_731, load_raw
from .ensemble import build_submission, lofo_corridor_blend, save_ensemble_config
from .metric import wrmse


def _run_once(save_artifacts=True):
    t0 = time.perf_counter()
    train, test, sample = load_raw()

    oof_dir = ROOT / "artifacts" / "oof"
    test_dir = ROOT / "artifacts" / "test"
    if save_artifacts:
        oof_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forward-chaining Folds A / B / C for all 3 corridors
    oof_c731, oof_c709, oof_c27_folds = {}, {}, {}
    va_by_fold = {}
    for fold_name, cfg in FOLDS.items():
        tr, va = split(train, fold_name)
        va = va[va["train_n"].isin(TEST_TRAINS)].reset_index(drop=True)
        va_by_fold[fold_name] = va
        origin = cfg["origin"]

        va_731 = va[va["train_n"].isin(TRAINS_731)].reset_index(drop=True)
        if len(va_731) > 0:
            p731 = Corridor731Suite().fit(tr, origin).predict_all(va_731)
            df_p = va_731[["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            for nm, arr in p731.items():
                df_p[nm] = arr
            oof_c731[fold_name] = df_p
            if save_artifacts:
                df_p.to_parquet(oof_dir / f"c731_fold_{fold_name}.parquet", index=False)

        va_709 = va[va["train_n"].isin((709, 710))].reset_index(drop=True)
        if len(va_709) > 0:
            p709 = Corridor709Suite().fit(tr, origin).predict_all(va_709)
            df_p = va_709[["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            for nm, arr in p709.items():
                df_p[nm] = arr
            oof_c709[fold_name] = df_p
            if save_artifacts:
                df_p.to_parquet(oof_dir / f"c709_fold_{fold_name}.parquet", index=False)

        va_27 = va[va["train_n"].isin((27, 28))].reset_index(drop=True)
        if len(va_27) > 0:
            p27 = Corridor27Suite().fit(tr, origin).predict_all(va_27)
            df_p = va_27[["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            for nm, arr in p27.items():
                df_p[nm] = arr
            oof_c27_folds[fold_name] = df_p
            if save_artifacts:
                df_p.to_parquet(oof_dir / f"c27_fold_{fold_name}.parquet", index=False)

    # 2. Rolling Feb-2026 W1..W4 validation for 27/28
    oof_c27_roll = {}
    for wname, origin, tr, va in rolling_27_28(train):
        va = va.reset_index(drop=True)
        p27 = Corridor27Suite().fit(tr, origin).predict_all(va)
        df_p = va[["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
        for nm, arr in p27.items():
            df_p[nm] = arr
        oof_c27_roll[wname] = df_p
        if save_artifacts:
            df_p.to_parquet(oof_dir / f"c27_rolling_{wname}.parquet", index=False)

    # 3. Per-corridor LOFO convex ensembling
    fw_abc = {k: v["weight"] for k, v in FOLDS.items()}
    w731, lofo731, blend731 = lofo_corridor_blend(oof_c731, Corridor731Suite.MODEL_NAMES, fold_weights=fw_abc, l2=0.001)
    w709, lofo709, blend709 = lofo_corridor_blend(oof_c709, Corridor709Suite.MODEL_NAMES, fold_weights=fw_abc, l2=0.001)
    w27, lofo27, blend27_roll = lofo_corridor_blend(oof_c27_roll, Corridor27Suite.MODEL_NAMES, fold_weights=None, l2=0.001)

    weights_by_corridor = {"c731": w731, "c709": w709, "c27": w27}
    lofo_by_corridor = {"c731": lofo731, "c709": lofo709, "c27": lofo27}
    if save_artifacts:
        save_ensemble_config(weights_by_corridor, lofo_by_corridor, ROOT / "configs" / "ensemble.json")

    # Assemble overall Fold A/B/C LOFO blended predictions across test trains
    fold_overall = {}
    fold_all_scores = {}
    for fold_name, cfg in FOLDS.items():
        parts = []
        if fold_name in oof_c731:
            d = oof_c731[fold_name][["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            d["pred"] = blend731[fold_name]
            parts.append(d)
        if fold_name in oof_c709:
            d = oof_c709[fold_name][["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            d["pred"] = blend709[fold_name]
            parts.append(d)
        if fold_name in oof_c27_folds:
            d = oof_c27_folds[fold_name][["id", "train_n", "trip_date", "n_segments", "occupancy"]].copy()
            p = np.zeros(len(d), dtype=float)
            for nm, w in w27.items():
                p += float(w) * oof_c27_folds[fold_name][nm].to_numpy(dtype=float)
            d["pred"] = np.maximum(p, 0.0)
            parts.append(d)
        comb = pd.concat(parts, ignore_index=True)
        sc = horizon_scores(comb, comb["pred"], cfg["origin"])
        fold_overall[fold_name] = sc
        fold_all_scores[fold_name] = sc["all"]

    # 4. Final full-history fits at FINAL_ORIGIN = 2026-02-28
    tr_full = train[train["trip_date"] <= pd.Timestamp(FINAL_ORIGIN)].copy()
    test_preds = {}

    te_731 = test[test["train_n"].isin(TRAINS_731)].reset_index(drop=True)
    p_te_731 = Corridor731Suite().fit(tr_full, FINAL_ORIGIN).predict_all(te_731)
    df_te_731 = te_731[["id", "train_n", "trip_date", "n_segments"]].copy()
    for nm, arr in p_te_731.items():
        df_te_731[nm] = arr
    test_preds["c731"] = df_te_731

    te_709 = test[test["train_n"].isin((709, 710))].reset_index(drop=True)
    p_te_709 = Corridor709Suite().fit(tr_full, FINAL_ORIGIN).predict_all(te_709)
    df_te_709 = te_709[["id", "train_n", "trip_date", "n_segments"]].copy()
    for nm, arr in p_te_709.items():
        df_te_709[nm] = arr
    test_preds["c709"] = df_te_709

    te_27 = test[test["train_n"].isin((27, 28))].reset_index(drop=True)
    p_te_27 = Corridor27Suite().fit(tr_full, FINAL_ORIGIN).predict_all(te_27)
    df_te_27 = te_27[["id", "train_n", "trip_date", "n_segments"]].copy()
    for nm, arr in p_te_27.items():
        df_te_27[nm] = arr
    test_preds["c27"] = df_te_27

    if save_artifacts:
        for cname, df_t in test_preds.items():
            df_t.to_parquet(test_dir / f"{cname}_test.parquet", index=False)

    sub_path = ROOT / "artifacts" / "submissions" / "submission_v2.csv"
    sub = build_submission(tr_full, test, sample, test_preds, weights_by_corridor, sub_path)
    elapsed = time.perf_counter() - t0

    metrics = {
        "fold_overall": fold_overall,
        "summary": summary(fold_all_scores),
        "oof_c731": oof_c731,
        "oof_c709": oof_c709,
        "oof_c27_roll": oof_c27_roll,
        "blend731": blend731,
        "blend709": blend709,
        "blend27_roll": blend27_roll,
        "weights": weights_by_corridor,
        "elapsed_s": elapsed,
    }
    if save_artifacts:
        _write_report(metrics, test, sub, ROOT / "reports" / "evaluation_v2.md")
    return sub, metrics


def _write_report(metrics, test_df, sub_df, out_path):
    lines = ["# Evaluation Report — `v2_scratch`", ""]
    lines.append(f"- **Runtime:** {metrics['elapsed_s']:.1f}s")
    lines.append(f"- **Weighted Fold Summary (2A + B + C) / 4:** `{metrics['summary']:.5f}`")
    lines.append("")

    lines.append("## 1. Overall Forward-Chaining CV (Test Trains, LOFO Blended)")
    lines.append("| Fold | Origin | All wRMSE | Near (<=46d, Public LB twin) | Far (>46d, Private LB twin) |")
    lines.append("|---|---|---|---|---|")
    for fn, sc in metrics["fold_overall"].items():
        near = f"{sc['near']:.4f}" if "near" in sc else "-"
        far = f"{sc['far']:.4f}" if "far" in sc else "-"
        lines.append(f"| {fn} | {FOLDS[fn]['origin']} | **{sc['all']:.4f}** | **{near}** | {far} |")
    lines.append("")

    def _corridor_table(title, oof_dict, blend_dict, model_names, weights):
        lines.append(f"## {title}")
        fnames = list(oof_dict.keys())
        header = "| Model | " + " | ".join(fnames) + " | Mean | Final Weight |"
        lines.append(header)
        lines.append("|---|" + "---|" * (len(fnames) + 2))
        for nm in model_names:
            vals = [
                wrmse(oof_dict[f]["occupancy"], oof_dict[f][nm], oof_dict[f]["n_segments"])
                for f in fnames
            ]
            w_str = f"{weights.get(nm, 0.0):.3f}"
            lines.append(
                f"| `{nm}` | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {np.mean(vals):.4f} | {w_str} |"
            )
        b_vals = [
            wrmse(oof_dict[f]["occupancy"], blend_dict[f], oof_dict[f]["n_segments"])
            for f in fnames
        ]
        lines.append(
            "| **LOFO Blend** | " + " | ".join(f"**{v:.4f}**" for v in b_vals) + f" | **{np.mean(b_vals):.4f}** | 1.000 |"
        )
        lines.append("")

    _corridor_table(
        "2. Corridor 731–734 (Dual-Leg + Hybrid Segment)",
        metrics["oof_c731"], metrics["blend731"], Corridor731Suite.MODEL_NAMES, metrics["weights"]["c731"],
    )
    _corridor_table(
        "3. Corridor 709/710 (3-Zone Leisure)",
        metrics["oof_c709"], metrics["blend709"], Corridor709Suite.MODEL_NAMES, metrics["weights"]["c709"],
    )
    _corridor_table(
        "4. Corridor 27/28 (Rolling Feb 2026 W1–W4)",
        metrics["oof_c27_roll"], metrics["blend27_roll"], Corridor27Suite.MODEL_NAMES, metrics["weights"]["c27"],
    )

    # Test prediction summary by train_n x period (aggregates only, zero raw rows)
    te = test_df[["id", "train_n", "trip_date"]].merge(sub_df, on="id", how="left")
    cal = calendar_indexed()
    c = cal.reindex(te["trip_date"])
    te["period"] = np.where(
        te["trip_date"] <= pd.Timestamp("2026-03-19"), "1_Ramadan",
        np.where(
            te["trip_date"] <= pd.Timestamp("2026-03-30"), "2_NovruzEid",
            np.where(te["trip_date"] <= pd.Timestamp("2026-04-15"), "3_PostHol_Pub", "4_Private"),
        ),
    )
    piv = te.pivot_table(index="train_n", columns="period", values="occupancy", aggfunc="mean")
    lines.append("## 5. Test Prediction Aggregates (`submission_v2.csv`, Mean Occupancy by Train × Period)")
    cols = list(piv.columns)
    lines.append("| train_n | " + " | ".join(cols) + " | Overall Mean | Min | Max |")
    lines.append("|---|" + "---|" * (len(cols) + 3))
    for tn, row in piv.iterrows():
        sub_t = te.loc[te["train_n"] == tn, "occupancy"]
        lines.append(
            f"| {int(tn)} | "
            + " | ".join(f"{row[col]:.3f}" if pd.notna(row[col]) else "-" for col in cols)
            + f" | {sub_t.mean():.3f} | {sub_t.min():.3f} | {sub_t.max():.3f} |"
        )
    lines.append("")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seedcheck", action="store_true", help="Run twice back-to-back and verify exact determinism.")
    args = ap.parse_args()

    sub1, metrics = _run_once(save_artifacts=True)
    print(f"Summary wRMSE: {metrics['summary']:.5f} (elapsed {metrics['elapsed_s']:.1f}s)")
    for fn, sc in metrics["fold_overall"].items():
        print(f"  Fold {fn}: all={sc['all']:.4f} near={sc.get('near', float('nan')):.4f} far={sc.get('far', float('nan')):.4f}")
    b731 = {f: wrmse(metrics["oof_c731"][f]["occupancy"], metrics["blend731"][f], metrics["oof_c731"][f]["n_segments"]) for f in metrics["oof_c731"]}
    b709 = {f: wrmse(metrics["oof_c709"][f]["occupancy"], metrics["blend709"][f], metrics["oof_c709"][f]["n_segments"]) for f in metrics["oof_c709"]}
    b27 = {f: wrmse(metrics["oof_c27_roll"][f]["occupancy"], metrics["blend27_roll"][f], metrics["oof_c27_roll"][f]["n_segments"]) for f in metrics["oof_c27_roll"]}
    print("  c731 LOFO:", {k: round(v, 4) for k, v in b731.items()})
    print("  c709 LOFO:", {k: round(v, 4) for k, v in b709.items()})
    print("  c27  Roll:", {k: round(v, 4) for k, v in b27.items()}, f"mean={np.mean(list(b27.values())):.4f}")

    if args.seedcheck:
        sub2, _ = _run_once(save_artifacts=False)
        max_diff = float(np.max(np.abs(sub1["occupancy"].to_numpy() - sub2["occupancy"].to_numpy())))
        print(f"Seedcheck max_abs_diff = {max_diff:.12f}")
        assert max_diff == 0.0, f"Non-deterministic predictions! max_abs_diff={max_diff}"


if __name__ == "__main__":
    main()
