"""Per-train/segment/calendar error breakdown of an OOF file. Prints aggregates only."""
import sys
import numpy as np, pandas as pd

name = sys.argv[1] if len(sys.argv) > 1 else "lgbm_v4"
d = pd.read_csv("data/raw/train.csv")
o = pd.read_parquet(f"artifacts/oof/{name}.parquet")
c = pd.read_parquet("data/processed/calendar.parquet").set_index("date")
m = d.merge(o, on="id")
m["trip_date"] = pd.to_datetime(m.trip_date)
m["p"] = m.pred.clip(lower=0)
m["w"] = 1 / m.n_segments
m["se"] = m.w * (m.occupancy - m.p) ** 2
m["bias"] = m.w * (m.p - m.occupancy)
m = m.join(c[["is_offday", "is_holiday", "is_novruz", "is_school_break", "is_bridge"]], on="trip_date")
m["dow"] = m.trip_date.dt.dayofweek


def tab(key, top=None):
    g = m.groupby(key).agg(se=("se", "sum"), w=("w", "sum"), bias=("bias", "sum"), n=("id", "size"))
    g["rmse"] = np.sqrt(g.se / g.w); g["bias"] = g.bias / g.w; g["share_sse"] = g.se / m.se.sum()
    g = g.sort_values("share_sse", ascending=False)
    print(f"\n== {key}"); print(g[["n", "rmse", "bias", "share_sse"]].round(3).head(top).to_string())


print(name, "overall wRMSE", round(np.sqrt(m.se.sum() / m.w.sum()), 4))
for k in ["fold", "train_n", "route", ["fold", "train_n"], "dow", "is_holiday", "is_offday", "is_novruz",
          "is_school_break", "is_bridge", "segment_order"]:
    tab(k, 15)
m["lowhist"] = (m.route == "Gəncə-Qəbələ-Gəncə")
tab("lowhist")
