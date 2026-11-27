"""Leak-free Event-Phase Analog Matcher (uses only trip_date <= origin).

Computes normalized multiplicative ratios gamma_{train, event_phase} relative to each train's
non-holiday baseline, shrunk toward 1.0 with pseudo-count k=2.0. Uses the consolidated
sample-rich event_phase taxonomy (amendment 1) so every phase has >= 5-20 historical trips.
"""
import numpy as np
import pandas as pd


class EventAnalogModel:
    def __init__(self, k=2.0, half_life=540.0):
        self.k = k
        self.half_life = half_life

    def fit(self, trips, origin, target_col="level"):
        o = pd.Timestamp(origin)
        t = trips[trips["trip_date"] <= o].copy()
        if len(t) == 0:
            self.phase_mult = {}
            self.mega_mid_mult = {}
            return self
        # Non-holiday baseline per (train_n, dow) shrunk to train mean
        nrm = t[t["offblock_len"] <= 2]
        t_base = nrm.groupby("train_n")[target_col].mean().to_dict()
        td_base = nrm.groupby(["train_n", "dow"])[target_col].mean().to_dict()
        base = np.array([
            td_base.get((int(tn), int(d)), t_base.get(int(tn), float(t[target_col].mean())))
            for tn, d in zip(t["train_n"], t["dow"])
        ])
        t["ratio"] = np.clip(t[target_col].to_numpy(dtype=float) / np.maximum(base, 0.05), 0.15, 2.5)
        t["w"] = 0.5 ** ((o - t["trip_date"]).dt.days.to_numpy(dtype=float) / self.half_life)
        t["wr"] = t["w"] * t["ratio"]

        self.phase_mult = {}
        for (tn, ep), g in t.groupby(["train_n", "event_phase"]):
            sw, swr = float(g["w"].sum()), float(g["wr"].sum())
            self.phase_mult[(int(tn), int(ep))] = (swr + self.k * 1.0) / (sw + self.k)

        self.mega_mid_mult = {}
        mm = t[t["is_mega_mid_wkd"] == 1]
        for tn, g in mm.groupby("train_n"):
            sw, swr = float(g["w"].sum()), float(g["wr"].sum())
            self.mega_mid_mult[int(tn)] = (swr + self.k * 1.0) / (sw + self.k)
        return self

    def multiplier(self, q):
        """Return multiplicative event-phase adjustment for query trip frame q."""
        out = np.ones(len(q), dtype=float)
        for i in range(len(q)):
            tn = int(q.iloc[i]["train_n"])
            ep = int(q.iloc[i]["event_phase"])
            if int(q.iloc[i]["is_mega_mid_wkd"]) == 1 and tn in self.mega_mid_mult:
                out[i] = self.mega_mid_mult[tn]
            elif ep >= 5:
                out[i] = self.phase_mult.get((tn, ep), 1.0)
        return out
