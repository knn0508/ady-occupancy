"""Deterministic Azerbaijan calendar, 2023-12-01..2026-07-31 (pure date arithmetic, no row/batch information).

Sources (all published before 2026-03-01):
- python-holidays==0.91 (PyPI 2026-02-16, MIT): AZ public holidays, substituted days off, computed Eid dates.
- convertdate==2.4.1 (PyPI 2026-02-08, MIT): Islamic calendar -> Ramadan day.
- Official pre-2026 AZ school break windows (autumn Nov 16-20, winter Jan 27-31, Novruz Mar 20-27,
  summer Jun 15-Sep 14) and New Year break Dec 30-Jan 7.
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import holidays
from convertdate import islamic

START, END = "2023-12-01", "2026-07-31"


def _next_dist(events, x, default, cap):
    """Days from each x to the next event >= x."""
    idx = np.searchsorted(events, x, side="left")
    out = np.full(len(x), default, dtype=float)
    ok = idx < len(events)
    out[ok] = (events[idx[ok]] - x[ok]) / np.timedelta64(1, "D")
    return np.minimum(out, cap).astype(int)


def _prev_dist(events, x, default, cap, strict=False):
    """Days from the last event <= x (or < x if strict) to x."""
    idx = np.searchsorted(events, x, side="left" if strict else "right") - 1
    out = np.full(len(x), default, dtype=float)
    ok = idx >= 0
    out[ok] = (x[ok] - events[idx[ok]]) / np.timedelta64(1, "D")
    return np.minimum(out, cap).astype(int)


@lru_cache(maxsize=1)
def build_calendar():
    days = pd.date_range(START, END)
    h = holidays.country_holidays("AZ", years=range(2023, 2027), language="en_US")
    c = pd.DataFrame({"date": days})
    c["dow"] = c.date.dt.dayofweek
    c["month"], c["day"], c["doy"] = c.date.dt.month, c.date.dt.day, c.date.dt.dayofyear
    names = c.date.dt.date.map(lambda d: h.get(d, "")).astype(str)
    c["is_holiday"] = (names != "").astype(int)
    work = set()
    for _, n in h.items():
        m = re.search(r"substituted from (\d\d)/(\d\d)/(\d{4})", n)
        if m:
            work.add(pd.Timestamp(int(m[3]), int(m[1]), int(m[2])))
    c["is_workday_on_weekend"] = c.date.isin(work).astype(int)
    c["is_weekend"] = (c.dow >= 5).astype(int)
    c["is_offday"] = (((c.is_weekend == 1) & (c.is_workday_on_weekend == 0)) | (c.is_holiday == 1)).astype(int)
    c["is_novruz"] = names.str.contains("Spring Festival").astype(int)
    c["is_eid_fitr"] = names.str.contains("Eid al-Fitr").astype(int)
    c["is_eid_adha"] = names.str.contains("Eid al-Adha").astype(int)
    isl = [islamic.from_gregorian(d.year, d.month, d.day) for d in c.date]
    c["is_ramadan"] = np.array([int(m == 9) for _, m, _ in isl])
    c["ramadan_day"] = np.array([int(dd) if m == 9 else 0 for _, m, dd in isl])

    md = c.month * 100 + c.day
    c["is_summer_break"] = ((md >= 615) & (md <= 914)).astype(int)
    c["is_winter_break"] = ((md >= 127) & (md <= 131)).astype(int)
    c["is_winter_break_ext"] = ((md >= 127) & (md <= 201)).astype(int)
    c["is_autumn_break"] = ((md >= 1116) & (md <= 1120)).astype(int)
    # Official Cabinet of Ministers Decree 2fd0ead491ea4043f2ef2d11ef331b5a.pdf (calendar_2026_pre_cutoff.csv):
    # May 1-5 additional spring school break for preschool & primary grades
    c["is_primary_spring_break"] = ((md >= 501) & (md <= 505)).astype(int)
    c["is_school_break"] = (
        (c.is_summer_break == 1) | (c.is_winter_break == 1) | (c.is_autumn_break == 1)
        | (c.is_primary_spring_break == 1)
        | (md >= 1230) | (md <= 107) | ((md >= 320) & (md <= 327))
    ).astype(int)
    c["is_valentine_day"] = (md == 214).astype(int)
    # Official ADY pre-cutoff schedule rules (ady_events_pre_cutoff.csv, all published <= 2026-02-25):
    # 1) Baku-Qabala (709/710) runs both directions on Sat & Sun from May 31 through Oct 10
    c["is_qabala_summer_dual"] = ((md >= 531) & (md <= 1010)).astype(int)
    # 2) Official ADY extra holiday trips on Baku-Qabala (2025-06-26..27, 2025-12-31..2026-01-04, 2026-03-20..30)
    c["is_ady_extra_qabala"] = (
        ((c.date >= pd.Timestamp("2025-06-26")) & (c.date <= pd.Timestamp("2025-06-27")))
        | ((c.date >= pd.Timestamp("2025-12-31")) & (c.date <= pd.Timestamp("2026-01-04")))
        | ((c.date >= pd.Timestamp("2026-03-20")) & (c.date <= pd.Timestamp("2026-03-30")))
    ).astype(int)
    # 3) Official ADY extra holiday relief trains on Baku-Aghstafa/Qazax (2025-12-26..2026-01-04, 2026-03-19..30)
    c["is_ady_extra_agstafa"] = (
        ((c.date >= pd.Timestamp("2025-12-26")) & (c.date <= pd.Timestamp("2026-01-04")))
        | ((c.date >= pd.Timestamp("2026-03-19")) & (c.date <= pd.Timestamp("2026-03-30")))
    ).astype(int)

    # off-day block geometry
    off = c["is_offday"].to_numpy()
    prev = np.r_[0, off[:-1]]
    nxt = np.r_[off[1:], 0]
    c["is_bridge"] = ((off == 0) & (prev == 1) & (nxt == 1)).astype(int)
    c["is_pre_offblock"] = ((off == 0) & (nxt == 1)).astype(int)
    c["is_post_offblock"] = ((off == 0) & (prev == 1)).astype(int)
    blk = (c["is_offday"] != c["is_offday"].shift()).cumsum()
    size = c.groupby(blk)["date"].transform("size").to_numpy()
    pos = (c.groupby(blk).cumcount() + 1).to_numpy()
    c["offblock_len"] = np.where(off == 1, size, 0)
    c["offblock_pos"] = np.where(off == 1, pos, 0)
    c["offblock_rem"] = np.where(off == 1, c["offblock_len"] - c["offblock_pos"] + 1, 0)
    c["offblock_rel_pos"] = np.where(
        off == 1, (c["offblock_pos"] - 1) / np.maximum(c["offblock_len"] - 1, 1), -1.0)
    c["is_long_block_start"] = ((c.offblock_len >= 3) & (c.offblock_pos <= 2)).astype(int)
    c["is_long_block_end"] = ((c.offblock_len >= 3) & (c.offblock_rem <= 2)).astype(int)
    # Never fire Ramadan depression inside a >=5d Novruz/Eid mega-block (e.g. 2025-03-27..30)
    # or on the eve of a >=5d mega-block (e.g. 2025-03-19 & 2026-03-19 where outbound holiday travel surges)
    nxt_len = np.r_[c["offblock_len"].to_numpy()[1:], 0]
    c["is_pre_megablock"] = ((off == 0) & (nxt_len >= 5)).astype(int)
    is_ram_non_mega = (
        (c.is_ramadan == 1) & (c.is_novruz == 0) & (c.is_eid_fitr == 0)
        & (c.offblock_len < 5) & (c.is_pre_megablock == 0)
    )
    c["is_deep_ramadan"] = (is_ram_non_mega & (c.ramadan_day >= 7)).astype(int)
    c["is_early_ramadan"] = (is_ram_non_mega & (c.ramadan_day < 7)).astype(int)

    L, P, R = c.offblock_len.to_numpy(), c.offblock_pos.to_numpy(), c.offblock_rem.to_numpy()
    pre, post = c.is_pre_offblock.to_numpy(), c.is_post_offblock.to_numpy()
    role = np.where(pre == 1, 1, 0)
    role = np.where(L == 1, 9, role)
    role = np.where((L == 2) & (P == 1), 2, role)
    role = np.where((L == 2) & (P == 2), 3, role)
    role = np.where((L >= 3) & (P >= 3) & (R >= 3), 6, role)
    role = np.where((L >= 3) & (P == 2), 5, role)
    role = np.where((L >= 3) & (P == 1), 4, role)
    role = np.where((L >= 3) & (R == 2) & (P > 1), 7, role)
    role = np.where((L >= 3) & (R == 1), 8, role)
    c["day_role"] = role.astype(int)
    # consolidated event phase (amendment 1: few, sample-rich phases)
    ep = np.zeros(len(c), dtype=int)                        # 0 plain workday
    ep = np.where(pre == 1, 1, ep)                           # 1 pre-offblock workday
    ep = np.where((post == 1) & (pre == 0), 2, ep)           # 2 post-offblock workday
    ep = np.where((L == 2) & (P == 1), 3, ep)                # 3 normal weekend day 1
    ep = np.where((L == 2) & (P == 2), 4, ep)                # 4 normal weekend day 2
    ep = np.where((L >= 3) & (P == 1), 5, ep)                # 5 block day 1
    ep = np.where((L >= 3) & (P == 2), 6, ep)                # 6 block day 2
    ep = np.where((L >= 3) & (P >= 3) & (R >= 3), 7, ep)     # 7 block middle
    ep = np.where((L >= 3) & (P >= 3) & (R <= 2), 8, ep)     # 8 block last two days
    ep = np.where(L == 1, 9, ep)                             # 9 single-day holiday
    c["event_phase"] = ep
    c["is_mega_mid_wkd"] = ((L >= 8) & (P >= 4) & (R >= 3) & (c.dow.to_numpy() < 5)).astype(int)

    x = c.date.to_numpy()
    hd = np.sort(c.date[c.is_holiday == 1].to_numpy())
    ef = np.sort(c.date[c.is_eid_fitr == 1].to_numpy())
    mega_end = np.sort(c.date[(c.offblock_len >= 7) & (c.offblock_rem == 1)].to_numpy())
    block5_end = np.sort(c.date[(c.offblock_len >= 5) & (c.offblock_rem == 1)].to_numpy())
    c["days_to_holiday"] = _next_dist(hd, x, 99, 99)
    c["days_from_holiday"] = _prev_dist(hd, x, 99, 99)
    c["days_to_eid_fitr"] = _next_dist(ef, x, 30, 30)
    c["days_since_megablock"] = _prev_dist(mega_end, x, 999, 999, strict=True)
    c["days_since_block5"] = _prev_dist(block5_end, x, 999, 999, strict=True)
    # AZ university spring semester ends May 31 -> June 1-14 exam/student return surge before June 15 school break
    c["is_uni_june_rush"] = ((md >= 601) & (md <= 614)).astype(int)
    # First 2 workdays immediately after a >=5d holiday block (intercity return rush on 731-734)
    c["is_post_mega_wkd12"] = (
        (c["days_since_block5"] >= 1) & (c["days_since_block5"] <= 2) & (c["is_offday"] == 0)
    ).astype(int)
    # Mid-block Ramadan weekday inside a >=7d mega-block (e.g. 2025-03-24..28 where fasting damps mid-block weekday travel)
    c["is_ram_mega_mid_wkd"] = (
        (c["offblock_len"] >= 7) & (c["offblock_pos"] >= 3) & (c["offblock_rem"] >= 3)
        & (c["dow"] < 5) & (c["is_ramadan"] == 1)
    ).astype(int)
    c["holiday_name"] = names
    return c


@lru_cache(maxsize=1)
def calendar_indexed():
    return build_calendar().set_index("date")
