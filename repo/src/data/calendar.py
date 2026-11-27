"""Build data/processed/calendar.parquet (2024-01-01..2026-06-30).

Source: python-holidays (MIT) AZ calendar (official public holidays + substituted days off,
Eid computed from the Islamic calendar), convertdate for Ramadan. School breaks are
approximate fixed windows (see docs/decisions/external-data.md). Pure date arithmetic only.
"""
import re
from pathlib import Path
import numpy as np, pandas as pd, holidays
from convertdate import islamic

OUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "calendar.parquet"


def build() -> pd.DataFrame:
    days = pd.date_range("2023-12-01", "2026-07-31")  # margin for days_to/from
    h = holidays.country_holidays("AZ", years=range(2023, 2027), language="en_US")
    c = pd.DataFrame({"date": days})
    c["dow"] = c.date.dt.dayofweek
    c["month"], c["day"], c["doy"] = c.date.dt.month, c.date.dt.day, c.date.dt.dayofyear
    names = c.date.dt.date.map(lambda d: h.get(d, ""))
    c["holiday_name"] = names
    c["is_holiday"] = (names != "").astype(int)
    c["is_dayoff_transfer"] = names.str.contains("Day off").astype(int)
    # weekend days that become working days (source of a substitution)
    work = set()
    for d, n in h.items():
        m = re.search(r"substituted from (\d\d)/(\d\d)/(\d{4})", n)
        if m:
            work.add(pd.Timestamp(int(m[3]), int(m[1]), int(m[2])))
    c["is_workday_on_weekend"] = c.date.isin(work).astype(int)
    c["is_weekend"] = (c.dow >= 5).astype(int)
    c["is_offday"] = (((c.is_weekend == 1) & (c.is_workday_on_weekend == 0)) | (c.is_holiday == 1)).astype(int)
    c["is_novruz"] = names.str.contains("Spring Festival").astype(int)
    c["is_eid_fitr"] = names.str.contains("Eid al-Fitr").astype(int)
    c["is_eid_adha"] = names.str.contains("Eid al-Adha").astype(int)
    def ram(d):
        y, m, day_h = islamic.from_gregorian(d.year, d.month, d.day)
        return (1, int(day_h)) if m == 9 else (0, 0)
    ram_res = c.date.map(ram)
    c["is_ramadan"] = ram_res.map(lambda x: x[0]).astype(int)
    c["ramadan_day"] = ram_res.map(lambda x: x[1]).astype(int)
    # official AZ school breaks (Cabinet of Ministers pre-2026 calendar):
    # autumn Nov 16-20, winter Jan 27-31 (+ adjacent closing weekend Feb 1), Novruz Mar 20-27, summer Jun 15-Sep 14
    md = c.month * 100 + c.day
    c["is_summer_break"] = ((md >= 615) & (md <= 914)).astype(int)
    c["is_winter_break"] = ((md >= 127) & (md <= 131)).astype(int)
    c["is_winter_break_ext"] = ((md >= 127) & (md <= 201)).astype(int)
    c["is_autumn_break"] = ((md >= 1116) & (md <= 1120)).astype(int)
    c["is_school_break"] = (
        c.is_summer_break
        | c.is_winter_break
        | c.is_autumn_break
        | ((md >= 1230) | (md <= 107))
        | ((md >= 320) & (md <= 327))
    ).astype(int)
    # bridge: working day squeezed between off days
    off = c.is_offday.values
    prev, nxt = np.roll(off, 1), np.roll(off, -1)
    c["is_bridge"] = ((off == 0) & (prev == 1) & (nxt == 1)).astype(int)
    c["is_pre_offblock"] = ((off == 0) & (nxt == 1)).astype(int)
    c["is_post_offblock"] = ((off == 0) & (prev == 1)).astype(int)
    # off-day block length, position from start, and days remaining to workday
    blk = (c.is_offday != c.is_offday.shift()).cumsum()
    c["offblock_len"] = np.where(c.is_offday == 1, c.groupby(blk).date.transform("size"), 0)
    c["offblock_pos"] = np.where(c.is_offday == 1, c.groupby(blk).cumcount() + 1, 0)
    c["offblock_rem"] = np.where(c.is_offday == 1, c["offblock_len"] - c["offblock_pos"] + 1, 0)
    c["offblock_rel_pos"] = np.where(
        c.is_offday == 1,
        (c["offblock_pos"] - 1) / np.maximum(c["offblock_len"] - 1, 1),
        -1.0,
    )
    c["is_long_block_start"] = ((c["offblock_len"] >= 3) & (c["offblock_pos"] <= 2)).astype(int)
    c["is_long_block_end"] = ((c["offblock_len"] >= 3) & (c["offblock_rem"] <= 2)).astype(int)
    # Structured day_role (0..9) separating workday, pre-offblock, normal wknd Sat/Sun, and long-block start/mid/end
    len_ = c["offblock_len"].to_numpy()
    pos_ = c["offblock_pos"].to_numpy()
    rem_ = c["offblock_rem"].to_numpy()
    pre_ = c["is_pre_offblock"].to_numpy()
    role = np.where(pre_ == 1, 1, 0)
    role = np.where(len_ == 1, 9, role)
    role = np.where((len_ == 2) & (pos_ == 1), 2, role)
    role = np.where((len_ == 2) & (pos_ == 2), 3, role)
    role = np.where((len_ >= 3) & (pos_ >= 3) & (rem_ >= 3), 6, role)
    role = np.where((len_ >= 3) & (pos_ == 2), 5, role)
    role = np.where((len_ >= 3) & (pos_ == 1), 4, role)
    role = np.where((len_ >= 3) & (rem_ == 2) & (pos_ > 1), 7, role)
    role = np.where((len_ >= 3) & (rem_ == 1), 8, role)
    c["day_role"] = role.astype(int)
    # distance to nearest public holiday (real holiday, not weekend) and Eid al-Fitr
    hd = c.date[c.is_holiday == 1].values
    ef = c.date[c.is_eid_fitr == 1].values
    di = c.date.values
    to = [(hd[hd >= x].min() - x).astype("timedelta64[D]").astype(int) if (hd >= x).any() else 99 for x in di]
    fr = [(x - hd[hd <= x].max()).astype("timedelta64[D]").astype(int) if (hd <= x).any() else 99 for x in di]
    to_ef = [(ef[ef >= x].min() - x).astype("timedelta64[D]").astype(int) if (ef >= x).any() else 30 for x in di]
    c["days_to_holiday"], c["days_from_holiday"] = np.minimum(to, 99), np.minimum(fr, 99)
    c["days_to_eid_fitr"] = np.minimum(to_ef, 30)
    c["is_valentine_day"] = (md == 214).astype(int)
    c = c[(c.date >= "2024-01-01") & (c.date <= "2026-06-30")].reset_index(drop=True)
    return c


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cal = build(); cal.to_parquet(OUT, index=False)
    print(cal.shape, cal[["is_holiday","is_offday","is_bridge","is_ramadan","is_workday_on_weekend"]].sum().to_dict())
