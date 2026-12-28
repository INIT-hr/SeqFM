# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (patchlinear_fm/data/freq.py) at v0.48.6; changes: none.
"""Frequency strings -> approximate seconds and coarse buckets used for balancing."""

from __future__ import annotations

import re
from typing import Optional

_DAY = 86_400.0
_UNIT_SECONDS = {
    "N": 1e-9, "ns": 1e-9, "U": 1e-6, "us": 1e-6, "L": 1e-3, "ms": 1e-3,
    "S": 1.0, "s": 1.0,
    "T": 60.0, "min": 60.0,
    "H": 3_600.0, "h": 3_600.0, "BH": 3_600.0, "bh": 3_600.0,
    "D": _DAY, "B": _DAY, "C": _DAY,
    "W": 7 * _DAY,
    "SM": 15.2 * _DAY, "SMS": 15.2 * _DAY,
    "M": 30.44 * _DAY, "MS": 30.44 * _DAY, "ME": 30.44 * _DAY, "BM": 30.44 * _DAY, "BMS": 30.44 * _DAY,
    "Q": 91.3 * _DAY, "QS": 91.3 * _DAY, "QE": 91.3 * _DAY, "BQ": 91.3 * _DAY,
    "A": 365.25 * _DAY, "AS": 365.25 * _DAY, "Y": 365.25 * _DAY, "YS": 365.25 * _DAY,
    "YE": 365.25 * _DAY, "BA": 365.25 * _DAY, "BY": 365.25 * _DAY,
}

BUCKETS = ["second", "minute", "hourly", "daily", "weekly", "monthly", "quarterly", "yearly"]


def freq_to_seconds(freq: Optional[str]) -> Optional[float]:
    if not freq:
        return None
    s = str(freq).strip()
    m = re.match(r"^(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?$", s)
    if not m:
        return None
    mult = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2)
    sec = _UNIT_SECONDS.get(unit)
    if sec is None:
        sec = _UNIT_SECONDS.get(unit.upper())
    if sec is None:
        return None
    return mult * sec


def freq_bucket(freq: Optional[str]) -> str:
    sec = freq_to_seconds(freq)
    if sec is None:
        return "unknown"
    if sec < 60:
        return "second"
    if sec < 3_600:
        return "minute"
    if sec < _DAY:
        return "hourly"
    if sec < 7 * _DAY:
        return "daily"
    if sec < 28 * _DAY:
        return "weekly"
    if sec < 89 * _DAY:
        return "monthly"
    if sec < 360 * _DAY:
        return "quarterly"
    return "yearly"


def is_sub_daily(bucket: str) -> bool:
    return bucket in ("second", "minute", "hourly")


# GluonTS's default seasonalities (gluonts.time_feature.get_seasonality), which GIFT-Eval uses for
# Seasonal Naive and for scaling MASE: one hour of seconds, one day of minutes or hours, a year of
# months or quarters, and 1 (no season) for days, weeks and years.
_BASE_SEASONALITY = {"S": 3600, "T": 1440, "MIN": 1440, "H": 24, "B": 5, "M": 12, "MS": 12, "ME": 12,
                     "BM": 12, "BMS": 12, "Q": 4, "QS": 4, "QE": 4, "BQ": 4}


# Calendar cycle per frequency, used as a period hint by the v0.2 expert head: the hour for
# second-level data, the day for minute- and hour-level data, the week for days, the year for
# weeks, months and quarters.  Unlike GluonTS's seasonality (1 for days and weeks) it names the
# cycle the data most likely has.
_CALENDAR = {"S": 3600, "T": 1440, "MIN": 1440, "H": 24, "D": 7, "B": 5, "W": 52, "M": 12, "MS": 12,
             "ME": 12, "BM": 12, "BMS": 12, "Q": 4, "QS": 4, "QE": 4, "BQ": 4}


def calendar_period(freq: Optional[str]) -> int:
    """Calendar cycle length in steps ('H' -> 24, '5T' -> 288, '10S' -> 360, 'D' -> 7), 0 if none."""
    if not freq:
        return 0
    m = re.match(r"^(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?$", str(freq).strip())
    if not m:
        return 0
    n = int(m.group(1)) if m.group(1) else 1
    base = _CALENDAR.get(m.group(2).upper(), 0)
    if base == 0 or n <= 0:
        return 0
    p = base / n
    return int(round(p)) if p >= 2 else 0


def gluonts_seasonality(freq: Optional[str]) -> int:
    """Season length GIFT-Eval uses for `freq` (e.g. 'H' -> 24, '15T' -> 96, 'D' -> 1, 'Q-DEC' -> 4)."""
    if not freq:
        return 1
    m = re.match(r"^(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?$", str(freq).strip())
    if not m:
        return 1
    n = int(m.group(1)) if m.group(1) else 1
    base = _BASE_SEASONALITY.get(m.group(2).upper(), 1)
    season, rem = divmod(base, n)
    return season if season >= 1 and rem == 0 else 1


# The next calendar cycle up, used by the v0.3 head as a second calendar slot: the day for second-
# level data, the week for minute- and hour-level data, the year for days (365) and business days
# (261).  Weeks, months and quarters have none beyond the year.
_CALENDAR2 = {"S": 86_400, "T": 10_080, "MIN": 10_080, "H": 168, "D": 365, "B": 261}


def _parse(freq: Optional[str]):
    if not freq:
        return None
    m = re.match(r"^(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?$", str(freq).strip())
    if not m:
        return None
    return (int(m.group(1)) if m.group(1) else 1), m.group(2).upper()


def calendar_periods(freq: Optional[str]) -> tuple:
    """(calendar cycle, next calendar cycle) in steps, 0 where none: 'H' -> (24, 168),
    '5T' -> (288, 2016), 'D' -> (7, 365), 'W' -> (52, 0), '10S' -> (360, 8640)."""
    p = _parse(freq)
    if p is None:
        return 0, 0
    n, unit = p
    out = []
    for table in (_CALENDAR, _CALENDAR2):
        base = table.get(unit, 0)
        v = base / n if n > 0 else 0
        out.append(int(round(v)) if base and v >= 2 else 0)
    return tuple(out)


# Frequency classes for the v0.3 frequency embedding (0 = unknown, e.g. synthetic or mixed series).
FREQ_CLASS_NAMES = ("unknown", "second", "minute (< 10 min)", "minute (10-59 min)", "hourly", "daily",
                    "weekly", "monthly", "quarterly", "yearly")


def freq_class(freq: Optional[str], factor: int = 1) -> int:
    """Class of the step length after aggregating `factor` steps (see FREQ_CLASS_NAMES)."""
    sec = freq_to_seconds(freq)
    if sec is None:
        return 0
    sec *= max(1, factor)
    for k, upper in enumerate((60, 600, 3_600, _DAY, 7 * _DAY, 28 * _DAY, 89 * _DAY, 360 * _DAY), start=1):
        if sec < upper:
            return k
    return 9
