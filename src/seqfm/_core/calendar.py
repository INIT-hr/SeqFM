# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/calendar.py) at v0.48.6; changes: none.
"""
SeqFM v0.8.0: calendar inputs.

A series' calendar is three integers per row, `(kind, origin, step)`: the time index of the forecast origin (the
first point after the context) and the index step between points, in units of the kind:

  0  none: no calendar (synthetic series, mixtures of series, an unknown frequency); every feature is 0
  1  seconds since 1970-01-01 (fixed steps: seconds to weeks)
  2  months since year 0, January (months, quarters, years); the day of the month is not kept
  3  business days since Monday 1970-01-05 (Monday to Friday; frequency B)

Point p of a model input whose context holds L points is at index origin + (p - L) x step, so a window cut anywhere
in a series, aggregated (the step times the factor), right-aligned or rolled forward a block keeps its calendar
exact with integer arithmetic.  `point_features` turns indices into nine features per point:

  time of day           sin, cos                     (kind 1; 0 otherwise)
  day of the week       sin, cos of (day + time)/7    (kinds 1 and 3)
  day of the year       sin, cos                      (every kind; months at their middle)
  day of the month      sin, cos of (day - 1 + time)/days in the month   (kinds 1 and 3)
  days in the month     (days - 30.44) / 2            (every kind)

`token_features` gives each token the features of the points of its own patch and of the patch it forecasts, and the
kind (one-hot), [B, N, 2 x patch x 9 + 3]; the model adds a zero-initialised linear map of them to the token.

Frequency strings follow pandas and GluonTS ("5T", "10min", "H", "h", "D", "W-SUN", "M", "ME", "MS", "Q-DEC", "A",
"Y", "B", ...); `freq_step` parses them without pandas, so training and the benchmarks read them alike.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

NONE, SECONDS, MONTHS, BDAYS = 0, 1, 2, 3
N_FEATURES = 9
N_KINDS = 3
EPOCH_MONDAY = 4                      # 1970-01-05, the first Monday after the epoch, is day 4
_UNIT_MONTHS = {"M": 1, "ME": 1, "MS": 1, "BM": 1, "BME": 1, "BMS": 1, "SM": None, "SMS": None,
                "Q": 3, "QE": 3, "QS": 3, "BQ": 3, "BQE": 3, "BQS": 3,
                "A": 12, "Y": 12, "YE": 12, "YS": 12, "AS": 12, "BA": 12, "BY": 12, "BYE": 12, "BAS": 12, "BYS": 12}
_FREQ = re.compile(r"^\s*(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?\s*$")


def freq_step(freq: Optional[str]) -> Tuple[int, int]:
    """A frequency string -> (kind, step): (1, seconds), (2, months), (3, business days) or (0, 0) for one without a
    calendar (sub-second, semi-monthly, business hours, custom, unknown)."""
    if not freq or not isinstance(freq, str):
        return NONE, 0
    m = _FREQ.match(freq)
    if not m:
        return NONE, 0
    n = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2)
    if n < 1 or unit in ("ms", "us", "ns", "L", "U", "N"):
        return NONE, 0
    if unit.lower() == "min" or unit == "T":
        return SECONDS, 60 * n
    if unit in ("S", "s") or unit.lower() == "sec":
        return SECONDS, n
    if unit in ("H", "h"):
        return SECONDS, 3600 * n
    if unit in ("D", "d"):
        return SECONDS, 86400 * n
    if unit in ("W", "w"):
        return SECONDS, 7 * 86400 * n
    if unit == "B":
        return BDAYS, n
    k = _UNIT_MONTHS.get(unit.upper())
    return (MONTHS, k * n) if k else (NONE, 0)


def _datetime64(t) -> Optional[np.datetime64]:
    """A pandas Timestamp or Period (its start), a datetime, np.datetime64 or ISO string -> datetime64[s]."""
    if t is None:
        return None
    if hasattr(t, "to_timestamp") and hasattr(t, "freqstr"):          # pandas Period: its start
        t = t.to_timestamp(how="start")
    try:
        if hasattr(t, "to_datetime64"):
            v = t.to_datetime64()
        else:
            v = np.datetime64(t)
        if np.isnat(v):
            return None
        return v.astype("datetime64[s]")
    except (ValueError, TypeError):
        return None


def time_index(t, kind: int) -> Optional[int]:
    """The index of time t in the units of `kind` (see the module docstring); None if t is missing.  A business-day
    index of a weekend date is that of the Monday after it."""
    v = _datetime64(t)
    if v is None or kind == NONE:
        return None
    if kind == SECONDS:
        return int(v.astype(np.int64))
    if kind == MONTHS:
        mo = v.astype("datetime64[M]").astype(np.int64)            # months since 1970-01
        return int(mo + 1970 * 12)
    if kind == BDAYS:
        week, wd = divmod(int(v.astype("datetime64[D]").astype(np.int64)) - EPOCH_MONDAY, 7)
        return week * 5 + wd if wd < 5 else (week + 1) * 5
    return None


def _normalized(kind: int, idx: int, step: int) -> int:
    """Quarters and years start in January, April, July or October (January for years) whatever day labels them: a
    quarter stamped at its end (March 31) and one stamped at its start (January 1) get the same index."""
    if kind == MONTHS and step % 12 == 0:
        return idx - idx % 12
    if kind == MONTHS and step % 3 == 0:
        return idx - idx % 3
    return idx


def calendar_of(start, freq: Optional[str]) -> Tuple[int, int, int]:
    """(kind, index of `start`, step) for a series whose first point is at `start`; (0, 0, 0) without one."""
    kind, step = freq_step(freq)
    if kind == NONE:
        return NONE, 0, 0
    idx = time_index(start, kind)
    if idx is None:
        return NONE, 0, 0
    return kind, _normalized(kind, idx, step), step


def origins(starts, freq: Optional[str], n: Optional[int] = None) -> Optional[np.ndarray]:
    """Forecast starts (the first forecast point of each row: Periods, Timestamps, datetime64, or None) and the
    frequency -> int64 [n, 3] (kind, origin, step) rows, (0, 0, 0) where unknown; None when there are no starts.
    Rows already in that form (an int64 array [n, 3], e.g. `after`) pass through."""
    if starts is None:
        return None
    if isinstance(starts, np.ndarray) and starts.ndim == 2 and starts.shape[1] == 3 and starts.dtype.kind in "iu":
        return starts.astype(np.int64)
    out = np.zeros((len(starts) if n is None else n, 3), dtype=np.int64)
    for i, s in enumerate(starts):
        out[i] = calendar_of(s, freq)
    return out


def after(lasts, freq: Optional[str]) -> np.ndarray:
    """The calendars one step after each time in `lasts` (the last point of each history: fev-bench's timestamps)
    -> int64 [n, 3] rows for `origins`."""
    out = np.zeros((len(lasts), 3), dtype=np.int64)
    for i, t in enumerate(lasts):
        kind, idx, step = calendar_of(t, freq)
        if kind != NONE:
            out[i] = (kind, _normalized(kind, idx + step, step), step)
    return out


# --------------------------------------------------------------------------- features (torch)
def _floor_div(a, b: int):
    import torch
    return torch.div(a, b, rounding_mode="floor")


def civil_from_days(days):
    """Days since 1970-01-01 (int64 tensor) -> (year, month 1-12, day 1-31) (H. Hinnant's algorithm)."""
    z = days + 719468
    era = _floor_div(z, 146097)
    doe = z - era * 146097
    yoe = _floor_div(doe - _floor_div(doe, 1460) + _floor_div(doe, 36524) - _floor_div(doe, 146096), 365)
    doy = doe - (365 * yoe + _floor_div(yoe, 4) - _floor_div(yoe, 100))
    mp = _floor_div(5 * doy + 2, 153)
    d = doy - _floor_div(153 * mp + 2, 5) + 1
    m = mp + 3 - 12 * (mp >= 10).long()
    y = yoe + era * 400 + (m <= 2).long()
    return y, m, d


def days_from_civil(y, m, d):
    """(year, month 1-12, day) int64 tensors -> days since 1970-01-01."""
    y = y - (m <= 2).long()
    era = _floor_div(y, 400)
    yoe = y - era * 400
    mp = m + 9 - 12 * (m > 2).long()                                 # March = 0
    doy = _floor_div(153 * mp + 2, 5) + d - 1
    doe = yoe * 365 + _floor_div(yoe, 4) - _floor_div(yoe, 100) + doy
    return era * 146097 + doe - 719468


def _leap(y):
    return ((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0)


def _days_in_month(y, m):
    """Days in month m (1-12) of year y, by arithmetic: no table copied to the device, so a training step that
    computes it never waits for the GPU."""
    return 28 + (m + _floor_div(m, 8)) % 2 + 2 % m + 2 * (m == 1).long() + ((m == 2) & _leap(y)).long()


def point_features(cal, rel):
    """cal int64 [B, 3] (kind, origin, step), rel int64 [B, T] or [T] (points after the origin; negative in the
    context) -> float32 [B, T, 9]; rows of kind 0 all zero."""
    import torch
    kind, origin, step = cal[:, 0:1], cal[:, 1:2], cal[:, 2:3]
    if rel.dim() == 1:
        rel = rel.unsqueeze(0)
    idx = origin + rel * step                                        # [B, T]
    zero = torch.zeros_like(idx)
    is_s, is_m, is_b = kind == SECONDS, kind == MONTHS, kind == BDAYS
    # days since the epoch and the second of the day, by kind
    day_s = _floor_div(idx, 86400)
    sod = idx - day_s * 86400
    wk = _floor_div(idx, 5)
    day_b = EPOCH_MONDAY + 7 * wk + (idx - 5 * wk)
    yr_m = _floor_div(idx, 12)
    mo_m = idx - 12 * yr_m + 1
    day_m = days_from_civil(yr_m, mo_m, torch.ones_like(idx))
    day = torch.where(is_s, day_s, torch.where(is_b, day_b, torch.where(is_m, day_m, zero)))
    tod = torch.where(is_s, sod, zero).float() / 86400.0
    y, m, d = civil_from_days(day)
    dim = _days_in_month(y, m)
    doy = day - days_from_civil(y, torch.ones_like(y), torch.ones_like(y))
    ndays = 365 + _leap(y).long()
    wd = (day + 3) % 7                                               # Monday 0 (1970-01-01 was a Thursday)
    two_pi = 2 * math.pi
    a_tod = two_pi * tod
    a_wd = two_pi * (wd.float() + tod) / 7.0
    pos_y = torch.where(is_m, doy.float() + 0.5 * dim.float(), doy.float() + tod)
    a_doy = two_pi * pos_y / ndays.float()
    a_dom = two_pi * ((d - 1).float() + tod) / dim.float()
    known = (kind != NONE).float()
    f_tod = is_s.float()
    f_wd = (is_s | is_b).float()
    feats = torch.stack([torch.sin(a_tod) * f_tod, torch.cos(a_tod) * f_tod,
                         torch.sin(a_wd) * f_wd, torch.cos(a_wd) * f_wd,
                         torch.sin(a_doy) * known, torch.cos(a_doy) * known,
                         torch.sin(a_dom) * f_wd, torch.cos(a_dom) * f_wd,
                         (dim.float() - 30.44) / 2.0 * known], -1)
    return feats


CHUNK_POINTS = 1 << 22                 # points per pass of `point_features` (its integer temporaries stay < 1 GB)


def token_features(cal, n_tokens: int, patch: int, rel0):
    """cal int64 [B, 3]; the first point of token 0 at `rel0` [B] (int64: points after the origin, negative in the
    context) -> float32 [B, n_tokens, 2 x patch x 9 + 3]: each token's points and the next token's, then the kind
    one-hot (all zero without a calendar).  Rows are taken CHUNK_POINTS points at a time."""
    import torch
    T = (n_tokens + 1) * patch
    B = cal.shape[0]
    step = max(1, CHUNK_POINTS // T)
    parts = []
    for a in range(0, B, step):
        c, r0 = cal[a: a + step], rel0[a: a + step]
        rel = r0.unsqueeze(-1) + torch.arange(T, device=cal.device)
        f = point_features(c, rel)                                   # [b, T, 9]
        win = f.unfold(1, 2 * patch, patch)                          # [b, n_tokens, 9, 2 x patch]
        parts.append(win.transpose(-1, -2).reshape(c.shape[0], n_tokens, 2 * patch * N_FEATURES))
    win = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    onehot = torch.stack([cal[:, 0] == k for k in (SECONDS, MONTHS, BDAYS)], -1).float()
    return torch.cat([win, onehot.unsqueeze(1).expand(-1, n_tokens, -1)], -1)


def n_token_features(patch: int) -> int:
    return 2 * patch * N_FEATURES + N_KINDS


def shifted(cal, points: int):
    """The calendar of the same rows `points` points later (a forecast rolled forward a block)."""
    import torch
    out = cal.clone()
    out[:, 1] = cal[:, 1] + points * cal[:, 2] * (cal[:, 0] != NONE).long()
    return out


def describe(cal_row: Iterable[int]) -> str:
    """A (kind, index, step) row as a readable time and step (tests, reports)."""
    kind, idx, step = (int(v) for v in cal_row)
    if kind == SECONDS:
        return f"{np.datetime64(idx, 's')} every {step} s"
    if kind == MONTHS:
        return f"{idx // 12:04d}-{idx % 12 + 1:02d} every {step} months"
    if kind == BDAYS:
        week, wd = divmod(idx, 5)
        return f"{np.datetime64(EPOCH_MONDAY + 7 * week + wd, 'D')} every {step} business days"
    return "no calendar"


def kinds_of(freqs: List[Optional[str]]) -> List[int]:
    return [freq_step(f)[0] for f in freqs]
