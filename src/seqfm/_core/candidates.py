# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (patchlinear_fm/model/candidates.py) at v0.48.6; changes: none.
"""
Candidate expert head for PatchLinear-FM (v0.3).

The v0.2 expert head added gated seasonal profiles to a mixed level.  Its GIFT-Eval diagnostics
showed seasonal gates of 0.1-0.5 even on series that repeat exactly (BizITObs dips once an hour,
seasonal naive is near perfect, the model drew dips at a third of their depth).  Two reasons: the
profiles were added, so a detected 24-hour cycle, a detected 168-hour week and the 24-hour
calendar cycle counted the daily pattern up to three times and the router had to learn to split
it; and nothing told the router how well each expert had worked on this particular series.

Here every expert is a complete forecast and the router mixes them with weights that sum to one,
so duplicates share weight instead of adding up:

  level candidates      last value, EMA level, mean and median of the backbone context,
                        OLS trend line, damped trend
  seasonal candidates   for each period slot (2 detected + the calendar cycles of the frequency):
                          snaive   repeat the last cycle
                          smean    mean of the last `n_cycles` cycles
                          slevel   shape of the last n_cycles cycles on the level of the last one
                          strend   that shape on the damped trend
                          slong    shape of up to `n_long` cycles on the level of the last one
                          smed     the same with the median of the cycles (robust to odd days)
                          sadj     repeat the last cycle, plus today's offset to it decaying as an
                                   AR(1) fitted to the seasonal differences x_t - x_{t-P}

Each candidate is also run from about `backtest_len` points (whole cycles of the series' main
period) before the end of the context and scored on those points (an in-context backtest).  The router's logits get a prior of
-beta * log(error / error of the last value), so before any training the head is an
inverse-error-weighted ensemble (the way TTM-R3 weights its ensemble members), and training
learns when to trust the backtest and when the series representation knows better.  Near and far
horizons have their own weights, blended with a learned decay time, as in v0.1/v0.2.

The quantile head still predicts residual and spread from the series representation.  A small
per-step combiner adds what one linear map cannot: corrections that depend on where the
candidates disagree at a given step and on the per-phase spread of the cycles (night-time solar
is certain, noon is not).

All candidate arithmetic is closed-form and runs without gradients in normalised units.

v0.4 anchored the trend candidates at the last value and averaged the backtest over three windows.
v0.5 adds anchored seasonal candidates (the mean cycle moved to the current level, kept or fading),
a recent-drift candidate, and a horizon-aware prior: a second backtest as long as the requested
horizon, with its own learned strength (see candidate_paths and CandidateHead.prepare).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .experts import autocorrelation, detect_periods, hint_periods
from .layers import masked_ema

LEVELS = ("last", "ema", "mean", "median", "trend", "damped")                  # v0.3
LEVELS_ANCHORED = ("last", "ema", "mean", "median", "drift", "ddrift", "ema_drift")   # v0.4 (anchored_drift)
RECENT = ("rdrift",)        # v0.5 (recent_drift > 0)
LEVEL_PREFIXES = tuple(sorted(set(LEVELS + LEVELS_ANCHORED + RECENT)))
SEASONAL = ("snaive", "smean", "slevel", "strend", "slong", "smed", "sadj")
SEASONAL_ANCHORED = ("sanc", "sancd")       # v0.5 (anchored_seasonal)
N_FREQ_CLASSES = 10          # see data.freq.freq_class


def seasonal_kinds(anchored_seasonal: bool = False) -> Tuple[str, ...]:
    return SEASONAL + (SEASONAL_ANCHORED if anchored_seasonal else ())


def level_names(anchored: bool = False, recent_drift: int = 0) -> List[str]:
    return list(LEVELS_ANCHORED if anchored else LEVELS) + (list(RECENT) if recent_drift > 0 else [])


def candidate_names(n_slots: int, anchored: bool = False, anchored_seasonal: bool = False,
                    recent_drift: int = 0) -> List[str]:
    return level_names(anchored, recent_drift) + \
        [f"{k}{s}" for k in seasonal_kinds(anchored_seasonal) for s in range(n_slots)]


def is_level(name: str) -> bool:
    return name in LEVEL_PREFIXES


@torch.no_grad()
def candidate_paths(xn: torch.Tensor, mask: torch.Tensor, periods: torch.Tensor, horizon: int,
                    end: Optional[torch.Tensor] = None, ema: Optional[torch.Tensor] = None,
                    local: int = 512, n_cycles: int = 3, n_long: int = 8, damping: float = 0.97,
                    alpha: float = 0.3, max_frac: float = 0.8, anchored: bool = False,
                    anchored_seasonal: bool = False, anchor_points: int = 6, anchor_decay: float = 0.0,
                    recent_drift: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Closed-form candidate forecasts from the points before `end`.

    xn, mask  [N, L]  normalised history (zeros / False where missing)
    periods   [N, S]  period of each slot (< 2 = none)
    end       [N]     exclusive end position (default L); later points are ignored
    ema       [N, L]  EMA of the history (computed here if not given; it is causal, so one EMA
                      serves every `end`)
    local             the window for mean, median and trend (the backbone's context)

    anchored (v0.4): the trend candidates start from the last observation ("drift", "ddrift") instead
    of the OLS line's own end, which on curved or trending series can be far from it (M4 weekly:
    4.5x seasonal naive vs 0.95 anchored), and a Theta-like "ema_drift" joins them.

    anchored_seasonal (v0.5): two more seasonal candidates per slot, the mean cycle moved to the
    current level.  "sanc" is the mean of up to n_long cycles plus the mean deviation of the last
    `anchor_points` points from it (x_t minus the mean of x_{t-P}, ..., x_{t-n P}), kept for every
    step; "sancd" is the mean of n_cycles cycles plus its own deviation, fading as decay^h
    (anchor_decay > 0) or exp(-h / P) (anchor_decay 0, about one cycle).  On series that repeat but
    drift in level (BizITObs) they beat every v0.4 candidate: 10-second application 0.48 x seasonal
    naive vs 0.78, 5-minute L2C long 0.35 vs 0.41.

    recent_drift (v0.5): "rdrift" continues the last value on the OLS slope of the last
    `recent_drift` points (cumulative counts: GIFT-Eval COVID deaths 0.84 -> 0.66 x naive when an
    8-point drift joins the v0.4 model in a backtest-weighted ensemble).

    Returns cand [N, K, horizon] with K = 6 + 7 S (7 + 7 S anchored, + 2 S anchored_seasonal, + 1 recent_drift), valid
    [N, K] and disp [N, S, horizon], the per-phase mean absolute deviation of up to n_long cycles
    around their mean (0 for < 2 cycles).
    """
    N, L = xn.shape
    dev = xn.device
    S = periods.shape[1]
    H = horizon
    if end is None:
        end = torch.full((N,), L, dtype=torch.long, device=dev)
    end = end.long().clamp(0, L)
    pos = torch.arange(L, device=dev).unsqueeze(0)
    m = mask & (pos < end.unsqueeze(-1))
    x = torch.where(m, xn.float(), torch.zeros((), device=dev))
    mf = m.float()
    zero = torch.zeros(N, 1, device=dev, dtype=torch.float64)
    cs = torch.cat([zero, torch.cumsum(x.double(), -1)], -1)    # prefix sums for window means
    cn = torch.cat([zero, torch.cumsum(mf.double(), -1)], -1)
    n_obs = cn[:, -1].float()
    hh = torch.arange(1, H + 1, device=dev, dtype=torch.float32).unsqueeze(0)

    # ---- level candidates ------------------------------------------------------------------
    li = torch.where(m, pos.expand(N, L), torch.full((N, L), -1, device=dev)).amax(-1)
    last = torch.where(li >= 0, x.gather(-1, li.clamp(min=0).unsqueeze(-1)).squeeze(-1),
                       torch.zeros(N, device=dev))
    if ema is None:
        ema = masked_ema(xn, mask, alpha)
    ema_l = ema.gather(-1, (end - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lc = min(local, L)                                           # local window [end - lc, end)
    lidx = end.unsqueeze(-1) - lc + torch.arange(lc, device=dev).unsqueeze(0)
    lok = lidx >= 0
    lidx = lidx.clamp(min=0)
    xl = x.gather(-1, lidx)
    lw = m.gather(-1, lidx) & lok
    lf = lw.float()
    n_loc = lf.sum(-1)
    mean = (xl * lf).sum(-1) / n_loc.clamp(min=1.0)
    med = torch.nanmedian(torch.where(lw, xl, torch.full_like(xl, float("nan"))), dim=-1).values
    med = torch.nan_to_num(med, nan=0.0)
    t = torch.arange(lc, device=dev, dtype=torch.float32).unsqueeze(0)
    tb = (t * lf).sum(-1) / n_loc.clamp(min=1.0)
    stt = (((t - tb.unsqueeze(-1)) ** 2) * lf).sum(-1)
    stx = ((t - tb.unsqueeze(-1)) * (xl - mean.unsqueeze(-1)) * lf).sum(-1)
    slope = torch.where((n_loc >= 3) & (stt > 0), stx / stt.clamp(min=1e-12), torch.zeros(N, device=dev))
    line_end = mean + slope * (lc - 1 - tb)
    damp_h = torch.cumsum(damping ** hh, dim=-1)
    line_damped = line_end.unsqueeze(-1) + slope.unsqueeze(-1) * damp_h      # seasonal-trend base
    if anchored:      # v0.4: drift from the last observation (the line's own end can be far from it)
        trend = last.unsqueeze(-1) + slope.unsqueeze(-1) * hh
        damped = last.unsqueeze(-1) + slope.unsqueeze(-1) * damp_h
    else:
        trend = line_end.unsqueeze(-1) + slope.unsqueeze(-1) * hh
        damped = line_damped

    def flat(v):
        return v.unsqueeze(-1).expand(N, H)
    has = n_obs >= 1
    if anchored:      # + Theta-like: the EMA level carried forward on the local slope
        ema_drift = ema_l.unsqueeze(-1) + slope.unsqueeze(-1) * hh
        levels = torch.stack([flat(last), flat(ema_l), flat(mean), flat(med), trend, damped, ema_drift], dim=1)
        lvalid = torch.stack([has, has, n_loc >= 1, n_loc >= 1, n_loc >= 3, n_loc >= 3, n_loc >= 3], dim=1)
    else:
        levels = torch.stack([flat(last), flat(ema_l), flat(mean), flat(med), trend, damped], dim=1)
        lvalid = torch.stack([has, has, n_loc >= 1, n_loc >= 1, n_loc >= 3, n_loc >= 3], dim=1)
    if recent_drift > 0:      # v0.5: OLS slope of the last `recent_drift` points of the local window
        r = min(int(recent_drift), lc)
        xr, wr = xl[:, -r:], lf[:, -r:]
        nr = wr.sum(-1)
        tr = torch.arange(r, device=dev, dtype=torch.float32).unsqueeze(0)
        trb = (tr * wr).sum(-1) / nr.clamp(min=1.0)
        xrb = (xr * wr).sum(-1) / nr.clamp(min=1.0)
        srr = (((tr - trb.unsqueeze(-1)) ** 2) * wr).sum(-1)
        srx = ((tr - trb.unsqueeze(-1)) * (xr - xrb.unsqueeze(-1)) * wr).sum(-1)
        rslope = torch.where((nr >= 3) & (srr > 0), srx / srr.clamp(min=1e-12), torch.zeros(N, device=dev))
        levels = torch.cat([levels, (last.unsqueeze(-1) + rslope.unsqueeze(-1) * hh).unsqueeze(1)], dim=1)
        lvalid = torch.cat([lvalid, (nr >= 3).unsqueeze(1)], dim=1)

    # ---- seasonal candidates ---------------------------------------------------------------
    P = periods.long().clamp(min=1)
    Pk = P.unsqueeze(-1)                                         # [N, S, 1]
    e3 = end.view(N, 1, 1)
    h0 = torch.arange(H, device=dev).view(1, 1, H)
    xs = x.unsqueeze(1).expand(N, S, L)
    ms = m.unsqueeze(1).expand(N, S, L)
    nmax = max(n_cycles, n_long)
    vals, oks = [], []
    for j in range(1, nmax + 1):
        idx = e3 - j * Pk + (h0 % Pk)
        ic = idx.clamp(0, L - 1)
        vals.append(torch.gather(xs, 2, ic))
        oks.append(torch.gather(ms, 2, ic) & (idx >= 0))
    V = torch.stack(vals, -1)                                    # [N, S, H, nmax], cycle 1 first
    O = torch.stack(oks, -1)
    Of = O.float()

    def cycle_mean(n):
        c = Of[..., :n].sum(-1)
        return torch.where(c > 0, (V[..., :n] * Of[..., :n]).sum(-1) / c.clamp(min=1.0), torch.zeros_like(c)), c

    smean, _ = cycle_mean(n_cycles)
    lmean, lcnt = cycle_mean(n_long)
    snaive = torch.where(O[..., 0], V[..., 0], smean)
    Vn = torch.where(O[..., :n_long], V[..., :n_long], torch.full_like(V[..., :n_long], float("nan")))
    lmed = torch.nan_to_num(torch.nanmedian(Vn, dim=-1).values, nan=0.0)
    disp = torch.where(lcnt > 1, ((V[..., :n_long] - lmean.unsqueeze(-1)).abs() * Of[..., :n_long]).sum(-1)
                       / lcnt.clamp(min=1.0), torch.zeros_like(lmean))

    def window_mean(n):          # mean of the observed points in the last n cycles, [N, S, 1]
        a = (end.unsqueeze(-1) - n * P).clamp(min=0)
        e = end.unsqueeze(-1).expand_as(a)
        tot = cs.gather(-1, e) - cs.gather(-1, a)
        cnt = cn.gather(-1, e) - cn.gather(-1, a)
        return (tot / cnt.clamp(min=1.0)).float().unsqueeze(-1)

    lastcyc = window_mean(1)
    shape3 = smean - window_mean(n_cycles)
    wl = window_mean(n_long)
    slevel = lastcyc + shape3
    strend = line_damped.unsqueeze(1) + shape3
    slong = lastcyc + (lmean - wl)
    smed = lastcyc + (lmed - wl)
    # seasonal naive + AR(1) on the seasonal differences d_t = x_t - x_{t-P} over the local window
    src = lidx.unsqueeze(1) - Pk                                 # [N, S, lc]
    xl3, lw3 = xl.unsqueeze(1).expand(N, S, lc), lw.unsqueeze(1).expand(N, S, lc)
    okd = lw3 & (src >= 0) & torch.gather(ms, 2, src.clamp(min=0))
    d = torch.where(okd, xl3 - torch.gather(xs, 2, src.clamp(min=0)), torch.zeros_like(xl3))
    pair = okd[..., 1:] & okd[..., :-1]
    num = (d[..., 1:] * d[..., :-1] * pair).sum(-1)
    den = (d[..., :-1] ** 2 * pair).sum(-1)
    phi = torch.where(den > 0, num / den.clamp(min=1e-12), torch.zeros_like(num)).clamp(0.0, 0.99)
    d_last = torch.where(okd[..., -1], d[..., -1], torch.zeros_like(d[..., -1]))   # at end - 1
    sadj = snaive + (d_last * 1.0).unsqueeze(-1) * phi.unsqueeze(-1) ** hh.unsqueeze(1)
    svalid = (P >= 2) & (P.float() <= max_frac * n_obs.unsqueeze(-1))
    parts = [levels, snaive, smean, slevel, strend, slong, smed, sadj]
    if anchored_seasonal:
        ma = max(1, int(anchor_points))
        tpos = end.view(N, 1, 1, 1) - 1 - torch.arange(ma, device=dev).view(1, 1, ma, 1)     # [N, 1, m, 1]
        tp = tpos.view(N, ma)
        xt = x.gather(-1, tp.clamp(0, L - 1)).unsqueeze(1)
        mt = (m.gather(-1, tp.clamp(0, L - 1)) & (tp >= 0)).unsqueeze(1)

        def offset(n):
            """mean deviation of the last ma observed points from the mean of the n values one, two,
            ... cycles before each of them -> [N, S]"""
            cyc = torch.arange(1, n + 1, device=dev).view(1, 1, 1, n)
            tb = tpos - cyc * P.view(N, S, 1, 1)                                           # [N, S, m, n]
            tc = tb.clamp(0, L - 1).reshape(N, S, ma * n)
            bv = torch.gather(xs, 2, tc).view(N, S, ma, n)
            bo = (torch.gather(ms, 2, tc).view(N, S, ma, n) & (tb >= 0)).float()
            bcnt = bo.sum(-1)
            back = (bv * bo).sum(-1) / bcnt.clamp(min=1.0)                                 # [N, S, m]
            okd = (mt & (bcnt > 0)).float()
            return ((xt - back) * okd).sum(-1) / okd.sum(-1).clamp(min=1.0)

        if anchor_decay > 0:
            fade = torch.full((N, S, 1), float(anchor_decay), device=dev) ** hh.unsqueeze(1)
        else:
            fade = torch.exp(-hh.unsqueeze(1) / P.float().unsqueeze(-1))
        # sanc: the mean of up to n_long cycles on the current level; sancd: the mean of n_cycles
        # cycles plus the current deviation, fading
        parts += [lmean + offset(n_long).unsqueeze(-1), smean + offset(n_cycles).unsqueeze(-1) * fade]
    cand = torch.cat(parts, dim=1)
    valid = torch.cat([lvalid] + [svalid] * (len(parts) - 1), dim=1)
    cand = torch.where(valid.unsqueeze(-1), cand, torch.zeros_like(cand))
    return cand, valid, disp * svalid.unsqueeze(-1).float()


@torch.no_grad()
def backtest_length(n_obs: torch.Tensor, kmax, frac: int = 4,
                    align: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Backtest length per series: min(kmax, observed points // frac), or with `align` (a period per
    series, < 2 = none) whole cycles of it: as many as fit in kmax, or one cycle of up to 1.5 kmax
    (a 5-minute day, a 10-second hour).  Whole cycles start the backtest at the same phase as the
    forecast, so its first steps are scored at the same time of day; on public copies of GIFT-Eval
    data this took a backtest-weighted ensemble from 1.26 to 1.10 x seasonal naive on 10-minute solar.
    kmax: an int, or one per series ([N], v0.5: the requested horizon).
    """
    if isinstance(kmax, torch.Tensor):
        km = kmax.to(device=n_obs.device, dtype=n_obs.dtype)
        km = km.expand_as(n_obs) if km.dim() == 0 else km
    else:       # SeqFM v0.3: filled on the device (a tensor made from a Python number is a blocking host copy)
        km = torch.full_like(n_obs, int(kmax))
    cap = torch.clamp(n_obs // frac, min=1)
    kb = torch.minimum(km, cap)
    if align is None:
        return kb
    P = align.long().clamp(min=1)
    whole = torch.where(P <= km, (km // P) * P, P)
    whole = torch.where(whole > cap, (cap // P) * P, whole)
    use = (P >= 2) & (P <= (3 * km) // 2) & (whole >= P)
    return torch.where(use, whole, kb)


@torch.no_grad()
def backtest_errors(xn: torch.Tensor, mask: torch.Tensor, periods: torch.Tensor, ema: torch.Tensor,
                    kmax=256, near: int = 32, frac: int = 4, align: Optional[torch.Tensor] = None,
                    n_windows: int = 1, hor_cap: Optional[int] = None, **kw
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    In-context backtest: every candidate forecasts the last k_b positions of the history from the
    points before them (k_b from `backtest_length`).  Returns the mean absolute error over the
    first `near` steps and over all k_b steps, [N, K] each (NaN where the candidate is not
    available from the shorter history), and k_b [N].  With n_windows > 1 the windows ending k_b,
    2 k_b, ... points earlier are scored too and the errors averaged in log space over the windows
    where a candidate is available (as TTM-R3 does with its rolling backtest).
    hor_cap (SeqFM v0.2): compute every backtest path to this many steps, a bound on k_b (1.5 kmax), instead of the
    batch's longest k_b, which must be read back from the GPU; the steps past each k_b are not scored, so the errors
    are the same.
    """
    N, L = xn.shape
    dev = xn.device
    n_obs = mask.sum(-1)
    kb = backtest_length(n_obs, kmax, frac * n_windows if n_windows > 1 else frac, align)
    hor = int(hor_cap) if hor_cap is not None else int(kb.max())
    h = torch.arange(hor, device=dev).unsqueeze(0)
    lsum_n = lsum_f = None
    for w in range(n_windows):
        end_b = L - kb * (w + 1)
        cand, valid, _ = candidate_paths(xn, mask, periods, hor, end=end_b.clamp(min=0), ema=ema, **kw)
        idx = (end_b.clamp(min=0).unsqueeze(-1) + h).clamp(max=L - 1)
        tgt = xn.float().gather(-1, idx)
        tm = (mask.gather(-1, idx) & (h < kb.unsqueeze(-1)) & (end_b >= 1).unsqueeze(-1)).unsqueeze(1).float()
        err = (cand - tgt.unsqueeze(1)).abs()
        far = (err * tm).sum(-1) / tm.sum(-1).clamp(min=1.0)
        nm = tm * (h < near).unsqueeze(1).float()
        nr = (err * nm).sum(-1) / nm.sum(-1).clamp(min=1.0)
        ok = (valid & (tm.sum(-1) > 0)).float()
        if n_windows == 1:
            nan = torch.full_like(far, float("nan"))
            return torch.where(ok > 0, nr, nan), torch.where(ok > 0, far, nan), kb
        lf, ln = torch.log(far + 1e-6) * ok, torch.log(nr + 1e-6) * ok
        if lsum_f is None:
            lsum_f, lsum_n, cnt = lf, ln, ok
        else:
            lsum_f, lsum_n, cnt = lsum_f + lf, lsum_n + ln, cnt + ok
    nan = torch.full_like(lsum_f, float("nan"))
    far = torch.where(cnt > 0, torch.exp(lsum_f / cnt.clamp(min=1.0)), nan)
    nr = torch.where(cnt > 0, torch.exp(lsum_n / cnt.clamp(min=1.0)), nan)
    return nr, far, kb


def weighted_trimmed_mean(x: torch.Tensor, w: torch.Tensor, alpha: float) -> torch.Tensor:
    """x, w [N, K, H] (w >= 0, summing to 1 over K) -> [N, H]: the mean of the weighted distribution of x
    over K between its alpha and 1 - alpha quantiles (v0.7).  alpha 0 is the weighted mean, alpha 0.5 the
    weighted median; in between it is continuous (and differentiable almost everywhere) in x and w.
    A candidate with a large weight cannot be trimmed away; one far from the others with a small
    weight cannot pull the forecast towards it."""
    if alpha <= 0:
        return (x * w).sum(1)
    xs, order = torch.sort(x, dim=1)
    ws = torch.gather(w, 1, order)
    hi = torch.cumsum(ws, dim=1)
    lo = hi - ws
    if alpha >= 0.5:
        idx = (hi < 0.5).sum(1, keepdim=True).clamp(max=x.shape[1] - 1)
        return torch.gather(xs, 1, idx).squeeze(1)
    overlap = (hi.clamp(max=1.0 - alpha) - lo.clamp(min=alpha)).clamp(min=0.0)    # weight inside [alpha, 1 - alpha]
    return (xs * overlap).sum(1) / overlap.sum(1).clamp(min=1e-12)


def relative_log_error(err: torch.Tensor, ref: int = 0, eps: float = 1e-3, clip: float = 6.0) -> torch.Tensor:
    """log((err + eps) / (err of candidate `ref` + eps)), 0 where unavailable."""
    r = torch.log((err + eps) / (err[:, ref: ref + 1] + eps))
    return torch.nan_to_num(r, nan=0.0, posinf=clip, neginf=-clip).clamp(-clip, clip)


class CandidateHead(nn.Module):
    """Router over complete closed-form forecasts with an in-context backtest prior, plus an
    optional per-step combiner (see the module docstring)."""

    BETA0 = 2.0                     # backtest prior strength at initialisation (v0.3 default)

    def __init__(self, d_rep: int, d_model: int, horizon: int, n_quantiles: int, n_periods: int = 2,
                 n_calendar: int = 2, n_cycles: int = 3, n_long: int = 8, max_period_frac: float = 0.6,
                 backtest_len: int = 256, combiner_hidden: int = 64, local: int = 512,
                 ema_alpha: float = 0.3, anchored_drift: bool = False, backtest_windows: int = 1,
                 beta_init: float = 2.0, beta_floor: float = 0.0, anchored_seasonal: bool = False,
                 anchor_points: int = 6, anchor_decay: float = 0.0, recent_drift: int = 0,
                 horizon_aware: bool = False, short_beta_init: float = 2.0, beta_boost: float = 0.0,
                 path_trim: float = 0.0):
        super().__init__()
        self.beta_boost = float(beta_boost)      # v0.6: added to the learned prior strengths (inference knob)
        self.path_trim = float(path_trim)        # v0.7: trimmed mean of the candidates instead of their mean
        self.recent_drift = recent_drift
        self.horizon_aware = horizon_aware
        self.anchored = anchored_drift
        self.anchored_seasonal = anchored_seasonal
        self.anchor_points, self.anchor_decay = anchor_points, anchor_decay
        self.seasonal_kinds = seasonal_kinds(anchored_seasonal)
        self.backtest_windows = backtest_windows
        if not beta_init > beta_floor >= 0:
            raise ValueError("need beta_init > beta_floor >= 0")
        self.beta_floor = float(beta_floor)
        self.horizon, self.k, self.n_cal = horizon, n_periods, n_calendar
        self.n_cycles, self.n_long, self.max_frac = n_cycles, n_long, max_period_frac
        self.backtest_len, self.local, self.alpha = backtest_len, local, ema_alpha
        self.n_slots = n_periods + n_calendar
        self.names = candidate_names(self.n_slots, anchored_drift, anchored_seasonal, recent_drift)
        self.n_level = len(level_names(anchored_drift, recent_drift))
        K = self.n_cand = len(self.names)
        self.n_feat = 2 * self.n_slots + 2 * K + 2 + ((K + 1) if horizon_aware else 0)
        self.feat = nn.Linear(self.n_feat, d_model)
        # near K, far K, decay, beta near, beta far (+ v0.5 horizon_aware: short-backtest beta near, far)
        self.router = nn.Linear(d_rep, 2 * K + 3 + (2 if horizon_aware else 0))
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self._beta_shift = math.log(math.expm1(beta_init - beta_floor))   # floor + softplus(shift) = beta_init
        self._sbeta_shift = math.log(math.expm1(short_beta_init)) if short_beta_init > 0 else -20.0
        self.combiner_hidden = combiner_hidden
        if combiner_hidden > 0:
            self.comb_proj = nn.Linear(d_rep, combiner_hidden)
            self.comb = nn.Sequential(nn.Linear(combiner_hidden + K + 4, combiner_hidden), nn.GELU(),
                                      nn.Linear(combiner_hidden, n_quantiles))
            nn.init.zeros_(self.comb[-1].weight)
            nn.init.zeros_(self.comb[-1].bias)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def periods(self, xn: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detected periods followed by the calendar ones -> periods, autocorrelation [N, S]."""
        acf, cnt = autocorrelation(xn, mask, dtype=torch.float32)
        per, strength = detect_periods(xn, mask, self.k, self.max_frac, acf=acf, cnt=cnt)
        cols_p, cols_s = [per], [strength]
        for j in range(self.n_cal):
            h = hints[:, j] if hints is not None and hints.shape[1] > j else \
                torch.zeros(xn.shape[0], dtype=torch.long, device=xn.device)
            p, s = hint_periods(acf, mask, h)
            cols_p.append(p.unsqueeze(-1))
            cols_s.append(s.unsqueeze(-1))
        return torch.cat(cols_p, -1), torch.cat(cols_s, -1)

    @torch.no_grad()
    def prepare(self, xn: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor],
                horizon: int, req: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Everything closed-form: periods, candidate paths, backtest errors, router features.
        req [N] (horizon_aware): the horizon each series is forecast for (default min(horizon, H_max))."""
        L = xn.shape[-1]
        periods, strength = self.periods(xn, mask, hints)
        ema = masked_ema(xn, mask, self.alpha)
        kw = dict(local=self.local, n_cycles=self.n_cycles, n_long=self.n_long, anchored=self.anchored,
                  anchored_seasonal=self.anchored_seasonal, anchor_points=self.anchor_points,
                  anchor_decay=self.anchor_decay, recent_drift=self.recent_drift)
        cand, valid, disp = candidate_paths(xn, mask, periods, horizon, ema=ema, **kw)
        # align the backtest to the first calendar cycle, else to the first detected period
        align = periods[:, self.k] if self.n_cal > 0 else periods[:, 0]
        align = torch.where(align > 1, align, periods[:, 0])
        cap = (3 * self.backtest_len) // 2 if getattr(self, "static_backtest", False) else None
        en, ef, kb = backtest_errors(xn, mask, periods, ema, kmax=self.backtest_len, align=align,
                                     n_windows=self.backtest_windows, hor_cap=cap, **kw)
        rn, rf = relative_log_error(en), relative_log_error(ef)
        base = torch.log(ef[:, 0].nan_to_num(nan=1.0) + 1e-3)                  # how predictable at all
        parts = [torch.log(periods.float()) / math.log(L), strength, rn / 6.0, rf / 6.0,
                 (base / 6.0).unsqueeze(-1), (torch.log(kb.float()) / math.log(self.backtest_len)).unsqueeze(-1)]
        extra = {}
        if self.horizon_aware:
            # v0.5: a second backtest as long as the requested horizon (whole calendar cycles when they
            # fit), so a 14-step daily forecast is judged on the last 14, 28, 42 days rather than on
            # windows 8 months back.  Only series asked for less than backtest_len have one; for the
            # others it would repeat the first, so their extra prior and features are 0
            N = xn.shape[0]
            if req is None:
                req = torch.full((N,), min(horizon, self.horizon), dtype=torch.long, device=xn.device)
            req = req.long().clamp(1, self.horizon)
            kmax_s = req.clamp(min=4, max=self.backtest_len)
            rs, kb_s = torch.zeros_like(rf), kb.clone()
            sub = torch.nonzero(kmax_s < self.backtest_len).squeeze(-1)
            if sub.numel():
                _, ef_s, kb_sub = backtest_errors(xn[sub], mask[sub], periods[sub], ema[sub], kmax=kmax_s[sub],
                                                  align=align[sub], n_windows=self.backtest_windows, **kw)
                rs[sub], kb_s[sub] = relative_log_error(ef_s), kb_sub
            parts += [rs / 6.0, (torch.log(req.float()) / math.log(self.horizon)).unsqueeze(-1)]
            extra = {"rel_short": rs, "kb_short": kb_s}
        feats = torch.cat(parts, dim=-1)
        # level candidates spread like their backtest error, seasonal ones like their cycles
        err_c = ef.nan_to_num(nan=0.0)
        n_lv = self.n_level
        dl = err_c[:, :n_lv].unsqueeze(-1).expand(-1, -1, horizon)
        ds = disp.repeat(1, len(self.seasonal_kinds), 1)
        return {"periods": periods, "strength": strength, "cand": cand, "valid": valid,
                "spread": torch.cat([dl, ds], dim=1), "rel_near": rn, "rel_far": rf, "kb": kb,
                "feats": feats, **extra}

    def forward(self, rep: torch.Tensor, prep: Dict[str, torch.Tensor], horizon: int, h_max: int
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """rep [N, d_rep] -> path [N, H], combiner offsets [N, H, Q] (or None) and diagnostics."""
        K = self.n_cand
        H = horizon
        cand, valid = prep["cand"], prep["valid"]
        r = self.router(rep).float()
        floor = self.beta_floor + self.beta_boost
        beta_n = floor + F.softplus(r[:, 2 * K + 1: 2 * K + 2] + self._beta_shift)
        beta_f = floor + F.softplus(r[:, 2 * K + 2: 2 * K + 3] + self._beta_shift)
        ln = r[:, :K] - beta_n * prep["rel_near"]
        lf = r[:, K: 2 * K] - beta_f * prep["rel_far"]
        betas = [beta_n, beta_f]
        if self.horizon_aware:        # + the horizon-matched backtest, with its own learned strength
            bs_n = F.softplus(r[:, 2 * K + 3: 2 * K + 4] + self._sbeta_shift)
            bs_f = F.softplus(r[:, 2 * K + 4: 2 * K + 5] + self._sbeta_shift)
            ln = ln - bs_n * prep["rel_short"]
            lf = lf - bs_f * prep["rel_short"]
            betas += [bs_n, bs_f]
        ln, lf = ln.masked_fill(~valid, -1e4), lf.masked_fill(~valid, -1e4)
        w_near, w_far = torch.softmax(ln, -1), torch.softmax(lf, -1)
        tau = 16.0 * torch.exp(r[:, 2 * K: 2 * K + 1].clamp(-6, 6))
        hh = torch.arange(H, device=rep.device, dtype=torch.float32).unsqueeze(0)
        ramp = 1.0 - torch.exp(-hh / tau)                                          # [N, H]
        near = torch.einsum("nk,nkh->nh", w_near, cand)
        far = torch.einsum("nk,nkh->nh", w_far, cand)
        path = (1 - ramp) * near + ramp * far
        out_path = path
        if self.path_trim > 0:        # v0.7: the forecast follows the trimmed mean; the combiner's inputs stay
            w = (1 - ramp).unsqueeze(1) * w_near.unsqueeze(-1) + ramp.unsqueeze(1) * w_far.unsqueeze(-1)
            out_path = weighted_trimmed_mean(cand, w, self.path_trim)
        diag = {"w_near": w_near, "w_far": w_far, "tau": tau.squeeze(-1), "beta": torch.cat(betas, -1)}
        if self.combiner_hidden <= 0:
            return out_path, None, diag
        spread = (1 - ramp) * torch.einsum("nk,nkh->nh", w_near, prep["spread"]) \
            + ramp * torch.einsum("nk,nkh->nh", w_far, prep["spread"])
        devs = torch.asinh(torch.where(valid.unsqueeze(-1), cand - path.unsqueeze(1), torch.zeros_like(cand)))
        hc = hh.clamp(max=h_max - 1)
        pe = torch.stack([torch.log1p(hc) / math.log1p(h_max), hc / h_max], dim=-1).expand(rep.shape[0], H, 2)
        z = F.gelu(self.comb_proj(rep.float())).unsqueeze(1).expand(-1, H, -1)
        inp = torch.cat([z, devs.transpose(1, 2), torch.asinh(spread).unsqueeze(-1),
                         torch.asinh(path).unsqueeze(-1), pe], dim=-1)
        return out_path, self.comb(inp), diag
