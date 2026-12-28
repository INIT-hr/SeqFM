# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (patchlinear_fm/model/experts.py) at v0.48.6; changes: none.
"""
Expert head for PatchLinear-FM: closed-form forecasters routed per series (v0.1, extended in v0.2).

A linear readout of a fixed-length window is a fixed map from the past to the future, so a single
set of weights cannot copy "one cycle back" when the cycle length changes from series to series.
That is the core zero-shot skill a per-dataset PatchLinear never needed.  The expert head adds it
without attention: the periods are read off the context's autocorrelation, closed-form experts
build candidate paths from them, and the network only decides how to combine them.

  level experts     last value, EMA level, context mean, mean of the latest cycle,
                    OLS trend line, damped OLS trend (v0.2: + context median)
                    -> mixed by two softmaxes (near and far horizon) blended with a learned decay
  seasonal experts  zero-mean profile of the last `n_cycles` cycles of each detected period
                    (v0.2: + the calendar cycle of the frequency, when one is given)
                    -> added through sigmoid gates
  residual          the quantile head (predicts corrections and the spread)

    q_tau[h] = sum_e w_e(h) level_e[h] + sum_i g_i season_i[h] + head_tau[h]

All experts work in normalised units and need no parameters; the router is one linear layer on the
series representation, which also receives the periods and their autocorrelation.

v0.2 options (all off in v0.1, whose checkpoints load and behave unchanged):
  expert context   the experts read a longer history than the backbone; no weight depends on its
                   length, so 2,048 points cost little and reveal 5-minute days and 10-second hours
  period hint      an extra seasonal expert on the calendar cycle of the series' frequency
  gate prior       gate_i = sigmoid(router_i + kappa * (acf_i - 0.5)), kappa learned (starts at 6),
                   so strongly periodic series start with the seasonal experts switched on
  median expert    the context median, a level that dips and spikes do not drag
Because the experts are closed-form they extend to any horizon; the model uses that for horizons
beyond the quantile head instead of feeding its own forecasts back in.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

N_LEVEL = 6                       # level experts in v0.1
LEVEL_NAMES = ("last", "ema", "mean", "cycle_mean", "trend", "damped_trend", "median")


def _ols_detrend(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Remove the least-squares line through the observed points (float64)."""
    L = x.shape[-1]
    pos = torch.arange(L, device=x.device, dtype=x.dtype).unsqueeze(0)
    n = m.sum(-1, keepdim=True).clamp(min=1.0)
    tb = (pos * m).sum(-1, keepdim=True) / n
    xb = (x * m).sum(-1, keepdim=True) / n
    stt = (((pos - tb) ** 2) * m).sum(-1, keepdim=True)
    b = ((pos - tb) * (x - xb) * m).sum(-1, keepdim=True) / stt.clamp(min=1e-12)
    return x - (xb + b * (pos - tb))


@torch.no_grad()
def autocorrelation(xn: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype = torch.float64
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autocorrelation of the linearly detrended context over observed pairs, and the pair counts.
    xn, mask [N, L] -> acf [N, L] (acf[:, 0] = 1), cnt [N, L].  float32 (v0.3) is plenty for
    finding peaks and much faster on GPUs with little float64 throughput."""
    N, L = xn.shape
    m = mask.to(dtype)
    x = torch.where(mask, _ols_detrend(xn.to(dtype), m), torch.zeros((), dtype=dtype, device=xn.device))
    n_fft = 1 << (2 * L - 1).bit_length()
    X = torch.fft.rfft(x, n_fft)
    M = torch.fft.rfft(m, n_fft)
    num = torch.fft.irfft(X * X.conj(), n_fft)[:, :L]
    cnt = torch.fft.irfft(M * M.conj(), n_fft)[:, :L].round()
    acf = num / cnt.clamp(min=1.0)
    acf = (acf / acf[:, :1].clamp(min=1e-12)).float()
    return acf, cnt.float()


@torch.no_grad()
def detect_periods(xn: torch.Tensor, mask: torch.Tensor, k: int = 2, max_frac: float = 0.6,
                   min_lag: int = 2, min_acf: float = 0.25, min_prominence: float = 0.2,
                   acf: Optional[torch.Tensor] = None,
                   cnt: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Periods from peaks of the autocorrelation of the linearly detrended context.

    Returns periods [N, k] (1 = none found) and their autocorrelation in [0, 1].
    periods[:, 0] is the shortest strong period: among peaks within 0.1 of the best one the
    smallest lag (so a cycle is preferred over its multiples), refined to the highest
    autocorrelation within -5%/+10% of it (long cycles give a broad, jagged peak).
    periods[:, 1] is the best peak at least 10% away from the first, e.g. the week in hourly data.
    A peak counts if its autocorrelation exceeds `min_acf` and has risen by `min_prominence` above
    the lowest value at smaller lags (which rules out the initial decay of smooth or persistent
    series).  Lags up to max_frac of the observed context are considered (>= ~1.7 cycles seen).
    """
    N, L = xn.shape
    dev = xn.device
    if acf is None or cnt is None:
        acf, cnt = autocorrelation(xn, mask)
    n_obs = mask.to(torch.float32).sum(-1, keepdim=True)
    lag = torch.arange(L, device=dev).unsqueeze(0).expand(N, L)
    lagf = lag.float()
    valid = (lag >= min_lag) & (lagf <= max_frac * n_obs) & (cnt >= 8)
    peak = torch.zeros_like(valid)
    peak[:, 1:-1] = (acf[:, 1:-1] > acf[:, :-2]) & (acf[:, 1:-1] >= acf[:, 2:])
    runmin = torch.cummin(torch.cat([acf[:, 1:2], acf[:, 1:]], dim=1), dim=1).values
    ok = valid & peak & (acf - runmin >= min_prominence) & (acf > min_acf)
    score = torch.where(ok, acf, torch.full_like(acf, -2.0))
    best = score.amax(-1, keepdim=True)
    found = best.squeeze(-1) > -1.0
    near = ok & (score >= best - 0.1)
    p0 = torch.where(near, lag, torch.full_like(lag, L)).amin(-1, keepdim=True).float()
    win = valid & (lagf >= torch.floor(0.95 * p0)) & (lagf <= torch.ceil(1.1 * p0) + 1)
    p_short = torch.where(win, acf, torch.full_like(acf, -9.0)).argmax(-1)
    ps = p_short.float().unsqueeze(-1)
    far = (lagf - ps).abs() > 0.1 * ps
    score2 = torch.where(far, score, torch.full_like(score, -2.0))
    p_long = torch.where(score2.amax(-1) > -1.0, score2.argmax(-1), torch.ones_like(p_short))
    periods = torch.stack([p_short, p_long], dim=-1)
    if k > 2:   # further peaks by score
        rest = torch.topk(score2, k - 1, dim=-1)
        extra = torch.where(rest.values[:, 1:] > -1.0, rest.indices[:, 1:], torch.ones_like(rest.indices[:, 1:]))
        periods = torch.cat([periods, extra], dim=-1)
    periods = periods[:, :k]
    periods = torch.where(found.unsqueeze(-1) & (periods < L) & (periods >= min_lag), periods,
                          torch.ones_like(periods))
    strength = torch.gather(acf, 1, periods.clamp(max=L - 1)).clamp(0.0, 1.0)
    strength = torch.where(periods > 1, strength, torch.zeros_like(strength))
    return periods, strength


@torch.no_grad()
def hint_periods(acf: torch.Tensor, mask: torch.Tensor, hint: torch.Tensor,
                 max_frac: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calendar period per series ([N], 0/1 = none) -> period [N] (1 if unusable) and its
    autocorrelation.  Usable when at least 1.25 cycles are observed (max_frac 0.8)."""
    N, L = acf.shape
    n_obs = mask.to(torch.float32).sum(-1)
    P = hint.to(device=acf.device, dtype=torch.long).reshape(N)
    ok = (P >= 2) & (P < L) & (P.float() <= max_frac * n_obs)
    P = torch.where(ok, P, torch.ones_like(P))
    s = torch.gather(acf, 1, P.clamp(max=L - 1).unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
    return P, torch.where(ok, s, torch.zeros_like(s))


@torch.no_grad()
def seasonal_profiles(xn: torch.Tensor, mask: torch.Tensor, periods: torch.Tensor, horizon: int,
                      n_cycles: int = 3) -> torch.Tensor:
    """Zero-mean average of the last n_cycles cycles of each period, repeated over the horizon.
    xn, mask [N, L]; periods [N, k] -> [N, k, horizon] (zeros where no period was found)."""
    N, L = xn.shape
    k = periods.shape[1]
    h = torch.arange(horizon, device=xn.device).view(1, 1, horizon)
    P = periods.unsqueeze(-1)
    src_x = xn.unsqueeze(1).expand(N, k, L)
    src_m = mask.unsqueeze(1).expand(N, k, L)
    acc = torch.zeros(N, k, horizon, device=xn.device)
    cnt = torch.zeros(N, k, horizon, device=xn.device)
    for j in range(1, n_cycles + 1):
        idx = L - j * P + (h % P)
        ok = idx >= 0
        idx_c = idx.clamp(0, L - 1)
        vals = torch.gather(src_x, 2, idx_c)
        mk = torch.gather(src_m, 2, idx_c) & ok
        acc += torch.where(mk, vals, torch.zeros_like(vals))
        cnt += mk.to(acc.dtype)
    prof = torch.where(cnt > 0, acc / cnt.clamp(min=1.0), torch.zeros_like(acc))
    # centre on the mean of the cycles used, i.e. over whole cycles rather than over the horizon
    pos = torch.arange(L, device=xn.device).view(1, 1, L)
    used = (pos >= L - n_cycles * P) & src_m
    centre = torch.where(used, src_x, torch.zeros_like(src_x)).sum(-1, keepdim=True) \
        / used.to(prof.dtype).sum(-1, keepdim=True).clamp(min=1.0)
    prof = prof - centre
    return prof * (periods > 1).unsqueeze(-1).to(prof.dtype)


@torch.no_grad()
def level_paths(xn: torch.Tensor, mask: torch.Tensor, trend: torch.Tensor, cycle: torch.Tensor,
                horizon: int, damping: float = 0.97, local: Optional[int] = None,
                median: bool = False) -> torch.Tensor:
    """
    [N, 6 (+1), horizon]: last value, EMA level, context mean (0), mean of the latest cycle,
    OLS trend line, damped OLS trend (and the context median).  `trend` is the backbone's EMA
    trend, `cycle` the period whose latest cycle is averaged.  The context mean, line and median
    use the last `local` points (the backbone's context, which defines the normalisation) when the
    experts see a longer history; the latest cycle may reach further back.
    """
    N, L = xn.shape
    dev, dt = xn.device, torch.float32
    pos_all = torch.arange(L, device=dev, dtype=dt).unsqueeze(0)
    idx = torch.where(mask, pos_all.long().expand(N, L), torch.full((N, L), -1, device=dev)).amax(-1)
    last = torch.where(idx >= 0, xn.gather(-1, idx.clamp(min=0).unsqueeze(-1)).squeeze(-1), torch.zeros(N, device=dev))
    ema = trend[:, -1]
    # mean of the latest cycle (the last P observed positions; P = 1 -> last value)
    P = cycle.clamp(min=1).to(dt).unsqueeze(-1)
    recent = (pos_all >= L - P) & mask
    cyc_mean = torch.where(recent, xn, torch.zeros_like(xn)).sum(-1) / recent.to(dt).sum(-1).clamp(min=1.0)
    cyc_mean = torch.where(recent.any(-1), cyc_mean, last)
    # OLS line over the local context (seasonally neutral when it spans several cycles)
    lc = min(local or L, L)
    xl, ml = xn[:, -lc:], mask[:, -lc:]
    pos = torch.arange(lc, device=dev, dtype=dt).unsqueeze(0)
    m = ml.to(dt)
    n = m.sum(-1)
    tbar = (pos * m).sum(-1) / n.clamp(min=1.0)
    xbar = (xl * m).sum(-1) / n.clamp(min=1.0)
    stt = (((pos - tbar.unsqueeze(-1)) ** 2) * m).sum(-1)
    stx = ((pos - tbar.unsqueeze(-1)) * (xl - xbar.unsqueeze(-1)) * m).sum(-1)
    slope = torch.where((n >= 3) & (stt > 0), stx / stt.clamp(min=1e-12), torch.zeros(N, device=dev))
    hh = torch.arange(1, horizon + 1, device=dev, dtype=dt).unsqueeze(0)
    line_end = xbar + slope * (lc - 1 - tbar)
    trend_line = line_end.unsqueeze(-1) + slope.unsqueeze(-1) * hh
    damp = torch.cumsum(damping ** hh, dim=-1)
    damped = line_end.unsqueeze(-1) + slope.unsqueeze(-1) * damp
    flat = lambda v: v.unsqueeze(-1).expand(N, horizon)  # noqa: E731
    paths = [flat(last), flat(ema), torch.zeros(N, horizon, device=dev), flat(cyc_mean), trend_line, damped]
    if median:
        med = torch.nanmedian(torch.where(ml, xl, torch.full_like(xl, float("nan"))), dim=-1).values
        paths.append(flat(torch.nan_to_num(med, nan=0.0)))
    return torch.stack(paths, dim=1)


class ExpertHead(nn.Module):
    """Router over closed-form experts.  The router starts at zero: equal level weights and
    seasonal gates of 0.5 (or set by the autocorrelation with the gate prior)."""

    def __init__(self, d_rep: int, d_model: int, horizon: int, n_periods: int = 2, n_cycles: int = 3,
                 max_period_frac: float = 0.6, median_expert: bool = False, period_hint: bool = False,
                 gate_prior: bool = False):
        super().__init__()
        self.horizon, self.k, self.n_cycles, self.max_frac = horizon, n_periods, n_cycles, max_period_frac
        self.median, self.use_hint, self.use_gate_prior = median_expert, period_hint, gate_prior
        self.n_level = N_LEVEL + int(median_expert)
        self.n_seas = n_periods + int(period_hint)
        self.feat = nn.Linear(2 * self.n_seas, d_model)
        self.router = nn.Linear(d_rep, 2 * self.n_level + self.n_seas + 1)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        if gate_prior:
            self.gate_slope = nn.Parameter(torch.tensor(6.0))
        self.register_buffer("hh", torch.arange(horizon, dtype=torch.float32), persistent=False)

    @property
    def level_names(self) -> Tuple[str, ...]:
        return LEVEL_NAMES[: self.n_level]

    @torch.no_grad()
    def periods(self, xn: torch.Tensor, mask: torch.Tensor, hint: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detected periods (and the calendar period, with the hint slot) -> periods [N, n_seas],
        their autocorrelation [N, n_seas] and the router features [N, 2 * n_seas]."""
        acf, cnt = autocorrelation(xn, mask)
        periods, strength = detect_periods(xn, mask, self.k, self.max_frac, acf=acf, cnt=cnt)
        if self.use_hint:
            h = hint if hint is not None else torch.zeros(xn.shape[0], dtype=torch.long, device=xn.device)
            ph, sh = hint_periods(acf, mask, h)
            periods = torch.cat([periods, ph.unsqueeze(-1)], dim=-1)
            strength = torch.cat([strength, sh.unsqueeze(-1)], dim=-1)
        L = xn.shape[-1]
        feats = torch.cat([torch.log(periods.float()) / math.log(L), strength], dim=-1)
        return periods, strength, feats

    def forward(self, rep: torch.Tensor, xn: torch.Tensor, mask: torch.Tensor, trend: torch.Tensor,
                periods: torch.Tensor, strength: Optional[torch.Tensor] = None, horizon: Optional[int] = None,
                local: Optional[int] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        H = horizon or self.horizon
        hh = self.hh if H == self.horizon else torch.arange(H, device=xn.device, dtype=torch.float32)
        cycle = periods[:, 0]
        if self.use_hint:          # no detected cycle: average the calendar one instead
            cycle = torch.where(cycle > 1, cycle, periods[:, -1])
        with torch.no_grad():
            levels = level_paths(xn, mask, trend, cycle, H, local=local, median=self.median)
            seas = seasonal_profiles(xn, mask, periods, H, self.n_cycles)
        r = self.router(rep).float()
        nl = self.n_level
        w_near = torch.softmax(r[:, :nl], dim=-1)
        w_far = torch.softmax(r[:, nl: 2 * nl], dim=-1)
        logits = r[:, 2 * nl: 2 * nl + self.n_seas]
        if self.use_gate_prior and strength is not None:
            logits = logits + self.gate_slope * (strength - 0.5)
        gates = torch.sigmoid(logits)
        tau = 16.0 * torch.exp(r[:, -1:].clamp(-6, 6))                               # decay time, steps
        ramp = 1.0 - torch.exp(-hh.unsqueeze(0) / tau)                               # [N, H]: 0 -> 1
        level = (1 - ramp) * (w_near.unsqueeze(-1) * levels).sum(1) + ramp * (w_far.unsqueeze(-1) * levels).sum(1)
        path = level + (gates.unsqueeze(-1) * seas).sum(1)
        diag = {"w_near": w_near, "w_far": w_far, "gates": gates, "tau": tau.squeeze(-1)}
        return path, diag
