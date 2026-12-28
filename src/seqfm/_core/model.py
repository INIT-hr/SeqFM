# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/model.py) at v0.48.6; changes: the KronLSTM mixer and its kernels removed (attention mixer only), RMSNorm from norm.py, the candidate head from candidates.py.
"""
SeqFM v0.2: a patch forecaster whose tokens pass through a causal mixer, trained with forecast tokens.

Tokens.  A sequence is cut into tokens of `patch` (32) points.  Token j reads its 32 values in its own frame,
asinh((x - mu_j) / sigma_j), and their 32 observation flags (Timestral's patch embedding: a residual MLP of the 64
numbers).  mu_j and sigma_j are the mean and spread of every observed value up to the end of patch j (Timestral's
causal per-patch standardisation, float64), sigma_j at least `scale_rel_floor` of the mean |x| so far, so a series
that is constant for a while does not get a zero scale.

Targets.  Token j forecasts patch j + 1 (32 steps, 21 quantiles), in the frame of the last visible patch at or
before it.  A visible token forecasts in its own frame.  Forecast tokens replace a span of patches by a learned mask
embedding plus an embedding of their offset k from the span's origin; masked token o - 1 + k forecasts patch o + k
in the frame of patch o - 1, the last visible one.  With up to 31 forecast tokens behind the last visible token, one
pass forecasts 32 patches = 1,024 steps, which is how inference runs: the context's last token and 31 forecast
tokens after it.  Training masks up to `spans` contiguous spans per sequence (contiguous, so a recurrent mixer sees
the same thing it sees at inference: forecast tokens after the last visible one), and every other token forecasts
the next patch: every patch after the first is a target.  The frames include the masked patches' true values, which
only later visible tokens use.  The loss is the pinball loss in asinh units (Timestral's), no target clipping.

Candidates.  v1.3's closed-form forecasts (PatchLinear-FM's CandidateHead: 44 paths of level, trend, seasonal and
anchored kinds, with their rolling backtest errors) are computed from the 8,192 points before a span's origin, in
the origin's frame, and each forecast token (and the origin token o - 1) gets the 32 values of every candidate for
the patch it forecasts, an inverse-backtest-weighted ensemble of them, and the backtest features, through an MLP
whose output starts at zero.  v0.2 (train.cand_spans "one"): one span per sequence carries them, and `cand_dropout`
of the sequences none, so the network also forecasts without them (~23% of the forecast tokens had candidates).
v0.3 ("all"): every span but a random `cand_dropout` share of them (~70%), as inference always gives them; their
windows are prepared in one stacked call.  Either way the step never reads anything back from the GPU.

Quantiles.  Timestral's monotone head: the median is free and the other levels fan out from it by
width_factor x (level gap) x softplus increments, so the 21 quantiles never cross.  Forecasts are
mu + sigma * sinh(q) in the origin frame, capped at the context's range plus `extreme_sigmas` scales.

Mixers: `kronlstm` (seqfm/kron.py: NX-AI/KronLSTM's Triton kernels when available, else the chunkwise PyTorch form)
or `attention` (causal, a sigmoid output gate and rotary positions on half of each head, as Timestral's).

Groups (v0.5.0, model.group_attention).  A batch's rows can come in groups of V consecutive rows, the series of one
item: targets first, then covariates, then padding (role -1).  Each row has a role: target (0), past-only covariate
(1, known up to the forecast origin) or known-future covariate (2, known over the horizon too).  After every
block's time mixer, `GroupAttention` lets a token read the tokens of its group at the same time step: a target
every other row, a covariate only the other covariates, so covariates inform targets and never the reverse (the
roles of Timestral's and Chronos-2's cross-series attention).  A learned sink key with a zero value lets a token
read nothing: a lone series gets exactly nothing from the layer.  v0.40.0 (model.group_self): every row may also
read itself, and a lone series passes through the layers as a group of one (Chronos-2's group attention, where a
group may be a single series), so the layers take part in every forecast.  A known-future covariate enters one
patch ahead (its token t holds patch t + 1, the patch target token t forecasts); a past-only covariate is hidden
wherever its group's targets are forecast (the spans), as at inference, where its future is unknown.  Only targets
are forecast and scored.  A role embedding marks each row.  The layers' output projections and the role embedding
start at zero.

The innovation channel (v0.9.0, model.innovations; seqfm/v2/innovations.py).  The errors of the context tokens' own
next-patch forecasts, in units of each forecast's spread, are read by a small causal mixer (across the series of an
item when a batch holds items) whose state at a forecast's origin shifts and widens that forecast in the same units.
Training scores both the backbone's forecasts and the corrected ones (train.innov_weight); inference reads the
errors over the mixer's receptive field before the origin.  Items without group attention (v0.9.0) are read row by
row: only the channel crosses between an item's series.

The spread-weighted loss (v0.11.0, train.spread; spread_weights).  Each trained value's pinball loss is weighted by
the inverse of the width of its forecast's predicted 80% interval in asinh units (at least train.spread_floor), per
value or per token (a token's points share one weight, from their mean width); the weights are not differentiated
and average 1 over each batch.  The benchmarks average errors relative to a baseline geometrically, so a value counts
there in inverse proportion to the error expected of it; the plain loss gives every value the same pull.  The
weights depend only on what the model reads, so every quantile's target is unchanged: only where the capacity goes.

The parity backbone (v0.12.0, model.parity; ParityLinear and below).  Negating a series negates its frames' means,
keeps their spreads, and so negates every value the model reads (asinh is odd).  Every hidden vector is split into a
sign-invariant half and a sign-flipping half that never mix: values enter the flipping half through bias-free maps,
flags and squared values the invariant half; projections are block-diagonal and bias-free on the flipping half;
attention scores (even . even + odd . odd), the attention and SwiGLU gates (read from the invariant half and the
flipping half squared) and the norms do not change sign; the head gives sign-flipping medians and skews and
sign-invariant spreads.  So the negated series gets exactly the mirrored quantiles, q_tau(-x) = -q_(1-tau)(x), and the
flip augmentation and the flipped second pass at inference change nothing.  The closed-form candidates are not
exactly sign-symmetric, so a parity model reads those of the series and of its negation as their difference (sign-
flipping) and their sum (invariant).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import RMSNorm
from .calendar import CHUNK_POINTS, N_FEATURES, n_token_features, point_features, shifted, token_features
from .config import ModelConfig
from .innovations import InnovationMixer, correct, innovations, item_allow

DECILES = tuple(round(0.1 * i, 1) for i in range(1, 10))
ROLE_PAD, ROLE_TARGET, ROLE_PAST, ROLE_KNOWN = -1, 0, 1, 2        # v0.5.0: a row's role in its group


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
@torch.no_grad()
def causal_frames(x: torch.Tensor, mask: torch.Tensor, patch: int, rel_floor: float, abs_floor: float
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [B, T] (any value where not observed), mask [B, T] bool, T = N x patch.

    -> mu, sigma [B, N] float64: the mean and standard deviation (Bessel's correction) of every observed value up
       to the end of each patch, sigma at least max(rel_floor x mean |x| so far, abs_floor); nobs [B, N]: how many
       values that is.  A patch with nothing observed up to its end gets mu 0, sigma 1.  The sums run on the values
       less the row's first observed value, so a series far from zero keeps its digits."""
    B, T = x.shape
    if T % patch:
        raise ValueError(f"length {T} is not a multiple of the patch {patch}")
    N = T // patch
    m = mask.to(torch.float64)
    xd = torch.where(mask, x.to(torch.float64), torch.zeros((), dtype=torch.float64, device=x.device))
    first = mask.to(torch.uint8).argmax(-1, keepdim=True)
    ref = xd.gather(1, first)
    xs = (xd - ref) * m
    n = m.reshape(B, N, patch).sum(-1).cumsum(-1)
    s1 = xs.reshape(B, N, patch).sum(-1).cumsum(-1)
    s2 = (xs * xs).reshape(B, N, patch).sum(-1).cumsum(-1)
    sa = xd.abs().reshape(B, N, patch).sum(-1).cumsum(-1)
    cnt = n.clamp(min=1.0)
    mean_s = s1 / cnt
    var = ((s2 - s1 * mean_s) / (n - 1.0).clamp(min=1.0)).clamp(min=0.0)
    floor = (rel_floor * sa / cnt).clamp(min=abs_floor)
    sigma = torch.maximum(var.sqrt(), floor)
    none = n < 0.5
    mu = torch.where(none, torch.zeros_like(mean_s), mean_s + ref)
    sigma = torch.where(none, torch.ones_like(sigma), sigma)
    return mu, sigma, n


CHECK = {"tokens": 16, "gain": 0.10, "min_tokens": 2}   # v0.35.0: the in-context check (fixed before its first run)


def check_gate(err_alone: torch.Tensor, err_cov: torch.Tensor, used: torch.Tensor, gain: float = 0.10,
               min_tokens: int = 2) -> torch.Tensor:
    """v0.35.0, the in-context check: how far a target's forecast reads its known covariates, from its context
    tokens' own next-patch forecasts read alone (err_alone [B]) and with the covariates (err_cov [B]), their pinball
    losses over the same recent tokens (used [B] of them): 1 where the covariates cut that loss by at least `gain`
    (a share), 0 where they did not cut it at all, linear between; 0 with fewer than min_tokens tokens to judge by."""
    ea, ec = err_alone.double(), err_cov.double()
    g = ((ea - ec) / (gain * ea).clamp_min(1e-12)).clamp(0.0, 1.0)
    ok = (used >= min_tokens) & (ea > 0) & torch.isfinite(ea) & torch.isfinite(ec)
    return torch.where(ok, g, torch.zeros_like(g))


def to_frame(values: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """asinh((values - mu) / sigma) in float32; values [B, N, P], mu and sigma [B, N] (float64)."""
    return torch.asinh((values.to(torch.float64) - mu.unsqueeze(-1)) / sigma.unsqueeze(-1)).float()


def from_frame(q: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Inverse of `to_frame`: mu + sigma sinh(q), float64; q [B, ...], mu and sigma [B]."""
    shape = (-1,) + (1,) * (q.dim() - 1)
    return mu.view(shape) + sigma.view(shape) * torch.sinh(q.to(torch.float64))


@torch.no_grad()
def right_align(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shift every row so its last observed value is the last position (rows with nothing observed stay).  The
    window sampler leaves a short series' future short (NaN after it); aligned, its points end where a context ends
    at inference, and no trailing token is left without a target."""
    return right_align_shift(x, mask)[:2]


@torch.no_grad()
def right_align_shift(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`right_align`, and each row's shift [B] (v0.8.0: aligned point p was point p - shift)."""
    B, T = x.shape
    pos = torch.arange(T, device=x.device)
    last = torch.where(mask, pos, torch.full_like(pos, -1)).amax(-1)
    shift = torch.where(last >= 0, T - 1 - last, torch.zeros_like(last))
    src = pos[None, :] - shift[:, None]
    ok = src >= 0
    src = src.clamp(min=0)
    return torch.where(ok, x.gather(1, src), torch.zeros_like(x)), ok & mask.gather(1, src), shift


# ---------------------------------------------------------------------------
# v0.5.0: groups
# ---------------------------------------------------------------------------
def group_allow(roles: torch.Tensor, V: int, self_read: bool = False) -> torch.Tensor:
    """roles [G x V] -> allow [G, V, V]: whether row i of a group may read row j: never itself or padding, a target
    every other row, a covariate only covariates (and padding nothing).  self_read (v0.40.0, model.group_self): every
    row but padding may also read itself."""
    r = roles.reshape(-1, V)
    valid = r >= 0
    target = r == ROLE_TARGET
    eye = torch.eye(V, dtype=torch.bool, device=roles.device)[None]
    cross = ~eye & (target[:, :, None] | ~target[:, None, :])
    return valid[:, :, None] & valid[:, None, :] & ((cross | eye) if self_read else cross)


@torch.no_grad()
def shift_known(x: torch.Tensor, mask: torch.Tensor, roles: torch.Tensor, patch: int
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Known-future covariates one patch ahead: their row's value at t becomes the value at t + patch (the last
    patch unobserved), so token t holds patch t + 1, the patch target token t forecasts.  Other rows unchanged."""
    known = (roles == ROLE_KNOWN)[:, None]
    xs = torch.cat([x[:, patch:], x.new_zeros(x.shape[0], patch)], -1)
    ms = torch.cat([mask[:, patch:], mask.new_zeros(mask.shape[0], patch)], -1)
    return torch.where(known, xs, x), torch.where(known, ms, mask)


@torch.no_grad()
def right_align_groups(x: torch.Tensor, mask: torch.Tensor, roles: torch.Tensor, V: int
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """`right_align` for groups: every row of a group moved by the shift that puts its targets' last observed value
    at the last position, so the group stays aligned in time."""
    return right_align_groups_shift(x, mask, roles, V)[:2]


@torch.no_grad()
def right_align_groups_shift(x: torch.Tensor, mask: torch.Tensor, roles: torch.Tensor, V: int
                             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`right_align_groups`, and each row's shift [B] (v0.9.0: the calendar of items' rows)."""
    B, T = x.shape
    pos = torch.arange(T, device=x.device)
    last = torch.where(mask & (roles == ROLE_TARGET)[:, None], pos, torch.full_like(pos, -1)).amax(-1)
    last = last.reshape(-1, V).amax(-1, keepdim=True).expand(-1, V).reshape(B)
    shift = torch.where(last >= 0, T - 1 - last, torch.zeros_like(last))
    src = pos[None, :] - shift[:, None]
    ok = src >= 0
    src = src.clamp(min=0)
    return torch.where(ok, x.gather(1, src), torch.zeros_like(x)), ok & mask.gather(1, src), shift


# ---------------------------------------------------------------------------
# forecast-token spans
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_spans(nobs: torch.Tensor, n_spans: int, max_span: int, region: float, min_obs: int,
                 generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Contiguous forecast-token spans for a batch.  nobs [B, N]: observations up to each token's end.

    The spans lie in the last `region` share of each row's trainable tokens (those from the first token whose frame
    holds min_obs observations): that part is cut into up to n_spans equal segments (fewer when a segment would be
    shorter than max_span + 3 tokens) and each segment [a, a + L) gets one span of m ~ U{1 .. min(max_span, L - 2)}
    tokens starting at s ~ U{a + 1 .. a + L - m - 1}: token s - 1 >= a is visible (the span's origin token) and the
    last masked token's target, patch s + m, is still inside the segment.
    -> start [B, n_spans] (the origin o = s: the first patch the span forecasts) and length m [B, n_spans],
       0 where a row has no span there.  No host synchronisation."""
    B, N = nobs.shape
    dev = nobs.device
    ok = nobs >= min_obs
    t0 = torch.where(ok.any(-1), ok.to(torch.uint8).argmax(-1), torch.full((B,), N, device=dev))
    r0 = torch.maximum(t0 + 1, N - torch.ceil(region * (N - t0).double()).long())
    lr = (N - r0).clamp(min=0)
    rows_spans = (lr // (max_span + 3)).clamp(min=1, max=n_spans)
    seg = lr // rows_spans
    i = torch.arange(n_spans, device=dev)[None]
    a = r0[:, None] + i * seg[:, None]
    last = i == rows_spans[:, None] - 1
    L = torch.where(last, lr[:, None] - (rows_spans[:, None] - 1) * seg[:, None], seg[:, None])
    mmax = torch.minimum(L - 2, torch.full_like(L, max_span)).clamp(min=0)
    active = (i < rows_spans[:, None]) & (mmax >= 1)
    u = torch.rand(B, n_spans, 2, device=dev, generator=generator, dtype=torch.float64)
    m = 1 + torch.minimum((u[..., 0] * mmax).floor().long(), (mmax - 1).clamp(min=0))
    cnt = (L - m - 1).clamp(min=1)
    s = a + 1 + torch.minimum((u[..., 1] * cnt).floor().long(), cnt - 1)
    zero = torch.zeros_like(m)
    return torch.where(active, s, zero), torch.where(active, m, zero)


@torch.no_grad()
def span_roles(start: torch.Tensor, length: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """start, length [B, S] -> masked [B, N] bool, fr [B, N] (the token whose frame each token forecasts in: its own,
    or its span's origin token start - 1) and off [B, N] (a masked token's offset from that origin token, 1 ..)."""
    t = torch.arange(N, device=start.device)
    inside = (t[None, None] >= start[..., None]) & (t[None, None] < (start + length)[..., None])   # [B, S, N]
    masked = inside.any(1)
    origin = ((start - 1)[..., None] * inside).sum(1)
    fr = torch.where(masked, origin, t[None].expand_as(origin))
    off = torch.where(masked, t[None] - fr, torch.zeros_like(fr))
    return masked, fr, off


def span_decay_norm(span_weight: float, decay: float, max_span: int) -> float:
    """v0.38.0, train.span_decay p: c in the span positions' weights (span_position_weights), so that a span of length
    m ~ U{1 .. max_span} (sample_spans) weighs on average what it weighed before, 1 + span_weight m: its origin token c,
    its forecast token k span_weight c (k + 1)^-p."""
    ms = range(1, int(max_span) + 1)
    old = sum(1.0 + span_weight * m for m in ms)
    new = sum(1.0 + span_weight * sum((k + 1.0) ** -decay for k in range(1, m + 1)) for m in ms)
    return old / new


def span_position_weights(masked: torch.Tensor, off: torch.Tensor, start: torch.Tensor, length: torch.Tensor,
                          span_weight: float, decay: float, max_span: int,
                          rows: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Each token's loss weight from its place in the spans, [B, N] (masked, off: span_roles; start, length [B, S]:
    sample_spans).  Up to v0.37: a forecast token span_weight, every other token 1.  v0.38.0, train.span_decay p > 0:
    a span's positions weigh more the nearer they are to its origin.  Its origin token (the last visible one, which
    forecasts the span's first patch as the context's last token does at inference) weighs c, its forecast token at
    offset k span_weight c (k + 1)^-p, every other token 1; c (span_decay_norm) keeps a span's expected weight.  rows
    [B] bool: the rows whose spans count (an item batch's targets); None: every row."""
    base = torch.where(masked, torch.full(masked.shape, float(span_weight), device=masked.device),
                       torch.ones(masked.shape, device=masked.device))
    if not decay:
        return base
    c = span_decay_norm(float(span_weight), float(decay), int(max_span))
    org = torch.zeros(masked.shape, dtype=torch.long, device=masked.device)
    org.scatter_add_(1, (start - 1).clamp(min=0), (length > 0).long())
    origin = org > 0
    if rows is not None:
        origin = origin & rows[:, None]
    fc = float(span_weight) * c * (off.float() + 1.0).pow(-float(decay))
    return torch.where(masked, fc, torch.where(origin, torch.full_like(fc, c), torch.ones_like(fc)))


@torch.no_grad()
def recent_inputs(x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, fr: torch.Tensor,
                  patch: int, points: int) -> torch.Tensor:
    """v0.10.0, model.recent: x [B, T] (any value where unobserved), mask [B, T], T = N x patch; mu, sigma [B, N]
    (causal_frames); fr [B, N] (the token whose frame each token forecasts in: its own, or its span's origin).

    -> [B, N, 2 points + 1] float32: for token j, with a = fr[j], the `points` points that end with patch a
       (patches a - points / patch + 1 .. a; those before the row's start count as unobserved): their offsets from
       the last observed of them in units of the frame's spread, asinh((x - last) / sigma_a), 0 where unobserved;
       their observed flags; and that last value's level in the frame, asinh((last - mu_a) / sigma_a), 0 when none
       is observed.  The window ends with patch a <= j: no token reads its targets."""
    B, T = x.shape
    N = T // patch
    xv = x.reshape(B, N, patch).to(torch.float64)
    ob = mask.reshape(B, N, patch)
    vs, os_ = [], []
    for back in range(points // patch - 1, -1, -1):                       # the oldest patch first
        idx = fr - back
        g = idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, patch)
        vs.append(xv.gather(1, g))
        os_.append(ob.gather(1, g) & (idx >= 0).unsqueeze(-1))
    wv, wo = torch.cat(vs, -1), torch.cat(os_, -1)                         # [B, N, points]
    seen = wo.any(-1)
    pos = points - 1 - wo.flip(-1).to(torch.uint8).argmax(-1)
    last = torch.where(seen, wv.gather(-1, pos.unsqueeze(-1)).squeeze(-1), torch.zeros_like(wv[..., 0]))
    mu_a, sg_a = mu.gather(1, fr), sigma.gather(1, fr)
    offs = torch.where(wo, torch.asinh((wv - last.unsqueeze(-1)) / sg_a.unsqueeze(-1)), torch.zeros_like(wv))
    level = torch.where(seen, torch.asinh((last - mu_a) / sg_a), torch.zeros_like(last))
    return torch.cat([offs.float(), wo.float(), level.float().unsqueeze(-1)], -1)


@torch.no_grad()
def spread_weights(q: torch.Tensor, w: torch.Tensor, mode: str, floor: float, lo: int, hi: int) -> torch.Tensor:
    """v0.11.0, train.spread: each trained value's weight on its pinball loss.  q [B, N - 1, P, Q] the forecasts'
    quantiles (asinh units), w [B, N - 1, P] the values' plain weights (0: not trained).  A value's weight is
    1 / max(width, floor), width its forecast's q[hi] - q[lo] (the 80% interval), or with mode token the mean width of
    its token's trained values; scaled so that sum(w x weights) = sum(w): the weighted mean over the batch is 1."""
    width = (q[..., hi] - q[..., lo]).float()
    wf = w.float()
    if mode == "token":
        on = (wf > 0).float()
        width = ((width * on).sum(-1, keepdim=True) / on.sum(-1, keepdim=True).clamp(min=1.0)).expand_as(wf)
    elif mode != "value":
        raise ValueError(f"unknown train.spread mode {mode!r}")
    s = 1.0 / width.clamp(min=floor)
    return s * (wf.sum() / (s * wf).sum().clamp(min=1e-12))


@torch.no_grad()
def candidate_spans(start: torch.Tensor, length: torch.Tensor, mode: str, dropout: float,
                    generator: Optional[torch.Generator] = None
                    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """The spans that carry candidates: rows [n], origins [n] and lengths [n] (length 0: a slot without a span,
    computed but unused), or Nones when none do.  A fixed count for a given batch size, so the candidates' shapes
    never depend on the data and nothing is read back from the GPU.

      all (v0.3)  every (row, span slot) pair but a random `dropout` share of them: ~70% of the forecast tokens
      one (v0.2)  one span of each row but a random `dropout` share of the rows, picked uniformly among its spans
                  (v0.2 drew it with torch.multinomial, which reads its input back and so stalled every step)"""
    B, S = start.shape
    dev = start.device
    if mode == "all":
        n_pairs = B * S
        n = n_pairs - int(round(dropout * n_pairs))
        if n <= 0:
            return None, None, None
        sel = torch.randperm(n_pairs, device=dev, generator=generator)[:n]
        return torch.div(sel, S, rounding_mode="floor"), start.reshape(-1)[sel], length.reshape(-1)[sel]
    if mode != "one":
        raise ValueError(f"cand_spans must be one or all, not {mode!r}")
    n = B - int(round(dropout * B))
    if n <= 0:
        return None, None, None
    rows = torch.randperm(B, device=dev, generator=generator)[:n]
    u = torch.rand(n, S, device=dev, generator=generator)
    pick = torch.where(length[rows] > 0, u + 1.0, u).argmax(-1, keepdim=True)     # uniform among the row's spans
    return rows, start[rows].gather(1, pick).squeeze(-1), length[rows].gather(1, pick).squeeze(-1)


def inference_roles(B: int, n_ctx: int, n_fc: int, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The roles of n_ctx context tokens followed by n_fc forecast tokens (origin token n_ctx - 1)."""
    N = n_ctx + n_fc
    t = torch.arange(N, device=device)
    masked = (t >= n_ctx)[None].expand(B, N)
    fr = torch.where(t >= n_ctx, torch.full_like(t, n_ctx - 1), t)[None].expand(B, N)
    off = (t - fr[0])[None].expand(B, N)
    return masked.contiguous(), fr.contiguous(), off.contiguous()


# ---------------------------------------------------------------------------
# v0.4.3: Decoupled Horizon Forecasting (Timestral's DHF)
# ---------------------------------------------------------------------------
# A training sequence of N patches is run as 2N tokens: the N context tokens (every patch, none masked) and N
# decoder tokens, one per position, made of the learned mask embedding and the embedding of its offset in its block.
# Each row's trainable positions are tiled into consecutive blocks of U{1 .. max_block} tokens; decoder token t of
# the block starting at s reads the context tokens j <= s and its block's decoder tokens up to itself, and
# forecasts patch t + 1.  The context tokens attend causally to the context only and get no loss, so every patch
# after the first is a decoder target and no context patch is hidden.  Targets are in the advancing frame (patch
# t + 1 in the frame of patch t, the true series' at training time); at inference a block's frames advance with its
# predicted medians (`advancing_frames`).  Our convention is kept: the token at position t forecasts patch t + 1,
# so a block's first decoder token sits at the position of the last context token it reads.
@torch.no_grad()
def dhf_layout(nobs: torch.Tensor, max_block: int, min_obs: int, generator: Optional[torch.Generator] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """nobs [B, N] -> start [B, N] (the position of the first decoder token of each position's block; -1 before
    the row's trainable tokens), off [B, N] (the offset in the block, 0 .. max_block - 1) and active [B, N] (a
    decoder token with a target: trainable and not the last position).  No host synchronisation."""
    B, N = nobs.shape
    dev = nobs.device
    ok = nobs >= min_obs
    t0 = torch.where(ok.any(-1), ok.to(torch.uint8).argmax(-1), torch.full((B,), N, device=dev))
    u = torch.rand(B, N, device=dev, generator=generator)
    lens = 1 + torch.minimum((u * max_block).floor().long(), torch.full_like(t0[:, None], max_block - 1))
    starts = t0[:, None] + torch.cumsum(lens, -1) - lens
    is_start = torch.zeros(B, N + 1, dtype=torch.bool, device=dev)
    is_start.scatter_(1, starts.clamp(max=N), True)
    t = torch.arange(N, device=dev)
    start = torch.where(is_start[:, :N], t[None].expand(B, N), torch.full((B, N), -1, device=dev)).cummax(-1).values
    off = torch.where(start >= 0, t[None] - start, torch.zeros_like(start))
    active = (start >= 0) & (t[None] < N - 1)
    return start, off, active


@torch.no_grad()
def dhf_mask(start: torch.Tensor) -> torch.Tensor:
    """start [B, N] (dhf_layout) -> the decoder queries' mask [B, 1, N, 2N] over [context ; decoder] keys (True =
    may attend): decoder token t reads the context tokens j <= start(t) and the decoder tokens u of its block with
    u <= t; a decoder token before the trainable tokens reads only itself."""
    B, N = start.shape
    t = torch.arange(N, device=start.device)
    ctx = t[None, None, :] <= start[:, :, None]
    same = (start[:, :, None] == start[:, None, :]) & (t[None, None, :] <= t[None, :, None]) & (start[:, :, None] >= 0)
    dec = same | torch.eye(N, dtype=torch.bool, device=start.device)[None]
    return torch.cat([ctx, dec], -1).unsqueeze(1)


@torch.no_grad()
def dhf_candidate_blocks(start: torch.Tensor, active: torch.Tensor, n_blocks: int, region: float,
                         generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Up to n_blocks blocks per row, drawn among those starting in the last `region` share of its trainable
    tokens (where the spans of the masked objective lie) -> first [B, S] (the position of each block's first decoder
    token) and size [B, S] (its decoder tokens with a target), 0 where a row has fewer blocks there."""
    B, N = start.shape
    dev = start.device
    t = torch.arange(N, device=dev)
    t0 = torch.where(active.any(-1), active.to(torch.uint8).argmax(-1), torch.full((B,), N, device=dev))
    r0 = torch.maximum(t0, N - torch.ceil(region * (N - t0).double()).long())
    first = (start == t[None]) & active & (t[None] >= r0[:, None])
    keys = torch.where(first, torch.rand(B, N, device=dev, generator=generator), torch.full((B, N), -1.0, device=dev))
    top = keys.topk(min(n_blocks, N), -1)
    ok = top.values >= 0
    idx = torch.where(ok, top.indices, torch.zeros_like(top.indices))
    size = ((start[:, None, :] == idx[:, :, None]) & active[:, None, :]).sum(-1)
    return idx, torch.where(ok, size, torch.zeros_like(size))


@torch.no_grad()
def advancing_frames(x: torch.Tensor, mask: torch.Tensor, mu0: torch.Tensor, sigma0: torch.Tensor, q_med: torch.Tensor,
                     patch: int, rel_floor: float, abs_floor: float, lo: Optional[torch.Tensor] = None,
                     hi: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """The frames of a decoded block (v0.4.3, DHF): x, mask [B, T] the context (as causal_frames reads it), mu0,
    sigma0 [B] its last patch's frame, q_med [B, J, P] the block's median outputs (asinh frame units, patch k in
    frame k).  -> mu, sigma [B, J] float64: frame 0 is the context's last; frame k adds the medians of patches
    0 .. k - 1 (each in data units through its own frame), as causal_frames would with those values observed.  With
    the true values in place of the medians it is causal_frames of the longer series, the frames DHF trains in
    (Timestral's advancing refine frame, timestral.scaler.advancing_block_frames, in our frames' statistics).
    lo, hi [B]: the medians are clipped to them before they are folded in (the forecast's own clip), so the frames
    hold the values the forecast gives and the next block reads."""
    B, T = x.shape
    J = q_med.shape[1]
    m = mask.to(torch.float64)
    xd = torch.where(mask, x.to(torch.float64), torch.zeros((), dtype=torch.float64, device=x.device))
    first = mask.to(torch.uint8).argmax(-1, keepdim=True)
    ref = xd.gather(1, first)
    has = mask.any(-1, keepdim=True)
    xs = (xd - ref) * m
    n = m.sum(-1)
    s1 = xs.sum(-1)
    s2 = (xs * xs).sum(-1)
    sa = xd.abs().sum(-1)
    mus, sigmas = [mu0.to(torch.float64)], [sigma0.to(torch.float64)]
    for k in range(1, J):
        v = mus[-1][:, None] + sigmas[-1][:, None] * torch.sinh(q_med[:, k - 1].to(torch.float64))   # [B, P]
        v = torch.nan_to_num(v, nan=0.0)
        if lo is not None:
            v = torch.maximum(torch.minimum(v, hi[:, None]), lo[:, None])
        ref = torch.where(has, ref, v[:, :1])          # a context with nothing observed: the first median is the ref
        has = torch.ones_like(has)
        d = v - ref
        n = n + patch
        s1 = s1 + d.sum(-1)
        s2 = s2 + (d * d).sum(-1)
        sa = sa + v.abs().sum(-1)
        cnt = n.clamp(min=1.0)
        mean_s = s1 / cnt
        var = ((s2 - s1 * mean_s) / (n - 1.0).clamp(min=1.0)).clamp(min=0.0)
        floor = (rel_floor * sa / cnt).clamp(min=abs_floor)
        mus.append(mean_s + ref[:, 0])
        sigmas.append(torch.maximum(var.sqrt(), floor))
    return torch.stack(mus, 1), torch.stack(sigmas, 1)


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------
def build_candidate_head(horizon: int):
    """PatchLinear-FM v1.3's closed-form candidates and backtests (configs/fm/v13_trend.yaml), used only for
    `prepare` (no learned part): two detected periods and two calendar ones, 3 / 8-cycle seasonal averages,
    anchored trends and seasonal profiles, a 3-window rolling backtest of 256 points.  horizon_aware is off: the
    model always forecasts 1,024 steps.  The backtest paths run to a fixed length (static_backtest), so preparing
    the candidates never waits for the GPU."""
    from .candidates import CandidateHead
    head = CandidateHead(1, 1, horizon, 9, n_periods=2, n_calendar=2, n_cycles=3, n_long=8, max_period_frac=0.6,
                         backtest_len=256, combiner_hidden=0, local=512, ema_alpha=0.3, anchored_drift=True,
                         backtest_windows=3, beta_init=4.0, beta_floor=3.0, anchored_seasonal=True, anchor_points=6,
                         anchor_decay=0.0, recent_drift=16, horizon_aware=False, path_trim=0.2)
    head.static_backtest = True       # backtest paths to a fixed bound: the same errors, no GPU read-back
    return head


@torch.no_grad()
def candidate_inputs(head, xn: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], horizon: int,
                     patch: int, beta: float, trim: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
    """The candidates of windows xn [n, L] (in the forecast origin's linear frame, NaN-free; mask [n, L]) ->
    per-patch inputs [n, J, (K + 1) x patch] (asinh of every candidate's values in each of the J = horizon / patch
    patches, then of their backtest-weighted, trimmed ensemble) and per-window inputs [n, F] (the backtest and period
    features of the candidate head, then the candidates' validity)."""
    from .candidates import weighted_trimmed_mean
    prep = head.prepare(xn.float(), mask, hints, horizon)
    valid = prep["valid"]
    cand = torch.nan_to_num(prep["cand"].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e6, 1e6)
    cand = torch.where(valid.unsqueeze(-1), cand, torch.zeros_like(cand))
    logit = (-beta * prep["rel_far"].float()).masked_fill(~valid, -1e4)
    w = torch.softmax(logit, -1)
    ens = weighted_trimmed_mean(cand, w.unsqueeze(-1).expand_as(cand), trim)
    n, K, H = cand.shape
    J = H // patch
    per = torch.cat([torch.asinh(cand).reshape(n, K, J, patch).permute(0, 2, 1, 3).reshape(n, J, K * patch),
                     torch.asinh(ens).reshape(n, J, patch)], -1)
    static = torch.cat([torch.nan_to_num(prep["feats"].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-10, 10),
                        valid.float()], -1)
    return per, static


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------
class ResidualMLP(nn.Module):
    """output(silu(hidden(x))) + residual(x): Timestral's patch embedding."""

    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.hidden = nn.Linear(d_in, hidden)
        self.output = nn.Linear(hidden, d_out)
        self.residual = nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.output(F.silu(self.hidden(x))) + self.residual(x)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.down._residual_out = True

    def forward(self, x):
        a, b = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(a) * b)


def partial_rope(x: torch.Tensor, rot: int, base: float, pos: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Rotary positions (rotate-half form) on the first `rot` dimensions of x [B, H, T, D]; the rest pass.  pos [T]:
    each token's position (default 0 .. T - 1; v0.4.3, DHF: a decoder token takes its patch's position)."""
    T = x.shape[-2]
    inv = base ** (-torch.arange(0, rot, 2, device=x.device, dtype=torch.float32) / rot)
    p = torch.arange(T, device=x.device, dtype=torch.float32) if pos is None else pos.to(torch.float32)
    ang = p[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1).to(x.dtype), torch.cat([ang.sin()] * 2, -1).to(x.dtype)
    xr, xp = x[..., :rot], x[..., rot:]
    x1, x2 = xr[..., : rot // 2], xr[..., rot // 2:]
    return torch.cat([xr * cos + torch.cat([-x2, x1], -1) * sin, xp], -1)


class GatedAttention(nn.Module):
    """Causal self-attention with a sigmoid output gate and rotary positions on part of each head (Timestral)."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, rope_base: float, rope_fraction: float):
        super().__init__()
        self.H, self.hd = n_heads, head_dim
        self.rot = int(head_dim * rope_fraction) // 2 * 2
        self.base = rope_base
        self.qkv = nn.Linear(d_model, 3 * n_heads * head_dim, bias=False)
        self.gate = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.out = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.out._residual_out = True

    def forward(self, x, two: Optional[Dict] = None):
        """two (v0.4.3, DHF): the sequence is [context ; decoder] (two["n_ctx"] context tokens first): the context
        queries attend over the context causally, the decoder queries over both with two["mask"] [B, 1, n_dec, T]
        (Timestral's two query passes; the context never reads a decoder token); two["pos"] [T] the positions."""
        B, T, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
        pos = None if two is None else two["pos"]
        q, k = partial_rope(q, self.rot, self.base, pos), partial_rope(k, self.rot, self.base, pos)
        if two is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            n = two["n_ctx"]
            oc = F.scaled_dot_product_attention(q[:, :, :n], k[:, :, :n], v[:, :, :n], is_causal=True)
            od = F.scaled_dot_product_attention(q[:, :, n:], k, v, attn_mask=two["mask"])
            o = torch.cat([oc, od], 2)
        o = o.transpose(1, 2).reshape(B, T, self.H * self.hd) * torch.sigmoid(self.gate(x))
        return self.out(o)


class GroupAttention(nn.Module):
    """v0.5.0: attention across the rows of a group at each time step.  x [B, N, d], B = G x V rows in groups of V;
    group["allow"] [G, V, V] (`group_allow`).  Every query may also read a learned sink key whose value is zero, so a
    token with nothing it may read adds nothing.  No positions (a group is a set); a sigmoid output gate as the
    time attention's; the output projection starts at zero."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.H, self.hd = n_heads, head_dim
        self.qkv = nn.Linear(d_model, 3 * n_heads * head_dim, bias=False)
        self.gate = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.out = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.sink = nn.Parameter(torch.zeros(n_heads, head_dim))

    def forward(self, x: torch.Tensor, group: Dict) -> torch.Tensor:
        B, N, _ = x.shape
        V = int(group["V"])
        G = B // V
        H, hd = self.H, self.hd
        if V == 1 and group.get("self"):          # v0.40.0: lone series, each reading the sink and itself
            q, k, v = self.qkv(x).reshape(B, N, 3, H, hd).unbind(2)
            s = (q.float() * (k.float() - self.sink.float())).sum(-1) * hd ** -0.5     # [B, N, H]
            o = (torch.sigmoid(s).unsqueeze(-1) * v.float()).to(v.dtype).reshape(B, N, H * hd)
            return self.out(o * torch.sigmoid(self.gate(x)))
        qkv = self.qkv(x).reshape(G, V, N, 3, H, hd).permute(3, 0, 2, 4, 1, 5)     # [3, G, N, H, V, hd]
        q, k, v = (t.reshape(G, N * H, V, hd) for t in qkv)
        sink = self.sink.to(k.dtype)[None, None].expand(G, N, H, hd).reshape(G, N * H, 1, hd)
        k = torch.cat([sink, k], 2)
        v = torch.cat([torch.zeros_like(sink), v], 2)
        allow = torch.cat([torch.ones(G, V, 1, dtype=torch.bool, device=x.device), group["allow"]], -1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])        # [G, N H, V, hd]
        o = o.reshape(G, N, H, V, hd).permute(0, 3, 1, 2, 4).reshape(B, N, H * hd)
        return self.out(o * torch.sigmoid(self.gate(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hd = cfg.head_dim or cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        if cfg.mixer == "kronlstm":
            raise ValueError("this release of SeqFM runs the attention mixer only (model.mixer: attention)")
        self.mixer = GatedAttention(cfg.d_model, cfg.n_heads, hd, cfg.rope_base, cfg.rope_fraction)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)
        self.group = None
        if getattr(cfg, "group_attention", False):        # v0.5.0
            self.norm_g = RMSNorm(cfg.d_model)
            self.group = GroupAttention(cfg.d_model, cfg.n_heads, hd)

    def forward(self, x, two: Optional[Dict] = None, group: Optional[Dict] = None):
        h = self.norm1(x)
        x = x + (self.mixer(h) if two is None else self.mixer(h, two))
        if group is not None and self.group is not None:
            x = x + self.group(self.norm_g(x), group)
        return x + self.ffn(self.norm2(x))


def monotone_quantiles(raw: torch.Tensor, widths: torch.Tensor, mid: int) -> torch.Tensor:
    """Timestral's non-crossing head: raw [..., Q] -> the median raw[..., mid] and the other levels at
    median -/+ cumsum(width x softplus(raw)) outwards; widths [Q] = width_factor x the gap to the next level inwards."""
    inc = widths * F.softplus(raw)
    med = raw[..., mid: mid + 1]
    up = torch.cumsum(inc[..., mid + 1:], dim=-1)
    down = torch.flip(torch.cumsum(torch.flip(inc[..., :mid], dims=[-1]), dim=-1), dims=[-1])
    return torch.cat([med - down, med, med + up], dim=-1)


# ---------------------------------------------------------------------------
# v0.12.0: the parity backbone
# ---------------------------------------------------------------------------
def invariants(x: torch.Tensor) -> torch.Tensor:
    """[even ; odd] [..., d] -> [even ; odd squared]: what a gate may read (nothing in it changes sign)."""
    e, o = x.chunk(2, dim=-1)
    return torch.cat([e, o * o], -1)


class ParityLinear(nn.Module):
    """[even ; odd] -> [even ; odd] with no crossing: even -> even (a bias if asked) and odd -> odd (never a bias), so
    the output's odd half changes sign with the input's and its even half does not move."""

    def __init__(self, d_in: int, d_out: int, bias: bool = False):
        super().__init__()
        self.even = nn.Linear(d_in // 2, d_out // 2, bias=bias)
        self.odd = nn.Linear(d_in // 2, d_out // 2, bias=False)

    def forward(self, x):
        e, o = x.chunk(2, dim=-1)
        return torch.cat([self.even(e), self.odd(o)], -1)

    def pair(self, e: torch.Tensor, o: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The two halves kept apart: (even, odd) -> (even, odd), no concatenation."""
        return self.even(e), self.odd(o)


class ParityEmbed(nn.Module):
    """A patch's values (sign-flipping) and flags -> [even ; odd]: the even half a residual MLP of the flags and the
    squared values; the odd half the values through bias-free maps, gated by the even inputs."""

    def __init__(self, patch: int, hidden: int, d_out: int):
        super().__init__()
        he, de = hidden // 2, d_out // 2
        self.e_hidden = nn.Linear(2 * patch, he)
        self.e_output = nn.Linear(he, de)
        self.e_residual = nn.Linear(2 * patch, de)
        self.o_gate = nn.Linear(2 * patch, he)
        self.o_hidden = nn.Linear(patch, he, bias=False)
        self.o_output = nn.Linear(he, de, bias=False)
        self.o_residual = nn.Linear(patch, de, bias=False)

    def forward(self, vals, obs):
        ev = torch.cat([obs.to(vals.dtype), vals * vals], -1)
        e = self.e_output(F.silu(self.e_hidden(ev))) + self.e_residual(ev)
        o = self.o_output(F.silu(self.o_gate(ev)) * self.o_hidden(vals)) + self.o_residual(vals)
        return torch.cat([e, o], -1)


class ParitySwiGLU(nn.Module):
    """silu(gate(invariants)) x up(x) -> down, up and down block-diagonal: half the hidden units even, half odd."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = ParityLinear(d, hidden)
        self.down = ParityLinear(hidden, d)
        self.down.even._residual_out = self.down.odd._residual_out = True

    def forward(self, x):
        ge, go = F.silu(self.gate(invariants(x))).chunk(2, dim=-1)
        ue, uo = self.up.pair(*x.chunk(2, dim=-1))
        de, do = self.down.pair(ge * ue, go * uo)
        return torch.cat([de, do], -1)


class ParityAttention(nn.Module):
    """GatedAttention with each head half even, half odd: q, k, v block-diagonal (q . k = even . even + odd . odd does
    not change sign), rotary positions on each half apart, the sigmoid gate read from the invariants."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, rope_base: float, rope_fraction: float):
        super().__init__()
        self.H, self.hd, self.h2 = n_heads, head_dim, head_dim // 2
        self.rot = int(self.h2 * rope_fraction) // 2 * 2
        self.base = rope_base
        self.qkv = ParityLinear(d_model, 3 * n_heads * head_dim)
        self.gate = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.out = ParityLinear(n_heads * head_dim, d_model)
        self.out.even._residual_out = self.out.odd._residual_out = True

    def forward(self, x):
        B, T, _ = x.shape
        H, h2 = self.H, self.h2
        ye, yo = self.qkv.pair(*x.chunk(2, dim=-1))
        qe, ke, ve = ye.reshape(B, T, 3, H, h2).permute(2, 0, 3, 1, 4)
        qo, ko, vo = yo.reshape(B, T, 3, H, h2).permute(2, 0, 3, 1, 4)
        rope = lambda u: partial_rope(u, self.rot, self.base)        # noqa: E731
        q = torch.cat([rope(qe), rope(qo)], -1)
        k = torch.cat([rope(ke), rope(ko)], -1)
        o = F.scaled_dot_product_attention(q, k, torch.cat([ve, vo], -1), is_causal=True)      # [B, H, T, hd]
        ge, go = torch.sigmoid(self.gate(invariants(x))).chunk(2, dim=-1)
        oe = o[..., :h2].transpose(1, 2).reshape(B, T, H * h2) * ge
        oo = o[..., h2:].transpose(1, 2).reshape(B, T, H * h2) * go
        return torch.cat(self.out.pair(oe, oo), -1)


class ParityBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hd = cfg.head_dim or cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mixer = ParityAttention(cfg.d_model, cfg.n_heads, hd, cfg.rope_base, cfg.rope_fraction)
        self.ffn = ParitySwiGLU(cfg.d_model, cfg.ffn_hidden)
        self.group = None

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))


def parity_quantiles(odd: torch.Tensor, even: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    """The monotone head with the mirror built in: odd [..., 1 + m] (the median, then a skew per level pair, sign-
    flipping), even [..., m] (a spread per pair, invariant), widths [m] the pairs' width factors, outwards -> Q = 2m + 1
    levels.  Pair k's increments are spread x (1 + tanh skew) upwards and spread x (1 - tanh skew) downwards: both
    positive (non-crossing), and negating odd swaps them.  At zero inputs, monotone_quantiles' starting quantiles."""
    med, skew = odd[..., :1], torch.tanh(odd[..., 1:])
    spread = widths * F.softplus(even)
    up = torch.cumsum(spread * (1.0 + skew), dim=-1)
    down = torch.cumsum(spread * (1.0 - skew), dim=-1)
    return torch.cat([med - torch.flip(down, dims=[-1]), med, med + up], dim=-1)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------
class SeqFM2(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        P, d, Q = cfg.patch, cfg.d_model, len(cfg.quantiles)
        self.parity = bool(getattr(cfg, "parity", False))                # v0.12.0
        dm = d // 2 if self.parity else d                                # the forecast tokens' (and calendar's) width
        self.embed = ParityEmbed(P, 2 * d, d) if self.parity else ResidualMLP(2 * P, 2 * d, d)
        self.mask_emb = nn.Parameter(torch.zeros(dm))
        self.off_emb = nn.Embedding(cfg.block, dm)
        self.blocks = nn.ModuleList([(ParityBlock if self.parity else Block)(cfg) for _ in range(cfg.n_layers)])
        self.role_emb = nn.Embedding(3, d) if getattr(cfg, "group_attention", False) else None     # v0.5.0
        self.norm_f = RMSNorm(d)
        if self.parity:                               # the medians and skews (odd), the spreads (even)
            self.head = None
            self.head_odd = nn.Linear(d // 2, P * (1 + cfg.mid), bias=False)
            self.head_even = nn.Linear(d // 2, P * cfg.mid)
        else:
            self.head = nn.Linear(d, P * Q)
        lv = list(cfg.quantiles)
        mid = cfg.mid
        gaps = [0.0] * Q
        for i in range(mid + 1, Q):
            gaps[i] = lv[i] - lv[i - 1]
        for i in range(mid):
            gaps[i] = lv[i + 1] - lv[i]
        self.register_buffer("widths", cfg.width_factor * torch.tensor(gaps, dtype=torch.float32), persistent=False)
        self.register_buffer("levels", torch.tensor(lv, dtype=torch.float32), persistent=False)
        self._cand = None
        self._cand_compiled = None
        if cfg.candidates:
            head = build_candidate_head(cfg.block_points)
            self._cand = [head]                     # a list: closed-form only, kept out of the parameters
            per, static = candidate_inputs(head, torch.randn(2, 600).cumsum(-1), torch.ones(2, 600, dtype=torch.bool),
                                           None, cfg.block_points, P, cfg.cand_beta)
            self.n_cand_per, self.n_cand_static = per.shape[-1], static.shape[-1]
            nf = self.n_cand_per + self.n_cand_static
            self.cand_in = nn.Linear(nf, cfg.cand_hidden)
            self.cand_off = nn.Embedding(cfg.block, cfg.cand_hidden)
            self.cand_out = nn.Linear(cfg.cand_hidden, dm)
            if self.parity:                           # v0.12.0: cand_in, cand_out read and write the even half
                self.cand_in_odd = nn.Linear(nf, cfg.cand_hidden, bias=False)
                self.cand_out_odd = nn.Linear(cfg.cand_hidden, d // 2, bias=False)
        # v0.8.0: calendar inputs, a bias-free map so a row without a calendar (all-zero features) adds nothing
        # (v0.12.0, parity: into the even half)
        self.cal_proj = nn.Linear(n_token_features(P), dm, bias=False) if getattr(cfg, "calendar", False) else None
        # v0.9.0: the innovation channel
        self.innov = InnovationMixer(P, cfg.innov_dim, cfg.innov_layers, cfg.innov_heads, cfg.innov_window,
                                     cfg.innov_ffn, cfg.block, cfg.rope_base, cfg.rope_fraction) \
            if getattr(cfg, "innovations", False) else None
        # v0.10.0: the recent-values input, a map like the candidates': silu(in(features) + offset) -> out
        if getattr(cfg, "recent", False):
            self.rec_in = nn.Linear(2 * cfg.recent_points + 1, cfg.recent_hidden)
            self.rec_off = nn.Embedding(cfg.block, cfg.recent_hidden)
            self.rec_out = nn.Linear(cfg.recent_hidden, d)
        else:
            self.rec_in = self.rec_off = self.rec_out = None
        # v0.33.0: the covariate head (seqfm/v2/covhead.py), after the backbone
        self.cov_head = None
        if getattr(cfg, "covariate_head", False):
            from .covhead import CovariateHead
            self.cov_head = CovariateHead(cfg)
        # v0.34.0: known-future covariates in the targets' input tokens (seqfm/v2/covinput.py)
        self.cov_in = None
        if getattr(cfg, "covariate_input", False):
            from .covinput import CovariateInput
            self.cov_in = CovariateInput(cfg)
        self._init()

    def _init(self) -> None:
        std = 0.02
        res = std / math.sqrt(2 * self.cfg.n_layers)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=res if getattr(mod, "_residual_out", False) else std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=std)
        nn.init.normal_(self.mask_emb, std=std)
        if self.parity:                                   # v0.12.0: as the plain head, near zero
            nn.init.normal_(self.head_odd.weight, std=0.1 * std)
            nn.init.normal_(self.head_even.weight, std=0.1 * std)
            nn.init.zeros_(self.head_even.bias)
        else:
            nn.init.normal_(self.head.weight, std=0.1 * std)  # near zero, so gradients reach the backbone at once
            nn.init.zeros_(self.head.bias)
        if self.cfg.candidates:
            nn.init.zeros_(self.cand_out.weight)
            nn.init.zeros_(self.cand_out.bias)
            if self.parity:
                nn.init.zeros_(self.cand_out_odd.weight)
        if self.cal_proj is not None:                     # v0.8.0: the calendar starts switched off
            nn.init.zeros_(self.cal_proj.weight)
        if self.role_emb is not None:                     # v0.5.0: the group layers start switched off
            nn.init.zeros_(self.role_emb.weight)
            for blk in self.blocks:
                nn.init.zeros_(blk.group.out.weight)
                nn.init.zeros_(blk.group.sink)
        if self.innov is not None:                        # v0.9.0: the channel starts switched off
            self.innov.reset_parameters()
        if self.rec_out is not None:                      # v0.10.0: the recent values start switched off
            nn.init.zeros_(self.rec_out.weight)
            nn.init.zeros_(self.rec_out.bias)
        if self.cov_head is not None:                     # v0.33.0: the covariate head starts switched off
            self.cov_head.reset_parameters()
        if self.cov_in is not None:                       # v0.34.0: trained from the start (train.init_from a
            self.cov_in.reset_parameters()                # checkpoint without it switches it off: init_weights)

    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_kron_backend(self, backend: str) -> str:
        """torch | fla | auto (fla when its kernels import and the model is on CUDA) -> the backend in use."""
        return "none"                    # the attention mixer has no kernel choice

    @property
    def candidate_head(self):
        return self._cand[0] if self._cand else None

    # ------------------------------------------------------------------
    def tokens(self, vals: torch.Tensor, obs: torch.Tensor, masked: torch.Tensor, off: torch.Tensor,
               cand: Optional[Dict[str, torch.Tensor]] = None, roles: Optional[torch.Tensor] = None,
               calf: Optional[torch.Tensor] = None, cale: Optional[torch.Tensor] = None,
               rec: Optional[torch.Tensor] = None, cove: Optional[torch.Tensor] = None) -> torch.Tensor:
        """vals, obs [B, N, P] (a token's values in its own frame and their flags), masked [B, N], off [B, N]
        -> the embedded tokens [B, N, d] (float32).  cand: rows [n], tok [n, J], use [n, J], per [n, J, F1],
        static [n, F2]: the candidate inputs added to token tok[i, k] of row rows[i] (offset k from its origin).
        roles [B] (v0.5.0, with model.group_attention; None = every row a target): each row's role embedding.
        calf [B, N, F] (v0.8.0, with model.calendar): each token's calendar features (calendar.token_features);
        cale [B, N, d] (v0.9.0): their map already applied (`calendar_embedding`, inference).
        rec [B, N, 2 recent_points + 1] (v0.10.0, with model.recent): each token's recent values (`recent_inputs`),
        mapped with its offset embedding and added.  cove [B, N, d] (v0.34.0, model.covariate_input): the known
        covariates' slots projected into each token (`covariate_tokens`), added to context and forecast tokens alike."""
        B, N, _ = vals.shape
        if self.parity:                                                    # v0.12.0
            return self._parity_tokens(vals, obs, masked, off, cand, calf, cale)
        h = self.embed(torch.cat([vals, obs.to(vals.dtype)], -1)).float()
        fc = self.mask_emb.float() + self.off_emb(off).float()
        h = torch.where(masked.unsqueeze(-1), fc, h)
        if self.cal_proj is not None and calf is not None:
            h = h + self.cal_proj(calf.to(self.cal_proj.weight.dtype)).float()
        if self.cal_proj is not None and cale is not None:
            h = h + cale.float()
        if cove is not None:                                               # v0.34.0
            h = h + cove.float()
        if self.role_emb is not None:
            r = torch.zeros(B, dtype=torch.long, device=h.device) if roles is None else roles.clamp(min=0).long()
            h = h + self.role_emb(r).float()[:, None, :]
        if self.rec_out is not None and rec is not None:
            u = self.rec_in(rec.to(self.rec_in.weight.dtype)) + self.rec_off(off)
            h = h + self.rec_out(F.silu(u)).float()
        if cand is not None and self.cfg.candidates:
            per, static = cand["per"], cand["static"]
            n, J = cand["tok"].shape
            z = torch.cat([per, static.unsqueeze(1).expand(-1, J, -1)], -1)
            offs = torch.arange(J, device=z.device)
            c = self.cand_out(F.silu(self.cand_in(z) + self.cand_off(offs))).float()
            c = c * cand["use"].unsqueeze(-1).to(c.dtype)
            flat = (cand["rows"].unsqueeze(-1) * N + cand["tok"]).reshape(-1)
            h = h.reshape(B * N, -1).index_add(0, flat, c.reshape(n * J, -1)).reshape(B, N, -1)
        return h

    def _parity_tokens(self, vals: torch.Tensor, obs: torch.Tensor, masked: torch.Tensor, off: torch.Tensor,
                       cand: Optional[Dict[str, torch.Tensor]], calf: Optional[torch.Tensor],
                       cale: Optional[torch.Tensor]) -> torch.Tensor:
        """v0.12.0, model.parity: tokens(...) as [even ; odd].  A forecast token's mask and offset embeddings, the
        calendar and the candidates' invariant part go to the even half; the candidates' sign-flipping part (their
        difference between the series and its negation, `_candidates`) to the odd half through bias-free maps gated
        by the invariant part."""
        B, N, _ = vals.shape
        d2 = self.cfg.d_model // 2
        h = self.embed(vals, obs).float()
        fc = torch.cat([self.mask_emb.float() + self.off_emb(off).float(), h.new_zeros(B, N, d2)], -1)
        h = torch.where(masked.unsqueeze(-1), fc, h)
        e, o = h[..., :d2], h[..., d2:]
        if self.cal_proj is not None and calf is not None:
            e = e + self.cal_proj(calf.to(self.cal_proj.weight.dtype)).float()
        if self.cal_proj is not None and cale is not None:
            e = e + cale.float()
        if cand is not None and self.cfg.candidates:
            per, static = cand["per"], cand["static"]                      # [n, J, 2 F1], [n, 2 F2]: odd ; even
            n, J = cand["tok"].shape
            F1, F2 = per.shape[-1] // 2, static.shape[-1] // 2
            st = static.unsqueeze(1).expand(-1, J, -1)
            z_odd = torch.cat([per[..., :F1], st[..., :F2]], -1)
            z_even = torch.cat([per[..., F1:], st[..., F2:]], -1)
            u = self.cand_in(z_even) + self.cand_off(torch.arange(J, device=z_even.device))
            use = cand["use"].unsqueeze(-1)
            ce = (self.cand_out(F.silu(u)).float() * use.to(torch.float32)).reshape(n * J, -1)
            co = (self.cand_out_odd(torch.sigmoid(u) * self.cand_in_odd(z_odd)).float()
                  * use.to(torch.float32)).reshape(n * J, -1)
            flat = (cand["rows"].unsqueeze(-1) * N + cand["tok"]).reshape(-1)
            e = e.reshape(B * N, -1).index_add(0, flat, ce).reshape(B, N, -1)
            o = o.reshape(B * N, -1).index_add(0, flat, co).reshape(B, N, -1)
        return torch.cat([e, o], -1)

    def backbone(self, h: torch.Tensor, two: Optional[Dict] = None, group: Optional[Dict] = None) -> torch.Tensor:
        """group (v0.5.0): {"V": rows per group, "allow": group_allow(roles, V)}; None: every row on its own (v0.40.0,
        model.group_self: each a group of one that reads itself, {"V": 1, "self": True})."""
        if group is None and getattr(self.cfg, "group_self", False):
            group = {"V": 1, "self": True}
        for blk in self.blocks:
            if group is not None:
                h = blk(h, two, group)
            else:
                h = blk(h) if two is None else blk(h, two)
        return h

    def quantiles(self, h: torch.Tensor) -> torch.Tensor:
        """h [..., d] -> monotone quantiles [..., P, Q] in asinh frame units (float32)."""
        if self.parity:                                                    # v0.12.0
            P, m = self.cfg.patch, self.cfg.mid
            e, o = self.norm_f(h).chunk(2, dim=-1)
            odd = self.head_odd(o).float().reshape(*h.shape[:-1], P, 1 + m)
            even = self.head_even(e).float().reshape(*h.shape[:-1], P, m)
            return parity_quantiles(odd, even, self.widths[m + 1:])
        raw = self.head(self.norm_f(h)).float()
        raw = raw.reshape(*h.shape[:-1], self.cfg.patch, len(self.cfg.quantiles))
        return monotone_quantiles(raw, self.widths, self.cfg.mid)

    # ------------------------------------------------------------------
    def _candidate_inputs(self, xn: torch.Tensor, mw: torch.Tensor, h: Optional[torch.Tensor]):
        cfg = self.cfg
        return candidate_inputs(self.candidate_head, xn, mw, h, cfg.block_points, cfg.patch, cfg.cand_beta)

    def compile_candidates(self) -> bool:
        """train.compile_candidates (v0.3): the training batches' candidate inputs through torch.compile, which fuses
        their ~2,000 small operations (a training batch always has the same shapes: one compilation).  Validation and
        inference keep the eager form.  -> whether there was anything to compile."""
        if not self.cfg.candidates:
            return False
        self._cand_compiled = torch.compile(self._candidate_inputs, dynamic=False)
        return True

    def _candidates(self, x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                    rows: torch.Tensor, origin: torch.Tensor, length: torch.Tensor, hints: Optional[torch.Tensor],
                    training: bool = False) -> Dict[str, torch.Tensor]:
        """Candidate inputs for the spans with origin `origin` [n] (the first forecast patch) and `length` masked
        tokens of rows `rows` [n]: from the cand_context points before the origin, in the frame of patch origin - 1;
        token origin - 1 + k gets offset k (k = 0 .. length).  training: a training batch (compile_candidates)."""
        cfg = self.cfg
        P, Lc, J = cfg.patch, cfg.cand_context, cfg.block
        xr, mr = x[rows], mask[rows]
        end = origin * P
        idx = end.unsqueeze(-1) - Lc + torch.arange(Lc, device=x.device)
        ok = idx >= 0
        idx = idx.clamp(min=0)
        xw = xr.gather(1, idx)
        mw = ok & mr.gather(1, idx)
        o = (origin - 1).unsqueeze(-1)
        m0, s0 = mu[rows].gather(1, o), sigma[rows].gather(1, o)
        xn = torch.where(mw, ((xw.double() - m0) / s0).float(), torch.zeros_like(xw, dtype=torch.float32))
        h = hints[rows] if hints is not None else None
        fn = self._cand_compiled if training and self._cand_compiled is not None else self._candidate_inputs
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.parity:                       # v0.12.0: the series and its negation, as (difference ; sum) / 2
                n = xn.shape[0]
                per2, static2 = fn(torch.cat([xn, -xn]), torch.cat([mw, mw]),
                                   torch.cat([h, h]) if h is not None else None)
                pa, pb, sa, sb = per2[:n], per2[n:], static2[:n], static2[n:]
                per = torch.cat([(pa - pb) * 0.5, (pa + pb) * 0.5], -1)
                static = torch.cat([(sa - sb) * 0.5, (sa + sb) * 0.5], -1)
            else:
                per, static = fn(xn, mw, h)
        k = torch.arange(J, device=x.device)
        use = k[None] <= length.unsqueeze(-1)
        tok = torch.where(use, (origin - 1).unsqueeze(-1) + k[None], (origin - 1).unsqueeze(-1).expand(-1, J))
        return {"rows": rows, "tok": tok, "use": use, "per": per, "static": static}

    def calendar_features(self, cal: Optional[torch.Tensor], n_tokens: int, rel0: torch.Tensor
                          ) -> Optional[torch.Tensor]:
        """v0.8.0: the tokens' calendar features [B, n_tokens, F] for rows' calendars cal [B, 3] (kind, origin,
        step), token 0's first point `rel0` [B] points after the origin; None without model.calendar or cal."""
        if self.cal_proj is None or cal is None:
            return None
        return token_features(cal.long(), n_tokens, self.cfg.patch, rel0.long())

    def calendar_embedding(self, cal: Optional[torch.Tensor], n_tokens: int, rel0: torch.Tensor
                           ) -> Optional[torch.Tensor]:
        """v0.9.0: cal_proj(calendar_features(...)) [B, n_tokens, d] without the [B, n_tokens, 579] features: the
        map's weights read as a convolution over the points' 9 features (a window of two patches, a stride of one),
        a few rows at a time, plus the kind's columns.  The same numbers as the training path (up to the order of
        the sums); v0.8.0's inference built the features whole, over 1 GB for 512 long histories, and three
        benchmark workers ran out of memory."""
        if self.cal_proj is None or cal is None:
            return None
        P = self.cfg.patch
        W = self.cal_proj.weight                                          # [d, 2P x 9 + 3]
        d = W.shape[0]
        n_pts = 2 * P * N_FEATURES
        w_pts = W[:, :n_pts].reshape(d, 2 * P, N_FEATURES).permute(0, 2, 1).contiguous()     # [d, 9, 2P]
        cal, rel0 = cal.long(), rel0.long()
        B = cal.shape[0]
        T = (n_tokens + 1) * P
        step = max(1, (CHUNK_POINTS // 4) // T)
        out = None
        for a in range(0, B, step):
            rel = rel0[a: a + step].unsqueeze(-1) + torch.arange(T, device=cal.device)
            f = point_features(cal[a: a + step], rel)                     # [b, T, 9]
            y = F.conv1d(f.transpose(1, 2), w_pts, stride=P).transpose(1, 2)                   # [b, n_tokens, d]
            if out is None:                                               # (bf16 under autocast)
                out = torch.empty(B, n_tokens, d, device=cal.device, dtype=y.dtype)
            out[a: a + step] = y
        onehot = torch.stack([cal[:, 0] == k for k in (1, 2, 3)], -1).float()                  # SECONDS, MONTHS, BDAYS
        return out + (onehot @ W[:, n_pts:].float().t()).unsqueeze(1).to(out.dtype)

    @torch.no_grad()
    def prepare_batch(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                      generator: Optional[torch.Generator] = None, roles: Optional[torch.Tensor] = None,
                      V: int = 1, cal: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """The closed-form part of a training batch (no gradients, no host sync): x [B, T] values (0 where
        missing), mask [B, T], T = N x patch; hints [B, 2] calendar periods (0 = none); t the train config.
        -> the token inputs (vals, obs, masked, off, cand), the targets z [B, N - 1, P] (patch t + 1 in token t's
        frame, asinh units) and their weights w [B, N - 1, P].  roles [B] (v0.5.0): a multivariate batch, rows in
        groups of V (`_prepare_groups`).  cal [B, 3] (v0.8.0, model.calendar): each window's calendar, its first
        future point (the window is a context and one block): the tokens' calendar features `calf`."""
        cfg = self.cfg
        if roles is not None:
            if getattr(cfg, "covariate_head", False) or getattr(cfg, "covariate_input", False):   # v0.33.0, v0.34.0
                return self._prepare_covariates(x, mask, hints, t, generator, roles, V, cal)
            if cfg.group_attention:
                return self._prepare_groups(x, mask, hints, t, generator, roles, V, cal)
            return self._prepare_items(x, mask, hints, t, generator, roles, V, cal)       # v0.9.0
        if cfg.objective == "dhf":
            return self._prepare_dhf(x, mask, hints, t, generator)
        P = cfg.patch
        B, T = x.shape
        N = T // P
        x, mask, shift = right_align_shift(x, mask)
        calf = self.calendar_features(cal, N, -shift - (T - cfg.block_points))
        mu, sigma, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        start, length = sample_spans(nobs, t.spans, t.max_span, t.span_region, t.min_obs, generator)
        masked, fr, off = span_roles(start, length, N)
        xv, ob = x.reshape(B, N, P), mask.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        mu_f, sg_f = mu.gather(1, fr), sigma.gather(1, fr)
        z = to_frame(xv[:, 1:], mu_f[:, :-1], sg_f[:, :-1])
        tw = (nobs.gather(1, fr)[:, :-1] >= t.min_obs).float()
        tw = tw * span_position_weights(masked, off, start, length, t.span_weight, getattr(t, "span_decay", 0.0),
                                        t.max_span)[:, :-1]
        w = ob[:, 1:].float() * tw.unsqueeze(-1)
        cand = None
        if cfg.candidates and t.spans > 0:
            rows, org, ln = candidate_spans(start, length, t.cand_spans, t.cand_dropout, generator)
            if rows is not None:
                org = torch.where(ln > 0, org, torch.full_like(org, N - 1))     # a slot without a span: unused
                cand = self._candidates(x, mask, mu, sigma, rows, org, ln, hints, training=True)
                cand["use"] = cand["use"] & (ln > 0).unsqueeze(-1)
        out = {"vals": vals, "obs": ob, "masked": masked, "off": off, "fr": fr, "cand": cand, "z": z, "w": w}
        if calf is not None:
            out["calf"] = calf
        if cfg.recent:                                                     # v0.10.0
            out["rec"] = recent_inputs(x, mask, mu, sigma, fr, P, cfg.recent_points)
        if getattr(t, "spread", "none") != "none":                         # v0.11.0: the loss's weights, set by train
            out["spread"], out["spread_floor"] = t.spread, float(t.spread_floor)
        if cfg.innovations:
            out.update(self._innovation_inputs(ob, nobs, masked, t))
        return out

    def _innovation_inputs(self, ob: torch.Tensor, nobs: torch.Tensor, masked: torch.Tensor, t,
                           roles: Optional[torch.Tensor] = None, V: int = 1) -> Dict:
        """v0.9.0: which next-patch forecasts' errors the channel reads, iok [B, N - 1, P] (token t's forecast of
        patch t + 1 at index t: both tokens visible, the point observed, token t's frame holding innov_min_obs
        observations), the loss weight of the corrected forecasts and, for items, which rows read which."""
        ok = ob[:, 1:] & (nobs[:, :-1] >= self.cfg.innov_min_obs).unsqueeze(-1)
        ok = ok & ~masked[:, :-1].unsqueeze(-1) & ~masked[:, 1:].unsqueeze(-1)
        out = {"iok": ok, "innov_weight": float(getattr(t, "innov_weight", 0.5))}
        if roles is not None:
            out["igroup"] = {"V": int(V), "allow": item_allow(roles, int(V))}
        return out

    @torch.no_grad()
    def _prepare_covariates(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                            generator: Optional[torch.Generator], roles: torch.Tensor, V: int,
                            cal: Optional[torch.Tensor]) -> Dict:
        """v0.33.0 (model.covariate_head): an item batch, rows in groups of V (one target, then known-future
        covariates, then padding).  Each target is prepared as a lone series (`prepare_batch`: its frames, spans,
        candidates and calendar), so the backbone reads it exactly as any series; its group's known covariates,
        moved by the target's shift as the group is aligned, become the head's inputs (`b["cov"]`).  Past-only
        covariates and further targets are not read.  v0.34.0 (model.covariate_input): the same, the covariates
        becoming the slots of their target's tokens (b["cov"]: their features, targets and slots, in their order)."""
        from .covhead import covariate_inputs, target_inputs
        B, T = x.shape
        dev = x.device
        roles = roles.long()
        xa, ma, _ = right_align_groups_shift(x, mask, roles, V)
        ti = (roles == ROLE_TARGET).nonzero().squeeze(-1)
        if len(torch.unique(ti // V)) != len(ti):
            raise ValueError("model.covariate_head reads groups of one target (train.multi_targets 1)")
        b = self.prepare_batch(x[ti], mask[ti], hints[ti] if hints is not None else None, t, generator,
                               cal=cal[ti] if cal is not None else None)
        ki = (roles == ROLE_KNOWN).nonzero().squeeze(-1)
        pos = torch.full((B // V,), -1, dtype=torch.long, device=dev)
        pos[ti // V] = torch.arange(len(ti), device=dev)
        gidx = pos[ki // V]
        ki, gidx = ki[gidx >= 0], gidx[gidx >= 0]
        N = T // self.cfg.patch
        if self.cov_in is not None:                                          # v0.34.0
            from .covinput import slot_ranks
            b["cov"] = {"x": covariate_inputs(xa[ki], ma[ki], self.cfg.patch, N), "gidx": gidx,
                        "slot": slot_ranks(gidx), "G": len(ti)}
            return b
        b["cov"] = {"x": covariate_inputs(xa[ki], ma[ki], self.cfg.patch, N), "gidx": gidx,
                    "tgt": target_inputs(b["vals"], b["obs"], b["masked"]),
                    "n": torch.bincount(gidx, minlength=len(ti))}
        return b

    def covariate_tokens(self, b: Dict) -> Optional[torch.Tensor]:
        """v0.34.0: a prepared item batch's known covariates as each target token's input (None without them)."""
        c = b.get("cov")
        if c is None or self.cov_in is None:
            return None
        return self.cov_in(c["x"], c["gidx"], c["slot"], int(c["G"]))

    def _with_covariates(self, h: torch.Tensor, b: Dict) -> torch.Tensor:
        """v0.33.0: the backbone's states with the covariate head's correction (a batch with b["cov"])."""
        c = b.get("cov")
        if c is None or self.cov_head is None:
            return h
        return h + self.cov_head(h, c["tgt"], c["x"], c["gidx"], c["n"])

    @torch.no_grad()
    def _prepare_items(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                       generator: Optional[torch.Generator], roles: torch.Tensor, V: int,
                       cal: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """prepare_batch for a batch of items read row by row (v0.9.0: a model without group attention): rows in
        groups of V (an item's targets, then its covariates, then padding, role -1), each group right-aligned by its
        targets; the spans drawn from each group's first row and shared by its targets (covariates keep every patch
        visible, as at inference up to the origin); only targets have forecast tokens and are scored; candidates for
        each group's first row (train.cand_spans and cand_dropout over its spans); each row's calendar (cal).  With
        model.innovations the channel reads each item's rows together (`igroup`); without it the rows are separate
        series: the control of v0.9.0 trains on the same batches."""
        cfg = self.cfg
        P = cfg.patch
        B, T = x.shape
        N = T // P
        G = B // V
        dev = x.device
        roles = roles.long()
        x, mask, shift = right_align_groups_shift(x, mask, roles, V)
        calf = self.calendar_features(cal, N, -shift - (T - cfg.block_points))
        mu, sigma, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        lead = torch.arange(G, device=dev) * V
        start_g, length_g = sample_spans(nobs[lead], t.spans, t.max_span, t.span_region, t.min_obs, generator)
        target = roles == ROLE_TARGET
        start_r, length_r = start_g.repeat_interleave(V, 0), length_g.repeat_interleave(V, 0)
        start = torch.where(target[:, None], start_r, torch.zeros_like(start_r))
        length = torch.where(target[:, None], length_r, torch.zeros_like(length_r))
        masked, fr, off = span_roles(start, length, N)
        xv, ob = x.reshape(B, N, P), mask.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        mu_f, sg_f = mu.gather(1, fr), sigma.gather(1, fr)
        z = to_frame(xv[:, 1:], mu_f[:, :-1], sg_f[:, :-1])
        tw = (nobs.gather(1, fr)[:, :-1] >= t.min_obs).float() * target[:, None].float()
        tw = tw * span_position_weights(masked, off, start, length, t.span_weight, getattr(t, "span_decay", 0.0),
                                        t.max_span, rows=target)[:, :-1]
        w = ob[:, 1:].float() * tw.unsqueeze(-1)
        cand = None
        if cfg.candidates and t.spans > 0:
            rows_g, org, ln = candidate_spans(start_g, length_g, t.cand_spans, t.cand_dropout, generator)
            if rows_g is not None:
                org = torch.where(ln > 0, org, torch.full_like(org, N - 1))
                cand = self._candidates(x, mask, mu, sigma, lead[rows_g], org, ln, hints, training=True)
                cand["use"] = cand["use"] & (ln > 0).unsqueeze(-1)
        out = {"vals": vals, "obs": ob, "masked": masked, "off": off, "fr": fr, "cand": cand, "z": z, "w": w}
        if calf is not None:
            out["calf"] = calf
        if cfg.recent:                                                     # v0.10.0
            out["rec"] = recent_inputs(x, mask, mu, sigma, fr, P, cfg.recent_points)
        if getattr(t, "spread", "none") != "none" and not cfg.innovations:  # v0.29.0: the targets' values weighed
            out["spread"], out["spread_floor"] = t.spread, float(t.spread_floor)
        if cfg.innovations:
            out.update(self._innovation_inputs(ob, nobs, masked, t, roles, V))
        return out

    @torch.no_grad()
    def _prepare_groups(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                        generator: Optional[torch.Generator], roles: torch.Tensor, V: int,
                        cal: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """prepare_batch for a multivariate batch (v0.5.0): rows in groups of V, each group's first row a target.
        Known-future covariates move one patch ahead (`shift_known`); each group is right-aligned by its targets;
        the spans are drawn from the group's first row and shared by its rows; a past-only covariate's values inside
        the spans are hidden (out of its frames too), as they are unknown when its targets are forecast; only target
        rows have forecast tokens and targets; candidates go to each group's first row (train.cand_spans and
        cand_dropout over its spans).  v0.29.0: each row's calendar (cal [B, 3], model.calendar: a known covariate's
        tokens carry the calendar of the values they hold, one patch on) and the spread-weighted loss (train.spread,
        over the targets' values).  -> prepare_batch's keys and roles, group."""
        cfg = self.cfg
        P = cfg.patch
        B, T = x.shape
        N = T // P
        G = B // V
        dev = x.device
        roles = roles.long()
        x, mask = shift_known(x, mask, roles, P)
        x, mask, shift = right_align_groups_shift(x, mask, roles, V)
        calf = self.calendar_features(cal, N, -shift - (T - cfg.block_points) + P * (roles == ROLE_KNOWN).long())
        _, _, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        lead = torch.arange(G, device=dev) * V
        start_g, length_g = sample_spans(nobs[lead], t.spans, t.max_span, t.span_region, t.min_obs, generator)
        start, length = start_g.repeat_interleave(V, 0), length_g.repeat_interleave(V, 0)
        inside, fr_t, off_t = span_roles(start, length, N)
        target = roles == ROLE_TARGET
        hide = ((roles == ROLE_PAST)[:, None] & inside).repeat_interleave(P, -1)
        mask = mask & ~hide
        mu, sigma, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        tok = torch.arange(N, device=dev)[None].expand(B, N)
        masked = inside & target[:, None]
        fr = torch.where(target[:, None], fr_t, tok)
        off = torch.where(target[:, None], off_t, torch.zeros_like(off_t))
        xv, ob = x.reshape(B, N, P), mask.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        mu_f, sg_f = mu.gather(1, fr), sigma.gather(1, fr)
        z = to_frame(xv[:, 1:], mu_f[:, :-1], sg_f[:, :-1])
        tw = (nobs.gather(1, fr)[:, :-1] >= t.min_obs).float() * target[:, None].float()
        tw = tw * span_position_weights(masked, off, start, length, t.span_weight, getattr(t, "span_decay", 0.0),
                                        t.max_span, rows=target)[:, :-1]
        w = ob[:, 1:].float() * tw.unsqueeze(-1)
        cand = None
        if cfg.candidates and t.spans > 0:
            rows_g, org, ln = candidate_spans(start_g, length_g, t.cand_spans, t.cand_dropout, generator)
            if rows_g is not None:
                org = torch.where(ln > 0, org, torch.full_like(org, N - 1))
                cand = self._candidates(x, mask, mu, sigma, lead[rows_g], org, ln, hints, training=True)
                cand["use"] = cand["use"] & (ln > 0).unsqueeze(-1)
        out = {"vals": vals, "obs": ob, "masked": masked, "off": off, "fr": fr, "cand": cand, "z": z, "w": w,
               "roles": roles, "group": {"V": V, "allow": group_allow(roles, V, getattr(cfg, "group_self", False))}}
        if calf is not None:                                               # v0.29.0
            out["calf"] = calf
        if getattr(t, "spread", "none") != "none":                         # v0.29.0: the targets' values weighed
            out["spread"], out["spread_floor"] = t.spread, float(t.spread_floor)
        return out

    @torch.no_grad()
    def _prepare_dhf(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                     generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        """prepare_batch for model.objective dhf (v0.4.3): every patch a context token, a decoder token per position
        (blocks of U{1 .. train.dhf_max_block}, `dhf_layout`), targets in the advancing frame (patch t + 1 in frame
        t, as a next-patch target), candidates for up to train.dhf_cand_blocks blocks per row (0: train.spans, the
        long batches' long_spans: as many candidate windows as the masked objective's spans) in the last span_region
        share.  -> as prepare_batch, with masked
        (a decoder token past its block's first), off (its offset), start and dmask (the decoder queries' mask)."""
        cfg = self.cfg
        P = cfg.patch
        B, T = x.shape
        N = T // P
        x, mask = right_align(x, mask)
        mu, sigma, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        start, off, active = dhf_layout(nobs, t.dhf_max_block, t.min_obs, generator)
        xv, ob = x.reshape(B, N, P), mask.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        z = to_frame(xv[:, 1:], mu[:, :-1], sigma[:, :-1])
        w = ob[:, 1:].float() * active[:, :-1].unsqueeze(-1).float()
        cand = None
        n_blocks = t.dhf_cand_blocks or t.spans
        if cfg.candidates and n_blocks > 0:
            first, size = dhf_candidate_blocks(start, active, n_blocks, t.span_region, generator)
            rows, org, ln = candidate_spans(first + 1, size, t.cand_spans, t.cand_dropout, generator)
            if rows is not None:
                valid = ln > 0
                org = torch.where(valid, org, torch.full_like(org, N - 1))     # a slot without a block: unused
                cand = self._candidates(x, mask, mu, sigma, rows, org, (ln - 1).clamp(min=0), hints, training=True)
                cand["use"] = cand["use"] & valid.unsqueeze(-1)
        return {"vals": vals, "obs": ob, "masked": off > 0, "off": off, "start": start, "cand": cand, "z": z, "w": w,
                "dmask": dhf_mask(start)}

    def _dhf_streams(self, b: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        """A DHF batch -> the [context ; decoder] tokens [B, 2N, d] and the attention's two-stream inputs."""
        vals, obs, off = b["vals"], b["obs"], b["off"]
        B, N, _ = vals.shape
        none = torch.zeros(B, N, dtype=torch.bool, device=vals.device)
        ctx = self.tokens(vals, obs, none, torch.zeros_like(off), None)
        dec = self.tokens(vals, obs, ~none, off, b["cand"])
        pos = torch.arange(N, device=vals.device)
        return torch.cat([ctx, dec], 1), {"n_ctx": N, "mask": b["dmask"], "pos": torch.cat([pos, pos])}

    def predict_batch(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        """prepare_batch's inputs -> quantiles [B, N - 1, P, Q] of every token but the last (asinh frame units;
        DHF: of the decoder tokens)."""
        if "dmask" in b:
            h, two = self._dhf_streams(b)
            N = b["vals"].shape[1]
            return self.quantiles(self.backbone(h, two)[:, N: 2 * N - 1])
        h = self.backbone(self.tokens(b["vals"], b["obs"], b["masked"], b["off"], b["cand"], b.get("roles"),
                                      b.get("calf"), rec=b.get("rec"), cove=self.covariate_tokens(b)),
                          group=b.get("group"))
        h = self._with_covariates(h, b)
        q = self.quantiles(h[:, :-1])
        return self.channel_quantiles(q, b) if (self.innov is not None and "iok" in b) else q

    def channel_quantiles(self, q: torch.Tensor, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        """v0.9.0: a prepared batch's backbone quantiles q [B, N - 1, P, Q] -> the innovation channel's corrected
        quantiles: the errors of the context tokens' next-patch forecasts (from q itself, without its gradient) at
        the positions of the patches they forecast, the mixer over them (and across an item's rows), and each
        token's forecast corrected from the mixer's state at its origin (b["fr"]) with its offset (b["off"])."""
        cfg = self.cfg
        lo, hi = self._outer80()
        e, ok = innovations(q.detach(), b["z"], b["iok"], cfg.mid, lo, hi)       # index t: patch t + 1's
        pad = e.new_zeros(e.shape[0], 1, e.shape[2])
        m = self.innov(torch.cat([pad, e], 1), torch.cat([pad.bool(), ok], 1), b.get("igroup"))   # position t: patch t
        fr = b["fr"][:, :-1]
        mo = m.gather(1, fr.unsqueeze(-1).expand(-1, -1, m.shape[-1]))
        return correct(q, self.innov.fuse(mo, b["off"][:, :-1]), cfg.mid, lo, hi)

    def channel_loss(self, h: torch.Tensor, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """v0.9.0: the loss of a model with the innovation channel: (1 - w) x the backbone's forecasts' + w x the
        corrected forecasts' (w = train.innov_weight; equal at the start, when the correction is zero).  The
        diagnostics are the corrected forecasts' (the ones benchmarked); loss_plain and loss_channel are both.
        The same computation as channel_quantiles, in three parts: the head with its loss and the errors
        (`channel_first`), the mixer, the correction with its loss (`channel_second`); train.compile compiles the
        first and the last (each a fused graph over [B, N - 1, P, Q]) and the mixer's blocks."""
        z, w, masked, off = b["z"], b["w"], b["masked"], b["off"]
        q, plain, e, ok = self.channel_first(h, z, w, masked, off, b["iok"])
        pad = e.new_zeros(e.shape[0], 1, e.shape[2])
        m = self.innov(torch.cat([pad, e], 1), torch.cat([pad.bool(), ok], 1), b.get("igroup"))
        mo = m.gather(1, b["fr"][:, :-1].unsqueeze(-1).expand(-1, -1, m.shape[-1]))
        cor = self.channel_second(q, self.innov.fuse(mo, off[:, :-1]), z, w, masked, off)
        wt = float(b.get("innov_weight", 0.5))
        out = dict(cor)
        out["loss"] = (1.0 - wt) * plain["loss"] + wt * cor["loss"]
        out["loss_plain"] = plain["loss"].detach()
        out["loss_channel"] = cor["loss"].detach()
        return out

    def channel_first(self, h: torch.Tensor, z: torch.Tensor, w: torch.Tensor, masked: torch.Tensor,
                      off: torch.Tensor, iok: torch.Tensor):
        """v0.9.0: the backbone's output -> its quantiles of every token but the last, their loss, and the errors of
        the next-patch forecasts with their flags (index t: patch t + 1's), from the quantiles without gradient."""
        cfg = self.cfg
        lo, hi = self._outer80()
        q = self.quantiles(h[:, :-1])
        plain = self.loss_from({"z": z, "w": w, "masked": masked, "off": off}, q)
        e, ok = innovations(q.detach(), z, iok, cfg.mid, lo, hi)
        return q, plain, e, ok

    def channel_second(self, q: torch.Tensor, delta: torch.Tensor, z: torch.Tensor, w: torch.Tensor,
                       masked: torch.Tensor, off: torch.Tensor) -> Dict[str, torch.Tensor]:
        """v0.9.0: the backbone's quantiles and the channel's corrections -> the corrected forecasts' loss."""
        lo, hi = self._outer80()
        return self.loss_from({"z": z, "w": w, "masked": masked, "off": off}, correct(q, delta, self.cfg.mid, lo, hi))

    def head_loss(self, h: torch.Tensor, z: torch.Tensor, w: torch.Tensor, masked: torch.Tensor,
                  off: Optional[torch.Tensor] = None, spread: str = "none",
                  spread_floor: float = 0.1) -> Dict[str, torch.Tensor]:
        """The backbone's output -> the quantiles of every token but the last and the loss (train.compile compiles
        this as one graph: the head, the monotone fan-out and the pinball loss on [B, N - 1, P, Q] fuse).  v0.11.0:
        spread weights the loss (spread_weights)."""
        return self.loss_from({"z": z, "w": w, "masked": masked, "off": off, "spread": spread,
                               "spread_floor": spread_floor}, self.quantiles(h[:, :-1]))

    def forward_loss(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if "dmask" in b:                      # v0.4.3, DHF: the loss on the decoder tokens only
            h, two = self._dhf_streams(b)
            N = b["vals"].shape[1]
            return self.head_loss(self.backbone(h, two)[:, N:], b["z"], b["w"], b["masked"], b["off"])
        h = self.backbone(self.tokens(b["vals"], b["obs"], b["masked"], b["off"], b["cand"], b.get("roles"),
                                      b.get("calf"), rec=b.get("rec"), cove=self.covariate_tokens(b)),
                          group=b.get("group"))
        h = self._with_covariates(h, b)
        if self.innov is not None:                # v0.9.0: the backbone's and the corrected forecasts' losses
            return self.channel_loss(h, b)
        return self.head_loss(h, b["z"], b["w"], b["masked"], b["off"], b.get("spread", "none"),
                              b.get("spread_floor", 0.1))

    def training_loss(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor], t,
                      generator: Optional[torch.Generator] = None, roles: Optional[torch.Tensor] = None,
                      V: int = 1, cal: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """One training batch (see prepare_batch) -> the loss and diagnostics, 0-dim tensors (no host sync)."""
        return self.forward_loss(self.prepare_batch(x, mask, hints, t, generator, roles, V, cal))

    def loss_from(self, b: Dict[str, torch.Tensor], q: torch.Tensor) -> Dict[str, torch.Tensor]:
        z, w, masked = b["z"], b["w"], b["masked"][:, :-1]
        e = z.unsqueeze(-1) - q
        tau = self.levels
        pin = torch.maximum(tau * e, (tau - 1.0) * e).mean(-1)              # [B, N - 1, P]
        den = w.sum().clamp(min=1.0)
        loss = (pin * w).sum() / den
        spread = b.get("spread") or "none"
        if spread != "none":                       # v0.11.0: the spread-weighted loss; loss_pinball keeps the plain one
            lo, hi = self._outer80()
            sw = spread_weights(q.detach(), w, spread, float(b.get("spread_floor", 0.1)), lo, hi)
            plain = loss
            loss = (pin * w * sw).sum() / den
        with torch.no_grad():
            span = masked.unsqueeze(-1).float() * w
            nxt = (~masked).unsqueeze(-1).float() * w
            lo, hi = self._outer80()
            inside = ((z >= q[..., lo]) & (z <= q[..., hi])).float()
            diag = {"loss_next": (pin * nxt).sum() / nxt.sum().clamp(min=1.0),
                    "loss_span": (pin * span).sum() / span.sum().clamp(min=1.0),
                    "cover_span": (inside * span).sum() / span.sum().clamp(min=1.0),
                    "span_share": span.sum() / den}
            off = b.get("off")
            if off is not None:          # v0.3: forecast tokens at least half a block past their origin (steps 513+)
                far = (masked & (off[:, :-1] >= self.cfg.block // 2)).unsqueeze(-1).float() * w
                diag["loss_far"] = (pin * far).sum() / far.sum().clamp(min=1.0)
            if spread != "none":
                diag["loss_pinball"] = plain.detach()
                diag["spread_max"] = (sw * (w > 0)).max()
                diag["spread_width"] = ((q[..., hi] - q[..., lo]).float() * w).sum() / den
        return {"loss": loss, **diag}

    def _outer80(self) -> Tuple[int, int]:
        lv = list(self.cfg.quantiles)
        return min(range(len(lv)), key=lambda i: abs(lv[i] - 0.1)), min(range(len(lv)), key=lambda i: abs(lv[i] - 0.9))

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forecast_block(self, ctx: torch.Tensor, hints: Optional[torch.Tensor] = None,
                       cal: Optional[torch.Tensor] = None, group: Optional[Dict] = None,
                       cov: Optional[Dict] = None, check: int = 0):
        """ctx [B, L] (NaN = missing, left-padded; L = context, or (v0.4.2) any multiple of the patch up to it, as
        short_context) -> quantiles [B, block_points, Q] in data units (float64): the context's last token and
        block - 1 forecast tokens after it.  cal [B, 3] (v0.8.0, model.calendar): the calendar of the first point
        after the context.  group (v0.9.0, model.innovations): {"V", "allow"}, the rows' items, whose rows the
        innovation channel reads together (None: every row alone).  cov (v0.33.0, model.covariate_head):
        {"full": [M, L + block_points] known-future covariates' values (NaN = missing) over the context and the block,
        "gidx": [M] each one's row of ctx}, read by the covariate head (rows without covariates: unchanged); v0.34.0
        (model.covariate_input): the same, as the slots of their rows' tokens (in their order).  check (v0.35.0) > 0:
        also each row's `_context_error` over its last `check` context tokens -> (quantiles, (loss [B], used [B]))."""
        cfg = self.cfg
        P, J = cfg.patch, cfg.block
        L = ctx.shape[-1]
        B = ctx.shape[0]
        if L % P or not cfg.block <= L // P or L > cfg.context:
            raise ValueError(f"expected contexts of a multiple of {P} points, {cfg.block * P} to {cfg.context}; "
                             f"got {L}")
        n_ctx = L // P
        mask = torch.isfinite(ctx)
        x = torch.where(mask, ctx, torch.zeros_like(ctx)).float()
        if cfg.objective == "dhf":
            return self._forecast_block_dhf(ctx, x, mask, hints)
        xf = torch.cat([x, x.new_zeros(B, (J - 1) * P)], -1)
        mf = torch.cat([mask, mask.new_zeros(B, (J - 1) * P)], -1)
        N = n_ctx + J - 1
        mu, sigma, nobs = causal_frames(xf, mf, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        masked, fr, off = inference_roles(B, n_ctx, J - 1, ctx.device)
        xv, ob = xf.reshape(B, N, P), mf.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        cand = None
        if cfg.candidates:
            rows = torch.arange(B, device=ctx.device)
            org = torch.full((B,), n_ctx, device=ctx.device, dtype=torch.long)
            cand = self._candidates(xf, mf, mu, sigma, rows, org, torch.full_like(org, J - 1), hints)
        cale = self.calendar_embedding(cal, N, torch.full((B,), -L, device=ctx.device, dtype=torch.long))
        rec = recent_inputs(xf, mf, mu, sigma, fr, P, cfg.recent_points) if self.rec_out is not None else None
        cove = None
        if cov is not None and self.cov_in is not None and len(cov["gidx"]):     # v0.34.0
            from .covinput import slot_inputs
            gidx = cov["gidx"].to(ctx.device).long()
            feats, slot = slot_inputs(cov["full"], gidx, P, N)
            cove = self.cov_in(feats, gidx, slot, B)
        h = self.backbone(self.tokens(vals, ob, masked, off, cand, cale=cale, rec=rec, cove=cove))
        cale = cove = None
        if cov is not None and self.cov_head is not None and len(cov["gidx"]):   # v0.33.0
            from .covhead import covariate_inputs, target_inputs
            full = cov["full"]
            fm = torch.isfinite(full)
            gidx = cov["gidx"].to(ctx.device).long()
            h = h + self.cov_head(h, target_inputs(vals, ob, masked), covariate_inputs(full, fm, P, N), gidx,
                                  torch.bincount(gidx, minlength=B))
        q = self.quantiles(h[:, n_ctx - 1:])                                 # [B, J, P, Q]
        if self.innov is not None:                                           # v0.9.0
            q = self._channel_block(h, xv, ob, mu, sigma, nobs, n_ctx, q, group)
        err = self._context_error(h, xv, ob, mu, sigma, nobs, n_ctx, check) if check > 0 else None
        q = q.reshape(B, J * P, -1)
        o = n_ctx - 1
        out = from_frame(q, mu[:, o], sigma[:, o])
        lo = torch.where(mask, ctx.double(), torch.full_like(ctx, float("inf"), dtype=torch.float64)).amin(-1)
        hi = torch.where(mask, ctx.double(), torch.full_like(ctx, float("-inf"), dtype=torch.float64)).amax(-1)
        lo = torch.where(torch.isfinite(lo), lo, torch.zeros_like(lo))
        hi = torch.where(torch.isfinite(hi), hi, torch.zeros_like(hi))
        span = cfg.extreme_sigmas * sigma[:, o]
        out = torch.nan_to_num(out, nan=0.0)
        out = torch.maximum(torch.minimum(out, (hi + span)[:, None, None]), (lo - span)[:, None, None])
        return (out, err) if check > 0 else out

    @torch.no_grad()
    def _context_error(self, h: torch.Tensor, xv: torch.Tensor, ob: torch.Tensor, mu: torch.Tensor,
                       sigma: torch.Tensor, nobs: torch.Tensor, n_ctx: int, tokens: int):
        """v0.35.0: each row's pinball loss (mean over the quantile levels, asinh units of the forecasting token's
        frame) of its context tokens' own next-patch forecasts, over the last `tokens` tokens whose next patch the
        context holds and that have a frame from data -> (loss [B], tokens used [B]).  h [B, N, d] the backbone's
        outputs; xv, ob [B, N, P] the values and flags; mu, sigma, nobs [B, N] the frames."""
        B = h.shape[0]
        K = min(int(tokens), n_ctx - 1)
        if K < 1:
            z = h.new_zeros(B, dtype=torch.float32)
            return z, z
        a = n_ctx - 1 - K                                       # tokens a .. n_ctx - 2: patches a + 1 .. n_ctx - 1
        qp = self.quantiles(h[:, a: n_ctx - 1]).float()         # [B, K, P, Q]
        zt = to_frame(xv[:, a + 1: n_ctx], mu[:, a: n_ctx - 1], sigma[:, a: n_ctx - 1]).float()
        ok = (ob[:, a + 1: n_ctx] & (nobs[:, a: n_ctx - 1] >= 1).unsqueeze(-1)).float()
        d = zt.unsqueeze(-1) - qp
        tau = self.levels.to(d.dtype)
        pin = torch.maximum(tau * d, (tau - 1) * d).mean(-1)    # [B, K, P]
        w = ok.sum(-1)
        per = (pin * ok).sum(-1) / w.clamp_min(1.0)             # [B, K]
        used = (w > 0).float()
        return (per * used).sum(-1) / used.sum(-1).clamp_min(1.0), used.sum(-1)

    @torch.no_grad()
    def _channel_block(self, h: torch.Tensor, xv: torch.Tensor, ob: torch.Tensor, mu: torch.Tensor,
                       sigma: torch.Tensor, nobs: torch.Tensor, n_ctx: int, q: torch.Tensor,
                       group: Optional[Dict] = None) -> torch.Tensor:
        """v0.9.0, inference: a block's quantiles q [B, J, P, Q] (the origin token n_ctx - 1 and the forecast tokens
        after it, asinh units) corrected by the innovation channel.  It reads the errors of the context tokens' own
        next-patch forecasts over the mixer's receptive field before the origin, the positions the origin's state
        depends on, so the state is the one a training batch gives the same token.  h [B, N, d] the backbone's
        outputs; xv, ob [B, N, P] the values and flags; mu, sigma, nobs [B, N] the frames."""
        cfg = self.cfg
        lo, hi = self._outer80()
        B, J = q.shape[:2]
        R = min(n_ctx, self.innov.receptive)                   # mixer positions n_ctx - R .. n_ctx - 1
        a = n_ctx - R
        b0 = max(a, 1)                                         # position t holds patch t's error (t >= 1)
        qp = self.quantiles(h[:, b0 - 1: n_ctx - 1])           # tokens b0 - 1 .. n_ctx - 2: patches b0 .. n_ctx - 1
        zt = to_frame(xv[:, b0: n_ctx], mu[:, b0 - 1: n_ctx - 1], sigma[:, b0 - 1: n_ctx - 1])
        ok = ob[:, b0: n_ctx] & (nobs[:, b0 - 1: n_ctx - 1] >= cfg.innov_min_obs).unsqueeze(-1)
        e, f = innovations(qp, zt, ok, cfg.mid, lo, hi)
        if b0 > a:                                             # the context's first patch: no forecast of it
            e = torch.cat([e.new_zeros(B, b0 - a, e.shape[2]), e], 1)
            f = torch.cat([f.new_zeros(B, b0 - a, f.shape[2]), f], 1)
        m = self.innov(e, f, group)[:, -1]                     # the origin's state [B, dim]
        off = torch.arange(J, device=q.device)[None].expand(B, J)
        delta = self.innov.fuse(m[:, None].expand(-1, J, -1), off)
        return correct(q, delta, cfg.mid, lo, hi)

    @torch.no_grad()
    def _forecast_block_dhf(self, ctx: torch.Tensor, x: torch.Tensor, mask: torch.Tensor,
                            hints: Optional[torch.Tensor]) -> torch.Tensor:
        """forecast_block for model.objective dhf (v0.4.3): the context tokens and one block of `block` decoder tokens
        (offsets 0 .. block - 1, at the positions n_ctx - 1 .. n_ctx + block - 2), each reading the whole context
        and its block's earlier decoder tokens; patch k comes back through the advancing frame of the context and
        the block's medians of patches 0 .. k - 1 (`advancing_frames`), the frames the decoder trained in."""
        cfg = self.cfg
        P, J = cfg.patch, cfg.block
        n_ctx = x.shape[1] // P
        q, mu, sigma = self._dhf_decode(x, mask, hints)                     # [B, J, P, Q], patch k in frame k
        o = n_ctx - 1
        lo = torch.where(mask, ctx.double(), torch.full_like(ctx, float("inf"), dtype=torch.float64)).amin(-1)
        hi = torch.where(mask, ctx.double(), torch.full_like(ctx, float("-inf"), dtype=torch.float64)).amax(-1)
        lo = torch.where(torch.isfinite(lo), lo, torch.zeros_like(lo))
        hi = torch.where(torch.isfinite(hi), hi, torch.zeros_like(hi))
        span = cfg.extreme_sigmas * sigma[:, o]
        lo, hi = lo - span, hi + span                                        # the clip of forecast_block
        mu_k, sg_k = advancing_frames(x, mask, mu[:, o], sigma[:, o], q[..., cfg.mid], P, cfg.scale_rel_floor,
                                      cfg.scale_abs_floor, lo, hi)
        out = mu_k[..., None, None] + sg_k[..., None, None] * torch.sinh(q.to(torch.float64))
        out = torch.nan_to_num(out.reshape(x.shape[0], J * P, -1), nan=0.0)
        return torch.maximum(torch.minimum(out, hi[:, None, None]), lo[:, None, None])

    @torch.no_grad()
    def _dhf_decode(self, x: torch.Tensor, mask: torch.Tensor, hints: Optional[torch.Tensor]
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One DHF block's pass: x, mask [B, L] (0 / False where missing) -> the decoder tokens' quantiles [B, block,
        P, Q] (asinh units, patch k in its advancing frame k) and the context's frames mu, sigma [B, L / P]."""
        cfg = self.cfg
        P, J = cfg.patch, cfg.block
        B, L = x.shape
        n_ctx = L // P
        dev = x.device
        mu, sigma, nobs = causal_frames(x, mask, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        xv, ob = x.reshape(B, n_ctx, P), mask.reshape(B, n_ctx, P)
        vals = to_frame(xv, mu, sigma) * ob
        none = torch.zeros(B, n_ctx, dtype=torch.bool, device=dev)
        hc = self.tokens(vals, ob, none, torch.zeros(B, n_ctx, dtype=torch.long, device=dev), None)
        cand = None
        if cfg.candidates:
            rows = torch.arange(B, device=dev)
            org = torch.full((B,), n_ctx, device=dev, dtype=torch.long)
            cand = self._candidates(x, mask, mu, sigma, rows, org, torch.full_like(org, J - 1), hints)
            cand["tok"] = cand["tok"] - (n_ctx - 1)        # the decoder stream's own positions 0 .. J - 1
        off = torch.arange(J, device=dev)[None].expand(B, J)
        hd = self.tokens(vals.new_zeros(B, J, P), ob.new_zeros(B, J, P), torch.ones(B, J, dtype=torch.bool, device=dev),
                         off, cand)
        pos = torch.cat([torch.arange(n_ctx, device=dev), n_ctx - 1 + torch.arange(J, device=dev)])
        dmask = torch.cat([torch.ones(J, n_ctx, dtype=torch.bool, device=dev),
                           torch.ones(J, J, dtype=torch.bool, device=dev).tril()], -1)[None, None]
        h = self.backbone(torch.cat([hc, hd], 1), {"n_ctx": n_ctx, "mask": dmask, "pos": pos})
        return self.quantiles(h[:, n_ctx:]), mu, sigma

    @torch.no_grad()
    def forecast(self, ctx: torch.Tensor, horizon: int, hints: Optional[torch.Tensor] = None,
                 cal: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ctx [B, L] (NaN = missing; the last `context` points are read, shorter ones left-padded) -> quantiles
        [B, Q, horizon] in data units (float64).  Past 1,024 steps the median is appended and the model forecasts
        the next block.

        v0.4.2: with model.short_context, a row whose history (from its first observed point to the end) is at most
        short_context points is read at short_context, as the short batches train; a longer one at context, as the
        long batches do.  Each row keeps its length for every block of a long horizon.

        v0.8.0: cal [B, 3], each row's calendar at its forecast start (model.calendar; ignored without it)."""
        if self.cal_proj is None:
            cal = None
        S = int(self.cfg.short_context or 0)
        if S <= 0:
            return self._forecast_at(ctx, horizon, hints, self.cfg.context, cal)
        T = ctx.shape[-1]
        fin = torch.isfinite(ctx)
        first = torch.where(fin.any(-1), fin.to(torch.uint8).argmax(-1),
                            torch.full(fin.shape[:1], T, dtype=torch.long, device=ctx.device))
        long_rows = (T - first) > S
        n_long = int(long_rows.sum())
        if n_long == 0:
            return self._forecast_at(ctx, horizon, hints, S, cal)
        if n_long == ctx.shape[0]:
            return self._forecast_at(ctx, horizon, hints, self.cfg.context, cal)
        out = None
        for rows, L in ((~long_rows, S), (long_rows, self.cfg.context)):
            idx = rows.nonzero().squeeze(-1)
            q = self._forecast_at(ctx[idx], horizon, hints[idx] if hints is not None else None, L,
                                  cal[idx] if cal is not None else None)
            if out is None:
                out = q.new_empty((ctx.shape[0],) + tuple(q.shape[1:]))
            out[idx] = q
        return out

    # ------------------------------------------------------------------ v0.9.0: items, the innovation channel
    @torch.no_grad()
    def forecast_items(self, ctx: torch.Tensor, roles: torch.Tensor, V: int, horizon: int,
                       hints: Optional[torch.Tensor] = None, cal: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`forecast` for items, read row by row by the backbone with the innovation channel across each item's
        rows (model.innovations): ctx [B, T] (NaN = missing; rows in groups of V, an item's series aligned in time
        and ending at the forecast origin; padding rows all NaN with role -1), roles [B] (ROLE_TARGET for the
        series forecast, any other role >= 0 for a series only read) -> quantiles [B, Q, horizon] in data units
        (float64), every row's.  A group is read at one length: context if any of its targets' histories is longer
        than short_context, else short_context.  Past one block each row continues from its own median.  cal [B, 3]
        (model.calendar): each row's calendar at the forecast start."""
        if self.innov is None:
            raise ValueError("forecast_items needs model.innovations (v0.5.0's groups: forecast_groups)")
        if self.cal_proj is None:
            cal = None
        B, T = ctx.shape
        dev = ctx.device
        roles = roles.to(dev).long()
        S, Lc = int(self.cfg.short_context or 0), self.cfg.context
        if S <= 0:
            return self._forecast_items_at(ctx, roles, V, horizon, hints, Lc, cal)
        fin = torch.isfinite(ctx) & (roles == ROLE_TARGET)[:, None]
        first = torch.where(fin.any(-1), fin.to(torch.uint8).argmax(-1), torch.full((B,), T, dtype=torch.long, device=dev))
        long_group = ((T - first) > S).reshape(-1, V).any(-1)
        if self.cov_in is not None:           # v0.34.0: a group with known covariates at the length its items train at
            long_group = long_group & ~(roles == ROLE_KNOWN).reshape(-1, V).any(-1)
        out = None
        for sel, L in ((~long_group, S), (long_group, Lc)):
            gi = sel.nonzero().squeeze(-1)
            if not len(gi):
                continue
            rows = (gi[:, None] * V + torch.arange(V, device=dev)[None]).reshape(-1)
            q = self._forecast_items_at(ctx[rows], roles[rows], V, horizon,
                                        hints[rows] if hints is not None else None, L,
                                        cal[rows] if cal is not None else None)
            if out is None:
                out = q.new_empty((B,) + tuple(q.shape[1:]))
            out[rows] = q
        return out

    @torch.no_grad()
    def _forecast_items_at(self, ctx: torch.Tensor, roles: torch.Tensor, V: int, horizon: int,
                           hints: Optional[torch.Tensor], L: int, cal: Optional[torch.Tensor]) -> torch.Tensor:
        group = {"V": int(V), "allow": item_allow(roles, int(V))}
        hist = ctx.float()
        if hist.shape[-1] < L:
            hist = torch.cat([hist.new_full((hist.shape[0], L - hist.shape[-1]), float("nan")), hist], -1)
        outs, done = [], 0
        while done < horizon:
            c = shifted(cal, done) if (cal is not None and done) else cal
            q = self.forecast_block(hist[:, -L:], hints, c, group)
            outs.append(q)
            done += q.shape[1]
            if done < horizon:
                hist = torch.cat([hist, q[..., self.cfg.mid].float()], -1)
        return torch.cat(outs, 1)[:, :horizon].transpose(1, 2).contiguous()

    # ------------------------------------------------------------------ v0.5.0: groups
    @torch.no_grad()
    def forecast_group_block(self, ctx: torch.Tensor, roles: torch.Tensor, V: int,
                             future: Optional[torch.Tensor] = None, hints: Optional[torch.Tensor] = None,
                             cal: Optional[torch.Tensor] = None, check: int = 0):
        """One pass for groups of V rows (model.group_attention): ctx [B, L] (NaN = missing; a group's rows aligned
        in time), roles [B] (ROLE_*; targets first in each group), future [B, block_points]: a known-future
        covariate's values over the block (NaN elsewhere and for other rows) -> quantiles [B, block_points, Q] in
        data units (float64), meaningful for the target rows.  The targets' context token and forecast tokens as
        `forecast_block`; a past-only covariate is unobserved past the context; a known-future one runs one patch
        ahead through the block.  cal [B, 3] (v0.29.0, model.calendar): each row's calendar at the first point after
        the context (a known covariate's tokens carry the calendar of the values they hold, one patch on).  check
        (v0.35.0) > 0: also each row's `_context_error` (the target rows' are meaningful) -> (quantiles, (loss,
        used))."""
        cfg = self.cfg
        P, J = cfg.patch, cfg.block
        B, L = ctx.shape
        if L % P or not cfg.block <= L // P or L > cfg.context or B % V:
            raise ValueError(f"expected groups of {V} rows and contexts of a multiple of {P} points, "
                             f"{cfg.block * P} to {cfg.context}; got {B} rows of {L}")
        dev = ctx.device
        roles = roles.to(dev).long()
        n_ctx = L // P
        N = n_ctx + J - 1
        mask = torch.isfinite(ctx)
        x = torch.where(mask, ctx, torch.zeros_like(ctx)).float()
        fut = ctx.new_full((B, J * P), float("nan")) if future is None else future.to(ctx.dtype)
        known = (roles == ROLE_KNOWN)[:, None]
        tail = torch.where(known, fut[:, : (J - 1) * P], torch.full_like(fut[:, : (J - 1) * P], float("nan")))
        full = torch.cat([ctx, tail, torch.where(known, fut[:, (J - 1) * P:], torch.full_like(fut[:, :P], float("nan")))], -1)
        mf = torch.isfinite(full)
        xf = torch.where(mf, full, torch.zeros_like(full)).float()
        xf, mf = shift_known(xf, mf, roles, P)
        xf, mf = xf[:, : N * P], mf[:, : N * P]
        mu, sigma, nobs = causal_frames(xf, mf, P, cfg.scale_rel_floor, cfg.scale_abs_floor)
        target = roles == ROLE_TARGET
        masked_t, fr_t, off_t = inference_roles(B, n_ctx, J - 1, dev)
        masked = masked_t & target[:, None]
        off = torch.where(target[:, None], off_t, torch.zeros_like(off_t))
        xv, ob = xf.reshape(B, N, P), mf.reshape(B, N, P)
        vals = to_frame(xv, mu, sigma) * ob
        cand = None
        if cfg.candidates:
            rows = target.nonzero().squeeze(-1)
            if len(rows):
                org = torch.full((len(rows),), n_ctx, device=dev, dtype=torch.long)
                cand = self._candidates(xf, mf, mu, sigma, rows, org, torch.full_like(org, J - 1), hints)
        cale = None
        if cal is not None:                                                # v0.29.0
            rel0 = torch.full((B,), -L, device=dev, dtype=torch.long) + P * (roles == ROLE_KNOWN).long()
            cale = self.calendar_embedding(cal.to(dev), N, rel0)
        h = self.backbone(self.tokens(vals, ob, masked, off, cand, roles, cale=cale),
                          group={"V": V, "allow": group_allow(roles, V, getattr(cfg, "group_self", False))})
        cale = None
        err = self._context_error(h, xv, ob, mu, sigma, nobs, n_ctx, check) if check > 0 else None
        q = self.quantiles(h[:, n_ctx - 1:]).reshape(B, J * P, -1)
        o = n_ctx - 1
        out = from_frame(q, mu[:, o], sigma[:, o])
        lo = torch.where(mask, ctx.double(), torch.full_like(ctx, float("inf"), dtype=torch.float64)).amin(-1)
        hi = torch.where(mask, ctx.double(), torch.full_like(ctx, float("-inf"), dtype=torch.float64)).amax(-1)
        lo = torch.where(torch.isfinite(lo), lo, torch.zeros_like(lo))
        hi = torch.where(torch.isfinite(hi), hi, torch.zeros_like(hi))
        span = cfg.extreme_sigmas * sigma[:, o]
        out = torch.nan_to_num(out, nan=0.0)
        out = torch.maximum(torch.minimum(out, (hi + span)[:, None, None]), (lo - span)[:, None, None])
        return (out, err) if check > 0 else out

    @torch.no_grad()
    def _covariate_group_block(self, ctx: torch.Tensor, roles: torch.Tensor, V: int,
                               future: Optional[torch.Tensor] = None, hints: Optional[torch.Tensor] = None,
                               cal: Optional[torch.Tensor] = None, check: int = 0):
        """v0.33.0, `forecast_group_block` for the covariate head: each group's targets forecast as lone series, each
        reading its group's known-future covariates (their context and the block's known future) in the head;
        past-only covariates are not read -> [B, block_points, Q] (the target rows'; zeros elsewhere).  v0.34.0: the
        same for model.covariate_input, the covariates in their group's order as the slots of the target's tokens."""
        B, L = ctx.shape
        Jp = self.cfg.block_points
        roles = roles.to(ctx.device).long()
        ti = (roles == ROLE_TARGET).nonzero().squeeze(-1)
        ki = (roles == ROLE_KNOWN).nonzero().squeeze(-1)
        kk, tt = ((ki // V)[:, None] == (ti // V)[None, :]).nonzero(as_tuple=True)
        fut = ctx.new_full((B, Jp), float("nan")) if future is None else future[:, :Jp].to(ctx.dtype)
        full = torch.cat([ctx[ki[kk]], fut[ki[kk]]], -1)
        r = self.forecast_block(ctx[ti], hints[ti] if hints is not None else None,
                                cal[ti] if cal is not None else None, cov={"full": full, "gidx": tt}, check=check)
        q, err = r if check > 0 else (r, None)
        out = q.new_zeros((B,) + tuple(q.shape[1:]))
        out[ti] = q
        if check <= 0:
            return out
        e, u = (err[0].new_zeros(B), err[1].new_zeros(B))
        e[ti], u[ti] = err
        return out, (e, u)

    @torch.no_grad()
    def forecast_groups(self, ctx: torch.Tensor, roles: torch.Tensor, V: int, horizon: int,
                        future: Optional[torch.Tensor] = None, hints: Optional[torch.Tensor] = None,
                        cal: Optional[torch.Tensor] = None, check: Optional[Dict] = None,
                        cov_context: Optional[str] = None) -> torch.Tensor:
        """`forecast` for groups of V rows: ctx [B, T] (NaN = missing; a group's rows aligned, ending at the forecast
        origin), roles [B], future [B, >= horizon] (the known-future covariates' values after the origin; NaN for
        other rows) -> quantiles [B, Q, horizon] (data units, float64; the target rows' are the forecasts).  Past
        1,024 steps the targets' medians, the known covariates' values and nothing for past-only covariates extend
        the history, and the next block is forecast.  A group whose longest target history exceeds
        model.short_context is read at context (the long batches' length), the others at short_context.  cal [B, 3]
        (v0.29.0, model.calendar): each row's calendar at the first point after the origin.  v0.34.0
        (model.covariate_input): a group with known covariates is read at short_context, the length its items train
        at; a group without them by its length, as `forecast` reads a series.  v0.36.0: with model.covariate_context
        "full" (its item batches also long) a group with known covariates is read by its length too; cov_context
        ("short" or "full") overrides the model's for this call.  check (v0.35.0, the in-context check;
        e.g. CHECK): each target of a group with known covariates is also forecast alone, as `forecast` reads it
        (v0.35.1: at context past short_context, whatever length the group is read at; v0.35.0 read it at the
        group's, short_context for v0.34.0's checkpoint), and its forecast moves from that one towards the group's as
        far as `check_gate` allows, judged on its context tokens' own next-patch forecasts (the gate set at the first
        block holds for the later ones); self.last_gates keeps the gates (one per such target, in row order)."""
        B, T = ctx.shape
        dev = ctx.device
        roles = roles.to(dev).long()
        self.last_gates = []
        S, Lc = int(self.cfg.short_context or 0), self.cfg.context
        if S <= 0:
            return self._forecast_groups_at(ctx, roles, V, horizon, future, hints, Lc, cal, check)
        fin = torch.isfinite(ctx) & (roles == ROLE_TARGET)[:, None]
        first = torch.where(fin.any(-1), fin.to(torch.uint8).argmax(-1), torch.full((B,), T, dtype=torch.long, device=dev))
        long_group = ((T - first) > S).reshape(-1, V).any(-1)
        cc = cov_context or getattr(self.cfg, "covariate_context", "short")
        if cc not in ("short", "full"):
            raise ValueError(f"cov_context must be short or full, not {cc!r}")
        if self.cov_in is not None and cc == "short":   # v0.34.0: groups with known covariates at short_context
            long_group = long_group & ~(roles == ROLE_KNOWN).reshape(-1, V).any(-1)
        out = None
        for sel, L in ((~long_group, S), (long_group, Lc)):
            gi = sel.nonzero().squeeze(-1)
            if not len(gi):
                continue
            rows = (gi[:, None] * V + torch.arange(V, device=dev)[None]).reshape(-1)
            q = self._forecast_groups_at(ctx[rows], roles[rows], V, horizon,
                                         future[rows] if future is not None else None,
                                         hints[rows] if hints is not None else None, L,
                                         cal[rows] if cal is not None else None, check)
            if out is None:
                out = q.new_empty((B,) + tuple(q.shape[1:]))
            out[rows] = q
        return out

    @torch.no_grad()
    def _forecast_groups_at(self, ctx: torch.Tensor, roles: torch.Tensor, V: int, horizon: int,
                            future: Optional[torch.Tensor], hints: Optional[torch.Tensor], L: int,
                            cal: Optional[torch.Tensor] = None, check: Optional[Dict] = None) -> torch.Tensor:
        Jp = self.cfg.block_points
        B = ctx.shape[0]
        # v0.35.0, the in-context check: the targets of groups with known covariates, also read alone
        K = int((check or {}).get("tokens", 0))
        has_known = (roles == ROLE_KNOWN).reshape(-1, V).any(-1)
        ti = ((roles == ROLE_TARGET) & has_known.repeat_interleave(V)).nonzero().squeeze(-1) if K > 0 else None
        lone = self._lone_lengths(ctx[ti]) if ti is not None and len(ti) else None    # v0.35.1: as `forecast`
        L_pad = max(L, int(lone.max())) if lone is not None else L
        hist = ctx.float()
        if hist.shape[-1] < L_pad:
            hist = torch.cat([hist.new_full((B, L_pad - hist.shape[-1]), float("nan")), hist], -1)
        need = -(-horizon // Jp) * Jp
        fut = hist.new_full((B, need), float("nan"))
        if future is not None:
            k = min(need, future.shape[-1])
            fut[:, :k] = future[:, :k].float()
        known = (roles == ROLE_KNOWN)[:, None]
        target = (roles == ROLE_TARGET)[:, None]
        gate = None
        outs, done = [], 0
        while done < horizon:
            c = shifted(cal, done) if (cal is not None and done) else cal          # v0.29.0
            block = self._covariate_group_block if (self.cov_head is not None or self.cov_in is not None) \
                else self.forecast_group_block
            if lone is not None:
                q, (ec, _) = block(hist[:, -L:], roles, V, fut[:, done: done + Jp], hints, c, check=K)
                qa, ea, used = self._lone_block(hist, ti, lone, hints, c, K)
                if gate is None:
                    gate = check_gate(ea, ec[ti], used, float(check.get("gain", CHECK["gain"])),
                                      int(check.get("min_tokens", CHECK["min_tokens"])))
                    self.last_gates.append(gate.float().cpu())
                q = q.clone()
                q[ti] = qa + gate.to(qa.dtype)[:, None, None] * (q[ti] - qa)
            else:
                q = block(hist[:, -L:], roles, V, fut[:, done: done + Jp], hints, c)
            outs.append(q)
            done += Jp
            if done < horizon:
                nxt = torch.where(target, q[..., self.cfg.mid].float(),
                                  torch.where(known, fut[:, done - Jp: done], torch.full_like(fut[:, :Jp], float("nan"))))
                hist = torch.cat([hist, nxt], -1)
        return torch.cat(outs, 1)[:, :horizon].transpose(1, 2).contiguous()

    def _lone_lengths(self, ctx: torch.Tensor) -> torch.Tensor:
        """The points `forecast` reads each row of ctx [n, T] at (v0.35.1): short_context where its history (from its
        first observed point to the end) fits in it, else context; context for every row without short_context."""
        n, T = ctx.shape
        S, Lc = int(self.cfg.short_context or 0), int(self.cfg.context)
        out = torch.full((n,), S if S > 0 else Lc, dtype=torch.long, device=ctx.device)
        if S > 0:
            fin = torch.isfinite(ctx)
            first = torch.where(fin.any(-1), fin.to(torch.uint8).argmax(-1),
                                torch.full((n,), T, dtype=torch.long, device=ctx.device))
            out = out.masked_fill((T - first) > S, Lc)
        return out

    def _lone_block(self, hist: torch.Tensor, ti: torch.Tensor, lone: torch.Tensor, hints: Optional[torch.Tensor],
                    cal: Optional[torch.Tensor], K: int):
        """The check's lone pass over one block: rows ti of hist, each read at its own length (lone [n] points) ->
        quantiles [n, block_points, Q], the context errors [n] and the tokens they used [n]."""
        qa = ea = used = None
        for Lv in torch.unique(lone).tolist():
            sub = (lone == Lv).nonzero().squeeze(-1)
            rows = ti[sub]
            q, (e, u) = self.forecast_block(hist[rows, -int(Lv):], hints[rows] if hints is not None else None,
                                            cal[rows] if cal is not None else None, check=K)
            if qa is None:
                qa = q.new_empty((len(ti),) + tuple(q.shape[1:]))
                ea, used = e.new_empty(len(ti)), u.new_empty(len(ti))
            qa[sub], ea[sub], used[sub] = q, e, u
        return qa, ea, used

    @torch.no_grad()
    def _forecast_at(self, ctx: torch.Tensor, horizon: int, hints: Optional[torch.Tensor], L: int,
                     cal: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`forecast` with every row read at L points (v0.4.1's forecast, L = context); v0.8.0: each block's
        calendar moves on by the steps already forecast."""
        hist = ctx.float()
        if hist.shape[-1] < L:
            hist = torch.cat([hist.new_full((hist.shape[0], L - hist.shape[-1]), float("nan")), hist], -1)
        outs, done = [], 0
        while done < horizon:
            c = shifted(cal, done) if (cal is not None and done) else cal
            q = self.forecast_block(hist[:, -L:], hints, c)                      # [B, block_points, Q]
            outs.append(q)
            done += q.shape[1]
            if done < horizon:
                hist = torch.cat([hist, q[..., self.cfg.mid].float()], -1)
        return torch.cat(outs, 1)[:, :horizon].transpose(1, 2).contiguous()
