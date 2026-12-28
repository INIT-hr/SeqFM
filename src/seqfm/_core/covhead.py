# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/covhead.py) at v0.48.6; changes: RMSNorm from norm.py.
"""
SeqFM v0.33.0: the covariate head.  An item's known-future covariates read after the backbone, which reads the target
alone (model.covariate_head).

A task's known-future covariates (a load or weather forecast, a promotion calendar, a price) tell where a target goes
in ways its own history cannot.  Timestral and Chronos-2 read them inside the backbone, by attention between an item's
series in its layers; SeqFM keeps the backbone a model of one series and reads them in a head after it:

  per covariate  a small causal transformer over time (cov_layers layers of cov_dim, rotary positions) reads at each
                 token the covariate's patch and the next one (its values over the patch the token forecasts: a known
                 future), the target's patch where it is visible (hidden where the spans objective masks it, as the
                 backbone has it) and the backbone's state of the token.  So it can learn from the series' own history
                 how the target moved with this covariate (an in-context regression, learned and non-linear) and what
                 the covariate's next values mean for the forecast.
  across them    the covariates' states are summed (any number, in any order; an irrelevant one can add nothing) and,
                 with the number of covariates and the backbone's state, a residual map turns the sum into a
                 correction of that state, which the model's own quantile head decodes.  Interactions between
                 covariates (a price from the load less the wind and solar output) form after the sum.
  zero at start  the correction's output map starts at zero: before training, or for a series without covariates
                 (which never reaches the head), the model forecasts exactly as without it.

No attention between series anywhere.  Each covariate is normalised over its own known values (its history and its
known future in the window): asinh((v - mean) / scale), the scale its standard deviation with the target frames'
floors.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .norm import RMSNorm
from .model import GatedAttention, ResidualMLP, SwiGLU


def covariate_inputs(x: torch.Tensor, mask: torch.Tensor, patch: int, n_tokens: int, rel_floor: float = 1e-4,
                     abs_floor: float = 1e-8) -> torch.Tensor:
    """x [M, T] covariates' values over the window (any value where missing), mask [M, T], T a multiple of the patch
    -> [M, n_tokens, 4 patch]: each token's patch and the next one, normalised over the row's known values, and their
    observed flags (a patch past the row's end: unobserved)."""
    M, T = x.shape
    P = patch
    m = mask.bool()
    xd = torch.where(m, x.double(), torch.zeros_like(x, dtype=torch.float64))
    n = m.sum(-1).clamp(min=1).double()
    mean = xd.sum(-1) / n
    var = (((xd - mean[:, None]) ** 2) * m).sum(-1) / n
    floor = torch.maximum(rel_floor * mean.abs(), torch.full_like(mean, abs_floor))
    sd = torch.maximum(var.sqrt(), floor)
    v = (torch.asinh((xd - mean[:, None]) / sd[:, None]) * m).float()
    k = T // P
    vv, mm = v[:, : k * P].reshape(M, k, P), m[:, : k * P].reshape(M, k, P).float()
    if k < n_tokens + 1:                                   # the window's last token: its next patch unobserved
        pad = vv.new_zeros(M, n_tokens + 1 - k, P)
        vv, mm = torch.cat([vv, pad], 1), torch.cat([mm, pad], 1)
    return torch.cat([vv[:, :n_tokens], vv[:, 1: n_tokens + 1], mm[:, :n_tokens], mm[:, 1: n_tokens + 1]], -1)


def target_inputs(vals: torch.Tensor, obs: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """The target's tokens as the head reads them: vals [G, N, P] (frame units), obs [G, N, P], masked [G, N] ->
    [G, N, 2 P + 1]: the values and observed flags where visible (nothing where masked) and the masked flag."""
    vis = obs.bool() & ~masked.bool().unsqueeze(-1)
    return torch.cat([vals.float() * vis, vis.float(), masked.float().unsqueeze(-1)], -1)


class CovLayer(nn.Module):
    """A pre-norm causal transformer layer over time (the backbone's gated attention and SwiGLU, its own weights)."""

    def __init__(self, d: int, heads: int, ffn: int, rope_base: float, rope_fraction: float):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.attn = GatedAttention(d, heads, d // heads, rope_base, rope_fraction)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class CovariateHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        P, d, dh = cfg.patch, cfg.d_model, cfg.cov_dim
        self.cov_in = ResidualMLP(4 * P, 2 * dh, dh)
        self.tgt_in = ResidualMLP(2 * P + 1, 2 * dh, dh)
        self.state_in = nn.Linear(d, dh, bias=False)
        self.layers = nn.ModuleList([CovLayer(dh, cfg.cov_heads, cfg.cov_ffn, cfg.rope_base, cfg.rope_fraction)
                                     for _ in range(cfg.cov_layers)])
        self.norm = RMSNorm(dh)
        self.mix = ResidualMLP(dh + d + 1, 2 * d, d)
        self.out = nn.Linear(d, d)

    def reset_parameters(self) -> None:
        """The correction starts at zero (the rest keeps the model's initialisation)."""
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor, tgt: torch.Tensor, cov: torch.Tensor, gidx: torch.Tensor,
                n_cov: Optional[torch.Tensor] = None) -> torch.Tensor:
        """h [G, N, d] the targets' backbone states; tgt [G, N, 2 P + 1] (`target_inputs`); cov [M, N, 4 P]
        (`covariate_inputs`); gidx [M] each covariate's target (a row of h) -> the correction [G, N, d], exactly zero
        for a target without covariates."""
        G, N, d = h.shape
        if cov.shape[0] == 0:
            return h.new_zeros(G, N, d)
        gidx = gidx.long()
        if n_cov is None:
            n_cov = torch.bincount(gidx, minlength=G)
        e = self.cov_in(cov.float()) + (self.tgt_in(tgt.float()) + self.state_in(h))[gidx]
        for layer in self.layers:
            e = layer(e)
        e = self.norm(e)
        s = e.new_zeros(G, N, e.shape[-1]).index_add_(0, gidx, e)
        cnt = torch.log1p(n_cov.to(s.dtype))[:, None, None].expand(G, N, 1)
        out = self.out(self.mix(torch.cat([s, h.to(s.dtype), cnt], -1)))
        return (out * (n_cov > 0).to(out.dtype)[:, None, None]).to(h.dtype)
