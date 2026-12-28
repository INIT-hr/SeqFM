# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/innovations.py) at v0.48.6; changes: RMSNorm from norm.py.
"""
SeqFM v0.9.0: the innovation channel.

Every context token forecasts the patch after it, so over the context those forecasts can be checked against what
happened.  The innovation of patch t is its values less the median that token t - 1 forecast for them, in units of
that forecast's spread (its 0.1 to 0.9 quantile distance over the unit normal's, 2 x 1.2816), point by point, in
token t - 1's frame and soft-clipped to +-5 (`innovations`).  They come out of the pass the model makes anyway.  An
error counts only where patch t was visible and observed, token t - 1 forecast it as its next patch, and token
t - 1's frame held `innov_min_obs` observations; elsewhere it is 0 with its flag off.

The mixer (`InnovationMixer`) reads only those: one token per patch (the innovations of its points and their flags),
`innov_layers` blocks of causal attention over the last `innov_window` patches of the same series (rotary positions,
a sigmoid output gate), then, when the batch holds items, attention across the other series of the item at the same
patch (`GroupAttention` of v0.5.0, with its sink: a lone series reads nothing), then a SwiGLU.  It never sees the
series' values or the backbone's state, so whatever it adds is what the errors tell.

Its state at a forecast's origin, with the forecast's offset from that origin, gives a shift and a log-scale for each
of the forecast's points (`InnovationMixer.fuse`, then `correct`): the median moves by shift x spread and the other
quantiles spread around it by exp(log-scale), so the quantiles stay ordered and the correction is in the same units
the innovations were measured in.  The output map starts at zero: the corrected forecast starts equal to the
backbone's.

Between series only innovations cross: they are scale-free and near zero where another series' surprises carry
nothing about this one, so ignoring them is the default; the mixer learns how a surprise in one series carries into
another's next patches.  For a single series the channel reads its own errors (a moving-average term).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import RMSNorm

SPREAD_Z = 2 * 1.2815515655446004       # the 0.1 to 0.9 quantile distance of a unit normal
CLIP = 5.0                              # innovations are soft-clipped to +-CLIP spreads
SPREAD_FLOOR = 1e-3                     # a spread below this (asinh frame units) counts as this
SHIFT_MAX = 8.0                         # the correction moves a median by at most this many spreads
LOG_SCALE_MAX = 2.0                     # and scales its spread by exp(+-LOG_SCALE_MAX) at most


def receptive_field(layers: int, window: int) -> int:
    """The mixer positions the last one's output depends on (each layer reads `window` positions back)."""
    return layers * (window - 1) + 1


def spread(q: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """q [..., Q] quantiles -> the spread [...] (the 0.1 to 0.9 distance over the unit normal's), floored."""
    return ((q[..., hi] - q[..., lo]) / SPREAD_Z).clamp(min=SPREAD_FLOOR)


def innovations(q: torch.Tensor, z: torch.Tensor, ok: torch.Tensor, mid: int, lo: int, hi: int
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """q [B, M, P, Q] the quantiles forecast for M patches (asinh frame units), z [B, M, P] those patches' values in
    the same frames, ok [B, M, P] which points count -> the innovations [B, M, P] (0 where not ok) and ok."""
    e = (z - q[..., mid]) / spread(q, lo, hi)
    e = CLIP * torch.tanh(e / CLIP)
    return torch.where(ok, e, torch.zeros_like(e)), ok


def correct(q: torch.Tensor, delta: torch.Tensor, mid: int, lo: int, hi: int) -> torch.Tensor:
    """q [..., P, Q] quantiles, delta [..., 2P] (per point: shift, log-scale; raw) -> corrected quantiles: the
    median moved by shift x spread, every other level's distance to it times exp(log-scale).  Ordered as q is."""
    P = q.shape[-2]
    shift = SHIFT_MAX * torch.tanh(delta[..., :P].float() / SHIFT_MAX)
    scale = torch.exp(LOG_SCALE_MAX * torch.tanh(delta[..., P:].float() / LOG_SCALE_MAX))
    med = q[..., mid: mid + 1]
    s = spread(q, lo, hi).unsqueeze(-1)
    # = median + shift x spread + (q - median) x scale, written so a zero correction returns q exactly
    return q + shift.unsqueeze(-1) * s + (q - med) * (scale - 1.0).unsqueeze(-1)


def item_allow(roles: torch.Tensor, V: int) -> torch.Tensor:
    """roles [G x V] (-1 padding) -> allow [G, V, V]: row i of an item may read every other real row of it (targets
    and covariates alike: what crosses is only innovations, and only up to the same patch)."""
    r = roles.reshape(-1, V)
    valid = r >= 0
    eye = torch.eye(V, dtype=torch.bool, device=roles.device)[None]
    return valid[:, :, None] & valid[:, None, :] & ~eye


def window_mask(n: int, window: int, device) -> torch.Tensor:
    """[n, n] bool: position i reads positions i - window + 1 .. i."""
    i = torch.arange(n, device=device)
    d = i[:, None] - i[None, :]
    return (d >= 0) & (d < window)


class WindowAttention(nn.Module):
    """Causal attention over the last `window` positions, rotary positions on part of each head, a sigmoid output
    gate (as the backbone's attention)."""

    def __init__(self, dim: int, heads: int, window: int, rope_base: float, rope_fraction: float):
        super().__init__()
        from .model import partial_rope              # (model.py imports this module)
        self._rope = partial_rope
        self.H, self.hd, self.window = heads, dim // heads, int(window)
        self.rot = int(self.hd * rope_fraction) // 2 * 2
        self.base = rope_base
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self._rope(q, self.rot, self.base), self._rope(k, self.rot, self.base)
        if self.window >= N:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(N, self.window, x.device))
        o = o.transpose(1, 2).reshape(B, N, D) * torch.sigmoid(self.gate(x))
        return self.out(o)


class InnovationBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, ffn: int, rope_base: float, rope_fraction: float):
        super().__init__()
        from .model import GroupAttention, SwiGLU
        self.norm1, self.norm_g, self.norm2 = RMSNorm(dim), RMSNorm(dim), RMSNorm(dim)
        self.attn = WindowAttention(dim, heads, window, rope_base, rope_fraction)
        self.group = GroupAttention(dim, heads, dim // heads)
        self.ffn = SwiGLU(dim, ffn)

    def forward(self, x: torch.Tensor, group: Optional[Dict] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        if group is not None:
            x = x + self.group(self.norm_g(x), group)
        return x + self.ffn(self.norm2(x))


class InnovationMixer(nn.Module):
    """innovations, flags [B, N, P] (position t: patch t's) -> the mixer's state [B, N, dim] (position t reads
    positions <= t only, of its own series and, with `group`, of the other series of its item); `fuse` turns a
    state and a forecast's offset from its origin into the forecast's correction [.., 2P] (shift, log-scale per
    point), zero at the start."""

    def __init__(self, patch: int, dim: int, layers: int, heads: int, window: int, ffn: int, block: int,
                 rope_base: float = 10000.0, rope_fraction: float = 0.5):
        super().__init__()
        self.patch, self.window, self.layers = int(patch), int(window), int(layers)
        self.inp = nn.Linear(2 * patch, dim)
        self.blocks = nn.ModuleList([InnovationBlock(dim, heads, window, ffn, rope_base, rope_fraction)
                                     for _ in range(layers)])
        self.norm = RMSNorm(dim)
        self.fuse_in = nn.Linear(dim, dim)
        self.fuse_off = nn.Embedding(block, dim)
        self.fuse_out = nn.Linear(dim, 2 * patch)

    @property
    def receptive(self) -> int:
        return receptive_field(self.layers, self.window)

    def reset_parameters(self) -> None:
        """The output map at zero (no correction); the group layers' outputs and sinks at zero, as v0.5.0's (a lone
        series, or one whose item tells it nothing, reads nothing across)."""
        nn.init.zeros_(self.fuse_out.weight)
        nn.init.zeros_(self.fuse_out.bias)
        for blk in self.blocks:
            nn.init.zeros_(blk.group.out.weight)
            nn.init.zeros_(blk.group.sink)

    def forward(self, innov: torch.Tensor, flags: torch.Tensor, group: Optional[Dict] = None) -> torch.Tensor:
        x = self.inp(torch.cat([innov, flags.to(innov.dtype)], -1).to(self.inp.weight.dtype))
        for blk in self.blocks:
            x = blk(x, group)
        return self.norm(x)

    def fuse(self, m: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
        """m [..., dim] the state at each forecast's origin, off [...] the forecast's offset from it -> [..., 2P]."""
        return self.fuse_out(F.silu(self.fuse_in(m) + self.fuse_off(off)))


def num_parameters(module: Optional[nn.Module]) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


__all__ = ["SPREAD_Z", "CLIP", "receptive_field", "spread", "innovations", "correct", "item_allow", "window_mask",
           "WindowAttention", "InnovationBlock", "InnovationMixer", "num_parameters"]
