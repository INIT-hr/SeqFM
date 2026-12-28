# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (patchlinear_fm/model/layers.py) at v0.48.6; changes: none.
"""
Building blocks for PatchLinear-FM.

Each block maps to a part of the original PatchLinear (layers/backbone.py,
layers/ema.py, layers/revin.py) and changes only what a foundation model needs:

  masked_instance_norm  <- RevIN            no per-channel affine, ignores missing points
  masked_ema            <- EMA              same recurrence; carries the trend across gaps,
                                            numerically safe for long contexts
  PatchEmbed            <- SeasonalConvStream steps 1-2   values + mask channel, LayerNorm
  SeasonalBlock         <- SeasonalConvStream steps 4-5   pre-norm residual, stackable
  RecentPatchReadout    <- SeasonalConvStream step 6      flatten recent patches + pooled summary
  GatingBlock           <- GatingBlock (unchanged)
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def masked_instance_norm(
    x: torch.Tensor,
    mask: torch.Tensor,
    rel_floor: float = 1e-2,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-row standardisation using observed points only.

    x, mask : [..., L]   (mask True = observed; x may hold NaN where mask is False)
    returns : x_norm [..., L] (0 at unobserved points), loc [..., 1], scale [..., 1]

    scale = max(std, rel_floor * mean|x|); an all-zero or empty context gets scale 1.
    The floor keeps normalised targets bounded when a context is nearly constant
    (common in intermittent demand and night-time solar), which RevIN does not do.
    """
    x = x.float()
    m = mask.to(torch.float32)
    x0 = torch.where(mask, x, torch.zeros_like(x))
    cnt = m.sum(-1, keepdim=True).clamp(min=1.0)
    loc = x0.sum(-1, keepdim=True) / cnt
    var = ((x0 - loc) * m).pow(2).sum(-1, keepdim=True) / cnt
    std = var.sqrt()
    absmean = x0.abs().sum(-1, keepdim=True) / cnt
    scale = torch.maximum(std, rel_floor * absmean)
    scale = torch.where(scale > eps, scale, torch.ones_like(scale))
    xn = torch.where(mask, (x0 - loc) / scale, torch.zeros_like(x))
    return xn, loc, scale


# ---------------------------------------------------------------------------
# EMA decomposition
# ---------------------------------------------------------------------------
def _ema_chunk(alpha: float) -> int:
    # keep (1 - alpha) ** chunk above ~1e-250 so the float64 closed form cannot underflow
    if alpha >= 1.0:
        return 16
    per_step = -math.log10(max(1.0 - alpha, 1e-300))
    return int(max(16, min(512, 250.0 / max(per_step, 1e-12))))


@torch.no_grad()
def masked_ema(x: torch.Tensor, mask: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Gap-aware exponential moving average along the last axis.

        e_t = e_{t-1} + a_t * (x_t - e_{t-1}),   a_t = alpha if observed else 0

    Before the first observation the trend equals the first observed value, so
    left padding is edge-filled; during gaps the trend is carried forward.
    With no missing values this is exactly the paper's Eq. (2) / layers/ema.py.

    The original implementation divides by (1 - alpha)^t, which underflows in
    float64 beyond roughly 2,000 steps at alpha = 0.3.  Here the closed form is
    applied in chunks with the state carried between them, so any length works.

    x, mask : [N, L]  ->  trend [N, L] float32
    """
    N, L = x.shape
    xd = torch.where(mask, x.double(), torch.zeros((), dtype=torch.float64, device=x.device))
    md = mask.to(torch.float64)
    # first observed value per row (0 if the row has none)
    has_obs = mask.any(-1)
    first_idx = torch.argmax(mask.to(torch.int8), dim=-1)
    first_val = xd.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)
    state = torch.where(has_obs, first_val, torch.zeros_like(first_val))  # e_{-1}

    a = alpha * md                      # [N, L]
    b = 1.0 - a                         # decay per step
    c = a * xd                          # input per step
    chunk = _ema_chunk(alpha)
    out = torch.empty_like(xd)
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        bp = torch.cumprod(b[:, s:e], dim=-1)                       # P_t
        acc = torch.cumsum(c[:, s:e] / bp, dim=-1)                  # sum c_s / P_s
        seg = bp * (state.unsqueeze(-1) + acc)                      # e_t
        out[:, s:e] = seg
        state = seg[:, -1]
    return out.to(torch.float32)


# ---------------------------------------------------------------------------
# Seasonal stream
# ---------------------------------------------------------------------------
def num_patches(context_len: int, patch_len: int, stride: int) -> int:
    """Same count as the paper: floor((L - p) / s) + 2 with end padding."""
    return (context_len - patch_len) // stride + 2


class PatchEmbed(nn.Module):
    """
    End-pad by `stride` (replicate, as in the paper), unfold into patches and embed.
    With use_mask the patch embedding sees [values || mask] so it can tell a
    missing value from a genuine zero.  BatchNorm -> LayerNorm: batch statistics
    mix unrelated series in pretraining and change between train and eval.
    """

    def __init__(self, patch_len: int, stride: int, d_model: int, use_mask: bool = True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.use_mask = use_mask
        self.proj = nn.Linear(patch_len * (2 if use_mask else 1), d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x, m: [N, L] float
        x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        m = F.pad(m.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        xp = x.unfold(-1, self.patch_len, self.stride)              # [N, P, p]
        mp = m.unfold(-1, self.patch_len, self.stride)              # [N, P, p]
        feats = torch.cat([xp, mp], dim=-1) if self.use_mask else xp
        h = self.norm(F.gelu(self.proj(feats)))                     # [N, P, d]
        valid = mp.sum(-1) > 0                                      # [N, P]
        return h * valid.unsqueeze(-1).to(h.dtype), valid


class SeasonalBlock(nn.Module):
    """
    One ModernTCN-style block: depthwise conv along the patch axis (kernel k_dw),
    then a pointwise ConvFFN, each pre-normed with a residual connection.
    The original stream ran these two steps once with post-BatchNorm and no
    residual; residuals are needed to stack several blocks.
    Fully unobserved patches are held at zero after every block.
    """

    def __init__(self, d_model: int, kernel: int, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        y = self.norm1(h).transpose(1, 2)                           # [N, d, P]
        y = F.gelu(self.dw(y)).transpose(1, 2)                      # [N, P, d]
        h = h + self.drop(y)
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h * valid.unsqueeze(-1).to(h.dtype)


class RecentPatchReadout(nn.Module):
    """
    Replaces the full flatten projection (Linear(N*d -> d), 49,216 of the
    116,173 ETT parameters) whose weights were tied to one lookback length.
    The most recent `recent` patches keep position-specific weights; all valid
    patches also enter through a masked mean, so older context adds no weights.
    """

    def __init__(self, n_patches_total: int, recent: int, d_model: int):
        super().__init__()
        self.recent = max(1, min(recent, n_patches_total))
        self.flat = nn.Linear(self.recent * d_model, d_model)
        self.pool = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        r = h[:, -self.recent:, :].flatten(1)
        v = valid.unsqueeze(-1).to(h.dtype)
        pooled = (h * v).sum(1) / v.sum(1).clamp(min=1.0)
        return self.flat(r) + self.pool(pooled)


class SeasonalStream(nn.Module):
    def __init__(self, context_len: int, d_model: int, patch_len: int, stride: int,
                 dw_kernel: int, n_blocks: int, ffn_mult: int, recent_patches: int,
                 dropout: float = 0.0, use_mask: bool = True):
        super().__init__()
        self.embed = PatchEmbed(patch_len, stride, d_model, use_mask=use_mask)
        self.blocks = nn.ModuleList(
            [SeasonalBlock(d_model, dw_kernel, ffn_mult, dropout) for _ in range(n_blocks)]
        )
        self.n_patches = num_patches(context_len, patch_len, stride)
        self.readout = RecentPatchReadout(self.n_patches, recent_patches, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h, valid = self.embed(x, m)
        for blk in self.blocks:
            h = blk(h, valid)
        return self.readout(self.drop(h), valid)


# ---------------------------------------------------------------------------
# Gating (identical to the original GatingBlock)
# ---------------------------------------------------------------------------
class GatingBlock(nn.Module):
    """output = x * sigmoid(W2 ReLU(W1 x))   (XLinear / PatchLinear Eq. 5)"""

    def __init__(self, d_in: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_in, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_in),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)
