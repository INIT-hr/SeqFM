# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/kron.py) at v0.48.6; changes: RMSNorm alone.
"""RMSNorm, as SeqFM's research code defines it (seqfm/kron.py)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)
