# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/covinput.py) at v0.48.6; changes: none.
"""
SeqFM v0.34.0: known-future covariates in each target's input tokens (model.covariate_input; option 3).

v0.33.0's covariate head read them after a frozen backbone: on fev-bench's tasks with known covariates it gained much
where they resembled its training items (electricity prices from load and renewable forecasts) and lost much where
they did not, a tie overall.  Here the backbone itself reads them, and the whole model trains with them from the start:

  slots       each known covariate of a target fills a slot of its own (at most model.cov_slots).  At every token the
              slot holds the covariate's patch and the next one (its values over the patch the token forecasts: a
              known future), normalised over its own known values (covhead.covariate_inputs), and their observed
              flags.  One map embeds every slot (with a slot's own learned offset), and the slots, each kept apart,
              are projected together into the target's token before the backbone: the model can tell a load forecast
              from a wind forecast, and its attention over the series' history can learn what each did to this series
              before.  In training the covariates' order is shuffled (multi_data.shuffle_covariates), so a slot's place
              means nothing.
  nothing     an empty slot adds nothing (the projection has no bias), so a series without covariates is read as the
              model reads any series.

No attention between series: the backbone stays a model of one series whose tokens carry what is known about its
future.  A group with known covariates is forecast at model.short_context, the length its items train at.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .model import ResidualMLP


def slot_ranks(gidx: torch.Tensor) -> torch.Tensor:
    """gidx [M] each covariate's target (covariates listed in their order) -> [M] each one's place among its
    target's covariates (0, 1, ...), in that order."""
    M = gidx.shape[0]
    if M == 0:
        return gidx.new_zeros(0)
    g = gidx.long()
    order = torch.sort(g, stable=True).indices
    gs = g[order]
    pos = torch.arange(M, device=g.device)
    start = torch.ones(M, dtype=torch.bool, device=g.device)
    start[1:] = gs[1:] != gs[:-1]
    first = torch.cummax(torch.where(start, pos, torch.zeros_like(pos)), 0).values
    out = torch.empty_like(g)
    out[order] = pos - first
    return out


class CovariateInput(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        P, d, dh, K = cfg.patch, cfg.d_model, cfg.cov_dim, cfg.cov_slots
        self.slots, self.dh = int(K), int(dh)
        self.enc = ResidualMLP(4 * P, 2 * dh, dh)                 # one map for every slot
        self.slot_emb = nn.Parameter(torch.zeros(K, dh))          # a slot's own offset (its place carries no meaning)
        self.proj = nn.Linear(K * dh, d, bias=False)              # the slots, kept apart, into the token

    def reset_parameters(self, zero: bool = False) -> None:
        """The slots' offsets small and random (so the slots start apart); zero=True: the projection at zero too (a
        model continuing a checkpoint without covariate inputs then forecasts as it did)."""
        nn.init.normal_(self.slot_emb, std=0.02)
        if zero:
            nn.init.zeros_(self.proj.weight)

    def forward(self, cov: torch.Tensor, gidx: torch.Tensor, slot: torch.Tensor, G: int) -> torch.Tensor:
        """cov [M, N, 4 P] (`covhead.covariate_inputs`), gidx [M] each covariate's target (a row of G), slot [M] its
        slot (`slot_ranks`; at most cov_slots - 1, larger ones dropped) -> [G, N, d] added to the targets' tokens,
        exactly zero for a target without covariates."""
        M, N, _ = cov.shape
        d = self.proj.out_features
        keep = slot < self.slots
        if M == 0 or not bool(keep.any()):
            return cov.new_zeros(G, N, d, dtype=torch.float32)
        cov, gidx, slot = cov[keep], gidx[keep].long(), slot[keep].long()
        e = self.enc(cov.float()) + self.slot_emb[slot].unsqueeze(1)          # [M, N, dh]
        z = e.new_zeros(G, N, self.slots, self.dh)
        z[gidx, :, slot] = e
        return self.proj(z.reshape(G, N, self.slots * self.dh)).float()


def slot_inputs(full: torch.Tensor, gidx: torch.Tensor, patch: int, n_tokens: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """full [M, T] known covariates' values over a window (NaN = missing), gidx [M] their targets in order -> (the
    slots' features [M, n_tokens, 4 patch], each covariate's slot [M])."""
    from .covhead import covariate_inputs
    return covariate_inputs(full, torch.isfinite(full), patch, n_tokens), slot_ranks(gidx)
