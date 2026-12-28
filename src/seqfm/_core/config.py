# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/config.py) at v0.48.6; changes: ModelConfig alone, with dict conversions.
"""The model configuration of SeqFM (ModelConfig, as the research code defines it)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List

MIXERS = ("kronlstm", "attention")
KRON_BACKENDS = ("auto", "torch", "fla")
CAND_SPANS = ("one", "all")
SPREAD_MODES = ("none", "value", "token")      # v0.11.0, train.spread
TRAINABLE = ("all", "groups", "covariate_head")                   # v0.29.0, train.trainable
# Timestral's 21 levels: 0.01, 0.05, 0.1 to 0.9 in steps of 0.05, 0.95, 0.99 (every decile is one of them)
QUANTILES_21 = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]


@dataclass
class ModelConfig:
    mixer: str = "kronlstm"             # kronlstm | attention: the token mixer of every block
    kron_backend: str = "auto"          # auto: NX-AI/KronLSTM's Triton kernels when importable on CUDA, else torch
    patch: int = 32                     # points per token
    context: int = 8192                 # history points read (256 tokens)
    # v0.4.2, the long-history stage: a history of at most short_context points is read at short_context (the
    # length the short batches train at), a longer one at context (the long batches'); 0 = every history at context
    short_context: int = 0
    block: int = 32                     # patches forecast per pass: 31 forecast tokens after the context
    # v0.4.3: how forecast tokens train.  spans: masked spans of the context (v0.2-v0.4.2); dhf: Timestral's
    # Decoupled Horizon Forecasting, a decoder stream beside the unmasked context, every patch a target, the
    # advancing frame (attention only; see seqfm/v2/model.py)
    objective: str = "spans"
    quantiles: List[float] = field(default_factory=lambda: list(QUANTILES_21))
    width_factor: float = 2.0           # Timestral's monotone head: increments of width_factor x level gap x softplus
    d_model: int = 192
    n_layers: int = 8
    n_heads: int = 3                    # head dimension 64
    head_dim: int = 0                   # 0 = d_model / n_heads
    ffn_hidden: int = 512               # SwiGLU width
    conv_size: int = 4                  # KronLSTM's short causal convolution on q, k, v
    chunk: int = 64                     # KronLSTM chunk (the Triton kernels' is fixed at 64)
    allow_neg_eigval: bool = False
    rope_base: float = 10000.0          # attention: rotary positions on rope_fraction of each head's dimensions
    rope_fraction: float = 0.5
    scale_rel_floor: float = 1e-4       # the causal scale is at least this share of the mean |x| observed so far
    scale_abs_floor: float = 1e-8
    candidates: bool = True             # v1.3's closed-form candidates as inputs to the forecast tokens
    cand_context: int = 8192            # points before the forecast origin the candidates read
    cand_hidden: int = 256
    cand_beta: float = 4.0              # the candidate ensemble's backtest prior, exp(-beta x relative log error)
    extreme_sigmas: float = 1e4         # forecasts capped at the context's range plus this many scales
    # v0.5.0: attention across the series of a group at each time step, after every block's time mixer (targets
    # read the other rows, covariates only covariates; a role embedding of target / past-only / known-future
    # covariate).  Both start at zero, so a checkpoint without them loads and forecasts unchanged.
    group_attention: bool = False
    # v0.40.0: every series passes through the group layers, a lone one as a group of one, and every row may also read
    # itself (Chronos-2's group attention, where a group may be a single series).  Without it a row never reads itself,
    # so a lone series gets exactly nothing from the layers (v0.5.0 - v0.35.0).  Needs group_attention.
    group_self: bool = False
    # v0.8.0: calendar inputs (seqfm/v2/calendar.py): each token gets a zero-initialised, bias-free linear map of the
    # calendar features of its own patch's points and of the patch it forecasts (time of day, day of the week, day of
    # the year, day of the month, days in the month) and the calendar's kind.  A row without a calendar gets zeros,
    # so a checkpoint without it loads and forecasts unchanged.  The spans objective, univariate rows only.
    calendar: bool = False
    # v0.9.0: the innovation channel (seqfm/v2/innovations.py).  Every context token forecasts its next patch; the
    # errors of those forecasts over the context (each series' innovations, in units of its forecast's spread) are
    # read by a small causal mixer, across the series of an item when the batch holds items, and shift and widen
    # each forecast in units of its own spread.  The correction starts at zero, so a checkpoint without the channel
    # loads and forecasts unchanged.  The spans objective, no group attention.
    innovations: bool = False
    innov_dim: int = 96                 # the mixer's width
    innov_layers: int = 2
    innov_heads: int = 2
    innov_window: int = 64              # patches of innovations each mixer token reads (its own and those before)
    innov_ffn: int = 256                # the mixer's SwiGLU width
    innov_min_obs: int = 8              # a forecast's error counts once its frame holds this many observations
    # v0.10.0: the recent-values input (model.recent_inputs).  Every token also reads the last recent_points points
    # before its forecast starts (its own patch and the ones before it; a forecast token, its origin's) at full
    # resolution: each as its offset from the last observed of them in units of the frame's spread (asinh), that
    # value's level in the frame (asinh), and their observed flags.  A small map with the token's offset embedding
    # adds them to the token's input; its output starts at zero, so a checkpoint without it loads and forecasts
    # unchanged.  The spans objective, every row read alone (no group attention, innovation channel or item batches).
    recent: bool = False
    recent_points: int = 64             # a multiple of the patch: two patches
    recent_hidden: int = 256            # the map's hidden width
    # v0.12.0, the parity backbone (seqfm/v2/model.py, ParityLinear and below): every hidden vector is half sign-
    # invariant channels and half sign-flipping ones that never mix, so the negated series gets exactly the mirrored
    # forecast (q_tau(-x) = -q_(1-tau)(x)) by construction; no flip augmentation or flipped second pass is needed.
    # The attention backbone with the spans objective, rows read alone; the quantile levels must be symmetric.
    parity: bool = False
    # v0.33.0, the covariate head (seqfm/v2/covhead.py): an item's known-future covariates read after the backbone,
    # which reads the target alone.  Per covariate, a small causal transformer over time reads the covariate's patch
    # and the next one, the target's visible patch and the backbone's state; the covariates' states are summed and a
    # residual map turns the sum into a correction of the backbone's state, starting at zero (a checkpoint without the
    # head loads and forecasts unchanged; a series without covariates never reaches it).  The spans objective, item
    # batches of one target and known covariates (train.multi_data.roles known), no group attention.
    covariate_head: bool = False
    cov_dim: int = 128                  # the head's width (v0.34.0: a covariate slot's width)
    cov_layers: int = 2
    cov_heads: int = 4
    cov_ffn: int = 256
    # v0.34.0, option 3 (seqfm/v2/covinput.py): known-future covariates in each target's input tokens.  Each known
    # covariate fills a slot of its own (at most cov_slots): at every token its patch and the next one, normalised over
    # its known values, are embedded and the slots projected into the target's token before the backbone, which reads
    # them with the series' history; empty slots and a series without covariates add nothing.  Trained with the whole
    # model on item batches (train.multi_data.roles known, train.multi_targets 1) mixed with the usual ones; a group
    # with known covariates is forecast at short_context (the length its items train at).
    covariate_input: bool = False
    cov_slots: int = 7
    # v0.36.0: the length a group with known covariates is read at (model.covariate_input): "short", short_context, as
    # v0.34.0's item batches trained; "full", by its targets' histories, as `forecast` reads a series (the item batches
    # also long: train.multi_long_share)
    covariate_context: str = "short"

    @property
    def n_tokens(self) -> int:          # context tokens
        return self.context // self.patch

    @property
    def block_points(self) -> int:
        return self.block * self.patch

    @property
    def mid(self) -> int:
        return min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - 0.5))


def model_config_from_dict(d: Dict[str, Any]) -> ModelConfig:
    """A ModelConfig from a dict of its fields (config.json's "model"); an unknown field is an error."""
    d = dict(d or {})
    names = {f.name for f in dataclasses.fields(ModelConfig)}
    bad = set(d) - names
    if bad:
        raise ValueError(f"unknown ModelConfig fields {sorted(bad)}")
    return ModelConfig(**d)


def model_config_to_dict(cfg: ModelConfig) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)
