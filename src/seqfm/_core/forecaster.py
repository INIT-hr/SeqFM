# SeqFM, Apache License 2.0 (see LICENSE). Copied from SeqFM's research code (seqfm/v2/forecaster.py) at v0.48.6; changes: built from a loaded model instead of a training checkpoint, calendar periods from freq.py.
"""SeqFM v0.2 forecaster: quantile forecasts of any horizon from a checkpoint, for the benchmark runner.

    f = SeqFM2Forecaster("RUNS/seqfm2_kron/best.pt", device="cuda")
    q, mean = f.forecast([series_a, series_b], horizon=48, freq="H")     # q [2, 9, 48] at levels 0.1 ... 0.9

Each context keeps its last `model.context` points (8,192; left-padded if shorter, NaN = missing); v0.4.2: a model
with a short_context reads a history of at most that many points at that length and a longer one at its context,
and `context` caps the history read (a 32,768-point model capped at 8,192 reads every history as its short batches
did, the long-history control).  The frequency
gives the candidates their calendar cycles (PatchLinear-FM's calendar_periods, as v1.3 is given them).  The point
forecast is the median; one pass forecasts 1,024 steps, longer horizons continue from the median.  Flipping and the
zero floor are the benchmark runner's (spec keys flip and clip_nonneg), as for every other model.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .calendar import origins
from .model import DECILES, ROLE_KNOWN, ROLE_PAD, ROLE_PAST, ROLE_TARGET


def decile_index(model) -> List[int]:
    lv = list(model.cfg.quantiles)
    return [min(range(len(lv)), key=lambda i: abs(lv[i] - d)) for d in DECILES]


def calendar_hints(freq: Optional[str], n: int) -> Optional[np.ndarray]:
    if not freq:
        return None
    from .freq import calendar_periods
    try:
        p1, p2 = calendar_periods(freq)
    except Exception:              # noqa: BLE001  (a frequency the table does not know: no calendar cycles)
        return None
    return np.tile(np.array([[int(p1), int(p2)]], dtype=np.int64), (n, 1))


OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed", "cuda_error_out_of_memory",
               "cudnn_status_not_enough_workspace")


def out_of_memory(exc: BaseException) -> bool:
    """v0.9.0: whether an exception means the GPU ran out of memory: torch's OutOfMemoryError, or a RuntimeError
    from CUDA or one of its libraries that says so."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in OOM_MARKERS)


def item_calendars(groups: Sequence[dict], freq: Optional[str]) -> Optional[np.ndarray]:
    """v0.9.0: each item's calendar at its forecast start [n_items, 3] from its "start" (a Period, Timestamp or
    datetime64, or a (kind, origin, step) row as calendar.after gives one); None when no item has a start."""
    from .calendar import calendar_of
    if not any(g.get("start") is not None for g in groups):
        return None
    out = np.zeros((len(groups), 3), dtype=np.int64)
    for i, g in enumerate(groups):
        st = g.get("start")
        if st is None:
            continue
        arr = np.asarray(st) if isinstance(st, (list, tuple, np.ndarray)) else None
        if arr is not None and arr.shape == (3,) and arr.dtype.kind in "iu":
            out[i] = arr.astype(np.int64)
        else:
            out[i] = calendar_of(st, freq)
    return out


def gate_summary(gates) -> Optional[dict]:
    """v0.35.1: the in-context check's gates (numbers, or tensors or arrays of them) -> {"targets": how many,
    "mean": their mean, "at_0": the share at 0 (the lone forecast kept), "at_1": the share at 1 (the covariates'
    forecast taken)}, or None without any."""
    vals = [np.atleast_1d(np.asarray(g, dtype=np.float64)).ravel() for g in gates]
    v = np.concatenate(vals) if vals else np.zeros(0)
    if not len(v):
        return None
    return {"targets": int(len(v)), "mean": float(v.mean()), "at_0": float((v <= 0.0).mean()),
            "at_1": float((v >= 1.0).mean())}


class SeqFM2Forecaster:
    def __init__(self, model, device: Optional[str] = None, batch_size: int = 256, bf16: bool = True,
                 backend: Optional[str] = None, candidates: bool = True, context: Optional[int] = None,
                 check=None, cov_context: Optional[str] = None, name: str = "SeqFM", step=None):
        """model: a loaded SeqFM2 (seqfm.hub.load_model); its weights are not changed."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        from types import SimpleNamespace
        self.model = model.to(self.device).eval()
        self.cfg = SimpleNamespace(model=model.cfg)
        ck = {"step": step}
        checkpoint = name
        m = self.cfg.model
        if context is not None:
            context = int(context)
            if context % m.patch or not m.block * m.patch <= context <= m.context:
                raise ValueError(f"context {context}: a multiple of {m.patch} from {m.block * m.patch} to {m.context}")
        self.context = int(context) if context else int(m.context)       # the history read (v0.4.2: a cap)
        # v0.35.0, the in-context check (seqfm/v2/model.py's CHECK): True for its fixed settings, or a dict of them
        from .model import CHECK
        self.check = (dict(CHECK, **check) if isinstance(check, dict) else dict(CHECK)) if check else None
        self.gates: List[float] = []                    # every gate the check set (one per target read with covariates)
        # v0.36.0: the length groups with known covariates are read at ("short" or "full"; None: the model's own)
        if cov_context is not None and cov_context not in ("short", "full"):
            raise ValueError(f"cov_context must be short or full, not {cov_context!r}")
        self.cov_context = cov_context
        if not candidates:                     # v0.2.1 ablation: forecast without v1.3's candidates
            self.model.cfg.candidates = False
        self.backend = self.model.set_kron_backend(backend or self.cfg.model.kron_backend)
        self.checkpoint = checkpoint
        self.step = ck.get("step")
        self.batch_size = int(batch_size)
        self.bf16 = bool(bf16) and self.device.type == "cuda"
        self.levels = list(DECILES)
        self.ix = decile_index(self.model)

    @property
    def calendar(self) -> bool:
        """v0.8.0: whether the model reads calendars (model.calendar): give `forecast` the forecast starts."""
        return bool(getattr(self.cfg.model, "calendar", False))

    @torch.no_grad()
    def forecast(self, contexts: Sequence[np.ndarray], horizon: int, freq: Optional[str] = None,
                 seed: Optional[int] = None, hints: Optional[np.ndarray] = None,
                 starts: Optional[Sequence] = None) -> Tuple[np.ndarray, np.ndarray]:
        """starts (v0.8.0): each row's forecast start, the time of its first forecast point (a pandas Period or
        Timestamp, datetime64; None where unknown), read with the frequency by a model with model.calendar."""
        L = self.context
        if hints is None:
            hints = calendar_hints(freq, len(contexts))
        cal = origins(starts, freq, len(contexts)) if (self.calendar and starts is not None) else None
        qs: List[np.ndarray] = []
        s = 0
        while s < len(contexts):
            chunk = contexts[s: s + self.batch_size]
            arr = np.full((len(chunk), L), np.nan, dtype=np.float32)
            for i, c in enumerate(chunk):
                c = np.asarray(c, dtype=np.float64).ravel()[-L:]
                if len(c):
                    arr[i, L - len(c):] = c
            ctx = torch.from_numpy(arr).to(self.device)
            h = torch.from_numpy(hints[s: s + len(chunk)]).to(self.device) if hints is not None else None
            c = torch.from_numpy(cal[s: s + len(chunk)]).to(self.device) if cal is not None else None
            q = self._guarded(lambda: self.model.forecast(ctx, int(horizon), h, c)[:, self.ix], len(chunk))
            ctx = h = c = None
            if q is None:                               # out of GPU memory: the same rows again, in half the batch
                continue
            q = q.cpu().numpy().astype(np.float64)
            empty = ~np.isfinite(arr).any(-1)           # nothing observed: zeros, as the other forecasters
            q[empty] = 0.0
            qs.append(q)
            s += len(chunk)
        q = np.concatenate(qs, 0)
        return q, q[:, 4].copy()

    def _guarded(self, run, rows: int):
        """v0.7.0: run one batch; out of GPU memory (benchmark workers share one GPU, each with its share of the
        memory), halve the batch for this and every later call and return None so the caller tries again.  A
        batch of one row that does not fit raises.  v0.9.0: any error that is out of memory counts (`out_of_memory`:
        the allocator's, and a CUDA library's failed allocation, which arrive as RuntimeError)."""
        oom = False
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16):
                return run()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not out_of_memory(exc) or rows <= 1 or self.batch_size <= 1:
                raise
            oom = True
        if oom:                                         # outside the handler, so the failed batch's memory is free
            self.batch_size = max(1, min(self.batch_size, rows) // 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"SeqFM2Forecaster: out of GPU memory at {rows} rows; batches of {self.batch_size} from now on",
                  flush=True)
        return None

    @torch.no_grad()
    def forecast_groups(self, groups: Sequence[dict], horizon: int, freq: Optional[str] = None,
                        seed: Optional[int] = None, max_rows: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        """v0.5.0: forecasts for items with covariates or several targets (a checkpoint with model.group_attention).
        groups: one dict per item, {"targets": [1-d arrays], "past": [1-d arrays], "known": [(history, future)]};
        every history of an item ends at the forecast origin (they may start at different times), and a known
        covariate's future holds the values after it (NaN where unknown; at least `horizon` long to be read whole).
        -> quantiles [n, 9, horizon] and medians [n, horizon] for every target, items in order and targets in order
        within each.  An item with more series than max_rows is split: its covariates (known ones first, then past
        ones) take at most max_rows - 1 rows, and its targets fill the rest in chunks, each chunk a group of its own
        with the same covariates (a model trained on groups of 8 reads groups of at most 8).  A group is read at one
        length: the model's context if any of its targets' histories is longer than short_context, else
        short_context (so a short target in a group with a long one is read as the long one is).  v0.29.0: an item's
        "start" (its forecast start) gives every row of it its calendar (model.calendar), as `_forecast_items`."""
        m, mc = self.model, self.cfg.model
        if getattr(mc, "innovations", False):           # v0.9.0: rows read alone, their errors across the item
            return self._forecast_items(groups, horizon, freq, max_rows)
        if not (mc.group_attention or getattr(mc, "covariate_head", False) or getattr(mc, "covariate_input", False)):
            raise ValueError(f"{self.checkpoint}: not a model that reads items (group attention, "
                             "model.group_attention, the innovation channel, model.innovations, the covariate "
                             "head, model.covariate_head, or covariate inputs, model.covariate_input)")
        L, H = self.context, int(horizon)
        cal_items = item_calendars(groups, freq) if self.calendar else None        # v0.29.0
        blocks, n_out = [], 0
        for gi, g in enumerate(groups):
            tg = list(g.get("targets", []))
            covs = [(np.asarray(h), ROLE_KNOWN, np.asarray(f)) for h, f in g.get("known", [])] + \
                   [(np.asarray(h), ROLE_PAST, None) for h in g.get("past", [])]
            covs = covs[: max(0, max_rows - 1)]
            per = max(1, max_rows - len(covs))
            for a in range(0, len(tg), per):
                chunk = tg[a: a + per]
                blocks.append(([(np.asarray(x), ROLE_TARGET, None) for x in chunk] + covs,
                               list(range(n_out + a, n_out + a + len(chunk))), gi))
            n_out += len(tg)
        q_out = np.zeros((n_out, len(self.levels), H))
        if not blocks:
            return q_out, q_out[:, 4].copy()
        V = max(len(rows) for rows, _, _ in blocks)
        hint = calendar_hints(freq, 1)
        s = 0
        while s < len(blocks):
            per_batch = max(1, self.batch_size // V)
            part = blocks[s: s + per_batch]
            B = len(part) * V
            ctx = np.full((B, L), np.nan, dtype=np.float32)
            fut = np.full((B, H), np.nan, dtype=np.float32)
            roles = np.full(B, ROLE_PAD, dtype=np.int64)
            cal = np.zeros((B, 3), dtype=np.int64) if cal_items is not None else None
            for b, (rows, _, gi) in enumerate(part):
                if cal is not None:
                    cal[b * V: b * V + len(rows)] = cal_items[gi]
                for k, (x, role, f) in enumerate(rows):
                    x = x.astype(np.float64).ravel()[-L:]
                    i = b * V + k
                    if len(x):
                        ctx[i, L - len(x):] = x
                    roles[i] = role
                    if f is not None:
                        f = f.astype(np.float64).ravel()[:H]
                        fut[i, : len(f)] = f
            dev = self.device
            hints = torch.from_numpy(np.tile(hint, (B, 1))).to(dev) if hint is not None else None
            c = torch.from_numpy(cal).to(dev) if cal is not None else None
            q = self._guarded(lambda: m.forecast_groups(torch.from_numpy(ctx).to(dev), torch.from_numpy(roles).to(dev),
                                                        V, H, torch.from_numpy(fut).to(dev), hints, c,
                                                        check=self.check, cov_context=self.cov_context)[:, self.ix],
                              B if len(part) > 1 else 1)
            if self.check and q is not None:
                self.gates.extend(float(v) for g in getattr(m, "last_gates", []) for v in g.tolist())
            hints = c = None
            if q is None:                               # out of GPU memory: the same items again, in fewer groups
                continue
            q = q.cpu().numpy().astype(np.float64)
            for b, (rows, idx, _) in enumerate(part):
                got = q[b * V: b * V + len(idx)]
                empty = ~np.isfinite(ctx[b * V: b * V + len(idx)]).any(-1)
                got[empty] = 0.0
                q_out[idx] = got
            s += len(part)
        return q_out, q_out[:, 4].copy()

    @torch.no_grad()
    def _forecast_items(self, groups: Sequence[dict], horizon: int, freq: Optional[str],
                        max_rows: int) -> Tuple[np.ndarray, np.ndarray]:
        """v0.9.0, `forecast_groups` for a model with the innovation channel: every series of an item is read by
        the backbone on its own and the channel reads the errors of all of them; the targets are forecast.  The
        covariates' histories are read (a known covariate's future is not: the channel reads errors up to the
        origin).  An item with more series than max_rows is split as `forecast_groups` splits it (its covariates,
        known ones first, take at most max_rows - 1 rows and its targets fill the rest in chunks, each a group of
        its own with the same covariates).  An item's "start" (its forecast start) gives every row of it its
        calendar (model.calendar)."""
        m = self.model
        L, H = self.context, int(horizon)
        cal_items = item_calendars(groups, freq) if self.calendar else None
        blocks, n_out = [], 0
        for gi, g in enumerate(groups):
            tg = list(g.get("targets", []))
            covs = [np.asarray(h) for h, _ in g.get("known", [])] + [np.asarray(h) for h in g.get("past", [])]
            covs = covs[: max(0, max_rows - 1)]
            per = max(1, max_rows - len(covs))
            for a in range(0, len(tg), per):
                chunk = tg[a: a + per]
                rows = [(np.asarray(x), ROLE_TARGET) for x in chunk] + [(c, ROLE_PAST) for c in covs]
                blocks.append((rows, list(range(n_out + a, n_out + a + len(chunk))), gi))
            n_out += len(tg)
        q_out = np.zeros((n_out, len(self.levels), H))
        if not blocks:
            return q_out, q_out[:, 4].copy()
        V = max(len(rows) for rows, _, _ in blocks)
        hint = calendar_hints(freq, 1)
        s = 0
        while s < len(blocks):
            per_batch = max(1, self.batch_size // V)
            part = blocks[s: s + per_batch]
            B = len(part) * V
            ctx = np.full((B, L), np.nan, dtype=np.float32)
            roles = np.full(B, ROLE_PAD, dtype=np.int64)
            cal = np.zeros((B, 3), dtype=np.int64) if cal_items is not None else None
            for b, (rows, _, gi) in enumerate(part):
                for k, (x, role) in enumerate(rows):
                    x = x.astype(np.float64).ravel()[-L:]
                    i = b * V + k
                    if len(x):
                        ctx[i, L - len(x):] = x
                    roles[i] = role
                if cal is not None:
                    cal[b * V: b * V + len(rows)] = cal_items[gi]
            dev = self.device
            hints = torch.from_numpy(np.tile(hint, (B, 1))).to(dev) if hint is not None else None
            c = torch.from_numpy(cal).to(dev) if cal is not None else None
            q = self._guarded(lambda: m.forecast_items(torch.from_numpy(ctx).to(dev), torch.from_numpy(roles).to(dev),
                                                       V, H, hints, c)[:, self.ix],
                              B if len(part) > 1 else 1)
            hints = c = None
            if q is None:                               # out of GPU memory: the same items again, in fewer groups
                continue
            q = q.cpu().numpy().astype(np.float64)
            for b, (rows, idx, _) in enumerate(part):
                got = q[b * V: b * V + len(idx)]
                empty = ~np.isfinite(ctx[b * V: b * V + len(idx)]).any(-1)
                got[empty] = 0.0
                q_out[idx] = got
            s += len(part)
        return q_out, q_out[:, 4].copy()
