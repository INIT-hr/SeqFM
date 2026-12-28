"""SeqFM's forecasting pipeline: quantile forecasts of any horizon, as the benchmark runs read the model.

    from seqfm import SeqFMPipeline
    pipe = SeqFMPipeline.from_pretrained("init-grupa/SeqFM-25M")
    fc = pipe.predict([series_a, series_b], prediction_length=48, freq="h",
                      forecast_start=[pd.Timestamp("2026-01-08 00:00"), pd.Timestamp("2026-03-01 12:00")])
    fc.quantiles        # [2, 9, 48] at the levels 0.1, ..., 0.9;  fc.median [2, 48]

How a series is read (the published benchmark settings, every one a default here):
  - its last 32,768 points (NaN marks a missing value; a shorter history is padded on the left);
  - averaged with the mirrored forecast of the negated series ("flip"): q_tau(x) = -q_{1-tau}(-x);
  - floored at zero when its history has no negative value ("clip": a missing value is not negative);
  - the frequency gives the model its calendar cycles; the forecast start (the time of the first forecast point)
    gives it the calendar of every point (time of day, day of the week, of the year, of the month).  Without them
    a series is read as undated.
  - with known-future covariates (`predict_with_covariates`), each target is read in a group with its own
    covariates (at most 7), and an in-context check moves its forecast towards the covariate-informed one only as
    far as the covariates improved the model's own next-patch forecasts over the history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ._core.calendar import after
from ._core.forecaster import SeqFM2Forecaster
from ._core.model import DECILES

LEVELS = [round(x, 1) for x in DECILES]
DEFAULT_REPO = "init-grupa/SeqFM-25M"


@dataclass
class Forecast:
    """quantiles [n, 9, H] at `quantile_levels`; mean [n, H] (the median: SeqFM forecasts quantiles)."""
    quantiles: np.ndarray
    mean: np.ndarray
    quantile_levels: List[float]

    @property
    def median(self) -> np.ndarray:
        return self.quantiles[:, self.quantile_levels.index(0.5)]


# --------------------------------------------------------------------------- post-processing (the benchmarks')
def nonneg_rows(contexts) -> np.ndarray:
    """[N] bool: the series whose context has no negative value (missing values count as non-negative)."""
    return np.array([bool(np.all(np.nan_to_num(np.asarray(c, dtype=np.float64), nan=1.0) >= 0)) for c in contexts],
                    dtype=bool)


def flip_average(q, mean, q_neg, mean_neg):
    """The forecast averaged with the mirrored forecast of the negated series: q_tau(x) = -q_{1-tau}(-x)."""
    if not np.allclose(np.asarray(LEVELS) + np.asarray(LEVELS)[::-1], 1.0):
        raise ValueError("flip needs symmetric quantile levels")
    return 0.5 * (q - q_neg[:, ::-1]), 0.5 * (mean - mean_neg)


def clip_nonneg(contexts, q, mean):
    ok = nonneg_rows(contexts)
    return np.where(ok[:, None, None], np.maximum(q, 0.0), q), np.where(ok[:, None], np.maximum(mean, 0.0), mean)


def validate_forecasts(q, mean, n: int, horizon: int) -> None:
    if q.shape != (n, 9, horizon) or mean.shape != (n, horizon):
        raise ValueError(f"Wrong prediction shapes {q.shape}, {mean.shape}; expected {(n, 9, horizon)}")
    if not np.isfinite(q).all() or not np.isfinite(mean).all():
        raise FloatingPointError("Non-finite forecast")
    if np.any(np.diff(q, axis=1) < -1e-8 * np.maximum(1, np.abs(q[:, :-1]))):
        raise ValueError("Crossed quantiles")


def _known_only_groups(groups):
    """Every target of every item in a group of its own with its item's known-future covariates."""
    out = []
    for g in groups:
        for t in g["targets"]:
            out.append(dict(g, targets=[t], past=[]))
    return out


def _negate_groups(groups):
    """Every series of every item negated (targets and covariates alike: a relation between them keeps its sign)."""
    neg = lambda x: -np.asarray(x, dtype=np.float32)  # noqa: E731
    out = []
    for g in groups:
        out.append(dict(g, targets=[neg(t) for t in g["targets"]], past=[neg(p) for p in g.get("past", [])],
                        known=[(neg(h), neg(f)) for h, f in g.get("known", [])]))
    return out


def _groups_targets(groups):
    return [t for g in groups for t in g["targets"]]


# --------------------------------------------------------------------------- the pipeline
class SeqFMPipeline:
    def __init__(self, model, config: Optional[Dict[str, Any]] = None, device: Optional[str] = None,
                 batch_size: int = 512, chunk: int = 4096, bf16: bool = True, flip: Optional[bool] = None,
                 clip_nonneg: Optional[bool] = None):
        """model: a loaded SeqFM2 (`seqfm.hub.load_model`); config: its config.json.  batch_size: series per model
        call (halved for the rest of the session if the GPU runs out of memory); chunk: series per forecast pass
        (a multiple of batch_size); bf16: bfloat16 autocast on CUDA (the published runs used it)."""
        config = dict(config or {})
        inf = dict(config.get("inference") or {})
        self.config = config
        self.flip = bool(inf.get("flip", True) if flip is None else flip)
        self.clip = bool(inf.get("clip_nonneg", True) if clip_nonneg is None else clip_nonneg)
        self.group_rows = int(inf.get("group_rows", 8))
        self.chunk = int(chunk)
        self.forecaster = SeqFM2Forecaster(model, device=device, batch_size=int(batch_size), bf16=bf16,
                                           candidates=bool(inf.get("candidates", True)), context=inf.get("context"),
                                           check=inf.get("cov_check", True), cov_context=inf.get("cov_context"),
                                           name=str(config.get("name", "SeqFM")), step=config.get("step"))
        self.context = int(self.forecaster.context)
        self.quantile_levels = list(LEVELS)

    @classmethod
    def from_pretrained(cls, repo_or_path: str = DEFAULT_REPO, device: Optional[str] = None,
                        revision: Optional[str] = None, token: Optional[str] = None, **kwargs) -> "SeqFMPipeline":
        from .hub import load_model
        model, config = load_model(repo_or_path, device=device, revision=revision, token=token)
        return cls(model, config, device=device, **kwargs)

    @property
    def device(self) -> torch.device:
        return self.forecaster.device

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _starts(n: int, freq: Optional[str], forecast_start, last_timestamp):
        if forecast_start is not None and last_timestamp is not None:
            raise ValueError("give forecast_start or last_timestamp, not both")
        if last_timestamp is not None:
            if len(last_timestamp) != n:
                raise ValueError(f"{len(last_timestamp)} last timestamps for {n} series")
            return after(list(last_timestamp), freq)
        if forecast_start is not None:
            if isinstance(forecast_start, np.ndarray) and forecast_start.ndim == 2:
                starts = forecast_start
            else:
                starts = list(forecast_start)
            if len(starts) != n:
                raise ValueError(f"{len(starts)} forecast starts for {n} series")
            return starts
        return None

    def _contexts(self, context) -> List[np.ndarray]:
        out = []
        for c in context:
            a = np.asarray(c)
            if a.ndim != 1:
                raise ValueError("each series is a 1-d array (forecast multivariate series variate by variate)")
            a = a[-self.context:].astype(np.float32)
            if np.isinf(a).any():
                raise ValueError("infinite values are not valid; mark missing values with NaN")
            out.append(a)
        return out

    # ------------------------------------------------------------------ target-only
    def _raw(self, contexts, horizon: int, freq, starts):
        """The model's forecasts of the series as they are, in passes of `chunk` series."""
        qs, means = [], []
        cal = self.forecaster.calendar and starts is not None
        for s in range(0, len(contexts), self.chunk):
            batch = contexts[s:s + self.chunk]
            if cal:
                q, mean = self.forecaster.forecast(batch, horizon, freq=freq, seed=s, starts=starts[s:s + self.chunk])
            else:
                q, mean = self.forecaster.forecast(batch, horizon, freq=freq, seed=s)
            validate_forecasts(q, mean, len(batch), horizon)
            qs.append(q)
            means.append(mean)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return np.concatenate(qs), np.concatenate(means)

    def _post(self, contexts, raw, neg, horizon: int):
        q, mean = raw
        if self.flip:
            q, mean = flip_average(q, mean, *neg)
        if self.clip:
            q, mean = clip_nonneg(contexts, q, mean)
        validate_forecasts(q, mean, len(contexts), horizon)
        return q, mean

    def predict_arrays(self, contexts: List[np.ndarray], prediction_length: int, freq: Optional[str] = None,
                       starts=None):
        """contexts as the benchmarks hand them (float32, at most `context` points each) -> (q [n, 9, H], mean)."""
        H = int(prediction_length)
        if H < 1:
            raise ValueError("prediction_length must be positive")
        if not len(contexts):
            return np.zeros((0, 9, H)), np.zeros((0, H))
        raw = self._raw(contexts, H, freq, starts)
        neg = self._raw([-np.asarray(c, dtype=np.float32) for c in contexts], H, freq, starts) if self.flip else None
        return self._post(contexts, raw, neg, H)

    @torch.no_grad()
    def predict(self, context: Sequence, prediction_length: int, freq: Optional[str] = None,
                forecast_start=None, last_timestamp=None) -> Forecast:
        """context: a list of 1-d series (NaN = missing).  freq: a pandas frequency ("h", "15min", "D", "W", "MS",
        ...).  forecast_start: the time of each series' first forecast point (pandas Timestamp or Period,
        numpy datetime64), or last_timestamp: the time of each series' last observed point."""
        contexts = self._contexts(context)
        starts = self._starts(len(contexts), freq, forecast_start, last_timestamp)
        q, mean = self.predict_arrays(contexts, prediction_length, freq, starts)
        return Forecast(q, mean, list(self.quantile_levels))

    # ------------------------------------------------------------------ with known-future covariates
    def predict_groups_arrays(self, groups: List[dict], prediction_length: int, freq: Optional[str] = None):
        """groups as the benchmarks hand them: one dict per item, {"targets": [1-d float32 arrays], "known":
        [(history, future)], "start": the item's forecast start (optional)} -> (q, mean) of every target, in order.
        Each target is read with its item's known covariates alone."""
        H = int(prediction_length)
        contexts = _groups_targets(groups)
        if not contexts:
            return np.zeros((0, 9, H)), np.zeros((0, H))

        def raw(gs):
            gs = _known_only_groups(gs)
            q, mean = self.forecaster.forecast_groups(gs, H, freq=freq, seed=0, max_rows=self.group_rows)
            validate_forecasts(q, mean, len(_groups_targets(gs)), H)
            return q, mean
        plain = raw(groups)
        neg = raw(_negate_groups(groups)) if self.flip else None
        return self._post(contexts, plain, neg, H)

    @torch.no_grad()
    def predict_with_covariates(self, context: Sequence, known_covariates: Sequence[Sequence],
                                prediction_length: int, freq: Optional[str] = None, forecast_start=None,
                                last_timestamp=None) -> Forecast:
        """context: a list of 1-d target series; known_covariates: per series, a list of numeric (history, future)
        rows, each history aligned with the end of its series' history and each future at least
        prediction_length long (NaN where unknown).  `seqfm.encode_covariate` turns a categorical column into such
        rows.  The other arguments as `predict`."""
        if len(known_covariates) != len(context):
            raise ValueError("one list of known covariates per series")
        starts = self._starts(len(context), freq, forecast_start, last_timestamp)
        groups = []
        for i, (t, known) in enumerate(zip(context, known_covariates)):
            g = dict(targets=[np.asarray(t, dtype=np.float32).ravel()], past=[],
                     known=[(np.asarray(h, dtype=np.float64).ravel(), np.asarray(f, dtype=np.float64).ravel())
                            for h, f in known])
            if starts is not None:
                g["start"] = starts[i]
            groups.append(g)
        q, mean = self.predict_groups_arrays(groups, prediction_length, freq)
        return Forecast(q, mean, list(self.quantile_levels))
