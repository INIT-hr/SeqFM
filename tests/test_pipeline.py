"""SeqFM's pipeline on a small random model (CPU, no download)."""

import numpy as np
import pandas as pd
import pytest
import torch

from seqfm import SeqFMPipeline, encode_covariate, save_pretrained
from seqfm._core.config import ModelConfig
from seqfm._core.model import SeqFM2


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    cfg = ModelConfig(mixer="attention", d_model=64, n_layers=2, n_heads=2, ffn_hidden=128, calendar=True,
                      covariate_input=True, covariate_context="full", cov_dim=32, cov_ffn=64, cand_hidden=64,
                      context=32768, short_context=8192)
    torch.manual_seed(0)
    net = SeqFM2(cfg)
    with torch.no_grad():                    # the zero-initialised inputs (calendar, covariates) made to matter
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))
    out = tmp_path_factory.mktemp("seqfm")
    save_pretrained(net, {"model_type": "seqfm", "name": "SeqFM-test", "inference": {}}, str(out))
    return str(out)


@pytest.fixture(scope="module")
def pipe(folder):
    return SeqFMPipeline.from_pretrained(folder, device="cpu")


def series(n, seed=0, shift=10.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return shift + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.5, n)


def test_shapes_and_order(pipe):
    fc = pipe.predict([series(300), series(5000, 1)], prediction_length=36, freq="h")
    assert fc.quantiles.shape == (2, 9, 36) and fc.mean.shape == (2, 36)
    assert np.all(np.diff(fc.quantiles, axis=1) >= -1e-6)
    assert np.allclose(fc.median, fc.quantiles[:, 4])


def test_reload_is_identical(pipe, folder):
    other = SeqFMPipeline.from_pretrained(folder, device="cpu")
    x = [series(700, 3)]
    a = pipe.predict(x, 24, freq="h").quantiles
    b = other.predict(x, 24, freq="h").quantiles
    assert np.array_equal(a, b)


def test_flip_is_antisymmetric(folder):
    p = SeqFMPipeline.from_pretrained(folder, device="cpu", clip_nonneg=False)
    x = series(900, 4, shift=0.0)
    a = p.predict([x], 24, freq="h").quantiles
    b = p.predict([-x], 24, freq="h").quantiles
    assert np.allclose(b, -a[:, ::-1], atol=1e-6)


def test_clip_nonnegative(pipe):
    x = np.abs(series(400, 5, shift=0.2))
    assert pipe.predict([x], 48, freq="h").quantiles.min() >= 0.0


def test_missing_values_and_long_history(pipe):
    x = series(40000, 6)
    x[::7] = np.nan
    fc = pipe.predict([x, np.full(50, np.nan)], 12, freq="h")
    assert np.isfinite(fc.quantiles).all()
    assert np.all(fc.quantiles[1] == 0.0)                  # nothing observed: zeros


def test_long_horizon(pipe):
    fc = pipe.predict([series(3000, 7)], 1500, freq="h")
    assert fc.quantiles.shape == (1, 9, 1500)


def test_calendar_inputs(pipe):
    x = [series(500, 8)]
    last = pd.Timestamp("2025-03-01 05:00")
    a = pipe.predict(x, 24, freq="h", forecast_start=[pd.Timestamp("2025-03-01 06:00")]).quantiles
    b = pipe.predict(x, 24, freq="h", last_timestamp=[last]).quantiles
    c = pipe.predict(x, 24, freq="h").quantiles
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)                          # the calendar is read


def test_known_covariates(pipe):
    n, h = 800, 24
    temp = np.sin(np.arange(n + h) / 9)
    holiday = np.where(np.arange(n + h) % 50 == 0, "holiday", "workday")
    known = [(temp[:n], temp[n:])] + encode_covariate(holiday[:n], holiday[n:])
    assert len(known) == 2
    fc = pipe.predict_with_covariates([series(n, 9)], [known], h, freq="h",
                                      last_timestamp=[pd.Timestamp("2025-01-01 00:00")])
    assert fc.quantiles.shape == (1, 9, h)
    none = pipe.predict_with_covariates([series(n, 9)], [[]], h, freq="h")
    assert none.quantiles.shape == (1, 9, h)


def test_encode_covariate():
    rows = encode_covariate(["a", "b", "a", "c"], ["a", "b"])
    assert len(rows) == 2                                  # b and c: the most common category is left out
    assert rows[0][1].shape == (2,)
    assert encode_covariate([1.0, 1.0, 1.0]) == []         # a constant row is left out
