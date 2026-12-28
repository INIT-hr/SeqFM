# SeqFM

SeqFM is a family of time-series foundation models for probabilistic forecasting by
[INIT Grupa](https://huggingface.co/init-grupa). This repository holds the inference code of **SeqFM-25M** and the
code that reproduces its results on the GIFT-Eval, fev-bench and TIME leaderboards.

- Weights: [init-grupa/SeqFM-25M](https://huggingface.co/init-grupa/SeqFM-25M) (24.8M parameters)
- Licence: Apache-2.0 (code and weights). The training data's sources and licences are listed in
  [docs/DATA.md](docs/DATA.md).

## Install

```bash
pip install "seqfm @ git+https://github.com/INIT-hr/SeqFM.git"
```

Python 3.10 or later and PyTorch 2.1 or later (tested with Python 3.13 and PyTorch 2.14-2.15). A GPU is optional (bfloat16 autocast on CUDA).

## Forecast

```python
import numpy as np
import pandas as pd
from seqfm import SeqFMPipeline

pipe = SeqFMPipeline.from_pretrained("init-grupa/SeqFM-25M")

history = np.random.default_rng(0).normal(10, 1, 2000)        # NaN marks a missing value
fc = pipe.predict([history], prediction_length=48, freq="h",
                  last_timestamp=[pd.Timestamp("2026-01-01 23:00")])
fc.quantiles      # [1, 9, 48]: the quantiles 0.1, 0.2, ..., 0.9
fc.median         # [1, 48]
```

- `context`: a list of 1-d series of any lengths; each is read with its last 32,768 points. Forecast a
  multivariate series variate by variate.
- `freq`: a pandas frequency string ("15min", "h", "D", "W", "MS", ...). It gives the model its calendar cycles.
- `forecast_start` (the time of the first forecast point) or `last_timestamp` (the time of the last observed point),
  one per series: the model then reads the calendar of every point. Without them a series is read as undated.
- Any horizon: one pass forecasts 1,024 steps; longer horizons continue from the median.

### With known-future covariates

```python
from seqfm import encode_covariate

n, h = len(history), 48
temperature = np.random.default_rng(1).normal(15, 5, n + h)       # known over the horizon
holiday = np.where(np.arange(n + h) % 168 < 24, "holiday", "workday")
known = [(temperature[:n], temperature[n:])] + encode_covariate(holiday[:n], holiday[n:])
fc = pipe.predict_with_covariates([history], [known], prediction_length=h, freq="h",
                                  last_timestamp=[pd.Timestamp("2026-01-01 23:00")])
```

Each target is read with its own known covariates (up to 7 rows; `encode_covariate` turns a categorical column into
indicator rows as the benchmarks did). An in-context check moves the forecast towards the covariate-informed one
only as far as the covariates improved the model's own next-patch forecasts over the history.

## How SeqFM-25M reads a series

The defaults are the settings of the published benchmark runs:

- the forecast is averaged with the mirrored forecast of the negated series, q_tau(x) = -q_(1-tau)(-x);
- a series whose history has no negative value is floored at zero;
- bfloat16 autocast on CUDA, in model calls of up to 512 series.

`SeqFMPipeline.from_pretrained(..., flip=False, clip_nonneg=False, bf16=False)` turns these off.

## The model

SeqFM-25M is a decoder-style patch transformer: tokens of 32 points, each in its own causal frame (the mean and
spread of the history up to that point), 12 blocks of gated causal attention with rotary positions (d_model 384,
6 heads, SwiGLU 1,024), and a monotone quantile head (21 levels, of which the 9 deciles are returned).
A forecast reads the history's last token and 31 forecast tokens after it: 1,024 steps per pass.

- **Inputs beyond the values:** calendar features of each patch and of the patch it forecasts, and closed-form
  candidate forecasts (level, trend and seasonal paths with their in-context backtest errors).
- **Known-future covariates:** the covariates enter the target's input tokens, one slot each.
- **Training:** from scratch, on synthetic series and a corpus of public real series (see
  [docs/DATA.md](docs/DATA.md)), in two stages (187,500 and 112,500 updates), the second with histories of up to
  32,768 points.

## Results

SeqFM-25M (24,816,160 parameters) on the three public leaderboards, as of 2026-12-24:

| Benchmark | Metric | SeqFM-25M | Rank among published models |
|---|---|---|---|
| GIFT-Eval (97 configurations) | CRPS / MASE (vs Seasonal Naive) | 0.4622 / 0.6806 | 24 of 101 (by CRPS) |
| fev-bench (100 tasks) | SQL skill / MASE skill | 0.4787 / 0.3623 | 30 of 68 (by SQL skill) |
| TIME (98 tasks) | CRPS / MASE (vs Seasonal Naive) | 0.5478 / 0.6492 | 25 of 51 (by CRPS) |

The benchmarks' data was kept out of training:

- The real data starts from GIFT-Eval's pretraining corpus, which GIFT-Eval's authors built to exclude GIFT-Eval's
  test data. The training corpus holds no GIFT-Eval dataset (train split included), none of fev-bench's datasets
  and none of TIME's.
- Every real source added beyond that corpus was checked against every scored window of the three benchmarks
  (295 tasks) and entered only without matching series.

### Reproduce

The code for each leaderboard is in [eval/](eval/). It reads the benchmarks with their own code and metrics:

| Benchmark | Code | Writes |
|---|---|---|
| GIFT-Eval | `eval/gift_eval/run_gift_eval.py` | `all_results.csv` |
| fev-bench | `eval/fev_bench/seqfm-25m/` (a model wrapper for autogluon/fev's `models/evaluate.py`) | `seqfm-25m.csv` |
| TIME | `eval/time/run_time.py` | `results/SeqFM-25M/...` |

## Citation

```bibtex
@software{seqfm2026,
  title  = {SeqFM: a time-series foundation model for probabilistic forecasting},
  author = {{INIT Grupa}},
  year   = {2026},
  url    = {https://github.com/INIT-hr/SeqFM}
}
```

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
