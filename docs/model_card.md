---
license: apache-2.0
library_name: seqfm
pipeline_tag: time-series-forecasting
tags:
- time-series
- forecasting
- foundation-model
- probabilistic-forecasting
---

# SeqFM-25M

SeqFM-25M is a time-series foundation model for zero-shot probabilistic forecasting by INIT Grupa: give it a
history of any length (up to 32,768 points are read) and it returns 9 quantiles for any horizon. It reads
calendar features when given the frequency and timestamps, and known-future covariates when given them.
24,816,160 parameters.

- Code: [github.com/INIT-hr/SeqFM](https://github.com/INIT-hr/SeqFM)
- Licence: Apache-2.0. The training data's sources and licences:
  [docs/DATA.md](https://github.com/INIT-hr/SeqFM/blob/main/docs/DATA.md).

## Use

```bash
pip install "seqfm @ git+https://github.com/INIT-hr/SeqFM.git"
```

```python
import numpy as np, pandas as pd
from seqfm import SeqFMPipeline

pipe = SeqFMPipeline.from_pretrained("init-grupa/SeqFM-25M")
history = np.random.default_rng(0).normal(10, 1, 2000)          # NaN marks a missing value
fc = pipe.predict([history], prediction_length=48, freq="h",
                  last_timestamp=[pd.Timestamp("2026-01-01 23:00")])
fc.quantiles     # [1, 9, 48] at 0.1, ..., 0.9
```

Known-future covariates: `pipe.predict_with_covariates(...)`; see the repository's README.

## Model

- A decoder-style patch transformer: tokens of 32 points, each in its own causal frame; 12 blocks of gated causal
  attention with rotary positions (d_model 384, 6 heads, SwiGLU 1,024).
- A monotone quantile head (21 levels; the 9 deciles are returned). One pass forecasts 1,024 steps; longer
  horizons continue from the median.
- Its inputs besides the values: calendar features, closed-form candidate forecasts with their in-context
  backtests, and known-future covariates (one input slot each, with an in-context check of how much they help).
- The published settings, the pipeline's defaults: the forecast averaged with the mirrored forecast of the negated
  series, a floor at zero for series that are never negative, bfloat16 autocast on CUDA.

## Results

As of 2026-12-24, among the models published on each leaderboard:

| Benchmark | Metric | SeqFM-25M | Rank |
|---|---|---|---|
| GIFT-Eval (97 configurations) | CRPS / MASE (vs Seasonal Naive) | 0.4622 / 0.6806 | 24 of 101 (by CRPS) |
| fev-bench (100 tasks) | SQL skill / MASE skill | 0.4787 / 0.3623 | 30 of 68 (by SQL skill) |
| TIME (98 tasks) | CRPS / MASE (vs Seasonal Naive) | 0.5478 / 0.6492 | 25 of 51 (by CRPS) |

The code that produces them is in the repository's `eval/` folder.

## Training data

SeqFM-25M was trained from scratch on synthetic series and on public real series:

- GIFT-Eval's pretraining corpus, without fev-bench's datasets;
- Simons-Pretrain's public univariate datasets, without the share-alike ones;
- public statistics and open-data tables collected for SeqFM;
- one small private dataset of the publisher.

The training corpus holds no dataset of GIFT-Eval (train split included), fev-bench or TIME. Every real source
added beyond GIFT-Eval's pretraining corpus was checked against every scored window of the three benchmarks.
Some sources within GIFT-Eval's pretraining corpus carry share-alike or non-commercial terms;
[docs/DATA.md](https://github.com/INIT-hr/SeqFM/blob/main/docs/DATA.md) lists them.

## Limitations

- Forecasts are quantiles of each series' own future: a multivariate series is forecast variate by variate, and
  only known-future covariates are read (past-only and static covariates are not).
- Like any zero-shot model, it can be wrong on series unlike its training data; check it on your own backtests
  before relying on it.

## Citation

```bibtex
@software{seqfm2026,
  title  = {SeqFM: a time-series foundation model for probabilistic forecasting},
  author = {{INIT Grupa}},
  year   = {2026},
  url    = {https://github.com/INIT-hr/SeqFM}
}
```
