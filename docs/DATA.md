# SeqFM-25M's training data

SeqFM-25M was trained from scratch on synthetic series and real series. The short-history batches were half real
and half synthetic windows; the long-history batches (up to 32,768 points) were 70% real.

## Synthetic series

The synthetic series were generated for SeqFM by many generators:
wave patterns (square, saw, triangle, pulse, step) with drifting amplitude and level shifts;
stochastic processes (Ornstein-Uhlenbeck with jumps, geometric Brownian motion, a CIR-like positive process);
calendar seasonalities with harmonics, drifting phases, piecewise trends and counts; Markov-switching regimes with
self-exciting bursts; structural and aggregated series; and items of targets with known covariates (prices, sales,
load and renewables). Training also used augmentations: TSMixup, downsampling, missing values and random trends.
The synthetic series hold no third-party data.

## Real series

121 groups of real series, each capped at 3% of the short batches' real windows. They come from four places:

- **GIFT-Eval's pretraining corpus** ([Salesforce/GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain),
  distributed under Apache-2.0): energy, transport, cloud, weather, economics, sales and web data collected from
  Monash, LOTSA, BuildingsBench, ProEnFo and other public sources. fev-bench's datasets within it (M5,
  Favorita, KDD Cup 2022, ProEnFo's GFC loads) were removed.
- **Simons-Pretrain's public univariate datasets** ([abel-lab/Simons-Pretrain](https://huggingface.co/datasets/abel-lab/Simons-Pretrain),
  revision 19da009, OpenMDW-1.1, each dataset under its own licence). Share-alike datasets were left out.
- **Public statistical and open-data sources collected for SeqFM:** Statistics Canada, Eurostat, the Croatian Bureau
  of Statistics, Comex Stat, InfoDengue, FreshRetailNet, and 19 open-data tables from the UK, Singapore, Japan,
  Belgium, the Netherlands, Switzerland, Korea, France, Taiwan, Ireland and the US.
- **One small private dataset** of the publisher (daily totals, not distributed).

[data_licences.csv](data_licences.csv) lists every group with its dataset, the licence as found and where the
licence was found.

## Licences: what to know

Most sources are under permissive terms: CC BY 4.0, CC0, Open Government Licences and US government works.
Some are not:

| Terms | Groups | Share of the real mix (short / long batches) |
|---|---|---|
| Share-alike (CC BY-SA 4.0) | Building Data Genome 2: sites Bear, Fox, Panther, Rat, Bull, Cockatoo, Hog | 3.2% / 5.6% |
| Non-commercial (CC BY-NC 4.0) | SILSO sunspot numbers; LargeST traffic (as listed; its raw data is Caltrans PeMS, public domain) | 1.5% / 3.2% |
| Unclear | Q-Traffic (Baidu); Urban Air China air quality (Microsoft Research); GoDaddy microbusiness density (Kaggle) | 3.2% / 2.2% |

All of these reached the corpus through GIFT-Eval's pretraining corpus, which is distributed under Apache-2.0.
Whether trained weights are an adaptation of their training data is an open legal question. If your use depends on
it, review the sources' terms.

## The benchmarks' data

- **GIFT-Eval:** its pretraining corpus was built by GIFT-Eval's authors to exclude GIFT-Eval's test data, and the
  training corpus holds no GIFT-Eval dataset, train split included.
- **fev-bench:** none of its datasets are in the corpus (`trained_on_datasets` is empty).
- **TIME:** none of its datasets are in the corpus; Simons-Pretrain's copies of benchmark datasets were left out by
  name.
- **The added sources:** every real source added beyond GIFT-Eval's pretraining corpus was checked against every
  scored window of the three benchmarks (295 tasks). The check matches runs of values exactly, rescaled, and as small
  integer counts, and was validated on planted copies. A source entered only without its matching series, and not at
  all if more than 1% of its series matched.
