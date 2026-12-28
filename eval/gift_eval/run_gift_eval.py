"""Evaluate SeqFM on GIFT-Eval (97 configurations) and write the leaderboard's `all_results.csv`.

    pip install "seqfm @ git+https://github.com/INIT-hr/SeqFM.git"
    git clone https://github.com/SalesforceAIResearch/gift-eval.git && git -C gift-eval checkout 82f89c3a2de1e7cd98e35dbcb6917cb4ebb6fd18
    hf download Salesforce/GiftEval --repo-type dataset --revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0 --local-dir DATA
    GIFT_EVAL=DATA python run_gift_eval.py --gift-repo gift-eval --out results/SeqFM-25M

GIFT-Eval's code is read from its repository's `src` (its package pins older numpy and datasets than current
Python needs; the code itself runs with current ones), and its `notebooks/dataset_properties.json` gives each
dataset's domain and number of variates.

Every configuration is read as GIFT-Eval's own notebooks read it: the official test split, a multivariate dataset as
its univariate view (each variate a series), GluonTS's `evaluate_model` with the leaderboard's eleven metrics and the
seasonality of the frequency.  Each series' last 32,768 points are read with its frequency and forecast start.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, Iterator, List, Optional

import numpy as np

# GIFT-Eval's configurations (its notebooks' short and medium/long dataset lists and pretty names)
SHORT_DATA = (
    "m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T electricity/H "
    "electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital covid_deaths us_births/D "
    "us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W temperature_rain_with_missing "
    "kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D car_parts_with_missing restaurant "
    "hierarchical_sales/D hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
    "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W "
    "jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T bitbrains_fast_storage/H "
    "bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
)
MED_LONG_DATA = (
    "electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T "
    "LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T jena_weather/H "
    "bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application bizitobs_service bizitobs_l2c/5T "
    "bizitobs_l2c/H"
)
PRETTY_NAMES = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
                "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CSV_COLUMNS = [
    "dataset", "model",
    "eval_metrics/MSE[mean]", "eval_metrics/MSE[0.5]", "eval_metrics/MAE[0.5]", "eval_metrics/MASE[0.5]",
    "eval_metrics/MAPE[0.5]", "eval_metrics/sMAPE[0.5]", "eval_metrics/MSIS", "eval_metrics/RMSE[mean]",
    "eval_metrics/NRMSE[mean]", "eval_metrics/ND[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss",
    "domain", "num_variates",
]
CHUNK = 4096          # series per forecast pass


def configs(properties: Dict, datasets: Optional[List[str]] = None) -> Iterator[Dict]:
    names = sorted(set(SHORT_DATA.split() + MED_LONG_DATA.split()))
    if datasets:
        names = [n for n in names if n in set(datasets)]
    med_long = set(MED_LONG_DATA.split())
    for ds_name in names:
        for term in ("short", "medium", "long"):
            if term != "short" and ds_name not in med_long:
                continue
            if "/" in ds_name:
                ds_key, ds_freq = ds_name.split("/")
                ds_key = PRETTY_NAMES.get(ds_key.lower(), ds_key.lower())
            else:
                ds_key = PRETTY_NAMES.get(ds_name.lower(), ds_name.lower())
                ds_freq = properties[ds_key]["frequency"]
            yield {"ds_name": ds_name, "ds_key": ds_key, "term": term, "config": f"{ds_key}/{ds_freq}/{term}"}


def gift_metrics():
    from gluonts.ev.metrics import MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE, MeanWeightedSumQuantileLoss
    return [MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(), SMAPE(), MSIS(),
            RMSE(), NRMSE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=LEVELS)]


class SeqFMGluonTSPredictor:
    """GluonTS-style predictor: predict(test_data.input) -> a QuantileForecast per entry ("mean" is the median)."""

    def __init__(self, pipe, prediction_length: int, freq: str, chunk: int = CHUNK):
        self.pipe, self.prediction_length, self.freq, self.chunk = pipe, int(prediction_length), freq, int(chunk)

    def predict(self, inputs, **kwargs):
        from gluonts.dataset.util import forecast_start
        from gluonts.model.forecast import QuantileForecast
        batch = []
        for entry in inputs:
            batch.append(entry)
            if len(batch) == self.chunk:
                yield from self._forecast(batch, forecast_start, QuantileForecast)
                batch = []
        if batch:
            yield from self._forecast(batch, forecast_start, QuantileForecast)

    def _forecast(self, entries, forecast_start, QuantileForecast):
        contexts = [np.asarray(e["target"])[-self.pipe.context:].astype(np.float32) for e in entries]
        if any(c.ndim != 1 for c in contexts):
            raise ValueError("expects GIFT-Eval's univariate view")
        starts = [forecast_start(e) for e in entries]
        q, mean = self.pipe.predict_arrays(contexts, self.prediction_length, self.freq, starts)
        for e, arr, mu, st in zip(entries, q, mean, starts):
            yield QuantileForecast(forecast_arrays=np.concatenate((arr, mu[None]), 0),
                                   forecast_keys=[str(lv) for lv in LEVELS] + ["mean"], start_date=st,
                                   item_id=e.get("item_id"))


def evaluate_config(pipe, cfg: Dict, properties: Dict, model_name: str) -> Dict:
    from gift_eval.data import Dataset
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality
    probe = Dataset(name=cfg["ds_name"], term=cfg["term"], to_univariate=False)
    ds = Dataset(name=cfg["ds_name"], term=cfg["term"], to_univariate=probe.target_dim != 1)
    predictor = SeqFMGluonTSPredictor(pipe, ds.prediction_length, ds.freq)
    res = evaluate_model(predictor, test_data=ds.test_data, metrics=gift_metrics(), batch_size=1024, axis=None,
                         mask_invalid_label=True, allow_nan_forecast=False, seasonality=get_seasonality(ds.freq))
    row = {"dataset": cfg["config"], "model": model_name}
    row.update({"eval_metrics/" + k: float(v) for k, v in res.iloc[0].items()})
    row.update(domain=properties[cfg["ds_key"]]["domain"], num_variates=properties[cfg["ds_key"]]["num_variates"])
    return row


def main(argv=None):
    from seqfm import SeqFMPipeline
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="init-grupa/SeqFM-25M", help="Hugging Face repo id or local folder")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--name", default="SeqFM-25M", help="the model name written in the results")
    ap.add_argument("--gift-repo", required=True, help="a clone of SalesforceAIResearch/gift-eval")
    ap.add_argument("--out", required=True, help="folder for all_results.csv")
    ap.add_argument("--datasets", nargs="*", default=None, help="only these dataset names (a quick check)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if not os.environ.get("GIFT_EVAL"):
        raise SystemExit("set GIFT_EVAL to the folder holding the Salesforce/GiftEval dataset")
    import sys
    sys.path.insert(0, os.path.join(a.gift_repo, "src"))
    with open(os.path.join(a.gift_repo, "notebooks", "dataset_properties.json")) as fh:
        properties = json.load(fh)
    pipe = SeqFMPipeline.from_pretrained(a.model, device=a.device, revision=a.revision)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "all_results.csv")
    done = {}
    if os.path.exists(path):                               # resume
        with open(path) as fh:
            done = {r["dataset"]: r for r in csv.DictReader(fh)}
    rows = list(done.values())
    todo = [c for c in configs(properties, a.datasets) if c["config"] not in done]
    for i, cfg in enumerate(todo):
        t0 = time.time()
        rows.append(evaluate_config(pipe, cfg, properties, a.name))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"[{len(done) + i + 1}] {cfg['config']}: CRPS {rows[-1]['eval_metrics/mean_weighted_sum_quantile_loss']}"
              f" ({time.time() - t0:.0f} s)", flush=True)
    print(f"{len(rows)} configurations in {path}")


if __name__ == "__main__":
    main()
