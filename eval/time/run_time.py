"""Evaluate SeqFM on TIME (98 tasks) and write the leaderboard's results folder.

    pip install "seqfm @ git+https://github.com/INIT-hr/SeqFM.git"
    git clone https://github.com/zqiao11/TIME.git && git -C TIME checkout a246570202a8287d3cb83ef0aa558b5ac7697bc3
    hf download Real-TSF/TIME --repo-type dataset --revision 83e3d0b3be28d11c7182bffcc1892d19b36c4da1 --local-dir DATA
    TIME_DATASET=DATA python run_time.py --time-repo TIME --out results

writes results/SeqFM-25M/<dataset>/<freq>/<term>/ with the three files TIME's `save_window_predictions` writes
(config.json, metrics.npz, predictions.npz, in its layout and with its metric function) and
results/SeqFM-25M/metadata.yaml.  Each instance's variates are forecast one by one, each its last 32,768 points with
the frequency and forecast start.  The saver itself holds every instance's full history in one padded array, which
does not fit in memory for TIME's largest tasks; this script scores instance by instance with the same function
instead and writes the same files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHUNK = 4096                    # series per forecast pass
GROUP_BYTES = 1 << 29           # full histories of one group of instances (float64): at most 512 MB
FLOAT16_SAFE_MAX = 60000.0      # as TIME's saver: predictions.npz holds float16, scaled by a power of ten if needed

METADATA = """name: {name}
organization: {organization}
url: {url}
tags:
  agentic: false
  ensemble: false
  zero-shot: true
  closed-api: false
"""


def tasks():
    from timebench.evaluation.data import get_dataset_settings, load_dataset_config
    config = load_dataset_config()
    for name, v in config["datasets"].items():
        for term in ("short", "medium", "long"):
            if term in v:
                yield name, term, get_dataset_settings(name, term, config)


def instance_groups(ds, v: int, chunk: int):
    """TIME's test instances in order, grouped so that one group's channels are at most `chunk` series and
    GROUP_BYTES of history -> lists of (inp, x [v, T] float64, y [v, h] float64)."""
    group, n, size = [], 0, 0
    for inp, label in ds.test_data:
        x = np.asarray(inp["target"], dtype=np.float64)
        y = np.asarray(label["target"], dtype=np.float64)
        if x.ndim == 1:
            x, y = x[None], y[None]
        if x.shape[0] != v:
            raise ValueError("unexpected TIME target-axis ordering")
        if group and (n + v > chunk or size + x.nbytes > GROUP_BYTES):
            yield group
            group, n, size = [], 0, 0
        group.append((inp, x, y))
        n += v
        size += x.nbytes
    if group:
        yield group


def evaluate_task(pipe, name, term, settings, out_root, model_name, hyper):
    from gluonts.dataset.util import forecast_start
    from gluonts.time_feature import get_seasonality
    from timebench.evaluation.data import Dataset
    from timebench.evaluation.metrics import compute_per_window_metrics_from_quantiles
    ds = Dataset(name=name, term=term, to_univariate=False, prediction_length=settings["prediction_length"],
                 test_length=settings["test_length"], val_length=settings["val_length"])
    h, v, windows, season = ds.prediction_length, ds.target_dim, ds.windows, get_seasonality(ds.freq)
    preds, rows, max_context = [], [], 0
    for group in instance_groups(ds, v, CHUNK):
        contexts, starts = [], []
        for inp, x, _ in group:
            fs = forecast_start(inp)
            contexts += [a[-pipe.context:].astype(np.float32) for a in x]
            starts += [fs] * x.shape[0]
        q_all = np.concatenate([pipe.predict_arrays(contexts[s:s + CHUNK], h, ds.freq, starts[s:s + CHUNK])[0]
                                for s in range(0, len(contexts), CHUNK)])
        for j, (inp, x, y) in enumerate(group):
            q = q_all[j * v:(j + 1) * v]                                   # [variate, quantile, horizon]
            m = compute_per_window_metrics_from_quantiles(q.transpose(1, 0, 2)[None, None], y[None, None],
                                                          x[None, None], seasonality=season, quantile_levels=LEVELS)
            rows.append({k: a[0, 0] for k, a in m.items()})
            preds.append(q.transpose(1, 0, 2))                             # [quantile, variate, horizon]
            max_context = max(max_context, x.shape[-1])
    count = len(rows)
    if count % windows:
        raise ValueError(f"{name}/{term}: {count} instances for {windows} windows")
    S = count // windows
    pq = np.stack(preds).reshape(S, windows, len(LEVELS), v, h)
    scale = 1.0
    peak = float(np.abs(pq).max()) if pq.size else 0.0
    if peak > FLOAT16_SAFE_MAX:
        scale = float(10 ** np.ceil(np.log10(peak / FLOAT16_SAFE_MAX)))
    ds_config = f"{name}/{term}"
    out = os.path.join(out_root, model_name, ds_config)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "predictions.npz"), predictions_quantiles=(pq / scale).astype(np.float16),
                        quantile_levels=np.array(LEVELS, dtype=float).astype(np.float16))
    metrics = {k: np.stack([r[k] for r in rows]).reshape(S, windows, v) for k in rows[0]}
    np.savez_compressed(os.path.join(out, "metrics.npz"), **metrics)
    config = {"dataset_config": ds_config, "num_series": S, "num_windows": windows, "num_variates": v,
              "prediction_length": h, "num_quantiles": len(LEVELS), "quantile_levels": [float(x) for x in LEVELS],
              "freq": ds.freq, "seasonality": season, "context_length": max_context,
              "metric_names": list(metrics), "prediction_scale_factor": scale}
    config.update(hyper)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    return {k: float(np.nanmean(a)) for k, a in metrics.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="init-grupa/SeqFM-25M", help="Hugging Face repo id or local folder")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--name", default="SeqFM-25M", help="the results folder's (and the leaderboard's) model name")
    ap.add_argument("--organization", default="INIT Grupa")
    ap.add_argument("--url", default="https://huggingface.co/init-grupa/SeqFM-25M")
    ap.add_argument("--time-repo", required=True, help="a clone of zqiao11/TIME")
    ap.add_argument("--out", required=True, help="the results folder (results/<name>/... is written in it)")
    ap.add_argument("--tasks", nargs="*", default=None, help="only these tasks, as dataset/freq/term (a check)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.time_repo, "src"))
    if not os.environ.get("TIME_DATASET"):
        raise SystemExit("set TIME_DATASET to the folder holding the Real-TSF/TIME dataset")
    from seqfm import SeqFMPipeline
    pipe = SeqFMPipeline.from_pretrained(a.model, device=a.device, revision=a.revision)
    hyper = {"model": a.name, "model_id": a.model, "max_context": pipe.context, "symmetric_averaging": pipe.flip,
             "clip_nonnegative": pipe.clip, "to_univariate": False, "calendar_inputs": True}
    os.makedirs(os.path.join(a.out, a.name), exist_ok=True)
    with open(os.path.join(a.out, a.name, "metadata.yaml"), "w") as fh:
        fh.write(METADATA.format(name=a.name, organization=a.organization, url=a.url))
    todo = [(n, t, s) for n, t, s in tasks() if a.tasks is None or f"{n}/{t}" in a.tasks]
    for i, (name, term, settings) in enumerate(todo):
        if os.path.exists(os.path.join(a.out, a.name, name, term, "config.json")):
            continue                                                       # resume
        t0 = time.time()
        res = evaluate_task(pipe, name, term, settings, a.out, a.name, hyper)
        print(f"[{i + 1}/{len(todo)}] {name}/{term}: CRPS {res.get('CRPS', float('nan')):.4f} "
              f"MASE {res.get('MASE', float('nan')):.4f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
