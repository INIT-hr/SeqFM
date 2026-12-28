# Reproducing SeqFM-25M's leaderboard results

Each benchmark is read with its own code, data and metrics, at these versions:

| Benchmark | Code | Data (Hugging Face dataset, revision) |
|---|---|---|
| GIFT-Eval | SalesforceAIResearch/gift-eval @ 82f89c3 | Salesforce/GiftEval @ 3084173 |
| fev-bench | autogluon/fev's `models/evaluate.py` | autogluon/fev_datasets @ d3e7e72 |
| TIME | zqiao11/TIME @ a246570 | Real-TSF/TIME @ 83e3d0b |

The runs used one A100 GPU with bfloat16 autocast. Small differences between GPUs or batch sizes are possible.

## GIFT-Eval

```bash
git clone https://github.com/SalesforceAIResearch/gift-eval.git && git -C gift-eval checkout 82f89c3a2de1e7cd98e35dbcb6917cb4ebb6fd18
hf download Salesforce/GiftEval --repo-type dataset --revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0 --local-dir gift-data
GIFT_EVAL=gift-data python eval/gift_eval/run_gift_eval.py --gift-repo gift-eval --out results/SeqFM-25M
cp eval/gift_eval/config.json results/SeqFM-25M/
```

To submit, add `results/SeqFM-25M/` (`all_results.csv`, `config.json`) to a fork of gift-eval, check it with
`python scripts/validate_results.py results/SeqFM-25M`, and open a pull request.

## fev-bench

`fev_bench/seqfm-25m/` is a model wrapper for autogluon/fev's evaluation harness:

```bash
git clone https://github.com/autogluon/fev.git && cd fev && pip install -e .
cp -r ../eval/fev_bench/seqfm-25m models/
python models/evaluate.py -m seqfm-25m -b benchmarks/fev_bench/tasks.yaml
mv seqfm-25m.csv benchmarks/fev_bench/results/seqfm-25m.csv
```

To submit, add the entry in `fev_bench/models.yaml` to `benchmarks/fev_bench/models.yaml` and open a pull request
with `models/seqfm-25m/`, the results file and that entry.

## TIME

```bash
git clone https://github.com/zqiao11/TIME.git && git -C TIME checkout a246570202a8287d3cb83ef0aa558b5ac7697bc3
hf download Real-TSF/TIME --repo-type dataset --revision 83e3d0b3be28d11c7182bffcc1892d19b36c4da1 --local-dir time-data
TIME_DATASET=time-data python eval/time/run_time.py --time-repo TIME --out results
```

This writes `results/SeqFM-25M/<dataset>/<freq>/<term>/` (`config.json`, `metrics.npz`, `predictions.npz`, as TIME's
`save_window_predictions` writes them) and `results/SeqFM-25M/metadata.yaml`. To submit, open a pull request to the
Hugging Face dataset Real-TSF/TIME-Output with that folder:

```python
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id="Real-TSF/TIME-Output", repo_type="dataset", folder_path="results/SeqFM-25M",
                      path_in_repo="results/SeqFM-25M", create_pr=True,
                      commit_message="Submit evaluation results for SeqFM-25M")
```
