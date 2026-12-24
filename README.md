# VISU Predict

**English** · [Português (Portugal)](README.pt-PT.md)

[![CI](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/benchmark_colab.ipynb)
[![Models on Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-FFD21E?logo=huggingface)](https://huggingface.co/almointellect/visu-predict)
[![Demo on Hugging Face](https://img.shields.io/badge/Hugging%20Face-demo-FFD21E?logo=huggingface)](https://huggingface.co/spaces/almointellect/visu-predict-demo)

**Traffic forecasting for road sensor networks.** VISU Predict reads the last hour of
readings from every sensor (12 five-minute steps) and forecasts the next hour for all of
them at once. Its model is V20: two networks that work as one, a spatio-temporal Transformer
(V19) and a network that follows the road graph (D2STGNN).

The repository includes:

- **One command each** to train V20, to score it and to forecast with it.
- **The standard METR-LA / PEMS-BAY protocol**, so scores compare directly with
  published results.
- **The tools to reproduce them:** data download, training recipes, seed statistics and
  ensembles.

**On Hugging Face:** the [trained V19 and D2STGNN models](https://huggingface.co/almointellect/visu-predict) behind the results
below, and a [demo](https://huggingface.co/spaces/almointellect/visu-predict-demo) in your browser, with one day
of traffic in Los Angeles.

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "rankSpacing": 32, "nodeSpacing": 40, "subGraphTitleMargin": {"top": 0, "bottom": 10}}}}%%
flowchart TB
    accTitle: Architecture of VISU Predict
    accDescr: The last hour of readings goes into two networks, V19 and D2STGNN. D2STGNN also follows the road graph. V20 is the average of their forecasts for the next hour. Older readings and a correction with the last 14 days are optional.

    H["<b>Older readings</b><br/>up to 14 days back"]
    X["<b>Last hour</b><br/>12 readings per sensor,<br/>time of day, weekday"]
    R["<b>Road graph</b><br/>how sensors connect"]

    subgraph V19["V19, attention"]
        V1["<b>One token per reading</b><br/>with time, weekday, sensor"]
        V2["<b>Attention along time</b><br/>3 layers, sensor by sensor"]
        V3["<b>Attention across sensors</b><br/>3 layers, step by step"]
        V4["<b>Output layer</b><br/>next 12 steps per sensor"]
        V1 ==> V2 ==> V3 ==> V4
    end

    subgraph D2["D2STGNN, road graph"]
        D1["<b>Gate</b><br/>passes on what spreads"]
        D3["<b>Graph convolutions</b><br/>follow it along the roads"]
        D4["<b>Recurrent unit, attention</b><br/>the rest, sensor by sensor"]
        D5["<b>Output layer</b><br/>sums 5 rounds of the above"]
        D1 ==> D3 ==> D4 ==> D5
        D3 ==> D5
    end

    C["<b>Correction</b><br/>of both forecasts"]
    A["<b>V20</b><br/>average of both forecasts"]
    Y["<b>Next hour</b><br/>12 forecasts per sensor"]

    H -..-> V19
    X ===> V19
    X ===> D2
    R ===> D2
    V4 ==> A
    D5 ==> A
    H -..-> C
    C -.-> A
    A ==> Y

    classDef main fill:#dbeafe,stroke:#2563eb,color:#0b1f44
    classDef optional fill:transparent,stroke:#8b949e,stroke-dasharray:5 4
    class X,R,V1,V2,V3,V4,D1,D3,D4,D5,A,Y main
    class H,C optional
    style V19 fill:transparent,stroke:#2563eb
    style D2 fill:transparent,stroke:#2563eb
```

[V20](docs/architecture.md#v20-two-networks-in-one-model) is the average of two networks that err in different ways:
V19 compares all steps and all sensors, [D2STGNN](docs/architecture.md#a-second-model-d2stgnn) follows the roads step by
step. The dashed parts come with history (`--history-lags 288 2016`), which helps on PEMS-BAY and not on METR-LA:

- **Older readings:** every token of V19 also gets one reading from yesterday and one from last week, at the time of
  day to be forecast.
- **Correction:** a [small network](docs/architecture.md#correction-after-training) adjusts both forecasts with the
  last 14 days.

In V19, each (time step, sensor) token combines the reading with time-of-day and day-of-week
embeddings and a learned per-sensor embedding. Three temporal and three spatial attention
layers follow (STAEformer design, 1.26 M parameters on METR-LA).

Training uses the standard protocol: chronological 70/10/20 split, masked MAE on raw
speeds, test windows identical to the literature. Details are in
[docs/architecture.md](docs/architecture.md).

## Results at a glance

Test MAE in mph at 15 / 30 / 60 minutes (lower is better), means over training seeds: three for V20 and D2STGNN,
five on METR-LA and three on PEMS-BAY for V19.

| Model | METR-LA | PEMS-BAY |
|---|---|---|
| **V20** | **2.55 / 2.88 / 3.28** | **1.25 / 1.55 / 1.82** |
| **V20 with history** (yesterday, last week, last 14 days) | | **1.23 / 1.50 / 1.73** |
| V19 alone | 2.64 / 2.95 / 3.33 | 1.30 / 1.60 / 1.87 |
| V19 alone, with history | | 1.27 / 1.53 / 1.75 |
| D2STGNN alone, trained here | 2.56 / 2.91 / 3.35 | 1.26 / 1.57 / 1.86 |
| D2STGNN (VLDB 2022) | 2.56 / 2.90 / 3.35 | 1.24 / 1.55 / 1.85 |
| STAEformer (CIKM 2023) | 2.65 / 2.97 / 3.34 | 1.31 / 1.62 / 1.88 |
| Graph WaveNet (IJCAI 2019) | 2.69 / 3.07 / 3.53 | 1.30 / 1.63 / 1.95 |
| DCRNN (ICLR 2018) | 2.77 / 3.15 / 3.60 | 1.38 / 1.74 / 2.07 |
| V18 (previous VISU model) | 3.64 / 3.79 / 4.11 | 2.15 / 2.24 / 2.39 |
| Repeat the last reading | 4.02 / 5.09 / 6.80 | 1.59 / 2.17 / 3.04 |

- **Against V18:** the average error of V20 is 25% lower on METR-LA and 34% lower on PEMS-BAY, with about two thirds of
  the parameters.
- **Against the field:** on METR-LA, and with history on PEMS-BAY, V20 has lower errors at 30 and 60 minutes than any
  reviewed single model with comparable scoring, and is level with the best at 15. It is an average of two networks,
  so it does not count in a ranking of single models. There, V19 alone is among the best at 60 minutes on METR-LA and
  about 0.1 mph behind the best at 15.
- **Without history,** two trainings of D2STGNN, averaged, do [at least as well](docs/results.md#which-models-to-average)
  on average as the pair of V20.
- **Trained again in December 2026.** For V19, version 0.2.0 reported 2.70 / 3.01 / 3.38 and 1.35 / 1.65 / 1.90,
  because `--compile` had [spoilt its training](docs/architecture.md#training-with---compile).

Full tables (RMSE, MAPE, seed spread), the comparison with published models, the ranking and
the ablations are in **[docs/results.md](docs/results.md)**. How V19 compares with the state of the art, and
what was tried to improve it, is in the
[research of December 2026](docs/research/2026-12-v19-vs-sota/README.md).

## Quick start

```bash
pip install "visu-predict @ git+https://github.com/almo-intellect/visu-predict"

visu-predict download                                 # METR-LA + PEMS-BAY (160 MB) into ./data
visu-predict train --dataset METR-LA --model v20      # train and test V20; everything in ./runs/<run-name>/
visu-predict forecast runs/<run-name> --readings data/METR-LA.csv --out next_hour.csv
```

The last command forecasts the hour after the last row of a table of readings; `--at "2012-06-20 17:00"` takes an earlier
time. On PEMS-BAY, train with `--history-lags 288 2016`. Without `--model v20`, `train` trains V19 alone.

- **GPU.** Training uses the GPU automatically. Install a CUDA build of PyTorch first if
  needed (see [pytorch.org](https://pytorch.org/get-started/locally/)). On an A100 or L4,
  add `--precision bf16` for faster training. Avoid `--compile` for now: with some PyTorch
  versions it [spoils the training](docs/architecture.md#training-with---compile).
- **CPU.** CPU works for the tests and for trying things out, but a full run needs a GPU
  (V19 about one to a few hours, V20 about twice as long).
- **No local GPU?** Use the [Colab notebook](notebooks/benchmark_colab.ipynb).

Each run writes to `runs/<run-name>/`:

| File | Content |
|---|---|
| `results.json` | validation and test MAE / RMSE / MAPE per horizon, training options, timings |
| `train_log.txt`, `history.json` | per-epoch log (flushed each epoch, so it can be watched on Google Drive) |
| `v20.pt` | with `--model v20`: the whole model in one file. Its two trainings are in `v19/` and `d2stgnn/` |
| `best.pt` | best weights of one network, self-contained (model configuration and scaler included) |
| `last.pt` | full training state, used by `--resume` |
| `val_predictions.npz`, `test_predictions.npz` | with `--save-predictions`; needed by `visu-predict ensemble` |
| `correction.pt`, `correction.json` | written by `visu-predict calibrate` |

## Commands

| Command | What it does |
|---|---|
| `visu-predict download` | Fetch the METR-LA / PEMS-BAY input files ([DATA.md](DATA.md)) |
| `visu-predict baselines --dataset D` | Score persistence and the historical average |
| `visu-predict train --dataset D --model v20` | Train V20 and report test metrics (without `--model`: V19 alone) |
| `visu-predict forecast runs/<run> --readings F.csv` | Forecast the next hour of every sensor with a V20 |
| `visu-predict combine runs/a runs/b` | Make a V20 from a V19 and a D2STGNN that are trained already |
| `visu-predict evaluate runs/<run>` | Re-score a trained run, optionally saving its predictions |
| `visu-predict calibrate runs/<run>` | Correct a trained run's forecasts with a small network fitted on training data |
| `visu-predict aggregate runs/` | Mean ± standard deviation over runs that differ only by seed |
| `visu-predict ensemble runs/a runs/b ...` | Score the average of several runs' predictions |
| `visu-predict queue --queue file.json` | Run many trainings, a few at a time on one GPU, resuming interrupted ones |
| `visu-predict weather` | Build hourly ERA5 weather files for a dataset |

Every command has `--help`. Common `train` options:

| Option | Purpose |
|---|---|
| `--seed 43` | another training seed |
| `--model v20` | train [V20](docs/architecture.md#v20-two-networks-in-one-model), both networks in one model |
| `--history-lags 288 2016` | add the readings from the same time yesterday and last week (V20: and the correction) |
| `--weather`, `--holidays` | extra inputs |
| `--graph-bias` | road-graph attention prior |
| `--model d2stgnn` | train [D2STGNN](docs/architecture.md#a-second-model-d2stgnn), a road-graph network to average with V19 |
| `--model legacy` | train V18 under the same protocol |
| `--epochs`, `--lr` | override the training recipe |
| `--no-test` | score validation only, so the test split [stays unseen](docs/architecture.md#choosing-on-validation-scoring-test-once) while variants are compared |

## Your own data

Put `MYCITY.csv` (first column: timestamps; then one column per sensor) in `data/`, then:

```bash
visu-predict baselines --dataset MYCITY
visu-predict train --dataset MYCITY --model v20      # or without --model v20, if you have no road graph
```

Readings of `0` count as missing. V20 needs the road graph as an adjacency matrix (`adj_MYCITY.pkl` / `.npy`),
V19 alone does not. To add weather, give the network's location:
`visu-predict weather --datasets MYCITY --lat -25.97 --lon 32.57 --tz Africa/Maputo`.

With only a few weeks of readings, start from a model of a large network: in a
[test with Cape Town](docs/results.md#in-another-city-cape-town-and-maputo) that lowered the error by
15% with one week and 4% with two. The steps are in
[transfer to another network](docs/architecture.md#transfer-to-another-network). All file
formats are in [DATA.md](DATA.md).

## Python API

```python
import pandas as pd
from visu_predict import V20

model = V20.load("runs/<run-name>", device="cuda")                       # or the path of a v20.pt
readings = pd.read_csv("latest.csv", index_col=0, parse_dates=True)      # a row per 5 minutes, a column per sensor
table = model.forecast(readings)                                         # the next 12 steps, in the same form
```

One hour of readings is enough, with history it has to be the last 15 days. The networks can also be trained and used
one by one:

```python
import torch
from visu_predict import STTrainConfig, STTransformer, fit, load_checkpoint, load_st_benchmark

data = load_st_benchmark("data", "METR-LA", batch_size=16, device="cuda")
model = STTransformer(num_nodes=data.num_nodes, steps_per_day=data.steps_per_day)
results = fit(model, data, STTrainConfig(max_epochs=200, precision="bf16"),
              run_dir="runs/metr-la", device="cuda")
print(results["test"]["h12"])          # 60-minute MAE / RMSE / MAPE

# later: rebuild the trained model and forecast one batch
model, scaler, _ = load_checkpoint("runs/metr-la/best.pt", device="cuda")
batch = next(iter(data.test))          # x: (B, 12, N, 1) scaled readings, tod / dow: calendar indices
with torch.no_grad():
    forecast = scaler.inverse_transform(model(batch["x"], batch["tod"], batch["dow"]))   # (B, 12, N) mph
```

## Reproducing the published numbers

```bash
visu-predict download
visu-predict queue --queue configs/v19_runs.json --max-concurrent 1   # all 16 runs
visu-predict aggregate runs/
visu-predict calibrate runs/PEMS-BAY_v19_lags_s* --score test          # V19 + history
visu-predict ensemble runs/METR-LA_v19_s*
```

The queue skips finished runs and resumes interrupted ones, so it can simply be restarted
after a Colab disconnect. The metrics of the published runs are in [`results/`](results).

## Project layout

```
src/visu_predict/
├── data.py          # benchmark data pipeline: windows, splits, scaling, calendar, weather
├── model.py         # STTransformer (+ graph prior, transfer to other networks)
├── d2stgnn.py       # D2STGNN, the second network
├── v20.py           # V20: both networks as one model
├── training.py      # training loop, early stopping, checkpoints, evaluation, baselines
├── metrics.py       # masked MAE / RMSE / MAPE per horizon
├── benchmark.py     # train / baselines / evaluate commands
├── calibration.py   # correction of a trained model's forecasts
├── analysis.py      # seed statistics and ensembles
├── job_queue.py     # multi-run queue
├── weather.py       # ERA5 weather builder
├── download.py      # dataset download
├── cli.py           # `visu-predict` command
└── legacy/          # V18 TrafficTransformer (pip install "visu-predict[legacy]")
configs/                  # v19_runs.json: the runs behind docs/results.md; paper_runs.json: those of 0.2.0
notebooks/                # Colab notebook
results/                  # metrics of the published runs
tools/                    # check of the compiled training pass on finished runs
docs/                     # results, architecture, research
tests/                    # pytest suite (CPU, 1 to 2 min)
```

## Versions

- **`main`**: V20, package version 0.3.0 ([CHANGELOG](CHANGELOG.md)). V19 came with version 0.2.0.
- **Tag [`v0.1.0`](https://github.com/almo-intellect/visu-predict/tree/v0.1.0)**: the
  previous package (V14 encoder-decoder Transformer with optional GNN pre-encoder).
- **`COLAB_NOBASELINE_V*` branches**: snapshots of the Colab working folders. V19 there is
  the same model as `main`, in its original file layout.
- **`sota-upgrade`**: experimental extensions of the 0.1.0 package (mixture of experts,
  Mamba, patching, pre-training), not benchmarked under this protocol.

## Development

```bash
git clone https://github.com/almo-intellect/visu-predict && cd visu-predict
pip install -e ".[dev,legacy]"
pytest                 # 1 to 2 min on CPU; VISU_DATA_DIR=<data folder> adds the real-data checks
ruff check src tests tools
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, © Almo Intellect. See [LICENSE](LICENSE).

## Authors

- Lauro Mota (`lauro.mota@almo.co.mz`), primary author
