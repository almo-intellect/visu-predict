# VISU Predict

**English** · [Português (Portugal)](README.pt-PT.md)

[![CI](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almo-intellect/visu-predict/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/quickstart_colab.ipynb)
[![Models on Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-FFD21E?logo=huggingface)](https://huggingface.co/almointellect/visu-predict)
[![Demo on Hugging Face](https://img.shields.io/badge/Hugging%20Face-demo-FFD21E?logo=huggingface)](https://huggingface.co/spaces/almointellect/visu-predict-demo)

**Traffic forecasting for road sensor networks.** VISU Predict reads the last hour of
readings from every sensor (12 five-minute steps) and forecasts the next hour for all of
them at once. Its best model is **V20**: two networks that work as one, a spatio-temporal
Transformer (V19) and a network that follows the road graph (D2STGNN).

| You want to | Go to |
|---|---|
| **use the best model** | [three lines of Python, or one command](#use-the-best-model) |
| **train it on your own road network** | [two files and two commands](#train-it-on-your-own-road-network) |
| try it without installing anything | the [demo](https://huggingface.co/spaces/almointellect/visu-predict-demo) in your browser, or the [quick start in Colab](https://colab.research.google.com/github/almo-intellect/visu-predict/blob/main/notebooks/quickstart_colab.ipynb) |
| forecast every five minutes in your own service | [one file and a function](#a-forecast-every-five-minutes) |
| build the networks into another project | [the networks as plain PyTorch modules](#the-networks-in-your-own-code) |
| compare it with other models | [results](#results-at-a-glance), [leaderboard](#leaderboard), [all numbers](docs/results.md) |

## Use the best model

```bash
pip install "visu-predict @ git+https://github.com/almo-intellect/visu-predict"
visu-predict download --datasets METR-LA        # readings to try it with: four months, 73 MB, into ./data
```

```python
import pandas as pd
from visu_predict import V20

model = V20.from_pretrained("METR-LA")          # Los Angeles; "PEMS-BAY" is the San Francisco Bay Area
readings = pd.read_csv("data/METR-LA.csv", index_col=0, parse_dates=True)
table = model.forecast(readings, at="2012-06-20 17:00")      # 12 rows, 17:05 to 18:00, and a column per sensor, in mph
```

The model comes from [Hugging Face](https://huggingface.co/almointellect/visu-predict) (7 MB, PEMS-BAY 19 MB) and is downloaded once. A
forecast takes about 0.1 seconds on a desktop processor. The same as a command:

```bash
visu-predict forecast METR-LA --readings data/METR-LA.csv --at "2012-06-20 17:00" --out next_hour.csv
```

- **Live readings?** Leave out `at`: the forecast then starts after the newest row. METR-LA needs the last hour, PEMS-BAY the last 15 days.
- **The table:** a row per five minutes (local time in the first column) and a column per sensor, in mph. The columns carry the names in
  `model.sensors`: station numbers for METR-LA, `0` to `324` for PEMS-BAY ([which is which](DATA.md#benchmark-datasets)). `0`, an empty
  cell or a missing row mean "no reading".
- **Other sensors than these** need a training of their own, because the networks learn what every sensor is like. That is the next section.

## Train it on your own road network

Put two files into `data/`:

| File | Content |
|---|---|
| `MYCITY.csv` | your readings, in km/h or mph (the errors come out in the same unit): a row for every five minutes, a column per sensor, `0` or empty = no reading. A few months of them are good. [Three lines make it from an export](DATA.md#making-the-table-of-readings) |
| `adj_MYCITY.npy` | the road graph, [made from a table of driving distances](DATA.md#making-the-road-graph) |

```bash
visu-predict train --dataset MYCITY --model v20 --run-name mycity                  # both networks, trained and tested -> runs/mycity/
visu-predict forecast runs/mycity --readings data/MYCITY.csv --out next_hour.csv   # the hour after the last row
```

- **Is it any good?** The training ends with a table `TEST, V20`. `visu-predict baselines --dataset MYCITY` prints the same table for two simple
  methods: repeating the last reading, and the usual reading at this hour and weekday. V20 should have the lower MAE. It has been tested on US
  highways with 207 and 325 sensors, so on city streets or with few sensors this check matters.
- **No road graph?** Leave out `--model v20`. That trains V19 alone, which does without. To forecast with it, first make a model file of the
  run: `visu-predict combine runs/mycity --out mycity.pt`, then `visu-predict forecast mycity.pt --readings latest.csv`.
- **At least 15 days of readings before every forecast?** Then try `--history-lags 288 2016` (one day and one week in steps of five
  minutes) as well: V20 then also reads yesterday and last week, and corrects its forecasts with the last 14 days. That helped on PEMS-BAY and
  not on METR-LA. So train it both ways with `--no-test`, each with a `--run-name` of its own (a second training with the same name replaces
  the first), keep the one with the lower average MAE in the table `VALIDATION, V20`, and score that one with `visu-predict evaluate runs/<run-name> --split test`.
- **Only a few weeks of readings?** Start from a model of a large network: in a
  [test with Cape Town](docs/results.md#in-another-city-cape-town-and-maputo) that lowered the error by 15% with one week and 4%
  with two. The steps are in [transfer to another network](docs/architecture.md#transfer-to-another-network).
- **Time and hardware.** A full training needs a GPU: on an A100 or L4 one to a few hours for V19 and about twice as long for V20 at the
  size of METR-LA. `python -c "import torch; print(torch.cuda.is_available())"` must print `True`. If not, install a CUDA build of PyTorch
  ([pytorch.org](https://pytorch.org/get-started/locally/)), or the training runs on the processor. On such cards, add `--precision bf16`. No GPU?
  The [benchmark notebook](notebooks/benchmark_colab.ipynb) trains in Colab, also with your own two files. Avoid `--compile` for now: with some
  PyTorch versions it [spoils the training](docs/architecture.md#training-with---compile).

File formats are in [DATA.md](DATA.md). Weather and public holidays are inputs for V19 alone: V20 refuses them, and `forecast` cannot use a
network trained with them. Weather did not lower the error on either benchmark, so start without.

## A forecast every five minutes

Copy `v20.pt` from the run folder to your server. Besides the package it is all you need there, no training data and no GPU:

```python
from visu_predict import V20

model = V20.load("v20.pt")                      # once, when the service starts

def next_hour(readings):                        # every five minutes: the last two hours, with history the last 16 days
    table = readings.where(readings > 0).resample("5min").mean().rename(columns=str)    # also merges the hour that comes twice in autumn
    silent = [s for s in model.sensors if s not in table.columns]
    if len(silent) > len(model.sensors) / 2:    # so many cannot be silent: the columns have other names
        raise ValueError(f"no column for {len(silent)} of {len(model.sensors)} sensors, for example {silent[0]!r}")
    return model.forecast(table.reindex(columns=model.sensors))                         # a silent sensor gets an empty column
```

Hand over more rows than needed: older ones are ignored, but a table that begins too late is refused. `V20.from_pretrained("METR-LA")` works
in place of `V20.load`.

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
- **Against the field:** in the mean of the three errors, V20 is ahead of 23 of the 24 reviewed single models with
  comparable scoring on METR-LA, where Traffic Transformer (2020) has a lower one, and with history ahead of all 34 on
  PEMS-BAY. It is an average of two networks, so it does not count in a ranking of single models. There, V19 alone shares
  the 9th place on METR-LA.
- **Without history,** two trainings of D2STGNN, averaged, do [at least as well](docs/results.md#which-models-to-average)
  on average as the pair of V20.
- **On Hugging Face:** [the trained models](https://huggingface.co/almointellect/visu-predict), one file per network, and all 17 trainings
  behind these numbers.
- **Trained again in December 2026.** For V19, version 0.2.0 reported 2.70 / 3.01 / 3.38 and 1.35 / 1.65 / 1.90,
  because `--compile` had [spoilt its training](docs/architecture.md#training-with---compile).

Full tables (RMSE, MAPE, seed spread), the comparison with published models, the ranking and
the ablations are in **[docs/results.md](docs/results.md)**. How V19 compares with the state of the art, and
what was tried to improve it, is in the
[research of December 2026](docs/research/2026-12-v19-vs-sota/README.md).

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
step. The dashed parts come with history (`--history-lags 288 2016`). Together they help on PEMS-BAY and not on
METR-LA, where the correction alone helps a little ([numbers](docs/architecture.md#v20-two-networks-in-one-model)):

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

## Leaderboard

The best published models on each benchmark (places 1 to 10), and where V20 and V19 stand. Test MAE in mph (lower is better), sorted by the
mean of the three errors. As of December 2026.

**METR-LA**

| # | Model | Input | 15 / 30 / 60 min | Mean |
|:-:|---|---|:-:|:-:|
| 1 | [Traffic Transformer](https://doi.org/10.1111/tgis.12644) (Transactions in GIS 2020) | 1 hour, 1 day, 7 days | 2.43 / 2.79 / 3.28 | 2.83 |
| – | **V20** (this project, two networks) | 1 hour | **2.55 / 2.88 / 3.28** | **2.90** |
| 2 | [AutoSTS](https://doi.org/10.1145/3511808.3557243) (CIKM 2022) | 1 hour | 2.57 / 2.89 / 3.28 | 2.91 |
| 3 | [D2STGNN](https://arxiv.org/abs/2206.09112) (VLDB 2022) | 1 hour | 2.56 / 2.90 / 3.35 | 2.94 |
| 3 | [FUSE-Traffic](https://arxiv.org/abs/2510.16053) (ACM SIGSPATIAL 2025) | 1 hour, event reports | 2.53 / 2.90 / 3.39 | 2.94 |
| 5 | [MLCAFormer](https://doi.org/10.1371/journal.pone.0331139) (PLOS One 2025) | 1 hour | 2.62 / 2.93 / 3.30 | 2.95 |
| 5 | [ST-MambaSync](https://arxiv.org/abs/2404.15899) (Information Fusion 2025) | 1 hour | 2.63 / 2.91 / 3.31 | 2.95 |
| 5 | [TESTAM](https://arxiv.org/abs/2403.02600) (ICLR 2024) | 1 hour | 2.54 / 2.96 / 3.36 | 2.95 |
| 8 | [LHMformer](https://github.com/viciousness-light/LHMformer) (CIKM 2025) | 1 day | 2.62 / 2.95 / 3.31 | 2.96 |
| 9 | [HimNet](https://arxiv.org/abs/2405.10800) (KDD 2024) | 1 hour | 2.60 / 2.95 / 3.37 | 2.97 |
| – | **V19** (this project) | 1 hour | **2.64 / 2.95 / 3.33** | **2.97** |
| 10 | [ST-SSDL](https://arxiv.org/abs/2510.04908) (NeurIPS 2025) | 1 hour, weekly means | 2.60 / 2.96 / 3.37 | 2.98 |
| 10 | [STEP](https://arxiv.org/abs/2206.09113) (KDD 2022) | 7 days | 2.61 / 2.96 / 3.37 | 2.98 |

**PEMS-BAY**

| # | Model | Input | 15 / 30 / 60 min | Mean |
|:-:|---|---|:-:|:-:|
| – | **V20 with history** (this project, two networks) | 14 days | **1.23 / 1.50 / 1.73** | **1.49** |
| 1 | [kNN-MTS](https://arxiv.org/abs/2505.11625) (IEEE TNNLS 2024) | 7 days, training data | 1.23 / 1.52 / 1.74 | 1.50 |
| 2 | [LMHR](https://arxiv.org/abs/2505.14737) (IEEE TAI 2025) | 7 days | 1.25 / 1.53 / 1.75 | 1.51 |
| 2 | [STD-MAE](https://arxiv.org/abs/2312.00516) (IJCAI 2024) | 3 days | 1.23 / 1.53 / 1.77 | 1.51 |
| – | **V19 with history** (this project) | 14 days | **1.27 / 1.53 / 1.75** | **1.52** |
| 4 | [Traffic Transformer](https://doi.org/10.1111/tgis.12644) (Transactions in GIS 2020) | 1 hour, 1 day, 7 days | 1.22 / 1.59 / 1.77 | 1.53 |
| 4 | [STEP](https://arxiv.org/abs/2206.09113) (KDD 2022) | 7 days | 1.26 / 1.55 / 1.79 | 1.53 |
| – | **V20** (this project, two networks) | 1 hour | **1.25 / 1.55 / 1.82** | **1.54** |
| 6 | [AutoSTF](https://arxiv.org/abs/2409.16586) (KDD 2025) | 1 hour | 1.27 / 1.56 / 1.81 | 1.55 |
| 6 | [D2STGNN](https://arxiv.org/abs/2206.09112) (VLDB 2022) | 1 hour | 1.24 / 1.55 / 1.85 | 1.55 |
| 6 | [LHMformer](https://github.com/viciousness-light/LHMformer) (CIKM 2025) | 1 day | 1.28 / 1.57 / 1.80 | 1.55 |
| 9 | [AutoSTS](https://doi.org/10.1145/3511808.3557243) (CIKM 2022) | 1 hour | 1.28 / 1.57 / 1.83 | 1.56 |
| 9 | [HimNet](https://arxiv.org/abs/2405.10800) (KDD 2024) | 1 hour | 1.27 / 1.57 / 1.84 | 1.56 |
| 9 | [ST-SSDL](https://arxiv.org/abs/2510.04908) (NeurIPS 2025) | 1 hour, weekly means | 1.26 / 1.57 / 1.86 | 1.56 |
| 9 | [STGM](https://github.com/Mouradost/STGM) (Expert Systems with Applications 2023) | 1 hour | 1.25 / 1.58 / 1.86 | 1.56 |

- **Positions** count published models only: peer-reviewed, with the values of their own papers and the same scoring rule. The
  [full leaderboard](docs/leaderboard.md) has all 24 on METR-LA and all 34 on PEMS-BAY.
- **Our rows have no position.** V20 is two networks in one, while the others are single models, and our results are not
  peer-reviewed.
- **Other papers report lower errors than V20,** for example [ST-Hyper](https://arxiv.org/abs/2509.02217) (CIKM 2025) with
  2.49 / 2.86 / 3.27 on METR-LA. They have no position because they are not peer-reviewed, use another scoring rule or cannot be
  checked. The full leaderboard [names them all, with the reasons](docs/leaderboard.md#not-ranked).
- **Small differences mean little.** One or two hundredths of a mph separate many neighbours. When another team trains the same
  model again, the result often moves by more.

## The networks in your own code

For forecasts you do not need this: `model.forecast(table)` does it all. But a V20 also gives you its two networks as plain PyTorch modules,
each with its scaling:

```python
import torch
from visu_predict import V20

v19, d2stgnn = V20.from_pretrained("METR-LA").members

speeds = torch.full((1, 12, 207), 60.0)             # (windows, steps, sensors) in mph, 0 = no reading
slot = torch.arange(96, 108)[None]                  # five-minute slot of the day: 96 is 08:00
weekday = torch.zeros(1, 12, dtype=torch.long)      # 0 is Monday

with torch.no_grad():
    parts = [m.scaler.inverse_transform(m.network(m.scaler.transform(speeds)[..., None], slot, weekday)) for m in (v19, d2stgnn)]
forecast = sum(parts) / 2                           # (1, 12, 207): the next hour. This mean is V20
```

This is V20 where it reads the last hour, as for METR-LA. With history (PEMS-BAY, `--history-lags`), V19 also takes the readings of yesterday
and last week, and both forecasts are corrected afterwards.

To build the networks into another project, copy [`model.py`](src/visu_predict/model.py) (V19, `STTransformer`) and
[`d2stgnn.py`](src/visu_predict/d2stgnn.py) (`D2STGNN`) into one package folder. They need PyTorch and NumPy only, and are under the MIT
License. The trained weights are in `v20.pt`, which opens without the package:

```python
saved = torch.load("v20.pt", map_location="cpu", weights_only=True)     # saved["sensors"]: the order of the sensors
for m in saved["members"]:                                              # m["scaler"]: mean and standard deviation of the readings
    network = build_model(m["model_class"], m["model_config"], adj=saved["adj"].numpy())            # from model.py
    network.load_state_dict(m["weights"])
```

Training from Python, one network at a time:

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

## Commands

| Command | What it does |
|---|---|
| `visu-predict download` | Fetch the METR-LA / PEMS-BAY input files ([DATA.md](DATA.md)) |
| `visu-predict baselines --dataset D` | Score persistence and the historical average |
| `visu-predict train --dataset D --model v20` | Train V20 and report test metrics (without `--model`: V19 alone) |
| `visu-predict forecast METR-LA --readings F.csv` | Forecast the next hour of every sensor, with the trained model or a V20 of yours |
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
| `--weather`, `--holidays` | extra inputs for V19 alone, not for V20 and `forecast` |
| `--graph-bias` | road-graph attention prior |
| `--model d2stgnn` | train [D2STGNN](docs/architecture.md#a-second-model-d2stgnn), a road-graph network to average with V19 |
| `--model legacy` | train V18 under the same protocol |
| `--epochs`, `--lr` | override the training recipe |
| `--no-test` | score validation only, so the test split [stays unseen](docs/architecture.md#choosing-on-validation-scoring-test-once) while variants are compared |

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
├── hub.py           # the trained models on Hugging Face, by name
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
DATA.md                   # file formats, how to make the road graph, your own data
configs/                  # v19_runs.json: the runs behind docs/results.md; paper_runs.json: those of 0.2.0
notebooks/                # quick start and benchmark, for Colab
results/                  # metrics of the published runs
tools/                    # check of the compiled training pass on finished runs
docs/                     # results, architecture, research
tests/                    # pytest suite (CPU, 1 to 2 min)
```

## Versions

- **`main`**: V20, package version 0.4.0 ([CHANGELOG](CHANGELOG.md)). V19 came with version 0.2.0.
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
