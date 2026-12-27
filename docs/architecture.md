# How VISU Predict works

The parts and how they fit together are drawn on the [front page](../README.md#how-it-works).

## V20: two networks in one model

V20 is the mean of two forecasts, one from V19 and one from [D2STGNN](#a-second-model-d2stgnn), half each. The two networks
work in different ways, so their errors differ and partly cancel out. The code is in
[`src/visu_predict/v20.py`](../src/visu_predict/v20.py).

```bash
visu-predict train --dataset METR-LA --model v20 --precision bf16
visu-predict train --dataset PEMS-BAY --model v20 --history-lags 288 2016 --precision bf16      # with history
visu-predict evaluate runs/<run>
visu-predict forecast runs/<run> --readings latest.csv --out next_hour.csv
```

- **Training.** One command trains both networks one after the other: V19 with the schedule of the
  [published runs](../configs/v19_runs.json), D2STGNN with its authors' settings in full precision. With `--history-lags`,
  V19 also reads those lags, and both networks get a [correction](#correction-after-training) with the last 14 days. Then the
  model is joined and scored on validation and test (`--no-test`: validation only). `--resume` goes on after an interruption.
  Options that belong to one of the networks are refused.
- **One file.** `v20.pt` has all it needs: weights, scaling, corrections, road graph and the names of the sensors. It holds only
  numbers and text, so opening it runs no code.
- **Forecasting.** `forecast` and `V20.forecast` take a table like the training data. An hour of readings is enough, with history
  it must reach back 14 days and two steps. 0, an empty cell and a missing row all mean "no reading". `--at` forecasts from an
  earlier time and ignores what came later. The forecasts are those of the benchmark, which a test checks.
- **From trained runs.** `visu-predict combine runs/<V19 run> runs/<D2STGNN run> --out v20.pt` joins networks that are trained
  already, and takes their corrections with history along. It also takes more than two runs and other weights (`--weights`).
- **What it needs.** The [adjacency matrix](../DATA.md#file-formats) of the roads. Weather and holidays cannot be used.
- **Effect.** Average test error 2.850 mph on METR-LA and 1.493 on PEMS-BAY, with history 1.440 there
  ([all numbers](results.md)). When to use history: it helps on PEMS-BAY. On METR-LA older readings as input make V20
  worse (2.673 instead of 2.658 on validation), and the history correction alone helps a little (2.653). So try it on validation.

## V19

V19 is a node-level spatio-temporal Transformer from the STAEformer family
(Liu et al., CIKM 2023), re-implemented with a few extensions. The code is in
[`src/visu_predict/model.py`](../src/visu_predict/model.py).

```mermaid
flowchart LR
    A["Last 12 readings<br/>of every sensor"] --> B["One token per<br/>(time step, sensor)"]
    B --> C["Temporal attention<br/>each sensor over its 12 steps<br/>(3 layers)"]
    C --> D["Spatial attention<br/>all sensors at each step<br/>(3 layers)"]
    D --> E["Per-sensor output head<br/>next 12 steps"]
```

Every (time step, sensor) pair becomes a 152-wide token, the concatenation of:

| Part | Size | Content |
|---|---|---|
| Value projection | 24 | the (z-scored) speed reading |
| Time-of-day embedding | 24 | one of 288 five-minute slots |
| Day-type embedding | 24 | day of the week, optionally "holiday" as an 8th type |
| Spatio-temporal adaptive embedding | 80 | learned per (input position, sensor): 12 × N × 80 |
| Weather embedding (optional) | 16 | city-level covariates, the same for all sensors |

The tokens pass through 3 temporal attention layers, where each sensor attends over its own
12 steps, and 3 spatial attention layers, where all sensors attend to each other at each
step. Each layer has 4 heads, a 256-wide feed-forward block, dropout 0.1 and post-LayerNorm.
A linear head then maps each sensor's 12 × 152 representation to its next 12 readings.
That head runs in fp32 even under mixed precision, because predictions are scaled back by
the speed standard deviation and bf16 rounding would add visible noise.

The model has 1.26 M parameters on METR-LA (207 sensors) and 1.37 M on PEMS-BAY (325).

**Fused attention.** PyTorch's fast attention kernels need a head size that is a multiple of
8, but 152 / 4 heads = 38. Heads are therefore zero-padded to 40 inside attention, with the
original 1/√38 scaling. The output is mathematically identical, and PyTorch can use its fused
kernels instead of a much slower fallback that builds every attention matrix in memory.

### Options

| Option | Effect | Measured effect on the benchmarks |
|---|---|---|
| `--history-lags 288 2016` | adds, for each input step, the reading from the same time yesterday and last week (only past data) | real gain on PEMS-BAY, none on METR-LA |
| `--graph-bias` | Graphormer-style spatial prior: a learned bias per head and shortest-path hop distance on the road graph, both directions, starting at zero | no gain, no harm |
| `--weather` | hourly weather embedded and broadcast to all sensors, with an availability flag | slightly worse (dry test periods) |
| `--holidays` | public holidays become an 8th day type | not measured on the benchmarks |
| `--norm-first` | pre-LayerNorm blocks | not used for the published runs |
| `--decoupled` | blocks of one spatial and one temporal layer replace "3 temporal, then 3 spatial", after D2STGNN. In each block a gate (from clock time, day and sensor) passes on the part of the signal that spreads between sensors. What spatial attention finds in it is subtracted, the rest goes through temporal attention, and the results of all six layers feed the forecast. 2.14 M parameters on METR-LA, 2.25 M on PEMS-BAY | experimental. 0.060 mph worse on METR-LA, it overfits |
| `--day-branch` | a small convolution network reads the last 24 hours of every sensor and adds to the forecast, after LHMformer. Gaps hold the last valid reading and are flagged. No training window is dropped. 1.72 M parameters on METR-LA, 1.83 M on PEMS-BAY. Such a model must be listed with one day of input | experimental. 0.190 mph worse on METR-LA: trained from scratch, the branch takes over the forecast. Added to a finished V19 it gains 0.006 |
| `--scaler observed` | the input mean and standard deviation come from the non-zero training readings only (METR-LA: 58.58 and 12.82 mph instead of 54.41 and 19.49). The zeros themselves stay in the inputs | 0.008 mph better on validation, 0.003 on test (METR-LA, five seeds): no clear gain |
| `--curriculum-batches 2000` | near steps first: the loss starts with step 1 and takes in one more step every 2,000 batches. Validation always covers all 12 steps | none (0.007 mph worse on METR-LA) |
| `--holdout-days 19` | the last 19 days of training windows are not trained on, nor are the 23 windows before them, which share readings with them. They come back as `data.holdout`, to fit a correction on days the model has not seen | the correction gains more, but the missing days cost 0.029 mph on PEMS-BAY: not worth it |
| `--health-windows 512` | after every epoch, forecasts 512 training windows and logs the share of readings above the forecast (`train_above`). At the end, `results.json` gets the typical miss per speed band (`bias`). Healthy: 49 to 51.5% above, and no band above 40 mph off by more than 0.15 mph (`max_abs_miss_above_40`, also in the last lines of the log). In slower traffic even a healthy model can miss by more. The 16 published runs have 48.3 to 51.9% and at most 0.23 mph | none, it only looks |
| `--no-test` | scores the validation split only, so that the test split stays unseen while variants are compared ([how to](#choosing-on-validation-scoring-test-once)) | none |

## The benchmark protocol

Everything follows the conventions of the published METR-LA / PEMS-BAY results, so numbers
are directly comparable:

- **Windows.** 12 steps in, 12 steps out, split 70 / 10 / 20 by window index as in DCRNN's
  `generate_training_data.py`. The test windows are the same as in the literature
  (METR-LA 6,850; PEMS-BAY 10,419).
- **Raw targets.** Zero readings are sensor faults. They stay in the data, are excluded from
  the loss and from every metric, and are never replaced by an average.
- **No leakage.** Inputs are z-scored with the mean and standard deviation of the training
  period only. History lags only reach back to data before the window.
- **Metrics.** Masked MAE, RMSE and MAPE on the original mph scale, at horizons 3, 6 and 12
  (15, 30, 60 minutes) and pooled over all 12 steps.

## Training recipe

The STAEformer recipe:

- **Loss and optimiser.** Masked MAE on the original scale, Adam with learning rate 1e-3,
  batch size 16.
- **Weight decay and learning-rate drops.** 3e-4 on METR-LA, with the learning rate falling
  ×0.1 at epochs 20 and 30. On PEMS-BAY, 1e-4 with drops at epochs 10 and 30.
- **Early stopping.** On validation MAE, with patience 30 (METR-LA) or 20 (PEMS-BAY).
  Training is capped at 200 / 300 epochs.

Every option can be overridden on the command line (`visu-predict train --help`). The published runs use a
shorter schedule with the same quality: `--epochs 24 --milestones 20 22` on METR-LA and
`--epochs 16 --milestones 10 14` on PEMS-BAY.

- **Checkpoints.** Each epoch writes `last.pt` (full state, for `--resume`) and, when
  validation improves, `best.pt`. Writes go through a temporary file, so an interrupted save
  never leaves a broken checkpoint. Both also store the model class, its configuration and
  the scaler, so `load_checkpoint()` and `visu-predict evaluate` can rebuild the model from
  one file.
- **Logs.** `train_log.txt` and `history.json` are flushed every epoch, so a run folder on
  Google Drive can be watched while it trains. `results.json` also records the package,
  PyTorch, CUDA and Python versions, the GPU and the source commit. Set `VISU_COMMIT` where
  the code is not a git checkout.
- **Speed.** `--precision bf16` is the fastest safe setting on recent GPUs. `--compile` saves
  another 9 to 18%, but see below. The final test pass always runs in full precision.
- **Several runs on one GPU** gain little or nothing: 6% with two runs on an RTX 5090, and a loss on
  an A100 with a slow processor. With NVIDIA's sharing service (`nvidia-cuda-mps-control -d`) three
  runs at once were 25% faster than one after the other. Four D2STGNN trainings at once, also with it, took 166
  minutes instead of about 230.
- **Processor.** V19 needs a fast one. A METR-LA step took 15.6 ms on an RTX 5090 with a 5.1 GHz
  processor and 39.5 ms on an A100 with a 2.1 GHz one.

## Training with `--compile`

`torch.compile` spoilt the training of version 0.2.0. In some PyTorch versions the compiled training
pass of V19 computes something else than the model that is evaluated, as soon as dropout is on.
Training then makes the weights right for the wrong pass, and the finished model is biased. No error
and no warning appears. Difference between the compiled and the plain training pass of two stored
models, in training loss (mph):

| PyTorch | METR-LA | PEMS-BAY | `--compile` in this package |
|---|---|---|---|
| 2.9.1, 2.10.0 | none | none | works |
| 2.11.0 | 0.007, bias 8.5 points | 0.111, bias 9.7 points | works: the faulty compiler step is switched off |
| 2.12.1 | 2.32 | 0.86 | refused |
| 2.13.0 | 0.57 | 0.71 | refused |
| 2.14.1, 2.15.0, 2.16.0 | none | none | works |

Tested on an NVIDIA A100. Check any other version before long training. The tool needs a finished run:

```bash
python tools/check_training_pass.py runs/<run> --data data --out check.json --parts loss,steps
```

How the fault was found: [experiments of December 2026](research/2026-12-v19-vs-sota/experiments.md).

## Correction after training

A model trained on absolute error should have half of the readings above its forecast and half
below, at every speed. Where it does not, a small network can repair the finished model:

```bash
visu-predict calibrate runs/PEMS-BAY_st_base_s43          # fit on training windows, score on validation
visu-predict aggregate runs/ --split val --corrected      # compare corrected runs
```

- **Inputs.** One sensor of one window at a time: the 12 forecasts and the 11 older readings,
  both minus the last valid reading, and the distance to the usual speeds of the sensor. For runs
  trained with history lags (or with `--history on`) also yesterday, last week, the last 14 days
  and the average of the training period, by clock time and never from the day of the target.
  A result with this history must be listed with 14 days of input.
- **Network.** Two hidden layers of 96, about 13,000 weights (23,000 with history), the same for
  all sensors. Its output is added to the forecast and starts at zero. Three networks with
  different seeds are averaged.
- **Fitting.** Masked absolute error on the model's own forecasts for 4,096 random training
  windows. `--fit-on holdout` takes the days that `--holdout-days` kept out of training instead,
  `--fit-from` the forecasts of another run. The last 23 windows of the period are left out,
  because they share readings with the next one.
- **Files.** `correction.pt` is enough to apply the correction later. `correction.json` has the
  errors and the forecast bias before and after. `--save-predictions` adds
  `val_predictions_corrected.npz`. The test split is read only with `--score test`.
- **Fitting again or not.** Every call fits a new correction and replaces the old one, unless
  `--frozen` is given. Then the stored one is scored as it is, and the command stops if its
  validation error has moved by more than 0.002.
- **Effect.** Without history it repairs a fault and brings no new skill: the published models of version
  0.2.0 improve from 2.979 to 2.948 (METR-LA) and from 1.583 to 1.550 (PEMS-BAY) on test, models trained
  without the fault hardly change. With history, on PEMS-BAY, it lowers the test error by 0.030 for a V19 that
  reads the last hour only (1.542 to 1.512), and by 0.006 for one that already reads older days (1.475 to 1.469).

In Python: `fit_correction(...)`, `Correction.apply(...)`, `save` and `load`, in
[`calibration.py`](../src/visu_predict/calibration.py).

## A second model: D2STGNN

[D2STGNN](https://arxiv.org/abs/2206.09112) (Shao et al., VLDB 2022) works differently from V19. V19 compares
all steps and all sensors with attention and forecasts all steps at once. D2STGNN follows the road graph and
moves through time step by step. So its errors differ, and the mean of the two is better than either:
[V20](#v20-two-networks-in-one-model). It can also be trained alone:

```bash
visu-predict train --dataset METR-LA --model d2stgnn --save-predictions
visu-predict ensemble runs/<D2STGNN run> runs/<V19 run>      # score the mean of the saved forecasts
```

- **How it works.** Five layers split the signal of every sensor in two. A gate (clock time, weekday, sensor)
  passes on the part that spreads between sensors. Graph convolutions over 3 steps model it, on one learned
  graph and on two graphs made from each window, upstream and downstream along the roads. What is left is the
  traffic of the sensor itself. A recurrent unit and attention along time model that. Both parts are carried
  into the future, one state for every 3 steps, and the forecast is made from the sum over all layers.
- **Settings.** Options that are left out follow the authors' settings for METR-LA: batch 32, Adam with
  learning rate 0.002 (halved after epochs 1, 30, 38, 46, 54, 62 and 70), weight decay 1e-5, clipping at 5,
  79 epochs. The loss starts with the first step and takes in one more every 6 epochs. On PEMS-BAY, as the
  authors do, the first 30 epochs cover all steps. Then the learning rate starts again and the near steps come
  first, with one more step every 3 epochs (`--curriculum-after 30`).
- **What it needs.** The adjacency matrix, `adj_<dataset>.pkl` or `.npy`. `--history-lags`, `calibrate`,
  `evaluate` and `aggregate` work as for V19. `--weather`, `--compile` (checked for V19 only) and the options
  of V19's network are refused.
- **Same network as the authors'.** [`d2stgnn.py`](../src/visu_predict/d2stgnn.py) was written after their
  code. With the same weights both give the same forecasts and gradients on METR-LA windows (to 1e-13 mph in
  double precision), and with dropout on the same average and spread.
- **Size and time.** 0.39 M parameters on METR-LA and 0.40 M on PEMS-BAY, less than a third of V19. The whole training takes
  37 and 78 minutes on an RTX 5090. A step takes 34 and 47 ms there (the authors' code: 58 and 91 ms).
- **History.** `visu-predict calibrate runs/<D2STGNN run> --history on` adds the last 14 days after training. Such a
  result must be listed with 14 days of input. Trained with `--history-lags 288 2016` on top, like V19, one D2STGNN gets better by
  another 0.013 mph on PEMS-BAY (1.467) and the average with one V19 by 0.003 (1.437).
- **Effect.** With one hour of input D2STGNN alone is more accurate than V19 on average, on PEMS-BAY with history the two
  are about equal. In both cases the average of the two beats both. On METR-LA with history V19 falls behind by 0.11, and
  the average is not certain to beat D2STGNN alone. Average test error, means over the seeds ([all numbers](results.md)):

  | | One V19 | One D2STGNN | Two V19 | V19 + D2STGNN | Two D2STGNN |
  |---|---|---|---|---|---|
  | METR-LA | 2.925 | 2.875 | 2.898 | 2.850 | **2.841** |
  | PEMS-BAY | 1.542 | 1.512 | 1.525 | 1.493 | 1.492 |
  | PEMS-BAY with history | 1.469 | 1.480 | 1.458 | **1.440** | 1.462 |

- **Which two to train.** On PEMS-BAY with history one of each, with one hour of input two D2STGNN or one of each. On METR-LA two
  D2STGNN are as good or better on average, with history, too; with one hour of input they are ahead at 15 minutes and the mix
  at 60. The pairs were compared after the test split had been scored, but validation says the same.

## Choosing on validation, scoring test once

Runs made with `--no-test` are compared on validation only. When the choice is final, the same
weights and the same corrections are scored on the test split:

```bash
visu-predict train --dataset METR-LA --seed 42 --no-test --save-predictions
visu-predict calibrate runs/<run> --save-predictions
visu-predict aggregate runs/ --split val --corrected      # choose

visu-predict evaluate runs/<run> --split test --record --save-predictions runs/<run>/test_predictions.npz
visu-predict calibrate runs/<run> --frozen --score test
visu-predict aggregate runs/                              # test means over seeds, also with --corrected
visu-predict ensemble runs/<run1> runs/<run2>
```

- **`evaluate`** reads the test split of such a run only with `--split test`. `--record` adds the
  metrics to `results.json`, where `aggregate` looks for them. It never replaces recorded ones.
- **`ensemble`** checks which split a prediction file belongs to and refuses the wrong one. `--weights` takes one
  weight per run; choose them with `--split val`.

## Transfer to another network

All weights except the sensor-specific embeddings are shared across sensors. A model
trained on a large network can therefore be moved to a new one, for example a city with
little history. The model to start from is on Hugging Face:

```bash
hf download almointellect/visu-predict --include "runs/PEMS-BAY_v19_s42/*" --local-dir .
```

```python
from visu_predict import V20, STTrainConfig, fit, load_checkpoint, load_st_benchmark
from visu_predict.v20 import Member

model, _, _ = load_checkpoint("runs/PEMS-BAY_v19_s42/best.pt")
target = load_st_benchmark("data", "MYCITY", scaler="observed", device="cuda")
model.adapt_to_graph(target.num_nodes, adj=target.adj)
fit(model, target, STTrainConfig(lr=3e-4, milestones=(60, 90)), run_dir="runs/mycity_transfer", device="cuda")

# one file for `visu-predict forecast mycity.pt --readings latest.csv`
V20([Member("v19", model, target.scaler, "observed")], target.sensor_ids, target.steps_per_day).save("mycity.pt")
```

`adapt_to_graph` re-initialises the node and adaptive embeddings, and the two sensor embeddings
of `--decoupled`, for the new sensor count. It keeps every attention and feed-forward layer, the
output head and the hop-distance bias tables.

- **When it is worth it.** In a [test with Cape Town](results.md#in-another-city-cape-town-and-maputo) a start from PEMS-BAY
  lowered the test error by 15% with one week of readings, by 3 to 4% with two to four weeks, and not with nine.
- **What it takes.** At least a week of readings to train on, and about another for validation. The standard split keeps only 10%
  for validation, two days of three weeks. With so little data set the shares yourself: `split_ratios=(0.4, 0.4, 0.2)` in
  `load_st_benchmark` makes eight, eight and four days of them. Without any training in the new city the model fails.
- **Train all weights.** `freeze_shared=True` trains only the new embeddings (and the graph-bias tables). In that test it was
  about as good as the mean of the same hour and weekday with one or two weeks of readings, and 11 to 14% worse with four or nine
  ([stage I](research/2026-12-v19-vs-sota/experiments.md#stage-i-24-december-2026-from-california-to-cape-town-and-maputo)).

Source and target must share the same time resolution (the time-of-day embedding has one entry
per slot of the day, 288 for 5-minute data) and the same input options: history lags,
holidays, weather and the one-day branch. For a city with hourly data, make hourly means of the
large network and train on them first (`visu-predict train --dataset PEMS-BAY-1H --scaler observed`):

```python
import pandas as pd

readings = pd.read_csv("data/PEMS-BAY.csv", index_col=0, parse_dates=True)
hours = readings.where(readings > 0).resample("1h")
hours.mean().where(hours.count() >= 6, 0).to_csv("data/PEMS-BAY-1H.csv")    # 0: fewer than 6 of 12 readings
```

The package names every step as if it were 5 minutes. With hourly data its "15 min", "30 min" and "60 min" are 3, 6 and 12 hours.

## Why V18 was replaced

V18 (`visu_predict.legacy`) treated sensors as features:

- **One token per time step.** All N sensors were packed into a single token, attended over
  the 12 tokens, mean-pooled, and mapped one vector to all 12 × N outputs.
- **No notion of sensors.** It had no sensor identity, no weights shared across sensors and
  no spatial reasoning.
- **Overfitting.** Train MAE was 1.33 against 2.20 on validation, and a larger model did
  worse (38 M parameters: validation loss 0.037 against 0.035 at 2.8 M).
- **Leaky evaluation.** Its evaluation replaced missing readings with sensor means and used
  time features that took values never seen in training, so its own scores were not
  comparable with the literature.

Under the standard protocol V18 scores 2.25 average MAE on PEMS-BAY. Repeating the last
reading scores 2.17.
