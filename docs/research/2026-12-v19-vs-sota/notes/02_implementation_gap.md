# 02. Why does V19 score worse than STAEformer's paper?

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: implementation-gap. Date: 22 December 2026. All errors are test MAE in mph unless stated. "Average" means all 12 steps pooled.

## 1. Short answer

| Possible cause | Share of the gap | How sure |
|---|---|---|
| Model code | none. Same weights give the same output within 0.00002 mph | measured |
| Metric code | none. The official metric functions give V19's scores to 4 decimals | measured |
| Data and windows | none. METR-LA is bit-identical. PEMS-BAY differs in 521 cells, worth 0.00001 mph | measured |
| bf16 at test time | below 0.001 mph (and V19 tests in full precision anyway) | measured |
| bf16 in training | no sign of harm | measured here, plus outside runs |
| Reporting | the paper gives one number per cell and names no repeats. V19 reports a mean of three seeds | read in the paper |
| Seed luck and training recipe | all that is left: about 0.045 mph (1.5%) on METR-LA and 0.049 mph (3%) on PEMS-BAY | the split between the two is **not settled** |

The two gap figures compare V19's three-seed average with the average in the STAEformer authors' own training log (2.979 against 2.934, and 1.583 against 1.534). The paper itself gives no average for these data sets.

Two readings of the last row remain. Both fit part of the evidence.

- **Reading A: V19 is a normal STAEformer, and the published numbers are good single runs.** An outside paper (SAGT) ran the official model code with three seeds on both data sets. Its means are V19's means: 2.99 against 2.98, and 1.57 against 1.58.
- **Reading B: a recipe detail holds V19 back.** Four single runs with the original recipe on METR-LA all beat all three V19 runs. One outside project reports five seeds at the paper's level, with a very small spread, using settings close to V19's.

The main setting that separates that five-seed project from V19 is the **input scaler**. It computes mean and standard deviation from observed readings only. V19 and the official code include the zeros that mean "missing". The project also trains without `torch.compile`, so the scaler is the first suspect, not a proven cause. It is the cheapest thing to try (section 7).

## 2. What I read

| Source | Link | What it gave |
|---|---|---|
| Official code, commit fc49d39 | https://github.com/XDZhelheim/STAEformer | model, recipe, loader, and the data arrays themselves |
| Its 27 issues and all comments | https://github.com/XDZhelheim/STAEformer/issues | the author on input channels, seeds and checkpoints |
| Paper, version 5 | https://arxiv.org/abs/2308.10425 | Table 1 and section 4.1 |
| The authors' own benchmark, commit 2db4de3 | https://github.com/XDZhelheim/Torch-MTS | full training logs, seed 233 |
| BasicTS, branch v0.5.8 | https://github.com/GestaltCogTeam/BasicTS/tree/v0.5.8/baselines/STAEformer | configuration only. Its result table has no STAEformer column |
| SAGT paper and code | https://arxiv.org/abs/2610.25140 , https://github.com/Ahghaffari/sagt | three seeds of the official model on both data sets |
| City-Scale-AI | https://github.com/iab131/City-Scale-AI | five seeds on METR-LA |
| SpeedCast-LA, pull request 7 | https://github.com/MorningMartin111/SpeedCast-LA/pull/7 | one bf16 run with its full history |
| STKAN paper | https://arxiv.org/abs/2607.13108 | one BasicTS re-run on both data sets |
| Thesis benchmark | https://github.com/auth889-ai/thesis/blob/HEAD/results/forecasting/benchmark.md | one BasicTS re-run on METR-LA |
| ST-GFM paper | https://arxiv.org/abs/2611.03512 | a re-run that **cannot be used** (section 6) |
| STAEformer collapse report | https://arxiv.org/abs/2610.22630 , Appendix B | the original layout can fail to train on another task |

## 3. Line-by-line comparison

Official = `XDZhelheim/STAEformer` at fc49d39. V19 = `pack/repo/src/visu_predict`. "yaml" = `model/STAEformer.yaml`.

| # | Topic | Official | V19 | Could it move the error? |
|---|---|---|---|---|
| 1 | **Input of the value projection** | 3 channels: scaled speed, raw time of day (0 to 1), raw weekday (0 to 6). yaml:28, 65; `model/STAEformer.py`:200-202 | 1 channel: scaled speed. `data.py`:515, `model.py`:218, 264 | **Different.** Could help V19. Evidence is mixed (section 5) |
| 2 | Start scale of that layer | weights within ±0.58 | within ±1.0 (follows from row 1) | Different. Direction unknown |
| 3 | Time-of-day slot | floor(tod x 288). `STAEformer.py`:205-207 | from the clock. `data.py`:170-172 | Same for all 288 slots, checked on both data sets |
| 4 | Weekday coding | Monday = 0. `STAEformer.py`:210-212 | same. `data.py`:173 | Same, checked |
| 5 | Adaptive embedding | 12 x N x 80, Xavier uniform. `STAEformer.py`:165-168 | same. `model.py`:228-231 | Same |
| 6 | Attention | separate Q, K, V with bias, explicit softmax, scale 1/sqrt(38). `STAEformer.py`:30-34, 56-67 | one joint layer, heads padded 38 to 40, fused kernel, same scale. `model.py`:64-67, 74-94 | Same function, measured |
| 7 | Start weights of attention | within ±0.081 | within ±0.081. `model.py`:66 | Same distribution, measured |
| 8 | Feed-forward | 256, ReLU. `STAEformer.py`:84-88 | same. `model.py`:104 | Same |
| 9 | Normalisation | LayerNorm after each block. `STAEformer.py`:98-105 | same. `model.py`:117-118 | Same |
| 10 | Dropout | 0.1 after attention and after feed-forward, none on attention weights. `STAEformer.py`:91-92 | same. `model.py`:107-108 | Same |
| 11 | Output head | one linear layer, 12 x 152 to 12. `STAEformer.py`:171-173, 232-240 | same, kept in fp32. `model.py`:258, 289-296 | Same |
| 12 | Loss | masked MAE in mph. `lib/utils.py`:32-43 | same. `metrics.py`:102-114 | Same to 0.000002 |
| 13 | Scaler | all training windows, zeros included. `lib/data_prepare.py`:43 | all training rows, zeros included. `data.py`:425-427 | Same in practice: 54.4059 / 19.4937 against 54.4055 / 19.4949, and 62.7357 / 9.4382 against 62.7376 / 9.4342 |
| 14 | Optimiser | Adam, 1e-3, epsilon 1e-8, L2 decay on every parameter. `model/train.py`:287-292 | same. `training.py`:107-111 | Same |
| 15 | Weight decay | 3e-4 / 1e-4. yaml:13, 52 | same. `benchmark.py`:33-36 | Same |
| 16 | Learning-rate drops | after epochs 20, 30 / 10, 30. yaml:14, 53; `train.py`:94 | same. `benchmark.py`:34-35, `training.py`:280-281 | Same |
| 17 | Gradient clipping | none (commented out). yaml:21 | none. `training.py`:46 | Same |
| 18 | Batch size | 16. yaml:16, 55 | 16. `cli.py`:51 | Same |
| 19 | Last short batch | kept. `data_prepare.py`:63-65 | dropped: 6 of 23,974 and 1 of 36,465 windows per epoch. `data.py`:499-503 | No |
| 20 | Epoch limit, patience | 200 / 30 and 300 / 20. yaml:17-18, 56-57 | same. `benchmark.py`:34-35 | Same |
| 21 | Validation score that picks the epoch | mean of batch losses. `train.py`:31-44 | pooled over all valid readings. `training.py`:277-278 | Different. May pick a neighbouring epoch. No direction |
| 22 | Improvement margin | any | 0.00001. `training.py`:283 | No |
| 23 | **Precision** | fp32 | bf16 in training and validation. `training.py`:98-104, 251-253, 277 | Different. No harm found (section 4) |
| 24 | **torch.compile** | no | yes. `training.py`:211, `configs/paper_runs.json` | Different. Evaluation is right (section 4). Training on a GPU could not be checked |
| 25 | TF32 matrix products | no | allowed. `training.py`:205-208 | Only the output head. No effect expected |
| 26 | **Seed** | drawn at random, set before the model is built, never printed. `train.py`:222-223, 241 | `--seed` is set inside `fit` (`training.py`:203), after the model is built (`benchmark.py`:157) | Different. V19's start weights are random and unrecorded. It breaks repeatability, not the mean error |
| 27 | Test pass | best weights, full precision. `train.py`:151, 185-211 | same. `training.py`:312-323 | Same |
| 28 | Metrics | `lib/metrics.py`:15-47 | `metrics.py`:38-54 | Same to 4 decimals |
| 29 | Windows and split | `index.npz` | `data.py`:187-206 | Identical: 23,974 / 3,425 / 6,850 and 36,465 / 5,209 / 10,419 |
| 30 | Data values | `data.npz` | CSV files | METR-LA identical. PEMS-BAY: 521 cells differ (section 4) |

**The paper and the official code disagree on row 1.** The paper says the input has one feature ("equals 1 in our case", section 2). The code feeds three. A reader asked about it in issue 3. The author answered that the paper's description "is not accurate" and that the code uses all features by default. V19 followed the paper.

## 4. Measurements

### 4.1 Same weights, same output

I copied the official model's weights into V19's `STTransformer` and compared both on random inputs (CPU, fp32, dropout off).

| Sensors | Input channels | Largest output difference | Loss, official / V19 | Largest relative gradient difference |
|---|---|---|---|---|
| 207 | 3 | 0.000023 mph | 22.255314 / 22.255312 | 0.0001 |
| 207 | 1 | 0.000023 mph | 24.994888 / 24.994888 | 0.00003 |
| 325 | 3 | 0.000024 mph | 26.357954 / 26.357952 | 0.0004 |
| 325 | 1 | 0.000023 mph | 24.403990 / 24.403988 | below 0.000001 |

Parameter counts match too: 1,258,980 with 3 channels and 1,258,932 with 1. After 20 Adam steps the two losses still agree: 17.6365 against 17.6363, and 17.5065 against 17.5052. **V19 is a correct re-implementation.**

### 4.2 bf16 against fp32

Trained V19 checkpoints (seed 42), evenly spaced test windows, CPU bf16 autocast.

| Data set | Windows | MAE fp32 | MAE bf16 | Difference | Mean change of a prediction |
|---|---|---|---|---|---|
| METR-LA | 400 | 2.97059 | 2.97005 | -0.00054 (standard error of the window mean 0.00024) | 0.019 mph |
| PEMS-BAY | 320 | 1.56662 | 1.56666 | +0.00004 (0.00009) | 0.010 mph |

The largest change at any single horizon is 0.0009 mph. The stored GPU predictions give the same MAE as CPU fp32 within 0.0001.

For training, the gradient matters more than the output. I compared one batch in bf16 and fp32, and two different batches in fp32 (METR-LA, batch 16, dropout off).

| Weights | Relative gradient error from bf16 | Relative change from drawing another batch |
|---|---|---|
| fresh | 0.6% | 72% |
| trained | 3.1% | 50% |

bf16 noise is 16 to 130 times smaller than ordinary batch noise. Two outside projects also trained in bf16 and reached the level of the paper and its authors' log, one on the test set and one on validation only (section 5).

### 4.3 Compiled validation is right

Two other agents recomputed validation MAE without compile, in fp32, on every second or third window (`work/recipe/out/valpred.log`, `work/our-errors/val_pred.log`). The values the compiled bf16 runs recorded agree within 0.0015 on every second window: METR-LA 2.7760 against 2.7761 (seed 42) and 2.8089 against 2.8075 (seed 44); PEMS-BAY 1.5290 against 1.5298 (seed 42) and 1.5971 against 1.5986 (seed 43). So compile did not break the forward pass or leave dropout on.

### 4.4 Data

The official repository ships its arrays, so no large download was needed.

- **METR-LA.** All 7,094,304 values are identical, including 575,302 zeros. Windows, time slots and weekdays are identical.
- **PEMS-BAY.** 521 of 16,937,700 cells differ. The official file has zeros there. Our CSV has plausible speeds (63 to 69 mph in the examples I looked at), so the gaps were filled somewhere upstream. They sit in four rows: 2017-04-20 01:40, 2017-05-05 19:55, 2017-05-09 20:35 and 2017-06-15 01:00. Only the last one is in the test period (217 cells).
- **Effect on V19's PEMS-BAY score:** 1.552188 with our labels, 1.552177 with the official labels.

### 4.5 The three seeds

- `--seed` does not fix the start weights (row 26). Each Python process starts PyTorch's generator at a different value; I saw three different values in three starts.
- The final weights of different seeds are practically uncorrelated (temporal attention |r| at most 0.005). So the three runs did start from different weights.
- **Seed 42 on PEMS-BAY equals the paper:** 1.309 / 1.617 / 1.881 against 1.31 / 1.62 / 1.88. The other two seeds stay at 1.37 to 1.38 / 1.66 to 1.67 / 1.91.

## 5. What others get when they run STAEformer

### METR-LA

| Run | Seeds | Value input | Scaler | Precision, compile | 15 / 30 / 60 min | Average | Best validation |
|---|---|---|---|---|---|---|---|
| Paper, Table 1 | not stated | 3 (code) | all readings | fp32, no | 2.65 / 2.97 / 3.34 | not given | not given |
| Authors' log | 1 (seed 233) | 3 | all readings | fp32, no | 2.654 / 2.960 / 3.346 | 2.934 | 2.754 |
| STKAN, in BasicTS | 1 | 3 (default) | all readings (default) | not stated | 2.65 / 2.96 / 3.33 | 2.93 | not given |
| Thesis, in BasicTS | 1 | 3 (default) | all readings (default) | not stated | 2.674 / 2.985 / 3.350 | not given | not given |
| **SAGT** | 3 | 3 | all readings | fp32, no | 2.72 ± 0.05 / 3.03 ± 0.07 / 3.38 ± 0.06 | 2.99 ± 0.05 | not given |
| **City-Scale-AI** | 4 (5 for validation) | 1 | **observed only** | bf16, no | 2.652 ± 0.007 / 2.963 ± 0.005 / 3.343 ± 0.004 | 2.933 (one seed) | 2.734 ± 0.008 |
| SpeedCast-LA | 1 | 1 | **observed only**, gaps filled with the last reading | bf16, no | test not run | not run | 2.737 |
| **V19** | 3 | 1 | all readings | bf16, yes | 2.698 ± 0.032 / 3.008 ± 0.020 / 3.382 ± 0.015 | 2.979 ± 0.023 | 2.785 ± 0.020 |

### PEMS-BAY

| Run | Seeds | 15 / 30 / 60 min | Average |
|---|---|---|---|
| Paper, Table 1 | not stated | 1.31 / 1.62 / 1.88 | not given |
| Authors' log | 1 (seed 233) | 1.300 / 1.598 / 1.855 | 1.534 |
| STKAN, in BasicTS | 1 | 1.30 / 1.61 / 1.87 | 1.54 |
| **SAGT** | 3 | 1.33 ± 0.01 / 1.64 ± 0.02 / 1.91 ± 0.02 | 1.57 ± 0.02 |
| **V19** | 3 | 1.352 ± 0.039 / 1.648 ± 0.027 / 1.902 ± 0.018 | 1.583 ± 0.027 |

### What this says

1. **The paper's number is reachable, so it is not an error.** The authors' own later log repeats it.
2. **It is not a mean of several runs, as far as the paper says.** The paper does not mention seeds or repeats. In issue 5 (a thread that began with the PEMS03 data set) a user wrote that seeds change the result clearly. The author replied that this is normal, and that one casual run while tidying the repository came out better than the paper. Another user there found his METR-LA run "basically consistent" with the paper, without giving numbers. In issue 23 the author advised trying several seeds, and called every value inside that range valid.
3. **For Reading A:** SAGT used the official model file (I compared the two files: only comments and unused arguments differ), the official arrays, windows and scaler. Its three-seed means equal V19's.
4. **Against Reading A:** SAGT did not use the original recipe. It dropped the learning rate at epochs 25, 45 and 65, clipped gradients at 5, and used weight decay 3e-4 on PEMS-BAY as well. Its pipeline also treats some models badly: MegaCRN gets 4.19 on METR-LA there and 2.98 in the STAEformer authors' log.
5. **For Reading B:** on METR-LA the four single runs with the original or BasicTS recipe beat every V19 run at every horizon. The chance of that by luck is 1 in 35. Single published runs may be selected, though.
6. **City-Scale against V19:** every V19 run is worse than every City-Scale run. The difference is 0.051 ± 0.012 on validation and 0.038 ± 0.009 at 60 minutes (chance of that ordering by luck: 1 in 56). It is not caused by City-Scale's slightly shorter test set. On its 6,832 windows V19 scores 2.982, a little worse than on all 6,850.

### What still differs between V19 and City-Scale

Both use speed only, bf16, batch 16 and the same learning-rate drops. Three things are left: the scaler, `torch.compile`, and trivial loader details.

| METR-LA training part | All readings (V19) | Observed readings only |
|---|---|---|
| Mean / standard deviation | 54.41 / 19.50 mph | 58.58 / 12.82 mph |
| Spread of real speeds after scaling | 0.66 | 1.00 |
| A missing reading enters as | -2.79 | -4.57 |

This is only a change of scale, so the model can represent the same things either way. It changes training: one step of the output layer moves the forecast 1.5 times less, and weight decay acts 1.5 times more strongly relative to the loss. That could make the first epochs calmer. This explanation is reasoning, not a measurement. **On PEMS-BAY there are no zeros, so this change does nothing there.**

## 6. A trap: ST-GFM's "60 minutes" is not step 12

ST-GFM (arXiv 2611.03512, Table 8) reports STAEformer re-trained at 2.55 / 2.86 / 3.21, and its own model at 1.576 for "60 minutes" on PEMS-BAY. I tested its definition with the simplest forecast, repeating the last reading.

| Repeat the last reading | "15 / 30 / 60 min" |
|---|---|
| ST-GFM, PEMS-BAY | 1.301 / 1.649 / 2.173 |
| Our data, **mean of steps 1-3 / 1-6 / 1-12** | 1.298 / 1.647 / 2.173 |
| Our data, error at step 3 / 6 / 12 | 1.593 / 2.175 / 3.044 |
| ST-GFM, METR-LA | 3.557 / 4.153 / 5.145 |
| Our data, mean of steps 1-3 / 1-6 / 1-12 | 3.555 / 4.149 / 5.140 |
| Our data, error at step 3 / 6 / 12 | 4.017 / 5.094 / 6.795 |

(METR-LA rows repeat the raw last reading, PEMS-BAY rows the last observed one. On PEMS-BAY the choice changes the means by 0.004 at most.)

Its persistence row is an average up to the horizon. If its own row is built the same way, its 1.576 compares with STAEformer's 12-step average of 1.534, so it is worse, not better. Do not use this paper's numbers, including its STAEformer re-run.

## 7. The cheapest experiment

### Short runs are enough to screen

I checked the 16 stored V19 runs. The best validation MAE in the two epochs after the first learning-rate drop predicts the final best validation MAE: correlation 0.97 on METR-LA and 0.99 on PEMS-BAY. It is only 0.017 and 0.009 higher on average. So a screening run needs **22 epochs on METR-LA and 12 on PEMS-BAY**, not 31 to 67.

V19's reference values at that point (validation, pooled):

| | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| METR-LA, epochs 21-22 | 2.776 | 2.771 | 2.830 | 2.792 |
| PEMS-BAY, epochs 11-12 | 1.541 | 1.611 | 1.601 | 1.584 |

### Step 1: observed-only scaler, METR-LA, three seeds

- 3 runs x 22 epochs x 55 s (A100 timing from the facts sheet) = 1.0 GPU hour, about USD 0.40 to 0.55.
- Adopt it if all three runs are at or below 2.755 on validation. City-Scale reports 2.734 for full runs. The authors' log has 2.754.
- This is the best value. It tests an improvement and explains the gap at the same time.

### Step 2: V19 in "official mode", both data sets, three seeds

- Three input channels, no compile, everything else as now. The official repository is not needed, because section 4.1 shows the code is equivalent.
- 6 short runs. Without compile the speed is unknown. The authors' log took 99 s and 277 s per epoch (fp32, RTX 5000 Ada). Taking those as a rough ceiling gives 4.6 GPU hours, USD 1.6 to 2.5.
- If the runs reach about 2.75 and 1.55, Reading B is right: keep the change. If they scatter around 2.79 and 1.58, Reading A is right: stop looking for bugs.
- **Limit:** three seeds can only show a clear pattern, not prove a 0.045 difference. With V19's spread of 0.033 that would take about ten seeds per side.

### Step 0, five minutes on the rented GPU

Compare compiled and plain V19 on the same weights and batch, with dropout off: output, loss and gradients. It is the one check that needs a GPU.

## 8. Candidates

| Id | Change | Expected on METR-LA | Expected on PEMS-BAY | Confidence |
|---|---|---|---|---|
| I-C1 | Fit the scaler on observed readings only | 0 to -0.05 | 0 | medium |
| I-C2 | Calendar channels in the value projection, as in the official code | +0.01 to -0.04 | +0.01 to -0.05 | low |
| I-C3 | Start three seeds, continue only the best on validation after the first drop | -0.01 to -0.04 against the mean of seeds | -0.01 to -0.03 | medium |
| I-C4 | Set the seed before building the model, record it, correct the documentation | 0 | 0 | high (it is a fix) |

I-C3 in numbers, from the stored runs. Picking the best of three seeds on validation gives 2.965 instead of 2.979 (METR-LA), 1.552 instead of 1.583 (PEMS-BAY), 2.994 instead of 3.035 (METR-LA with lags) and 1.516 instead of 1.525 (PEMS-BAY with lags). Averaging the three models is better still (2.937 and 1.545 on record), so I-C3 only matters when a single model is wanted. It must be reported as "best of three on validation".

**Documentation to correct in the project:** `docs/architecture.md` calls the recipe "the STAEformer recipe". It should say that the official code also feeds time of day and weekday into the value projection. `DATA.md` should mention the 521 filled PEMS-BAY cells.

## 9. Side results other agents may use

- **Same-pipeline table by the STAEformer authors** (seed 233, one run each, `logs/results.csv` in Torch-MTS), average MAE on METR-LA / PEMS-BAY: HimNet 2.929 / 1.524, STAEformer 2.934 / 1.534, MegaCRN 2.976 / 1.544, Graph WaveNet 3.021 / 1.580, STID 3.115 / 1.564.
- **City-Scale-AI's negative results on STAEformer**, METR-LA, 60 minutes, single runs against 3.34: 24 input steps 3.372; wider and deeper model 3.350; mixup 3.379; loss weighted to 60 minutes plus weight averaging 3.343; dropout 0.05 3.366. Dropout 0.15 gave 3.326 in one run, but it was singled out on test results.
- **Its four-seed ensemble:** 2.620 / 2.922 / 3.292, average 2.895.

## 10. What contradicts what

- The paper says one input feature. The code uses three. The author confirms the code.
- SAGT's three seeds (2.99 ± 0.05) and City-Scale's (3.343 ± 0.004 at 60 minutes) disagree on both the level and the spread of STAEformer on METR-LA. Different scalers and schedules may explain it. Nobody has tested that.
- The bf16 suspicion in the brief does not hold up.
- I expected `--seed` problems to mean one shared starting point for all seeds. That was wrong. The starting points differ and are simply not recorded.

## 11. What I could not check

- **Training with `torch.compile` on a GPU.** No GPU was available. A partial CPU test was started and then stopped.
- **City-Scale-AI's raw logs.** They are not in its repository. The numbers come from its report and research log. It is a student project without peer review.
- **SAGT's configuration files.** They are not in its repository. The schedule and clipping come from the paper's text.
- **The original h5 files.** I compared with the authors' arrays instead.
- **Several seeds on PEMS-BAY with the original recipe.** I found none.
- **How the stored V19 runs were seeded.** They were made with an older runner that is not in the pack. The code order in row 26 is that of version 0.2.0.
- **V19's speed without compile, or on any rented GPU.**

## 12. Scripts

All in `work/implementation-gap/scripts/`: `equivalence.py` (4.1), `bf16_eval.py` and `grad_and_seed_checks.py` (4.2, 4.5), `check_data.py` and `persistence_and_fill.py` (4.4, 6), `windows_and_stats.py` (5), `observed_stats.py` (5), `short_schedule.py` (7), `compile_and_seed.py` (not finished). Downloaded code is in `code/implementation-gap/`. It was read, not run, except the official model, loss and metric files.
