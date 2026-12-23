# 05. Training and inference, without changing the network

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: recipe. Date: 22 December 2026. Ids start with "R".
All errors are test MAE in mph unless a line says otherwise. "15 / 30 / 60" means minutes ahead. "Average" pools all 12 steps. "Seed 42 / 43 / 44" are the three stored V19 base runs of each data set.

## 1. Short answer

1. **The stored V19 weights are not finished.** On their own training data, 54 to 61% of the readings lie above the forecast in five of the six base checkpoints. A model trained on absolute error should have 50%. Only PEMS-BAY seed 42, the "lucky" one, is right.
2. **A few ordinary training steps repair this.** About 30 extra steps at rate 1e-5, in full precision and without `torch.compile`, cut the test error on all three checkpoints I tried: by 0.034 ± 0.004 (METR-LA seed 44), 0.017 ± 0.002 (METR-LA seed 42) and 0.018 ± 0.001 (PEMS-BAY seed 43). At 15 minutes the gains are 0.056, 0.024 and 0.022. The gain stays when seeds are averaged (0.024). Only training data is used. For scale: V19's whole gap to the STAEformer authors' own log is 0.045 on METR-LA and 0.049 on PEMS-BAY.
3. **The likely reason is ordinary.** Four of the five faulty checkpoints were saved while the learning rate was still 1e-4. At that rate one step can move all forecasts by 0.05 to 0.2 mph (what I measured at 1e-5, times ten). The rule "keep the epoch with the best validation" froze them in mid-swing. METR-LA seed 44 does not fit this, because it was saved at 1e-5. For that one a fault in `torch.compile` is possible, but not shown. A five-minute GPU test can tell (section 6).
4. **Do not pay for these.** Clipping plus a longer schedule, a weight-averaging tail, mixup, Huber or quantile loss, weighting the 60-minute error, and error feedback were all tested by others or by me. None helped a healthy model of this kind.
5. **Averaging seeds is the one safe gain.** Three seeds give 0.042 (METR-LA) and 0.038 (PEMS-BAY). Infinitely many would give 0.063 and 0.057. Averaging tricks inside one run are unlikely to beat that limit.
6. **A trap for the next training runs.** PyTorch 2.13.0, 2.14.0 and 2.14.1 can produce wrong dropout masks in compiled models on NVIDIA GPUs. Colab ships 2.14.1 today. Our documented command uses `--compile` and dropout. V19's stored runs used 2.11.0, which does not have this defect.

## 2. How the leading models train

Read in the official code (commit in brackets). Two values with a slash are METR-LA / PEMS-BAY.

| Model | Optimiser | Learning rate | Weight decay | Warm-up | Schedule | Batch | Clip | Horizon curriculum or teacher forcing | Epoch limit (patience) |
|---|---|---|---|---|---|---|---|---|---|
| **V19** | Adam, eps 1e-8 | 1e-3 | 3e-4 / 1e-4 | none | x0.1 after 20, 30 / 10, 30 | 16 | none | none | 200 (30) / 300 (20) |
| STAEformer [fc49d39] | Adam, eps 1e-8 | 1e-3 | 3e-4 / 1e-4 | none | same as V19 | 16 | none ("clip_grad: 5" is commented out) | off (`use_cl: False`, a step size of 2,500 is still in the file) | 200 (30) / 300 (20) |
| STAEformer in BasicTS [c218c07] | Adam | 1e-3 | 3e-4 | none | x0.1 after 20, 25 | 16 | none | none | 100 |
| MLCAFormer [f7884c8] | Adam | 1e-3 | 3e-4 / 1e-4 | none | x0.1 after 10, 20 / 8, 18, 28 | 16 | none | off | 30 (10) / 50 (20) |
| HimNet [2a9aa44] | Adam, eps 1e-3 | 1e-3 | 5e-4 / 1e-4 | none | x0.1 after 30, 40 / 25, 35 | 16 | 5 | teacher forcing fades out (6,000) | 200 (20) |
| D2STGNN [82c2d38] | Adam, eps 1e-8 | 2e-3 | 1e-5 | none | x0.5 after 1, 30, 38, 46, 54, 62, 70, 80 | 32 | 5 | one more step every 6 epochs / 30 epochs on all steps, then restart the rate and add one step every 3 epochs | 80 |
| MegaCRN [5158190] | Adam, eps 1e-3 | 1e-2 | 0 | none | x0.1 after 50, 100 | 64 | 5 | teacher forcing fades out (2,000) | 200 (20) |
| ST-SSDL [a98331d] | Adam, eps 1e-3 | 1e-2 | 0 | none | x0.1 after 50, 70 / 10, 70, 150 | 64 | 5 | teacher forcing fades out (2,000 / 8,000) | 200 (30) |
| TESTAM [20ee781] | Adam, betas 0.9, 0.98 | peak 3e-3 (paper) | 0 | 4,000 steps | cosine with a restart every 4,000 steps | 16 / 32 | 5 | none. Dropout 0.0 in the published command | 100 (15) |
| STEP, forecasting stage [566e273] | Adam | 5e-3 / 1e-3 | 1e-5 | none | x0.5 after 1, 18, 36, 54, 72 | 32 | 3 | one more step every 6 epochs / after 30 epochs, every 3 | 100 |
| STD-MAE, forecasting stage [29fba76] | Adam | 5e-3 / 1e-3 | 1e-5 | none | x0.5 after 1, 18, 36, 54, 72 | 8 | 3 | one more step every 6 epochs | 100 / 120 |
| PDFormer (no METR-LA or PEMS-BAY runs) | AdamW | 1e-3 | 0.05 | 5 epochs | cosine down to 1e-4 | 16 | 5 | on. Also stochastic depth 0.3 | 300 (50) |

All of them use the masked absolute error on the two speed data sets. PDFormer's default is the same loss.

**What the table shows**

- STAEformer, its BasicTS copy and MLCAFormer are the only ones without clipping. MLCAFormer and STAEformer still have the best published 60-minute errors on METR-LA (3.30 and 3.34).
- STAEformer's 10 high-rate epochs on PEMS-BAY, copied by V19, are among the fewest in the table. HimNet uses 25, MegaCRN 50.
- TESTAM's code and paper disagree. The code's formula gives 2.8e-3 at the end of the warm-up and jumps to 5.6e-3 at each restart. The paper says the peak is 3e-3.
- ST-SSDL's script fixes one seed per data set (999 and 666). Its numbers are single, chosen starts.

## 3. Evidence by question

"Same data" means METR-LA or PEMS-BAY. Changes are "with the trick" minus "without", so negative is better.

### (a) Optimisation

| Change | Result | Where | Strength |
|---|---|---|---|
| Learning-rate decay (x0.97 per epoch) | METR-LA average 3.032 without, 3.002 with | Graph WaveNet re-tuned, Table 2, https://arxiv.org/abs/1912.07390 | same data, mean of 2 runs |
| Clip at 3 instead of 5 | 3.023 against 3.002 | same table | same data, mean of 2 runs |
| Cyclical rates, larger batches, other dropout, other weight decay | "did not improve validation MAE" | same paper, section 7.1 | same data, no numbers |
| **Clip 5 + drops at 25, 45, 65 + weight decay 3e-4, on the official STAEformer** | METR-LA 2.72 ± 0.05 / 3.03 ± 0.07 / 3.38 ± 0.06, average 2.99 ± 0.05. PEMS-BAY 1.33 ± 0.01 / 1.64 ± 0.02 / 1.91 ± 0.02, average 1.57 ± 0.02 | SAGT, Tables IV and V, https://arxiv.org/abs/2610.25140 | same data, same model, 3 seeds. **No better than V19 today** |
| Warm-up for a Transformer that normalises after each block | translation score 8.45 without, about 34 with (IWSLT14 German to English) | https://arxiv.org/abs/2002.04745, section 3 | another field |
| Sharpness-aware training (SAM) | squared error 17% lower than the same small Transformer without it. Seed spread much smaller (0.041 to 0.001 on road occupancy, 96 steps). Every step costs two gradient passes | SAMformer, Table 1 and section 5, https://arxiv.org/abs/2402.10198 | other series and much longer horizons |

I found no test of warm-up, AdamW, cosine schedules or pre-normalisation on METR-LA or PEMS-BAY.

### (b) Weight averaging

| Test | Result | Source |
|---|---|---|
| **Averaging tail on STAEformer, METR-LA** (5 epochs at a constant 1e-5, tested together with more weight on 60 min) | "small gain on val (-0.001) that vanished on test". Test 3.343 against 3.339 at 60 min | City-Scale-AI, `REPORT.md`, https://github.com/iab131/City-Scale-AI (student project, single run) |
| Averaging over 10 cycles of high and low rate (AWA), traffic flow | -1.0%, -0.6%, -0.05%, -0.5% on PEMS03, 04, 07, 08 | DeepSTUQ, Table V, https://arxiv.org/abs/2208.05875 |
| Averaging the forecasts of 10 such snapshots (FGE) against a plain model | -5.1%, -3.8%, -2.5%, -1.0% on the same sets | DeepSTUQ, Table IV |
| Moving average of weights, image tasks | helps with a cosine schedule. With step drops it "only matches" the baseline | https://arxiv.org/abs/2411.18704, appendix with Figure 4 |
| Moving averages on eight standard workloads | 18% fewer steps to the target. The benefit shrinks when the rate is lowered to zero anyway | https://arxiv.org/abs/2502.06761, Figures 2 and 7 |

V19 lowers its rate by steps, so little is left for averaging. I found no such test on PEMS-BAY.

### (c) Loss functions

Same data, single runs, MAE at 15 / 30 / 60 min. Source: Table 1 of https://arxiv.org/abs/2308.15464.

| D2STGNN trained with | METR-LA | PEMS-BAY |
|---|---|---|
| absolute error | 2.555 / 2.903 / 3.350 | 1.253 / 1.566 / 1.881 |
| quantile | 2.557 / 2.908 / 3.355 | 1.253 / 1.565 / 1.876 |
| Huber | 2.559 / 2.906 / 3.360 | 1.258 / 1.572 / 1.879 |
| MAE-focal | 2.595 / 2.945 / 3.395 | 1.284 / 1.604 / 1.932 |
| squared error | 2.685 / 3.067 / 3.633 | 1.348 / 1.666 / 1.987 |

- **The three robust losses are equal.** MAE-focal and squared error buy a little RMSE with a clearly worse MAE.
- **Losses for correlated errors.** Dynamic regression gains 1.7% (PEMSD7-M, speed) and 3.4% (PEMS08, flow) in relative RMSE over older models (https://arxiv.org/abs/2301.06650, Table 2). The loss alone gives almost nothing (0.1707 to 0.1702). The gain comes from feeding past errors back at test time, which changes the protocol. SAEA reports similar gains but at 15 / 30 / 45 minutes (https://arxiv.org/abs/2510.23656). It cannot be compared with our tables.
- **Weighting the horizons.** More weight on 60 minutes gave validation -0.04 and no test gain on STAEformer (City-Scale-AI). Less weight on far steps lowered MAE by 1 to 10% on electricity data against squared error (CARD, Table 3, https://arxiv.org/abs/2305.12095). V19 already uses the absolute error, so that comparison does not carry over.
- **Selective learning** (skip steps that cannot be learned): MAE -1.4 to -7% for modern models trained on squared error (https://arxiv.org/abs/2510.25207, Table 1). Not tested on traffic speed or against an absolute-error baseline.

### (d) Horizon curriculum

Change when the curriculum is used:

| Model, METR-LA | 15 min | 30 min | 60 min | Repeats | Source |
|---|---|---|---|---|---|
| D2STGNN | -0.06 | -0.06 | -0.03 | not stated | Table 5, https://arxiv.org/abs/2206.09112 |
| DGCRN (teacher forcing stays on) | -0.01 | -0.01 | -0.03 | 5 | Table IV, https://arxiv.org/abs/2104.14917 |
| MTGNN (validation, average) | -0.011 ± 0.011 | | | 10 | Table 4, https://arxiv.org/abs/2005.11650 |
| Graph WaveNet, first trained on steps 1 to 6 | -0.01 | -0.01 | +0.02 | 2 | Table 1, https://arxiv.org/abs/1912.07390 |

- **At 15 minutes the effect is between 0.01 and 0.06.** Only D2STGNN shows a large one.
- STAEformer's authors had the switch in their file and left it off.
- **A model trained only on near steps is better on near steps.** Using a 30-minute model for the first half hour changed Graph WaveNet's 15-minute error from 2.66 to 2.64 (METR-LA) and from 1.299 to 1.286 (PEMS-BAY).

### (e) Regularisation and augmentation

| Change on STAEformer, METR-LA, 60 min | Result against 3.339 | Source |
|---|---|---|
| dropout 0.05 / 0.15 instead of 0.10 | 3.366 / 3.326 (single runs, the second picked on test) | City-Scale-AI, `RESEARCH_LOG.md` |
| mixup | 3.379 | same |

- **Dropout at the start only** ("early dropout") helps models that underfit: +0.3 to +0.5 points on ImageNet (https://arxiv.org/abs/2303.01500, main results table). Nothing on traffic.
- **Swapping sensor embeddings at random** is worth 6 to 7% inside RAGL on four large flow networks (17.32 against 16.16 on SD, Table 4, https://arxiv.org/abs/2506.07179). But the authors explain in section 3 that it fails alone in models with plain residual connections. V19 is such a model.
- I found no test of random sensor dropping, input noise or stochastic depth on our two data sets.

### (f) Inference

| Method | Evidence | Uses | Can the number stand next to published single models? |
|---|---|---|---|
| More training steps ("polish") | measured, section 5 | training data | **Yes** |
| One offset per sensor and horizon | measured, section 5 | validation (or training) labels | **Yes, if disclosed** |
| Average of K seeds | our runs: -0.042 / -0.038 for three. City-Scale-AI: 3.343 to 3.290 for four at 60 min | K models | **Only as "ensemble of K"** |
| Near-range model for near steps | see (d) | two models | Only as "two models" |
| One model taught by several | Two DCRNNs that learn from each other and from themselves, 60 min: METR-LA 3.54 to 3.41, PEMS-BAY 1.97 to 1.89. Two GTS models: 3.44 to 3.37 and 1.95 to 1.93 (https://doi.org/10.1016/j.eswa.2024.124138, Tables 10 and 12, no repeats) | one model at test time | **Yes**, state the teachers |
| Correct the next forecast with errors already seen | ResCAL on a strong model: 0.00 to 0.04 (https://arxiv.org/abs/2209.05406, Table 4). Ours: 0.002 (section 5) | test labels after they happened, and more than 12 input steps | **No** |
| Keep training during the test (ADCSD, ST-TTC) | ST-TTC on STAEformer: -0.7 to -1.5% on flow (https://arxiv.org/abs/2506.00635, Table 2). METR-LA: -0.006 at 60 min (City-Scale-AI) | test labels in time order | **No** |
| Choose seeds, epochs or weights on the test set | | test labels | **Never** |

### (g) Precision and `torch.compile`

- **Half precision (fp16, 2019)** "hurt metrics considerably" for Graph WaveNet (https://arxiv.org/abs/1912.07390, section 7.1). No numbers. V19 uses bf16, which is a different format.
- **bf16 rounds to about 0.4%.** In weather models 16-bit networks are nearly lossless if the physical state stays in 32 bits. bf16 costs more skill than fp16 (https://arxiv.org/abs/2611.09573). V19 keeps its output layer in 32 bits, which is the right design.
- **TF32** has a relative error of 0.0022 against 0.000039 in PyTorch's own example (https://docs.pytorch.org/docs/2.12/notes/cuda.html). Harmless here.
- **For V19, bf16 is not the problem.** My measurements are in section 5.
- **`torch.compile` has had silent faults in exactly this kind of code.** See section 6.

## 4. What the seeds and logs say

**Averaging K seeds, and the limit for K = infinity** (fit error = a + b / K, my calculation. The error-analysis notes give the same values.)

| | 1 seed | 2 | 3 | limit |
|---|---|---|---|---|
| METR-LA | 2.979 | 2.948 | 2.937 | 2.916 |
| METR-LA with lags | 3.035 | 2.987 | 2.970 | 2.938 |
| PEMS-BAY | 1.583 | 1.555 | 1.545 | 1.526 |
| PEMS-BAY with lags | 1.525 | 1.508 | 1.502 | 1.490 |

**V19 against the STAEformer authors' own log** (Torch-MTS, seed 233, one run each, https://github.com/XDZhelheim/Torch-MTS/tree/main/logs/STAEformer): 2.934 on METR-LA and 1.534 on PEMS-BAY, against our 2.979 and 1.583.

- On PEMS-BAY our three-seed mean is worse by almost the same amount at every step: 0.054 mph at 5 minutes, 0.047 at 60. That is what a constant offset looks like.
- The validation loss falls when the rate is first lowered: by 0.03 to 0.06 in V19's base runs, by 0.05 and 0.09 in the STAEformer authors' runs, and by 0.01 to 0.23 in six other models (`e8_lrdrop.py`). So this step is normal.

## 5. What I measured on the stored runs

CPU, fp32, dropout as stated. Scripts and logs: `work/recipe/scripts`, `work/recipe/out`.

**R-M1. The forecasts are too low on the training data too.** 160 random training windows per checkpoint (`e5b.log`).

| Checkpoint | rate at its best epoch | share of readings above the forecast, 5 / 15 / 30 / 60 min | median miss at 15 min |
|---|---|---|---|
| METR-LA 42 | 1e-4 | 55 / 56 / 54 / 55% | +0.27 mph |
| METR-LA 43 | 1e-4 | 56 / 54 / 57 / 56% | +0.19 |
| METR-LA 44 | 1e-5 | 57 / 61 / 59 / 56% | +0.49 |
| **PEMS-BAY 42** | 1e-5 | **52 / 51 / 50 / 50%** | +0.02 |
| PEMS-BAY 43 | 1e-4 | 55 / 59 / 57 / 55% | +0.20 |
| PEMS-BAY 44 | 1e-4 | 61 / 60 / 59 / 58% | +0.22 |

**R-M2. A simple offset already helps.** One number per sensor and horizon, fitted on validation, scored on the full test set (`e3_bay.log`, `e3_la.log`).

| Checkpoint | average before | after | change at 15 min |
|---|---|---|---|
| METR-LA 42 | 2.966 | 2.950 | -0.018 |
| METR-LA 44 | 3.005 | 2.968 | -0.058 |
| PEMS-BAY 42 | 1.552 | 1.550 | -0.001 |
| PEMS-BAY 43 | 1.600 | 1.576 | -0.037 |

The bad seeds gain most, so the seeds also move closer together. On METR-LA one number per horizon (12 in total) gives most of it: -0.011 and -0.029.

**R-M3. A short polish repairs the weights themselves.** Start from the stored checkpoint. Fresh Adam at 1e-5 with the run's own weight decay, fp32, no compile, batch 16, dropout on. Five batches at rate zero fill Adam's averages, then about 30 real steps. Only training windows are used.

| Checkpoint | steps | validation sample | test sample | test change at 15 min |
|---|---|---|---|---|
| METR-LA 44 | 33 | 2.806 to 2.757 (-0.049 ± 0.011) | 2.992 to 2.958 (**-0.034 ± 0.004**) | -0.056 |
| METR-LA 42 | 30 | 2.760 to 2.735 (-0.025 ± 0.007) | 2.962 to 2.945 (**-0.017 ± 0.002**) | -0.024 |
| PEMS-BAY 43 | 30 | 1.615 to 1.592 (-0.023 ± 0.002) | 1.612 to 1.595 (**-0.018 ± 0.001**) | -0.022 |
| Average of METR-LA 42 and 44 | | | 2.944 to 2.920 (**-0.024 ± 0.003**) | -0.038 |

The test samples are evenly spaced windows: 429 on METR-LA, 435 on PEMS-BAY. Before and after use the same windows. The error is the standard error over 24 blocks of time. Logs: `e14_la44.log`, `e14_la42.log`, `e14_bay43.log`, `e15.log`.

- About 30 steps was chosen from the validation path of METR-LA 44. No test window was scored before that. The runs were resumed from a saved state after crashes.
- On PEMS-BAY 30 steps removed only 60% of the offset (0.21 to 0.08 mph at 15 minutes). The speed scale is half as large there, so each step moves the forecast half as far. More steps should give more.
- The gain in the average of two seeds is as large as in single models. So this removes a shared fault. It adds to the gain from averaging.
- **Control: PEMS-BAY 42, the healthy checkpoint.** Its readings are balanced at the start (50 to 51% above the forecast) and its gradient norm is 2.0, against 4.9 for seed 43. After 5 and 10 steps its validation sample stays at 1.7477 and 1.7475, from 1.7474. So the polish does no harm where nothing is wrong. I stopped it there.

The path for METR-LA seed 44 on 48 fixed validation windows: 2.936 at the start, then 2.922 (5 steps), 2.912 (10), 2.901 (20), 2.898 (30). The share of readings above the forecast went from 61% to 52% at 15 minutes. The gradient norm fell from 14.4 to 3.5.

**Why the weights were unfinished: two explanations**

- **Ordinary (fits four of the five).** At 1e-5, ten steps moved the forecasts by 0.12 to 0.19 mph on METR-LA and by about 0.05 on PEMS-BAY. At 1e-4 a single step can move them about as far. So a snapshot from that phase can easily be off by one or two tenths. METR-LA 42 and 43 and PEMS-BAY 43 and 44 were all saved in that phase. Later epochs were quieter but had started to overfit, so none of them won on validation.
- **Not explained: METR-LA 44.** It was saved after about 10,000 steps at 1e-5. Those steps should have removed the offset many times over. PEMS-BAY 42 was also saved at 1e-5, and it is clean. This one case is why section 6 exists.
- All five offsets have the same sign. Pure chance would give that in 1 of 16 cases.

**R-M4. What it is not.**

| Suspect | Test | Result |
|---|---|---|
| Dropout switched off at test time | PEMS-BAY 43, training and validation windows, dropout on and off | same offset, 0.01 to 0.02 mph apart |
| bf16 | same windows in bf16 and fp32, six checkpoints | forecasts move by 0.03 to 0.08 mph, mean shift at most 0.016, MAE by at most 0.003 |
| bf16 noise in the gradient | METR-LA 44, one small batch (4 windows, 48 sensors) | 14% error, cosine 0.991. Drawing another batch: 270%, cosine 0.16. With a full batch the implementation-gap notes find 3% against 50% |
| `compile` assuming the wrong precision for the backward pass (documented by PyTorch as a "silent" risk) | gradients with both settings, `aot_eager` backend | identical. This backend does not test the GPU code generator |
| Outages on METR-LA causing huge gradients | batches made of outage windows | gradient norm 12 to 30 against 13 for clean windows. No spikes |
| CPU and GPU computing different forecasts | CPU against the stored GPU test forecasts (dropout off) | equal within 0.05 mph (storage rounding). The training mode could not be compared |
| Averaging many dropout passes at test time | PEMS-BAY 43, 4 passes | no gain (1.534 against 1.533) |

**R-M5. Error feedback is worth almost nothing.** Correcting each forecast with the newest known errors changes the test average by -0.002 (METR-LA 42), -0.003 (METR-LA 44), -0.002 (PEMS-BAY 42) and -0.012 (PEMS-BAY 43). The last one only repairs the offset again. The error-analysis notes (06) find the same.

**Related findings of other agents.** The long-history notes (03, section 8) fit a small network on V19's forecasts and gain 0.03 to 0.06 on the same bad checkpoints and on all lag runs. The error-analysis notes (06, sections 8 and 9) see the same offset and count 98 to 652 dead units of 1,536. All three views fit "training that was not finished".

## 6. The compile question, and a five-minute test

V19 trained with `torch.compile` under PyTorch 2.11.0. Colab's package list shows that version from 22 May to 3 November 2026 (https://github.com/googlecolab/backend-info, file `pip-freeze.gpu.txt`). I assume the runs used Colab's default.

Known faults around that version (all from https://github.com/pytorch/pytorch/issues):

| Issue | What goes wrong | Versions | Does it fit V19? |
|---|---|---|---|
| #193061 | compiled backward pass returns wrong gradients in chains of LayerNorm blocks, once a batch has about 16,000 tokens or more | 2.10.0 to 2.13.0 | V19 has 39,744 and 62,400 tokens and six chained blocks. But the report needs a shared scale-and-shift parameter, which V19 lacks. **Possible, not shown** |
| #203481 | bf16 weight gradients can lose the last few rows (NVIDIA library) | seen on 2.11.0 to 2.15.0 | only at special sizes. Effect would be tiny |
| #198333, #201046 | compiled dropout repeats its mask in groups of four, or uses different masks forward and backward | 2.13.0, 2.14.0, 2.14.1. Switched off from 2.15.0 | not the stored runs. **A real risk for new runs** |

I checked the last row in the source of each release: the faulty path is present without a switch in 2.13.0, 2.14.0 and 2.14.1, and off by default in 2.15.0 and 2.16.0.

**For the suspicion.** METR-LA 44 (section 5). Also, City-Scale-AI trains the same model with the same optimiser, schedule, batch size and bf16, but without compile. Its four seeds have a standard deviation of 0.004 at 60 minutes and reach the paper's level. It also scales the input differently, so this is not a clean comparison.

**Against it.** PEMS-BAY 42 was trained with compile as well, and it is well finished. Validation and test forecasts of compiled models are right.

**The test, on any rented NVIDIA GPU, five minutes:**

1. Load `METR-LA_st_base_s44/best.pt`. Dropout 0. One fixed batch of 16 training windows.
2. Compute all gradients four ways: eager fp32, eager bf16, compiled fp32, compiled bf16. In fp32, compiled and eager should agree within 1% for every weight tensor. In bf16 allow about 15%, because rounding flips the sign of tiny errors. No tensor should be far off, zero or unchanged from the last batch. `e9_compile_grad.py` does this. Change "cpu" to "cuda" and the backend to the default.
3. Repeat the compiled runs with `TORCHINDUCTOR_MIX_ORDER_REDUCTION=0`.
4. From the same checkpoint, take 40 steps at 1e-5, once eager and once compiled. Both should bring the share of readings above the forecast from 61% to about 50% at 15 minutes.

If step 2 or 4 fails, compile is at fault and all runs should be repeated without it (R-C2). If both pass, compile is acceptable on a version without the dropout fault, and only the polish is needed.

**Until then:** train without `--compile`. If speed forces compile, use PyTorch 2.15.0 or later and run the test first. Versions 2.10 to 2.13 have the LayerNorm fault, 2.13.0 to 2.14.1 the dropout fault.

## 7. Candidates, best value first

Prices use the snapshot in the facts sheet. Speeds without compile are not measured. The STAEformer authors' log took 99 s (METR-LA) and 277 s (PEMS-BAY) per epoch in fp32 on an RTX 5000 Ada. I use that as a cautious upper value.

| Id | Change | METR-LA | PEMS-BAY | Extra cost | Confidence |
|---|---|---|---|---|---|
| **R-C1** | GPU test of section 6, then polish all 12 checkpoints | -0.017 to -0.034 per seed (measured), about -0.025 on average | near 0 for seed 42, -0.02 to -0.05 for 43 and 44, about -0.02 on average | under 1 GPU hour, about USD 0.2 to 0.5 | high / medium |
| **R-C2** | Only if the GPU test fails, or if polished seeds still trail 2.934 / 1.534 by more than 0.02: retrain without compile, then polish | 0 to -0.02 on top of R-C1 | 0 to -0.03 on top of R-C1 | 4.6 GPU hours for six short runs, USD 0.9 to 2.0 | low to medium |
| R-C3 | Offset per sensor and horizon, no training. Replaces R-C1, does not add to it | -0.015 to -0.037 | 0 to -0.024 | none | high |
| R-C4 | Teach one model with the three-seed average | -0.01 to -0.025 | -0.01 to -0.025 | one normal run per seed | low to medium |
| R-C5 | Horizon curriculum, drops moved later | 0 to -0.03, mostly at 15 min | 0 to -0.02 | about 8 extra epochs | low |
| R-C6 | Near-range copy for steps 1 to 3 | -0.01 to -0.02 at 15 min only | -0.01 at 15 min only | 3 epochs per seed | low |

**Exact settings**

- **R-C1.** New Adam, betas 0.9 / 0.999, rate 1e-5, weight decay 3e-4 / 1e-4, fp32, no compile, no clipping, batch 16, dropout 0.1. TF32 off. Five batches at rate 0, then up to 300 steps. Check validation every 30 steps and keep the best. Second arm: one epoch at 1e-4, then 300 steps at 1e-5. Log the share of readings above the forecast on 512 fixed training windows. It should end between 49 and 51%.
- **Shorter schedule for all new runs (a proposal, not tested as a whole).** Lower the rate a second time soon after the first: drops after epochs 20 and 22 on METR-LA, stop at 24. Drops after 10 and 12 on PEMS-BAY, stop at 14. Reason: the polish from epoch 16 brought PEMS-BAY 43 to about 1.576 on validation (1.599 minus the measured 0.023), while the run's own epochs 31 to 36 at the same low rate stayed at 1.602 to 1.607. This saves about half of the training cost.
- **R-C2.** As V19 today, bf16, without `--compile`. Seeds 42, 43, 44. Short runs first: 22 epochs on METR-LA, 12 on PEMS-BAY (the implementation-gap notes show that this is enough to judge). Then the R-C1 polish. Keep a moving average of the weights (decay 0.999) as a free extra and score it on validation. It changes nothing in training.
- **R-C3.** Offset = median of (reading minus forecast) on validation, per sensor and horizon. Shrink factor 0 to 1, chosen by fitting on the first half of validation and scoring the second.
- **R-C4.** Teacher = average of the three polished seeds, stored for all training windows (0.12 GB and 0.28 GB as float16). Loss = half absolute error to the readings, half to the teacher. The teacher also fills gaps in METR-LA's labels. Cheap first arm: start from the best seed, 5 epochs at 1e-4, then the polish.
- **R-C5.** Loss on step 1 only at first. Add a step every 1,100 batches. Step 12 arrives after 8.1 epochs on METR-LA and 5.3 on PEMS-BAY. Move the drops to 28 and 38 (METR-LA) and 15 and 35 (PEMS-BAY). Validation always covers all 12 steps.
- **R-C6.** From the polished checkpoint, 3 epochs at 1e-4 with the loss on steps 1 to 3, then the polish. Use this copy for steps 1 to 3 only.

**What can share a run**

- The moving average, the health check (share above the forecast) and the final polish go into every run.
- R-C1 comes first and needs no new training. It even runs on a CPU: 30 steps took 5 to 15 minutes here. R-C3 is the simplest fallback.
- **Make the polish a fixed last stage of every future run**, whatever the network.
- R-C4 needs R-C1 or R-C2 for its teachers.
- R-C5 needs its own three seeds against R-C2. R-C6 needs only its fine-tuning.
- **Compare after the polish.** It removes part of the seed noise, so small differences become easier to see.

**Not worth paying for:** clip + longer schedule (tested, equal), averaging tail (tested, equal), mixup (worse), Huber or quantile (equal), extra weight on 60 minutes (equal), embedding swaps alone (authors say it fails), cyclical rates, error feedback, test-time training.

## 8. What contradicts what

- **Weight averaging.** It helps on traffic flow (DeepSTUQ) and not on STAEformer with METR-LA (City-Scale-AI). The second used a very low constant rate, which leaves little to average.
- **Seed spread of STAEformer on METR-LA at 60 minutes.** 0.004 (City-Scale-AI) against 0.06 (SAGT) and 0.015 (V19).
- **Curriculum.** 0.06 at 15 minutes in D2STGNN, 0.01 in DGCRN and MTGNN.
- **Clipping.** Useful for Graph WaveNet, no visible help for STAEformer in SAGT.
- **Dropout.** TESTAM publishes 0.0. City-Scale-AI finds less dropout worse.

## 9. What I could not check

- **Anything on a GPU.** The compile question stays open.
- **The PyTorch version of the stored runs.** It is not recorded. I inferred it from Colab's history.
- **The polish on METR-LA 43, PEMS-BAY 44 and the lag runs**, with more than about 30 steps, and on the full test sets. Samples and errors are given in section 5.
- **Raw logs of City-Scale-AI.** It is a student project without review. Its numbers come from its report.
- **PEMS-BAY evidence** is thin for weight averaging, mixup and curriculum.
- Some CPU jobs were interrupted for lack of memory and continued from saved states. All results above come from runs that finished.

## 10. Sources read

Papers: the arXiv and DOI links in section 3. Also STAEformer https://arxiv.org/abs/2308.10425, HimNet https://arxiv.org/abs/2405.10800, TESTAM https://arxiv.org/abs/2403.02600, STD-MAE https://arxiv.org/abs/2312.00516, STEP https://arxiv.org/abs/2206.09113, PDFormer https://arxiv.org/abs/2301.07945, BasicTS+ https://arxiv.org/abs/2310.06119, ADCSD https://arxiv.org/abs/2401.04148, CompFormer https://arxiv.org/abs/2309.09074. On offsets after training: Igel and Oehmcke, https://arxiv.org/abs/2203.16470. They show that a network picked on validation is generally left with a random offset, and advise correcting it by default.

Code (read, not run), all under https://github.com: XDZhelheim/STAEformer, XDZhelheim/Torch-MTS, XDZhelheim/HimNet, GestaltCogTeam/D2STGNN, GestaltCogTeam/STEP, GestaltCogTeam/BasicTS, deepkashiwa20/MegaCRN, HyunWookL/TESTAM, Jimmy-7664/STD-MAE, Jimmy-7664/ST-SSDL, hehengyuan25/MLCAFormer-for-traffic, BUAABIGSCity/PDFormer, iab131/City-Scale-AI. Commits: `code/recipe/COMMITS.txt`.
