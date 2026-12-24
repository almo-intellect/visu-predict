# 08. Challenge: our measurements repeated, and the case against every idea

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: "challenge-ideas". Date: 22 December 2026.

**How to read the numbers**

- All errors are test MAE in miles per hour (mph) unless a line says otherwise. Lower is better.
- "15 / 30 / 60" are minutes ahead, each step taken alone. "Average" pools all 12 steps.
- "Gain" is the drop in MAE, so a positive gain is good. Square brackets hold 95% intervals from resampling whole days. They do not cover seed noise.
- "Seed 42 / 43 / 44" are the stored V19 runs. "Lag runs" are V19 with the day and week lags.
- "Head" is a small correction network behind a finished, frozen V19 (ideas E-C1 and H-C4).
- "SD" is the standard deviation between three seeds: 0.023 on METR-LA, 0.027 on PEMS-BAY, 0.010 for the PEMS-BAY lag runs.

---

## 1. Short answer

1. **The eight measured claims hold as numbers. One conclusion does not.** E5 says that history must be fed as differences because this gives twice the gain. I get the same factor with a short fit. With a longer fit it is gone. So E5 must not decide how history is built.
2. **The free correction head is real, for all runs that need it.** Fitted on training windows only, it lowers V19's three-seed mean from 2.979 to 2.951 (METR-LA), from 1.583 to 1.553 (PEMS-BAY) and from 1.525 to 1.494 (PEMS-BAY lag runs). The lag ensemble goes from 1.502 to 1.474. No GPU is needed.
3. **Five ideas are one idea.** The head (E-C1, H-C4, A-C1), the polish (R-C1) and the offsets (R-C3) repair the same fault. Head and polish together give no more than the head alone. Their gains must not be added.
4. **The head changes how every other idea must be judged.** It closes about 60% of V19's gap to the STAEformer authors' own log. It cuts the seed spread on PEMS-BAY from 0.027 to 0.005. And the "bad" PEMS-BAY seeds are no longer bad: seed 43 becomes the best of the three. So all arms of a new experiment must be compared after the head.
5. **New evidence points at the GPU training pass.** For one stored run (PEMS-BAY lag seed 42) the GPU reported a training loss that is 0.019 ± 0.003 lower than its saved weights give in an ordinary pass. For the healthy seed 42 the two agree within 0.001. The five-minute GPU test should come before any paid training. It must run with dropout ON. The gradient comparison in file 05 is set up with dropout 0.
6. **The best idea nobody proposed: fit the head on windows that V19 has not seen.** On PEMS-BAY the same head with history gains 0.071 instead of 0.031 (three-seed average of plain V19). It needs one extra run that leaves out the last 19 training days.
7. **No single network change is worth buying first.** I expect 0.02 mph or less from each, on top of the head. Three seeds against three cannot show that.
8. **D2STGNN (L-C1) stays the best paid bet for METR-LA**, but as an ensemble partner and with a stop rule. Three of five outside re-runs are worse than V19.

---

## 2. What I did and what I read

**Order of work.** I wrote my own code from the raw files and got my own numbers before I opened any script of the other agents. I knew the reported values, because they are part of my task, and I had read the notes. I did use their stored forecasts for training and validation windows. I checked them first: my own pass through the checkpoints gives the same values (largest difference 0.000 mph for the unrounded files, 0.031 for the rounded ones).

**Raw material.** `pack/data/*.csv`, `pack/runs/*` (forecasts, weights, histories), `pack/repo`. I computed the missing training and validation forecasts for the other checkpoints myself, so all 12 are covered (`work/challenge-ideas/fc/`).

**Notes of the other agents:** files 01 to 07 in this folder.

**Published numbers that I opened again myself, because my verdicts lean on them**

| Source | What I read |
|---|---|
| SAGT, https://arxiv.org/abs/2610.25140 , Tables IV and V | STAEformer 2.99 ± 0.05 and 1.57 ± 0.02, TESTAM 2.99 ± 0.05 and 1.53 ± 0.01 (three seeds) |
| Loss-function study, https://arxiv.org/abs/2308.15464 , Table 1 | D2STGNN 2.555 / 2.903 / 3.350 and 1.253 / 1.566 / 1.881 |
| NexuSQN, https://arxiv.org/abs/2307.01482 , Table II | D2STGNN average 3.05 and 1.55 |
| FUSE-Traffic, https://arxiv.org/abs/2510.16053 , Table 5 | D2STGNN average 3.00 and 1.68 |
| ReLearner, https://arxiv.org/abs/2602.02563 , Table V | METR-LA averages in one pipeline: D2STGNN 3.01, STAEformer 3.02 |
| SIMBAD, https://arxiv.org/abs/2611.09015 , Table 11 | LHMformer 2.66 / 2.97 / 3.34 and 1.34 / 1.66 / 1.93 |
| BasicTS+, https://arxiv.org/abs/2310.06119 , Table V | D2STGNN 2.88 and 1.52, 152.33 and 374.32 s per epoch |
| D2STGNN, https://arxiv.org/abs/2206.09112 , Tables 4 and 5 | its ablations |
| DGCRN, https://arxiv.org/abs/2104.14917 , Table IV; MTGNN, https://arxiv.org/abs/2005.11650 , Table 4 | curriculum: 0.01 / 0.01 / 0.03 and 2.7828 to 2.7715 |
| TESTAM, https://arxiv.org/abs/2403.02600 , Table 2 | its ablations |
| GC-MoE, https://arxiv.org/abs/2605.30486 , Table II | average of three models 3.046 and 1.590 |
| STD-MAE, https://arxiv.org/abs/2312.00516 , Table 5 | STAEformer rows on PEMS04 and PEMS08 |
| Graph WaveNet re-tuned, https://arxiv.org/abs/1912.07390 , Table 1 | near-range model: 2.66 to 2.64 and 1.299 to 1.286 at 15 minutes |
| City-Scale-AI, https://github.com/iab131/City-Scale-AI , `REPORT.md` | four STAEformer seeds, averaging tail 3.339 to 3.343 |

Other published numbers below are quoted from the notes of the agent who read them.

---

## 3. The eight measured claims, repeated

| Id | Claim (short) | Reported | My number | Agrees |
|---|---|---|---|---|
| E1 | Average of infinitely many seeds | METR-LA 2.979 to 2.916, PEMS-BAY 1.583 to 1.526 | 2.979 to 2.916, 1.583 to 1.526 | **yes** |
| E2 | Sensors where V19 loses to "repeat the last reading" at 5 minutes, PEMS-BAY | 11 / 128 / 96 of 325 | 11 / 128 / 96 | **yes** |
| E3 | Gain of a small network fitted on training windows, at 15 and 60 minutes | PEMS-BAY 43: 0.070, 0.035. METR-LA 42: 0.037, 0.005. PEMS-BAY 42: none | PEMS-BAY 43: 0.067, 0.038. METR-LA 42: 0.026, 0.015. PEMS-BAY 42: -0.002, 0.001 | **yes**, sizes differ by up to 0.011 |
| E4 | Extra gain of history, PEMS-BAY 42, fitted on validation, at 15 and 60 minutes | 0.028, 0.110 | 0.026, 0.112 (6 passes), 0.020, 0.104 (30 passes) | **yes** |
| E5 | History as differences gives twice the gain of absolute speeds | 0.022 against 0.010, 0.076 against 0.041 | short fit: 0.020 against 0.011, 0.050 against 0.024. **Long fit: 0.020 against 0.024, 0.059 against 0.058** | **numbers yes, conclusion no** |
| E6 | METR-LA history adds at most 0.011 at 15 and 0.007 to 0.036 at 60 minutes | as stated | -0.009 to 0.012 and 0.006 to 0.018, fitted on training windows | **yes** |
| E7 | Labels with a gap in their own inputs, and what clean inputs would gain | 6.4%, 0.030 [0.010, 0.053] | 6.4%, 0.030 [0.011, 0.054] | **yes** |
| E8 | Best validation MAE of epochs 1 to 10 against final test MAE, 8 PEMS-BAY runs | correlation 0.97 | 0.970 | **yes**, but see below |

**What the claims do not say**

- **E1.** The fit is good: it misses the two-seed value by 0.0002 mph at most. But the number mixes two things, seed noise and the shared fault. After the head, averaging three seeds gains 0.031 / 0.025 / 0.020 (METR-LA / PEMS-BAY / lag runs) instead of 0.042 / 0.038 / 0.024. So 17 to 34% of the "seed noise" goes away without more seeds.
- **E2.** The labels must come from the CSV file. The stored labels are rounded, and with them I first counted 10 / 124 / 95. New: all three lag runs lose on 99 to 113 sensors. So this is not a problem of "bad seeds" only.
- **E3.** The gain on METR-LA is spread more evenly over the horizons than reported.
- **E4.** The disagreement between files 03 and 06 is settled in favour of file 06. File 03 found less because its fit was short. But the 0.110 needs validation labels. Fitted on training windows, the extra gain at 60 minutes is about half (0.053).
- **E5.** 40 passes instead of 6, seed 43, training windows. Absolute speeds have small useful differences, so a short fit does not find them. V19 trains for more than 60,000 steps. See section 4.4.
- **E7.** The cap covers damage at forecast time only. It says nothing about what the zeros do during training. If the match also uses weekend, the cap is 0.040 [0.018, 0.067].
- **E8.** The 0.97 comes mainly from differences between groups of runs. Within the three lag runs it is 0.12 at epoch 10. At epochs 11 and 12, after the first rate drop, it is 0.99 and 0.97. With eight runs the 95% interval is 0.84 to 0.99.

**Other agents' numbers that I repeated on the way**

| Claim | Reported | Mine |
|---|---|---|
| Polish, METR-LA 44 (R-C1), 429 windows | 2.992 to 2.958 | 2.992 to 2.958, from their saved weights |
| Offsets per sensor and horizon fitted on validation (R-C3) | METR-LA 42 / 44: 0.016 / 0.037. PEMS-BAY 42 / 43: 0.002 / 0.024 | 0.015 / 0.033 and 0.001 / 0.023 |
| Lookup (L-C2), PEMS-BAY 42 / 43 / lag ensemble | 0.008 / 0.018 / 0.003 | 0.007 / 0.018 / 0.002 |
| Seed is set after the model is built (I-C4) | `benchmark.py` line 157, `training.py` line 203 | read in the code, correct |

---

## 4. New measurements

### 4.1 The head on all 12 checkpoints, clean

One setup for all runs: the 12 forecasts and the 12 own readings, both relative to the last reading, plus the distance to the sensor's free-flow speed. Two hidden layers of 96. Fitted on 431 to 916 **training** windows, 6 passes, three network seeds averaged. Scored on every fourth test window (`x3_final.py`). "History" adds the day lag, week lag, 14-day profile and training average.

I chose the inputs and the 6 passes after a first look at test results of two runs (PEMS-BAY 43 and METR-LA 42), where the variants differed by 0.005 or less. After that nothing was changed. So the table is a good estimate, not a final result (section 7, trap 12).

| Run | Before | Gain of the head | Gain with history |
|---|---|---|---|
| METR-LA 42 / 43 / 44 | 2.964 / 2.964 / 3.005 | 0.026 / 0.017 / 0.040 | 0.033 / 0.028 / 0.051 |
| METR-LA lag runs 42 / 43 / 44 | 2.990 / 3.024 / 3.078 | 0.011 / 0.055 / 0.037 | 0.021 / 0.063 / 0.056 |
| PEMS-BAY 42 / 43 / 44 | 1.549 / 1.598 / 1.594 | **0.000** / 0.052 / 0.039 | 0.031 / 0.091 / 0.080 |
| PEMS-BAY lag runs 42 / 43 / 44 | 1.534 / 1.524 / 1.514 | 0.031 / 0.040 / 0.024 | 0.039 / 0.043 / 0.027 |
| METR-LA, three seeds averaged | 2.936 | 0.017 | 0.024 |
| PEMS-BAY, three seeds averaged | 1.542 | 0.017 | 0.048 |
| PEMS-BAY lag runs, three averaged | 1.501 | 0.028 | 0.028 |

What this means for the official numbers (official value minus the measured gain):

| | 15 | 30 | 60 | average | SD before / after |
|---|---|---|---|---|---|
| METR-LA + head | 2.666 | 2.977 | 3.363 | **2.951** | 0.024 / 0.014 |
| METR-LA + head, three seeds averaged | 2.640 | 2.946 | 3.316 | **2.920** | |
| PEMS-BAY + head | 1.315 | 1.617 | 1.882 | **1.553** | 0.027 / 0.005 |
| PEMS-BAY + head with history | 1.298 | 1.577 | 1.824 | **1.516** | 0.027 / 0.006 |
| PEMS-BAY lags + head | 1.288 | 1.559 | 1.782 | **1.494** | 0.010 / 0.010 |
| PEMS-BAY lags + head, three seeds averaged | 1.278 | 1.538 | 1.752 | **1.474** | |

- The source-check agent built its own head and gets the same: PEMS-BAY lag runs 1.525 to 1.490, METR-LA seed 42 minus 0.029, PEMS-BAY seeds 43 and 42 minus 0.054 and 0.001 (file 07, section 4.8).
- **Against the STAEformer authors' own log** (2.934 and 1.534) the gap was 0.045 and 0.049. After the head it is 0.017 and 0.019. So about 60% of the "implementation gap" is this fault.
- **METR-LA and history.** On test, history adds about 0.01. On validation it adds 0.000 for the three-seed average. By our own rule (choose on validation) history stays out on METR-LA.
- **For PEMS-BAY without lags** the history head should be fitted on the last 19 days of training. On validation this is 0.005 to 0.008 better than fitting on all training windows, for all three seeds and for their average. For the lag runs it is not better.

### 4.2 Head and polish are the same repair

I ran forward passes with the recipe agent's polished weights and fitted the same head on top.

| | Before | Head only | Polish only | Both |
|---|---|---|---|---|
| METR-LA 44 (429 windows) | 2.992 | 2.955 | 2.958 | 2.953 |
| METR-LA 42 (429 windows) | 2.962 | 2.937 | 2.945 | 2.941 |
| PEMS-BAY 43 (435 windows) | 1.612 | 1.572 | 1.595 | 1.572 |

- **The gains do not add up.** On top of the head the polish gives between -0.005 and 0.002.
- On PEMS-BAY, 30 polish steps reach about 45% of what the head reaches.

### 4.3 Why a head should not be fitted on windows V19 already knows

PEMS-BAY, history head, always 42,000 rows, two network seeds (`c5_oos.py`). Gain in average test MAE:

| Fitted on | V19 has seen these windows? | seed 42 | seed 43 | lag seed 42 | three seeds averaged |
|---|---|---|---|---|---|
| all training windows | yes | 0.023 | 0.074 | 0.036 | 0.031 |
| last 19 days of training | yes | 0.031 | 0.087 | 0.040 | 0.044 |
| first 9 days of validation | **no** | 0.062 | 0.099 | 0.047 | 0.063 |
| last 9 days of validation | **no** | 0.072 | 0.109 | 0.057 | 0.074 |
| all of validation | **no** | 0.068 | 0.108 | 0.054 | 0.071 |

- Being recent explains about a third of the difference (19 to 39%, depending on the run). Being unseen explains the rest.
- **Reason.** On its own training windows V19 already knows the typical week, so history looks useless there. In the test period the week has drifted, and history matters. The gain with a validation fit grows from 0.05 in the first two test weeks to 0.11 in the last (three seeds averaged).
- **The rows "validation" are a diagnosis, not a result.** They use validation labels for fitting. The clean way is in section 6, idea 1.
- With a validation fit all three plain seeds end at the same level (SD 0.001).
- On METR-LA the same step is worth only 0.007.

### 4.4 E5: the advantage of differences is a matter of fitting time

PEMS-BAY seed 43, fitted on training windows (`x2_form43.json`). Extra gain of history on top of the head:

| History fed as | passes | 15 min | 60 min | average |
|---|---|---|---|---|
| differences | 6 | 0.020 | 0.050 | 0.034 |
| absolute z-scores | 6 | 0.011 | 0.024 | 0.017 |
| differences | 40 | 0.020 | 0.059 | 0.034 |
| absolute z-scores | 40 | **0.024** | **0.058** | **0.037** |

The same happens for seed 42 with a validation fit: 0.064 against 0.055 after 6 passes, 0.054 against 0.060 after 30.

### 4.5 The training fault: what the stored runs say about its cause

**Eleven of twelve checkpoints are off, all in the same direction.** Share of training readings above the forecast, all steps (`fw_all.log`, `fw2.log`):

| | 42 | 43 | 44 |
|---|---|---|---|
| METR-LA | 55% | 55% | 59% |
| METR-LA lag runs | 56% | 61% | 56% |
| PEMS-BAY | **50%** | 57% | 59% |
| PEMS-BAY lag runs | 58% | 58% | 56% |

File 05 explains this mainly by chance: the checkpoint was saved in mid-swing at rate 1e-4. Two facts speak against that.

1. **The direction.** A random swing would go up or down. Eleven equal signs have a chance of 1 in 1,000.
2. **A second run does not fit.** File 05 names METR-LA 44 as the only exception, saved after 10,500 steps at the low rate 1e-5. PEMS-BAY lag seed 42 was saved after 15,000 steps at 1e-5 and is off as well (58%).

**A direct test with the stored logs.** The GPU wrote down its training loss. I computed the loss of the saved weights again on training windows, in full precision, without compile, with dropout on (`c7_gpu_vs_eager.py`).

| PEMS-BAY run | Rate when saved | Ordinary pass | GPU record | Difference | Relative to seed 42 |
|---|---|---|---|---|---|
| seed 42 (healthy) | 1e-5 | 1.3129 | 1.3123 | +0.001 | |
| **lag seed 42** | 1e-5 | 1.3821 | 1.3632 | **+0.019** | **+0.018 ± 0.003** |
| seed 43 | 1e-4 | 1.4253 | 1.4194 | +0.006 | +0.005 ± 0.004 |
| seed 44 | 1e-4 | 1.3914 | 1.3833 | +0.008 | +0.007 ± 0.003 |
| lag seed 43 | 1e-4 | | | | +0.021 ± 0.006 |
| lag seed 44 | 1e-4 | | | | +0.008 ± 0.004 |

- For lag seed 42 the GPU recorded a better loss than its saved weights give. At the rate 1e-5 the weights hardly move, so a swing cannot explain it.
- Its GPU loss with dropout (1.363) is even lower than the ordinary loss **without** dropout (1.366). Dropout normally costs about 0.017.
- **My reading:** in training mode the compiled GPU pass did not compute the same thing as the saved model. `torch.compile` is the first suspect. bf16 alone is not enough: others measured at most 0.003.
- **This is evidence, not proof.** It is one clear run. For the four runs saved at 1e-4 a swing could also explain the difference. The last two rows use a coarser grid and assume the same cost of dropout.
- Dropout itself is not the cause. For METR-LA 44 the share is 60% at 15 minutes with dropout on and off (`dropcheck.log`).
- Validation on the GPU was right. My recomputed validation errors fit the records.

### 4.6 The lookup (L-C2) after the head

PEMS-BAY, weights per horizon fitted on validation, 868 test windows (`c4_knn.json`). Gain of the lookup:

| Model | on V19 as it is | after the head | after the head with history |
|---|---|---|---|
| seed 42 | 0.007 | 0.006 | 0.003 |
| seed 43 | 0.018 | 0.006 | 0.002 |
| lag seed 44 | 0.004 | 0.002 | 0.001 |
| three seeds averaged | 0.003 | 0.002 | 0.001 |
| three lag runs averaged | 0.002 | 0.001 | 0.001 |

### 4.7 What different models bring to an average

Every fourth (METR-LA) or eighth (PEMS-BAY) test window (`c2_pairs.json`).

| Pair | METR-LA: error correlation, gain over the mean of the two | PEMS-BAY |
|---|---|---|
| two plain seeds | 0.94, 0.031 | 0.93, 0.029 |
| plain + road graph | 0.91, 0.047 | 0.92, 0.032 |
| plain + weather | 0.88, 0.070 | 0.92, 0.028 |
| plain + lags | 0.89, 0.053 | 0.89, 0.037 |

| METR-LA average of | MAE |
|---|---|
| three plain seeds | 2.936 |
| three plain seeds + 40% graph run | 2.911 |
| three plain seeds + 25% weather run (alone 3.041) | 2.916 |
| **three plain seeds + graph + weather, equal weights** | **2.903** |
| all eight stored runs | 2.901 |

- **A weak but different partner still helps on METR-LA.** That supports L-C1.
- **But 0.033 of that gain is already on our disk.** A D2STGNN blend has to beat 2.90, not 2.94.
- These mixes were compared on test data. The choice must be repeated on validation. The weights of the graph and weather runs are not in the pack, so I could not do it.
- On PEMS-BAY nothing beats the lag ensemble by more than 0.006.

### 4.8 Checked and useless: averaging with the forecast made 5 minutes earlier

For each target time I mixed in the previous forecast with a weight of 10, 20 or 30%. All 12 runs get worse on average, by 0.000 to 0.012 (`c3_lagged.log`).

### 4.9 How small a difference can three seeds show?

Smallest true difference that three seeds against three find with 80% probability (two-sided 5% t-test):

| | without the head | after the head |
|---|---|---|
| METR-LA | 0.071 | 0.042 |
| PEMS-BAY | 0.083 | 0.016 |
| PEMS-BAY lag runs | 0.031 | 0.029 |

So comparing after the head makes a PEMS-BAY experiment about five times sharper. On METR-LA most ideas below stay out of reach of three seeds.

---

## 5. The case against every idea

**Reference.** For E-C1, H-C4, A-C1, R-C1 and R-C3 the gain is against today's V19. For all others it is what I expect **on top of the head**, because the head is free. "Chance" means: the three-seed mean improves by more than one SD.

### 5.1 Overview

| Id | Idea | Verdict | METR-LA | PEMS-BAY | Chance (METR-LA, PEMS-BAY) | Same as |
|---|---|---|---|---|---|---|
| E-C1 | Correction head after training | **strong** | 0.028 (ensemble 0.017) | 0.030, lag runs 0.032, lag ensemble 0.028 | measured: just above one SD on both, three SD for the lag runs | |
| H-C4 | The same, or a non-linear output | **strong** | as E-C1 | as E-C1 | as E-C1 | E-C1 |
| R-C1 | GPU test, then polish | **strong** (the test) | 0.02 to 0.03, on top of the head 0 | 0.01 to 0.02, on top of the head 0 | 50%, 15%. On top of the head 3% | |
| I-C4 | Seed before the model is built | **strong** (a fix) | 0 | 0 | none expected | |
| L-C1 | D2STGNN averaged with V19 | plausible | 0.02 to 0.06 against the V19 ensemble | 0 to 0.01 | 55%, 10% | |
| A-C6 | D2STGNN | plausible | as L-C1 | as L-C1 | as L-C1 | L-C1 |
| I-C1 | Scaler from observed readings | plausible | 0 to 0.02 | 0 | 20%, 0% | |
| R-C2 | Retrain without compile | plausible | 0 to 0.02 | 0 to 0.02 | 20%, 20%. If the GPU test fails 50% | |
| E-C3 | Better history channels | plausible | 0 | 0.003 to 0.015 beyond today's lags | 3%, 30% | |
| H-C1 | Seasonal channels | plausible | 0 to 0.01 | as E-C3 | 5%, 30% | E-C3 |
| A-C1 | Input skip and head inside V19 | plausible | as E-C1, nothing on top | as E-C1, nothing on top | on top of the head 5%, 5% | E-C1 |
| L-C3 | Recover the training loss | weak | 0 to 0.02 | 0 to 0.01 | 20%, 5% | I-C1 and I-C3 |
| L-C2 | Lookup in the training set | weak | 0 | 0.001 | 0%, 1% | |
| I-C2 | Calendar channels, no compile | weak | about 0 | about 0 | 5%, 7% | |
| I-C3 | Best of several seeds | weak | 0 to 0.01 | 0 to 0.005 | 5%, 3% | |
| R-C3 | Offset per sensor | weak (E-C1 is better) | 0.020 | 0.014 | 35%, 5%. On top of the head 0% | E-C1 |
| E-C2 | Direct path from the readings | weak | 0 to 0.005 | 0 to 0.01 | 3%, 10% | |
| E-C4 | Weight averaging | weak | 0 to 0.01 | 0 to 0.01 | 7%, 7% | |
| R-C4 | Teach one model with the average | weak | 0.005 to 0.015 | 0.003 to 0.01 | 10%, 7% | |
| R-C5 | Horizon curriculum | weak | 0 to 0.01 | 0 to 0.01 | 6%, 5% | |
| R-C6 | Near-range copy | weak | 0 to 0.005 | 0 to 0.003 | 1%, 1% | |
| H-C2 | One-day side branch | weak | 0 to 0.01 | 0 to 0.003 | 8%, 3% | |
| A-C2 | Decoupled blocks | weak | 0 to 0.015 | 0 to 0.01 | 7%, 5% | |
| A-C3 | Graph branch | weak | 0 | 0 to 0.015 | 3%, 10% | |
| A-C4 | Target-time decoder | weak | 0 to 0.01 | 0 to 0.01 | 5%, 5% | |
| E-C5 | Missing flag and filled gaps | weak | 0 to 0.01 | 0 | 7%, 0% | |
| A-C5 | Input channels for gaps | weak | 0 to 0.01 | 0 | 7%, 0% | E-C5 |
| E-C6 | Weight decay groups, GELU | weak | -0.01 to 0.01 | -0.01 to 0.01 | 5%, 4% | |
| H-C3 | Pre-trained long-history encoder | **refuted** | 0 or worse | 0 to 0.005 | 2%, 3% | |
| E-C7 | Stop bad runs at epoch 10 | **refuted** | 0 | 0 | none | I-C3 |

Costs below use the A100 epochs of the facts sheet (55 s and 65 to 87 s) and USD 0.40 to 0.54 per hour. Speed without compile is not known, so such runs may cost more.

### 5.2 Repairing what we have

**E-C1, correction head.**
- *Against it.* It repairs a symptom. A well-trained run gains nothing (PEMS-BAY 42: 0.000). If new training no longer has the fault, most of this gain goes away. The first choice of its inputs was made on test data. Fitted on training windows it misses part of what is there.
- *What survives.* It works on 11 of 12 runs with one simple setup, and three other agents found the same with their own code.
- *Cheapest test.* Done. Left to do: freeze one setup on validation, run it once, report it.

**H-C4, the same idea.** Same objections. Its PEMS-BAY lag result (1.526 to 1.489) holds: I get 0.032, the source check 0.036. A non-linear output layer trained inside V19 is another matter. It would learn through the same training pass that produced the fault.

**A-C1, skip and head inside V19.** The frozen form is E-C1. Sensor and clock inputs add little: 0.003 and another 0.002 on PEMS-BAY 43. The joint form learns on windows V19 knows (section 4.3). *Test:* one PEMS-BAY run of 12 epochs, only after the GPU test.

**R-C1, GPU test and polish.**
- *Against it.* The polish adds nothing to the head (section 4.2). The gradient comparison in file 05 sets dropout to 0. A fault that only shows with dropout on would pass it. Only its last step, 40 training steps, could notice one.
- *Cheapest test, sharper.* On the rented GPU load PEMS-BAY lag seed 42. Take the 862 training windows 2,004, 2,044, ... Compute the mean loss with dropout ON, several passes, once eager and once compiled with bf16, on PyTorch 2.11.0 and on the version planned for new runs. The ordinary pass gives 1.382. The old run recorded 1.363. If the compiled pass gives about 1.363, the fault is found. This takes minutes and costs less than USD 0.10.

**R-C2, retrain without compile.**
- *Against it.* After the head only 0.017 and 0.019 are left to the authors' log. SAGT trained the official model without compile and still got 2.99 and 1.57.
- *For it.* Section 4.5, and two outside projects without compile reach 2.931 to 2.933.
- *Cheapest test.* The GPU test. If it fails, every old run is suspect and this becomes the new baseline. If it passes, one METR-LA seed of 22 epochs is enough to look. In both cases train new runs without compile, so the control arm comes for free.

**R-C3, offset per sensor.** The numbers are right. But the head is better on 11 of 12 runs, and this version uses validation labels. The same offsets fitted on training windows do as well on METR-LA (0.014 / 0.013 / 0.033 against 0.015 / 0.013 / 0.033). Use it as a quick health check, fitted on training windows.

**I-C3, continue the best seed.** This is selection. The three runs are worth more as an average (0.042 and 0.038). After the head the PEMS-BAY seeds have 1.549 / 1.546 / 1.556. The one that would have been dropped (43) is the best. *Test:* done.

**E-C7, stop bad runs at epoch 10.** At epoch 10 the link does not exist within the lag runs (0.12). And the "bad" runs are good members once the head is on. If a run must be cut, decide at epoch 12, on corrected validation error. *Test:* done.

**I-C4, seed order.** Correct and free. It lowers no error, and old runs stay unrepeatable. *Test:* a unit test that two builds with one seed give equal weights.

### 5.3 Training recipe

**I-C1, scaler from observed readings.**
- *Against it.* The head closes 60% of the gap that this idea wants to explain. Polished V19 seeds reach about 2.75 on validation. That equals the authors' log (2.754), which has zeros in its scaler. Both outside projects with the other scaler also train without compile, so the two causes are mixed. The proposed rule (adopt at 2.755 on raw validation) would be passed by any checkpoint that happens to be balanced.
- *Cheapest test.* After the GPU test: METR-LA, both scalers, both without compile, three seeds, 22 epochs, compared after the head. 2 A100-hours, about USD 0.8 to 1.1.

**L-C3, recover the training loss.** Part 1 is I-C1. Part 2 is clipping plus I-C3. Clipping at 5 was tried on the official STAEformer with three seeds: 1.57 ± 0.02, no better than V19 (1.583 ± 0.027). *Test:* only the one of I-C1.

**I-C2, calendar channels.** The two outside projects that reach 2.93 feed speed only. The clock and the weekday are already in V19's tokens. What is useful here is "no compile", and that is R-C2. *Test:* one extra arm in the I-C1 experiment, no own money.

**E-C4, weight averaging.** The bounds 0.062 and 0.058 are for independent seeds. The weights of one run share one solution. Part of the bound is the common fault (section 3). The only test on a STAEformer gave 3.343 against 3.339, together with another change. *Test:* keep the average as a by-product of any paid run and score it on validation.

**R-C4, teach one model with the average.** After the head the average itself is worth only 0.031 / 0.025 / 0.020, and a student gets a part. The teacher has seen the training windows (PEMS-BAY: 1.30 there, 1.53 on validation), so it also teaches what it memorised. The evidence is from older recurrent models without repeats. *Test:* 5 epochs from one seed per data set, with and without the teacher: about 25 A100-minutes, USD 0.2.

**R-C5, curriculum.** Two of three ablations show 0.01. The large one (0.06) is a model that forecasts in chunks, where near steps feed far ones. V19 predicts all steps at once from one layer. The STAEformer authors had the switch and left it off. *Test:* three seeds and three controls with the same later rate drops: 2.8 A100-hours, USD 1.1 to 1.5. Not worth it.

**R-C6, near-range copy.** Its own estimate (0.005 and 0.003) is too small to be shown by any run we can pay for. The head already gives 0.03 to 0.04 at 15 minutes. *Test:* none.

**E-C6, weight decay groups and GELU.** A correlation of 0.46 to 0.49 over six models is not significant (0.81 would be needed). The best PEMS-BAY run has 577 dead units. PEMS-BAY already overfits by 0.2. It changes three things at once. *Test:* three METR-LA seeds of 22 epochs, 1 A100-hour. Not now.

### 5.4 History

**E-C3 and H-C1, better history channels.**
- *Against them.* The stated reason for differences does not hold (section 4.4). Beyond today's lag runs, richer history adds 0.003 to 0.008 per run and 0.000 for the ensemble in a clean fit. A network trained on windows it knows undervalues history (section 4.3). On METR-LA validation shows no gain.
- *Cheapest test.* First the head on unseen windows (section 6, idea 1). It uses the same channels without retraining V19. If channels are built anyway, use clock time and missing flags.

**H-C2, one-day branch.** The published gain (0.02 to 0.03) is one SD, from single runs. The PEMS-BAY part failed in the only outside re-run (1.93 at 60 minutes). Two agents found next to nothing in the last 24 hours once the lags are there. *Test:* three METR-LA seeds of 22 epochs after the head, 1 A100-hour. I would not pay for it.

**H-C3, pre-trained encoder.** Three independent facts speak against it. STEP's own encoder explained nothing of V19's error (file 03). City-Scale-AI tried a one-week encoder on a STAEformer for METR-LA four times and got 3.48 to 3.52 instead of 3.34 (file 07). On flow data it gives STAEformer only 1.2 to 1.6%. One official PEMS-BAY seed costs more than this whole budget. *Test:* done on the CPU.

**L-C2, lookup.** Right numbers, but the head with history already holds the same information (section 4.6). It leaves 0.001. It also needs the whole training set at forecast time. *Test:* done. If somebody wants more: use V19's inner state as the key, on the CPU.

### 5.5 Network changes

**L-C1 and A-C6, D2STGNN.**
- *Against it.* Five outside re-runs on METR-LA: two are good (2.555 at 15 minutes in the loss-function study, average 2.91 in LibCity), three have averages of 3.00, 3.01 and 3.05, all worse than V19. In the one pipeline that ran both, D2STGNN (3.01) and STAEformer (3.02) are equal. The result is an ensemble, and our own five V19 variants already average to 2.903. On PEMS-BAY a partner of that quality gave 0.008.
- *What survives.* Error correlation counts more than quality. A partner with 3.04 still gave 0.020 on METR-LA. If the good result is reached, I expect about 0.05.
- *Cheapest test.* One METR-LA seed, about 3.4 hours on an RTX 3090, USD 0.6 to 0.7. The 152 s per epoch were measured with batches of 64, so batch 32 may take longer. Store validation forecasts. Go on only if the blend with the corrected V19 ensemble is at least 0.02 better on validation.

**A-C2, decoupled blocks.** The ablation removed them from a tuned recurrent graph model. That says little about adding them to full attention with learned sensor embeddings. Two agents found no unused neighbour information in V19's errors. It adds 66 to 72% parameters. *Test:* wait for L-C1. If D2STGNN does not reach 2.95 in our own pipeline, drop this.

**A-C3, graph branch.** Road-graph information failed here once (+0.002 and +0.079). In the three-seed re-run TESTAM and STAEformer are equal on METR-LA (2.99). TESTAM's PEMS-BAY lead (1.53 against 1.57) is real, but several parts differ at once. It costs 50 to 57% more arithmetic. *Test:* three PEMS-BAY seeds of 12 epochs with one graph layer, after the head, about 1 A100-hour. Low priority.

**A-C4, target-time decoder.** The clock time of the target is the clock time of the input plus a constant. V19 has it. Clock inputs gave the head 0.003 on PEMS-BAY 43. TESTAM's METR-LA result, the main support, was not repeated. *Test:* target-clock features in the head, on the CPU.

**E-C2, direct path.** Its bounds (0.017 and 0.024) lie inside what the head already takes. After the head all PEMS-BAY runs have 0.86 at 5 minutes. And PEMS-BAY 42 reaches 0.864 without any skip, so the network can follow the last reading when it is trained properly. *Test:* three PEMS-BAY seeds of 12 epochs without compile, compared after the head: under 1 A100-hour, USD 0.3 to 0.5.

**E-C5 and A-C5, missing readings.** Only 6.4% of the scored labels are touched, and the ceiling is 0.030. Missing flags given to the head changed nothing (0.0255 with, 0.0265 without). No leading model uses a flag. *Test:* a third arm in the I-C1 experiment, no own money.

---

## 6. What everyone missed

1. **Fit the head on windows V19 has not seen.** Train one extra PEMS-BAY V19 without the last 19 days of the training period, with the same recipe. Forecast those 19 days. Fit the history head there. Apply it to the stored V19. Validation and test stay untouched. Section 4.3 suggests 0.01 to 0.04 more than the clean head: about 1.475 instead of 1.497 for the three plain seeds averaged. *Cost:* one run, about 0.6 to 1.1 A100-hours, USD 0.2 to 0.6. *Open question:* the head must meet the same kind of fault in both models. So make this run with the training that new runs will use.
2. **Test the compiled pass with dropout on** (section 5.2, R-C1), with the number to look for: 1.382 against 1.363.
3. **Compare all arms after the head**, on validation. Otherwise an experiment mostly measures how balanced a checkpoint happens to be. The old verdict on the road graph for PEMS-BAY (+0.079) may be affected. For the METR-LA lags I checked: after the head they are still 0.05 worse than plain V19, so that verdict stands.
4. **Use the runs we already paid for.** On METR-LA the five plain, graph and weather runs average to 2.903, against 2.936 for three seeds. Make validation forecasts for the graph and weather runs and fix the weights there. This is also the bar for D2STGNN.
5. **Fit the history head on recent training weeks** for PEMS-BAY without lags. Free, and chosen on validation (section 4.1).
6. **Fine-tune V19 on the last training weeks.** The PEMS-BAY week drifts, and recent windows help the head. One or two epochs at 1e-5 or 1e-4 on the last four to six weeks cost a few GPU minutes. Untested.
7. **Checked, no gain:** averaging with the forecast made 5 minutes earlier (section 4.8).

---

## 7. Traps in the protocol

1. **Fitting on validation is training on validation.** It gives large gains (with history on PEMS-BAY from 0.045 for the lag ensemble to 0.117 for seed 43), but such a number cannot stand next to published single models. Blend weights and a few offsets are tolerable if disclosed. A network with thousands of weights is not.
2. **A head fitted on validation cannot be judged on validation.** Example, METR-LA 42, history head, 30 passes: gain 0.175 on validation, 0.012 on test.
3. **Validation and test labels overlap by 11 steps.** The last validation window reaches 11 steps into the test labels. Leave out the last 23 windows of a split before fitting anything on it. The same holds between training and validation.
4. **Samples of windows are not the full test set.** PEMS-BAY seed 42 has 1.552 on all windows, but 1.549, 1.550 or 1.565 on every 4th, 6th or 12th. Compare before and after on the same windows only.
5. **Thinning can hit the same clock times.** 288 steps are a day. Every 48th window gives only six clock times. Use a step like 47. My own METR-LA training grid had this flaw. The gains agree with those from a denser grid.
6. **An average "including today" leaks.** A 14-day profile or a training average used during training must leave out the day of the target.
7. **Row lags are not clock lags** in the week after 12 March 2017 on PEMS-BAY.
8. **History counts as input.** A model with a 14-day profile must be listed with "14 days", also if only the head uses it.
9. **Do not add up gains** of E-C1, H-C4, A-C1, R-C1, R-C3, E-C2 and L-C2. They overlap almost fully.
10. **Judging seeds before the head misleads.** Report every seed that was started.
11. **Stored labels are rounded.** For comparisons with "repeat the last reading" use the CSV file.
12. **The test set has been looked at many times today.** Several agents, including me, tried dozens of variants on it. Fix the final setup on validation, then score it once. Expect a slightly smaller gain than in these notes.
13. **Day intervals are not seed intervals.** A narrow bracket does not mean that the next seed will behave the same.
14. **PyTorch version.** Write it into every run. Versions 2.10 to 2.14.1 contain compile faults (file 07, section 4.6). Without compile this does not matter.

---

## 8. What I would do, in this order

| Step | What | Cost | Decision |
|---|---|---|---|
| 0 | Freeze one head on validation and apply it to all stored runs. PEMS-BAY without lags: with history, last 19 training days | none | new reference: 2.951 / 2.920 and 1.494 / 1.474 |
| 1 | GPU test with dropout on | under USD 0.10 | compile or not, and are old runs suspect |
| 2 | PEMS-BAY: one run without the last 19 training days, for the head | USD 0.2 to 0.6 | keep if validation gains 0.01 or more over step 0 |
| 3 | METR-LA: two scalers, no compile, three seeds, 22 epochs | USD 0.8 to 1.1 | adopt if better by 0.02 on validation after the head. Three seeds show a pattern, not a proof (section 4.9) |
| 4 | METR-LA: one D2STGNN seed | USD 0.6 to 0.7 | go on if the blend gains 0.02 on validation |

Together under USD 3. No rental is approved yet. The project owner decides.

---

## 9. What contradicts what

- **File 05 against section 4.5.** File 05 calls the fault mostly ordinary. The equal signs, the second run at 1e-5 and the loss comparison speak for a systematic cause.
- **File 06 on the form of history** (E5) against section 4.4. The effect is one of short fitting.
- **File 03 against file 06 on the size of the history gain.** My numbers support file 06.
- **File 06 on early stopping (E-C7) and file 02 (I-C3)** against section 4.1. After the head there is no bad PEMS-BAY seed on test. On validation seed 42 still leads by 0.012, so validation would pick the seed that ends last on test.
- **How far V19 is behind a good STAEformer.** 0.045 to 0.049 before the head, 0.017 to 0.019 after it.

## 10. What I could not check

- **Anything on a GPU.** The compile question stays open.
- **Section 4.5 for METR-LA.** There is no healthy METR-LA run to compare with.
- **Idea 1 of section 6 itself.** Its gain comes from fits on validation windows. A held-out part of the training period lies further from the test period and may give a little less.
- **Whether the head helps a run trained without the fault.** PEMS-BAY 42 suggests no for the plain head and yes (0.03) for the history head.
- **D2STGNN.** No forecasts exist here. The expected blend gain is an estimate from our own model variants.
- **The graph and weather runs** on validation and with the head. Their weights are not in the pack.
- **Neighbours in the head.** I left them out. File 06 found that they do not help.
- **Prices without compile.** V19's speed without compile was never measured.
- My chances in section 5.1 are judgements, not calculations.

## 11. Files

Folder: `challenge-ideas/`.

| File | Content |
|---|---|
| `cc.py`, `corr.py`, `fw.py`, `x2.py` | shared code: windows, features, small network, forward passes |
| `c1_simple.py`, `c1_simple.json`, `e2_exact.log` | E1, E2, E7, E8 |
| `x1_a.json`, `x1_b.json`, `x1_c.json`, `x2_form43.json`, `x2_la42.json` | E3, E4, E5, E6 |
| `fw_all.py`, `fw2.py`, `fw3.py`, `fc/` | forecasts of all checkpoints on training and validation windows, and of the polished weights |
| `x2_bay_all.json`, `x2_bay_lag.json`, `x2_la_all.json`, `x2_la_pol42.json` | head with training and validation fits, every run |
| `x3_final.py`, `x3_bay.json`, `x3_la.json` | the table in section 4.1 |
| `x2_la_pol.json`, `x2_la_pol42.json`, `x2_bay_pol.json` | head and polish (4.2) |
| `c5_oos.py`, `c5_oos.json`, `c6_recent.py`, `c6_recent.json` | seen and unseen windows, recent windows (4.1, 4.3) |
| `c7_gpu_vs_eager.py`, `c7_gpu_vs_eager.log`, `c7b.log`, `dropcheck.log` | the GPU record against an ordinary pass (4.5) |
| `c4_knn.py`, `c4_knn.json` | lookup after the head (4.6) |
| `c2_pairs.py`, `c2_pairs.json`, `c3_lagged.log` | averages of stored runs (4.7, 4.8) |
| `web/`, `tabs.py` | papers read again |
