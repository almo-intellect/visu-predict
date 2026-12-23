# 06. Where V19's error comes from

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Measured on our own stored predictions, 22 December 2026. No web research. Agent name: `our-errors`. All ids start with "E".

All errors are test MAE in mph unless a line says otherwise. "V19" means the mean of the three single base models (seeds 42, 43, 44). Square brackets hold 95% intervals from a bootstrap over whole days.

## 1. Short answer

**Three facts that should drive the next architecture**

1. **V19 uses badly what it already sees.** A small network that gets only V19's own forecast and V19's own inputs can correct it. It removes 0.04 to 0.05 mph on METR-LA. On PEMS-BAY it removes 0.08 to 0.10 mph from a bad seed (10% of the error at 5 minutes) and 0.00 to 0.05 mph from the good seed. V19's forecasts are pulled toward the middle and follow the current speed too weakly. At 5 minutes, two of three PEMS-BAY seeds lose to "repeat the last reading" on 30 to 39% of the sensors. The next model needs a direct path from the last readings to the output, and a calibrated output.
2. **PEMS-BAY lacks history. METR-LA does not.** Yesterday, last week and the 14-day profile add 0.03 mph at 15 minutes, 0.07 at 30 and 0.11 to 0.14 at 60 on PEMS-BAY. On METR-LA they add at most 0.01 at 15 minutes and 0.01 to 0.04 at 60. History pays where the daily pattern drifts. Fed as differences to the current level it gives about twice as much as fed as absolute speeds.
3. **Seed noise costs 0.06 mph on both data sets.** Averaging infinitely many seeds would remove 0.062 (METR-LA) and 0.058 (PEMS-BAY). That is nearly all of the 60-minute gap on METR-LA, but only a third of the 15-minute gap on both. What stays after averaging is a gap at 15 minutes (0.124 and 0.080 mph).

**What would NOT help, according to our own data**

- **Better handling of missing readings:** at most 0.03 mph on METR-LA and nothing on PEMS-BAY. Only 6.4% of the scored labels have a dirty input.
- **Long history for METR-LA below 30 minutes:** 0.00 to 0.01 mph.
- **Feeding back recent forecast errors:** at most 0.005 mph for a healthy model. It only repairs bad seeds.
- **More neighbour information:** the last hour of 6 neighbours adds 0.00 to 0.01 mph after V19 has done its work. The neighbours' long history adds nothing once the sensor's own history is there.
- **Special modules for "hard" sensors:** the worst 10% of sensors carry only 17 to 19% of the error, and they are hard for persistence too.
- **Training in fp32 instead of bf16:** rounding changes the forecasts by 0.01 to 0.06 mph and the MAE by at most 0.002.
- **Mixing model variants in an ensemble on PEMS-BAY:** no better than three lag models.

## 2. Data and checks

- I used the stored test predictions of 16 runs, the two CSV files, the training histories and the 12 checkpoints in `pack/`.
- **Alignment is exact.** Test sample i starts at step 27,399 + i (METR-LA) or 41,674 + i (PEMS-BAY). The stored label [i, h] equals the CSV value at step start + 12 + h for every value of all 16 runs, after rounding to float16.
- **The recorded MAE is reproduced** for all 16 runs and all horizons within 0.0002 mph. The number of scored labels matches too.
- Rebuilt on the CPU, the checkpoints give the stored predictions within 0.08 mph (mean difference 0.011 to 0.014). The validation MAE on every third window is 2.7760 against 2.7761 on record (METR-LA seed 42).
- The test periods are 24 days (METR-LA, 4 to 27 June 2012) and 37 days (PEMS-BAY, 25 May to 30 June 2017).
- **Test data is dirtier than training data on METR-LA.** Zeros are 7.1% of the training readings and 12.1% of the test readings. PEMS-BAY has no zeros at all in this file.

Script: `e0_align.py`. Result: `json/e0_alignment.json`.

## 3. E1: where the error sits

"Free flow" speed of a sensor is the 85th percentile of its training readings. "Congested" means below 75% of that. The regime compares the last reading before the forecast with the true value at the target time.

| Regime | METR-LA: labels / share of error / MAE | PEMS-BAY: labels / share of error / MAE |
|---|---|---|
| free flow, stays free | 81.1% / 49.9% [47, 53] / 1.83 | 90.6% / 62.0% [59, 66] / 1.08 |
| slowing (free to congested) | 3.4% / 16.3% [16, 17] / 14.09 | 1.8% / 12.6% [12, 14] / 11.16 |
| congested, stays congested | 11.1% / 23.8% [22, 26] / 6.38 | 5.8% / 18.9% [17, 21] / 5.16 |
| recovering (congested to free) | 3.5% / 8.6% [8, 9] / 7.43 | 1.8% / 6.5% [6, 7] / 5.67 |
| no reading in the last hour | 0.8% / 1.4% / 4.84 | none |

- **Most error is quiet error.** On PEMS-BAY 62% of all error is made in steady free flow, with small misses of about 1 mph. On METR-LA it is 50%.
- **Transitions are rare but expensive.** Slowing and recovering hold 7% (METR-LA) and 4% (PEMS-BAY) of the labels and 25% and 19% of the error.
- With the congestion limit at 60% or 85% of free flow the picture stays the same (`json/e1_*.json`).

| Horizon | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| METR-LA MAE | 2.29 | 2.70 | 3.01 | 3.38 |
| PEMS-BAY MAE | 0.91 | 1.35 | 1.65 | 1.90 |
| Share of the total error, METR-LA (12 steps = 100%) | 6.4% | 7.5% | 8.4% | 9.5% |
| Share of the total error, PEMS-BAY | 4.8% | 7.1% | 8.7% | 10.0% |

- **Time of day.** Weekday 15:00 to 20:00 is the worst period on METR-LA: 17% of labels, 26% of error, MAE 4.45. On PEMS-BAY the two weekday peaks hold 27% of labels and 46% of error (MAE 2.69 and 2.66). Weekends are easy on PEMS-BAY (1.02).
- **METR-LA is noisy at night.** Between 02:00 and 04:00 its MAE is 2.7 to 2.9, against 0.8 on PEMS-BAY.
- **The error is not concentrated in a few sensors.** The worst 10% of sensors carry 17.4% (METR-LA) and 18.8% (PEMS-BAY) of the error. The worst half carries 65% and 63%.
- **Hard sensors are hard for everyone.** A sensor's V19 error correlates 0.98 (METR-LA) and 0.91 (PEMS-BAY) with its persistence error. The three seeds agree on the ranking (0.98 to 1.00).
- **The error is concentrated in few moments.** The worst 5% of single forecasts hold 35% (METR-LA) and 38% (PEMS-BAY) of the error. The median error is only 1.40 and 0.76 mph.

Script: `e1_where.py`. Results: `json/e1_METR-LA.json`, `json/e1_PEMS-BAY.json`.

## 4. E2: missing data (METR-LA only)

**Most zeros do not matter, because the labels are missing too.** 77% of all zeros come from moments when more than 90% of the network is silent. So only 6.4% of the scored labels have a zero among their sensor's own 12 inputs.

| Zeros among the 12 inputs | share of labels | share of error | MAE | MAE at 5 / 15 / 60 min |
|---|---|---|---|---|
| 0 | 93.6% | 92.2% | 2.93 [2.77, 3.07] | 2.27 / 2.66 / 3.33 |
| 1 to 3 | 2.9% | 3.2% | 3.27 [2.88, 3.77] | 2.60 / 3.03 / 3.54 |
| 4 to 11 | 2.6% | 3.2% | 3.67 [3.18, 4.08] | 2.74 / 3.24 / 4.30 |
| 12 | 0.8% | 1.4% | 4.84 [4.20, 5.69] | 6.00 / 5.33 / 4.59 |

- **What hurts is a missing LAST reading.** Dirty windows with the last reading present have MAE 3.19. With the last reading missing it is 4.75.
- **Upper bound.** If dirty inputs were as good as clean ones for the same sensor and hour, the average MAE would fall by 0.030 mph [0.010, 0.053]. Matching also on weekend gives 0.036 [0.017, 0.061]. Matching on sensor, period and traffic state gives 0.022 [0.011, 0.036].
- **Silent neighbours do not hurt a clean sensor.** If 10% or more of the network is silent, a clean sensor loses 0.001 mph [-0.001, 0.004] on average.

**Filling the gaps without retraining does not help.** I ran V19 (seed 42) on 160 random test windows with the zeros replaced:

| Missing inputs replaced by | change of the average MAE (positive = better) |
|---|---|
| last valid reading | -0.012 [-0.054, 0.018] |
| last reading up to 30 minutes old, then the usual value for that time | 0.000 [-0.021, 0.017] |
| the usual value for that time | +0.005 [-0.016, 0.023] |

The model has learned to read a zero as "missing". Sensors with 12 zeros even get worse (4.38 to 4.78 or 5.21).

**Lag channels of the lag runs.** Difference between the lag runs and the base runs (means of 3 seeds each) on the same labels:

| Lag channels of that sensor and window | share of labels | lag runs minus base | at 60 min |
|---|---|---|---|
| all 24 lag readings present | 71.4% | +0.030 [+0.013, +0.051] | +0.038 |
| at least one missing | 28.6% | +0.122 [+0.082, +0.176] | +0.189 |

- Missing lag readings explain 62% of the damage (0.035 of the 0.056 mph).
- **Even with perfect lag channels the lags do not help METR-LA.** In steady free flow the change is 0.00. In recoveries it is +0.67 mph.

Scripts: `e2_missing.py`, `e2b_impute.py`. Results: `json/e2_missing.json`, `json/e2b_impute.json`.

## 5. E3: seed noise against bias

I averaged the predictions of 1, 2 and 3 seeds and fitted MAE = a + b / K. The fit is almost perfect: the error at K = 2 is at most 0.0006 mph. "Infinite" is the value a.

| | horizon | 1 seed | 2 | 3 | infinite | removed by averaging |
|---|---|---|---|---|---|---|
| METR-LA | 15 min | 2.698 | 2.671 | 2.662 | 2.644 | 0.054 [0.050, 0.059] |
| | 30 min | 3.008 | 2.977 | 2.966 | 2.945 | 0.063 [0.057, 0.068] |
| | 60 min | 3.382 | 3.343 | 3.330 | 3.304 | 0.078 [0.071, 0.086] |
| | average | 2.979 | 2.948 | 2.937 | 2.916 | **0.062** [0.057, 0.068] |
| PEMS-BAY | 15 min | 1.352 | 1.331 | 1.324 | 1.310 | 0.043 [0.040, 0.045] |
| | 30 min | 1.648 | 1.619 | 1.610 | 1.591 | 0.058 [0.053, 0.062] |
| | 60 min | 1.902 | 1.863 | 1.850 | 1.824 | 0.078 [0.071, 0.085] |
| | average | 1.583 | 1.555 | 1.545 | 1.526 | **0.058** [0.053, 0.062] |
| PEMS-BAY with lags | average | 1.526 | 1.508 | 1.502 | 1.490 | 0.035 [0.031, 0.040] |

**How much of our gap to the published numbers is seed variance?** The published values are the best per horizon in FACTS.md, section 3.

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| METR-LA gap to the best (2.52 / 2.90 / 3.30) | 0.178 | 0.108 | 0.082 |
| share of it that is seed variance | 31% | 58% | 95% |
| PEMS-BAY gap to the best (1.23 / 1.53 / 1.77) | 0.122 | 0.118 | 0.132 |
| share of it that is seed variance | 35% | 49% | 59% |

- **After perfect averaging, the gap that stays is at 15 minutes:** 0.124 mph on METR-LA and 0.080 on PEMS-BAY.
- A fair warning: the published numbers are single models, so they carry seed variance too.
- **Where seeds disagree.** The 13% (METR-LA) and 7% (PEMS-BAY) of forecasts below 75% of free flow hold 69% and 66% of the seed variance.
- **The disagreement is not a simple offset.** A constant offset per sensor and horizon explains 2 to 3% of it. An offset per sensor, horizon and hour explains 7 to 13%.
- **Mixing variants.**

| Members | METR-LA average | PEMS-BAY average |
|---|---|---|
| base x 3 | 2.937 | 1.545 |
| lags x 3 | 2.970 | 1.502 |
| base x 3 + lags x 3 | 2.925 | 1.502 |
| base x 3 + graph + weather | 2.905 | 1.541 |
| all 8 runs | 2.904 | 1.508 |

Mixing in worse models helps METR-LA a little. On PEMS-BAY nothing beats the three lag models by more than noise.

Script: `e3_ensemble.py`. Results: `json/e3_METR-LA.json`, `json/e3_PEMS-BAY.json`.

## 6. E4: errors that are already visible

At forecast time the errors of earlier forecasts are known for all targets up to now.

**How strongly do they predict the next error?** Correlation of the error at horizon h with the newest known error (forecast issued 1 step ago) and with older ones:

| Data, seed | horizon | issued 1 step ago | 3 | 6 | 12 | yesterday, same time and horizon |
|---|---|---|---|---|---|---|
| METR-LA 42 | 5 min | 0.10 | 0.06 | 0.04 | 0.01 | 0.05 |
| | 60 min | 0.05 | 0.07 | 0.09 | 0.09 | 0.15 |
| PEMS-BAY 42 (good) | 5 min | 0.10 | 0.04 | 0.01 | -0.01 | 0.05 |
| | 60 min | 0.05 | 0.09 | 0.10 | 0.09 | 0.17 |
| PEMS-BAY 43 (bad) | 5 min | **0.22** | 0.09 | 0.05 | 0.03 | 0.11 |
| | 60 min | 0.09 | 0.08 | 0.08 | 0.08 | 0.17 |

**What would a correction gain?** Linear in the last 12 known errors, fitted on the first half of the test period, scored on the second. The numbers are the gain beyond a constant shift, in mph.

| | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| METR-LA 42, own errors | 0.004 | 0.002 | 0.003 | 0.003 |
| METR-LA 42, plus yesterday's error | 0.005 | 0.004 | 0.009 | 0.016 |
| PEMS-BAY 42, own errors | 0.005 | 0.003 | 0.004 | 0.004 |
| PEMS-BAY 42, plus yesterday's error | 0.006 | 0.008 | 0.016 | 0.029 |
| PEMS-BAY 43, own errors | **0.034** | 0.020 | 0.020 | 0.016 |
| PEMS-BAY 43, plus yesterday's error | 0.043 | 0.030 | 0.036 | 0.049 |
| PEMS-BAY ensemble, own errors | 0.011 | 0.007 | 0.008 | 0.008 |

- **A healthy model leaves almost nothing in its recent errors.** At most 0.005 mph.
- **A bad seed repeats its errors.** That is the level defect of fact 1, not new information.
- **Yesterday's error at the same clock time helps at 30 to 60 minutes.** That is history again (fact 2).
- Errors of neighbours add 0.000 to 0.004 mph.

Scripts: `e4_lean.py` (final numbers) and `e4_past_errors.py` (first version, METR-LA). Results: `json/e4_lean_*.json`, `json/e4_METR-LA.json`.

## 7. E5: what is missing from the input?

**Method.** I froze V19 and trained a small network (two hidden layers of 64 units, absolute-error loss) to predict its error (label minus forecast). It learns on the first half of the test period and is scored on the second half (12 days METR-LA, 19 days PEMS-BAY). This is a diagnosis. It can never be a result. The gain has two parts:

- **C, "already seen":** V19's own 12 forecasts, the sensor's 12 readings, the count of missing readings, the last hour of 6 neighbours, the clock, and fixed sensor statistics. A gain here means V19 uses its input badly.
- **History, "never seen":** S = the sensor's average at the target time in training. L = readings one day and one week before, with neighbours in time. R = average of the same clock time over the last 14 days of the same day type. H = the same sensor 1 to 24 hours back. N = day lag, week lag, 14-day profile and the last 3 hours of the 3 nearest upstream and 3 nearest downstream sensors.

**Part 1: what V19 sees but does not use well** (gain in mph, adding one group at a time, seed 42)

| Added group | METR-LA 5 / 15 / 30 / 60 min | PEMS-BAY 5 / 15 / 30 / 60 min |
|---|---|---|
| a constant shift only | 0.010 / 0.017 / 0.007 / 0.008 | 0.000 / 0.000 / 0.000 / 0.000 |
| V19's own forecast (calibration) | 0.025 / 0.042 / 0.047 / 0.041 | 0.003 / 0.015 / 0.030 / 0.037 |
| + own 12 readings | 0.044 / 0.047 / 0.048 / 0.043 | 0.016 / 0.021 / 0.036 / 0.042 |
| + number of missing readings | 0.044 / 0.047 / 0.046 / 0.040 | (none missing) |
| + neighbours' last hour | 0.055 / 0.047 / 0.045 / 0.038 | 0.013 / 0.021 / 0.038 / 0.047 |
| + clock and sensor statistics (= C) | 0.055 / 0.047 / 0.048 / 0.040 | 0.014 / 0.021 / 0.039 / 0.049 |

A longer fit gave a little more on METR-LA (C = 0.072 / 0.055 / 0.053 / 0.045), so these are lower limits.

**Part 2: what V19 does not see** (extra gain on top of C, seed 42)

| History set | METR-LA 5 / 15 / 30 / 60 min | PEMS-BAY 5 / 15 / 30 / 60 min |
|---|---|---|
| S, training average | 0.002 / 0.004 / 0.001 / 0.011 | 0.001 / 0.006 / 0.013 / 0.026 |
| L, one day and one week before | -0.001 / 0.007 / 0.010 / 0.029 | 0.004 / 0.023 / 0.049 / 0.105 |
| R, 14-day recent profile | 0.000 / 0.011 / 0.013 / 0.021 | 0.006 / 0.025 / 0.053 / 0.101 |
| **S + L + R** | 0.000 / 0.011 / 0.016 / 0.036 | **0.007 / 0.035 / 0.067 / 0.136** |
| 95% interval at 60 min | [0.011, 0.059] | [0.111, 0.161] |
| H, the last 24 hours | 0.001 / -0.002 / -0.005 / -0.009 | 0.001 / 0.008 / 0.017 / 0.036 |
| N, neighbours' history | -0.007 / -0.005 / -0.007 / -0.013 | -0.003 / 0.000 / 0.003 / 0.017 |
| everything | -0.003 / 0.009 / 0.007 / 0.029 | 0.003 / 0.033 / 0.067 / 0.141 |

**Does it hold for other models?**

| Model, how the correction was fitted and scored | C ("already seen") 5 / 15 / 30 / 60 min | history (S + L + R) on top |
|---|---|---|
| PEMS-BAY seed 43 (bad), half and half | **0.097** / 0.087 / 0.081 / 0.087 | 0.008 / 0.034 / 0.072 / 0.127 |
| PEMS-BAY ensemble of 3, half and half | 0.039 / 0.038 / 0.046 / 0.051 | 0.006 / 0.031 / 0.067 / 0.110 |
| PEMS-BAY **lag** ensemble, half and half | **0.073** / 0.044 / 0.034 / 0.033 | 0.003 / 0.008 / 0.016 / 0.033 |
| METR-LA ensemble of 3, half and half | 0.045 / 0.046 / 0.046 / 0.027 | -0.006 / 0.006 / 0.009 / 0.022 |
| PEMS-BAY seed 42, fitted on validation, all test days | - / 0.013 / - / 0.022 | - / 0.028 / - / 0.110 |
| PEMS-BAY seed 43, fitted on validation, all test days | - / 0.082 / - / 0.058 | - / 0.030 / - / 0.106 |
| METR-LA seed 42, fitted on validation, all test days | - / 0.041 / - / 0.017 | - / 0.008 / - / 0.020 |
| PEMS-BAY seed 43, fitted on **training** windows, all test days | - / 0.070 / - / 0.035 | - / 0.022 / - / 0.076 |
| PEMS-BAY seed 42 (good), fitted on **training** windows, all test days | - / 0.000 / - / 0.001 | - / 0.024 / - / 0.052 |
| METR-LA seed 42, fitted on **training** windows, all test days | - / 0.037 / - / 0.005 | - / -0.001 / - / 0.007 |

**Does the form of the history matter?** Same network, same rows, same information (PEMS-BAY seed 43, gain on top of C):

| Form of S, L and R | 15 min, fitted on training | 60 min, training | 15 min, validation | 60 min, validation |
|---|---|---|---|---|
| differences to the forecast and to the last reading, scaled per column | 0.022 | 0.076 | 0.030 | 0.106 |
| absolute speeds with V19's global z-score (how the lag option feeds them) | 0.010 | 0.041 | 0.013 | 0.063 |

**What this says**

- **Keep the correction simple.** Fitted on validation, METR-LA seed 42 gains 0.045 mph at 15 minutes and 0.036 at 60 from the forecast and the 12 readings alone. With neighbours, clock and sensor statistics added, the gain falls to 0.040 and 0.017.
- **The repair of V19's own output is mostly calibration.** Of the 0.082 mph that bad seed 43 gains at 15 minutes (fitted on validation), 0.056 come from V19's own forecast alone and 0.027 from the 12 readings. On METR-LA the forecast alone gives nearly all of it from 15 minutes on. At 5 minutes the readings matter as much.
- **PEMS-BAY: history is the missing information, and it matters from 15 minutes on.** The day and week lags and the 14-day profile bring about the same amount, and they add up in part (0.105 and 0.101 alone, 0.136 together at 60 minutes).
- **Most of that gain is in free flow.** At 60 minutes C plus history removes 0.185 mph. Of this, 0.139 comes from steady free flow, 0.030 from congestion, 0.016 from transitions.
- **The lag models have collected most of it, not all.** After training with lags, better history still adds 0.008 / 0.016 / 0.033 mph at 15 / 30 / 60 minutes. But the lag models pay with a large level defect at 5 minutes (C = 0.073).
- **METR-LA: history is a side issue.** It adds nothing at 5 minutes and about 0.01 at 15. At 60 minutes the estimates run from 0.007 to 0.036, depending on the fit.
- **Feed history as differences.** The same readings give about twice as much when they enter as differences instead of absolute speeds.
- **The last 24 hours and the neighbours' history are not worth their cost.** They add nothing once S, L and R are present.
- **The three defects are separate.** Averaging three seeds does not remove the C gain or the history gain.
- **A usable result.** The rows "fitted on training windows" break no rule of the benchmark. With them, bad seed 43 goes from 1.378 to 1.285 at 15 minutes and from 1.909 to 1.798 at 60 minutes, and good seed 42 from 1.303 to 1.279 and from 1.876 to 1.823 (every 14th test window). That is close to the full lag models (1.326 and 1.803) at 60 minutes and better at 15, for a minute of CPU time. One caution: I chose the feature sets while looking at test data. Before anyone reports such a number, the choice must be repeated on validation data.

Scripts: `e5_lean.py`, `lean.py`, `e5_trainfit.py`, `e5_form.py`, and `e5_missing_info.py` with `feats.py` for the first METR-LA run. Results: `json/e5_*.json`.

## 8. E6: bias, drift and calibration

A model trained on absolute error should put half of the labels above its forecast, whatever is known at forecast time.

| Share of labels above the forecast | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| METR-LA | 56.0% | 56.9% | 56.1% | 55.1% |
| PEMS-BAY | 54.7% | 54.9% | 53.7% | 52.1% |

All eight intervals exclude 50%. They are 1 to 3 points wide.

| Forecast, relative to the sensor's free-flow speed | METR-LA: labels above | PEMS-BAY: labels above |
|---|---|---|
| below 0.40 | 59% | 61% |
| 0.60 to 0.75 | 49% | 46% |
| 0.75 to 0.85 | 50% | 44% |
| 0.85 to 0.92 | 52% | 42% |
| 0.92 to 0.97 | 55% | 49% |
| 0.97 to 1.02 | **60%** | **59%** |

- **V19 pulls its forecasts toward the middle.** In full free flow it is too low (60% of labels are above). On PEMS-BAY it is too high between 75% and 92% of free flow (42 to 44% above).
- **It is built in, not drift.** The recipe agent ran the checkpoints on training windows: 54 to 57% of labels are above the forecast there too (METR-LA seeds 42 and 43, `work/recipe/out/e5b.log`). Dropout is not the cause (`e5_bay.log`: evaluation mode and the mean of dropout passes differ by 0.01 mph).
- The check must not be made by the true regime. For labels that turned out congested, 63% lie below the forecast by construction.

What simple shifts would give (fitted on the first half, scored on the second, mean of 3 seeds):

| Correction | METR-LA | PEMS-BAY |
|---|---|---|
| one shift per horizon | 0.017 | 0.001 |
| one shift per sensor and horizon | 0.028 | 0.013 |
| per horizon, forecast band and traffic state | 0.030 | 0.025 |
| per sensor, horizon, 3-hour block and weekday or weekend | 0.017 | **0.049** (0.064 at 60 min) |

- **PEMS-BAY has a drift of the daily pattern per sensor.** The last row works there and not on METR-LA. This is the same signal that the history features use.
- **Mean signed error.** METR-LA forecasts are too high on average: +0.09 mph at 5 minutes, +0.56 at 60 minutes. PEMS-BAY: -0.01 and +0.28. A median forecast must be too high on average when slow-downs are rare, so this is not a fault.
- **No clear drift by week on METR-LA:** weekly bias 0.32, 0.39, 0.30, 0.32. PEMS-BAY: -0.04, 0.21, 0.15, 0.23, 0.20, 0.17, while its weekly MAE rises from 1.44 to 1.78.
- **Hour.** Weekday 10:00 to 15:00 is over-predicted by 0.7 to 1.0 mph on METR-LA and 0.6 to 1.1 on PEMS-BAY.
- **Sensors that changed.** 32 PEMS-BAY sensors have a test median more than 2 mph away from their training median. They hold 13% of the error. On nine PEMS-BAY sensors V19 is worse than persistence over all horizons (for example sensor 10: 4.02 against 3.51, sensor 46: 2.78 against 2.31). On METR-LA there is one.

Script: `e6_bias.py`. Results: `json/e6_METR-LA.json`, `json/e6_PEMS-BAY.json`.

## 9. E7: training, and good against bad seeds

**From the histories** (`e7_history.py`, `json/e7_history.json`)

| Run | best epoch | train MAE at best | validation at best | gap | test |
|---|---|---|---|---|---|
| METR-LA 42 / 43 / 44 | 22 / 21 / 37 | 2.691 / 2.724 / 2.701 | 2.776 / 2.771 / 2.807 | 0.09 / 0.05 / 0.11 | 2.966 / 2.965 / 3.005 |
| METR-LA lags 42 / 43 / 44 | 23 / 24 / 16 | 2.684 / 2.717 / 2.872 | 2.796 / 2.851 / 2.852 | 0.11 / 0.13 / -0.02 | 2.994 / 3.028 / 3.082 |
| PEMS-BAY 42 / 43 / 44 | 32 / 16 / 24 | 1.304 / 1.407 / 1.372 | 1.530 / 1.599 / 1.596 | 0.23 / 0.19 / 0.22 | 1.552 / 1.600 / 1.598 |
| PEMS-BAY lags 42 / 43 / 44 | 37 / 11 / 20 | 1.363 / 1.434 / 1.390 | 1.545 / 1.551 / 1.531 | 0.18 / 0.12 / 0.14 | 1.535 / 1.525 / 1.516 |

- **PEMS-BAY overfits, METR-LA hardly does.** The train-to-validation gap is 0.19 to 0.23 on PEMS-BAY and 0.05 to 0.11 on METR-LA. (The training MAE includes dropout, so the true gap is a little larger.)
- **Lags shrink the PEMS-BAY gap** from 0.21 to 0.15 on average.
- **A bad PEMS-BAY run can be recognised before the first learning-rate drop.** The best validation MAE of the first 10 epochs predicts the final test MAE with correlation 0.97 over 8 runs (METR-LA, first 20 epochs: 0.84). Base seeds: 1.583 (good), 1.639 and 1.639 (bad).
- After the second drop, validation never improves by more than 0.004 mph.

**What separates the bad PEMS-BAY seeds (43, 44) from the good one (42)?**

| PEMS-BAY | seed 42 | seed 43 | seed 44 | lags 42 / 43 / 44 |
|---|---|---|---|---|
| test MAE at 5 min | 0.864 | 0.955 | 0.925 | 0.936 / 0.932 / 0.936 |
| test MAE average | 1.552 | 1.600 | 1.598 | 1.535 / 1.525 / 1.516 |
| dead feed-forward units (of 1,536) | 210 | 500 | 652 | 159 / 270 / 577 |
| response to +1 mph on all 12 own readings, free flow, at 5 min | 0.90 | 0.82 | 0.84 | 0.80 / 0.79 / 0.80 |
| same, at 60 min | 0.61 | 0.55 | 0.56 | 0.50 / 0.49 / 0.51 |

- **The bad seeds lose at the short horizon, in free flow.** Seed 43 minus seed 42 is +0.091 at 5 minutes, +0.073 at 15 and +0.029 at 60. Seed 44: +0.061, +0.057, +0.031. Free flow makes up 61% and 76% of the average difference.
- **They follow the current level less.** If a sensor's own readings all rise by 1 mph, the 5-minute forecast rises by 0.90 mph in the good seed and by 0.82 to 0.84 in the bad ones. A linear model per sensor uses 0.98. Over the six PEMS-BAY models this response and the 5-minute error correlate at -0.86.
- **Dead units are common but do not explain the quality.** Between 98 and 652 of the 1,536 ReLU units never fire on 40 validation windows. The correlation with the test error is 0.46 (PEMS-BAY) and 0.49 (METR-LA) over six models each, and the best PEMS-BAY model has 577 dead units.
- **Weight decay has emptied part of the network.** 7.5 to 12% of all METR-LA weights and 3 to 6% of all PEMS-BAY weights are smaller than 1e-10. (Side effect: such tiny numbers made CPU inference about three times slower. Setting weights below 1e-30 to zero fixes that and changes nothing else.)
- **The last spatial layer writes very little, but that little matters.** Its attention and feed-forward outputs are 1 to 2% as large as the signal they are added to, in all 12 models (first spatial layer: 19 to 42% and 8 to 13%). I first took it for idle. The block test below shows the opposite.

**Block test.** I switched blocks off in the trained seed-42 models and scored 48 test windows again. The numbers are the rise in MAE, in mph. A trained model never saw such a cut, so this overstates what the block would be worth in a new model.

| Block | PEMS-BAY 5 / 15 / 60 min, average | METR-LA 5 / 15 / 60 min, average |
|---|---|---|
| third spatial layer off | +0.150 / +0.065 / +0.055, +0.055 | +0.236 / +0.126 / +0.184, +0.139 |
| second and third spatial layers off | +0.354 / +0.202 / +0.189, +0.191 | +0.790 / +0.621 / +0.592, +0.578 |
| first spatial attention off | +0.017 / +0.055 / +0.176, +0.109 | +0.084 / +0.236 / +0.229, +0.241 |
| first spatial attention replaced by a plain average | +0.008 / +0.029 / +0.093, +0.064 | +0.109 / +0.270 / +0.269, +0.286 |
| third temporal attention off | +0.041 / +0.091 / +0.203, +0.146 | +0.100 / +0.125 / +0.074, +0.102 |
| all three temporal attentions replaced by a plain average | +0.070 / +0.179 / +0.438, **+0.294** | +0.073 / +0.046 / -0.045, **-0.012** |

- **The last spatial layer mostly serves the 5-minute forecast.** A signal of 1 to 2% decides 0.15 to 0.24 mph there. So the short horizon hangs on very fine adjustments deep in the network. This is one more reason for a direct path from the readings.
- **On METR-LA the temporal attention has learned to average.** A plain average of the 12 steps does as well as its weights. On PEMS-BAY the weights matter.

- **Attention weights are spread out, but they are not useless.** The mean entropy is 0.96 to 1.00 of the maximum in the first temporal layer and 0.80 to 0.90 in the first spatial layer. Only a few heads are selective. The block test shows where the weights matter.
- **The adaptive embedding is small.** It carries 1 to 4% of the variance of the input token. The value carries 42 to 73%, the weekday 18 to 47%, the time of day 4 to 11%.
- **bf16 rounding is harmless.** A bf16 forward pass moves the forecasts by 0.01 to 0.06 mph and the MAE by at most 0.002. The recipe agent found the same.

Scripts: `e7_history.py`, `e7_inside.py`, `e7b_ablate.py`. Results: `json/e7_history.json`, `json/e7_inside_METR-LA.json`, `json/e7_inside_PEMS-BAY.json`, `json/e7b_*.json`.

## 10. E8: the short horizon against simple models

"AR" is one linear model per sensor: the last 12 readings, plus the sensor's average profile. It is fitted on the training period with absolute error. Only labels with 12 complete inputs are scored (95% on METR-LA, 100% on PEMS-BAY).

| MAE | persistence | AR | V19 seeds 42 / 43 / 44 | V19 ensemble | V19 + lags (mean) |
|---|---|---|---|---|---|
| METR-LA 5 min | 2.789 | 2.495 | 2.265 / 2.265 / 2.269 | 2.242 | 2.300 |
| METR-LA 10 min | 3.170 | 2.792 | 2.492 / 2.490 / 2.530 | 2.475 | 2.534 |
| METR-LA 15 min | 3.452 | 3.002 | 2.643 / 2.645 / 2.699 | 2.628 | 2.690 |
| PEMS-BAY 5 min | 0.972 | 0.955 | 0.864 / **0.955** / 0.925 | 0.890 | 0.935 |
| PEMS-BAY 10 min | 1.329 | 1.270 | 1.130 / 1.212 / 1.190 | 1.152 | 1.169 |
| PEMS-BAY 15 min | 1.594 | 1.482 | 1.309 / 1.382 / 1.366 | 1.324 | 1.326 |

- **METR-LA: V19 does not lose to simple models.** One sensor of 207 is worse than persistence. In very quiet traffic it only ties (1.015 against 0.999).
- **PEMS-BAY: two of three seeds lose to persistence on many sensors at 5 minutes.** Seed 43 loses on 128 of 325 sensors (39%), seed 44 on 96 (30%), seed 42 on 11 (3%).
- The loss is in calm traffic. When the last hour moved by less than 3 mph (55% of labels), persistence has 0.579, AR 0.565, seed 42 0.530, seed 43 **0.616** and seed 44 **0.598**.
- **A blend shows the size.** Best weight on AR (first half) and gain (second half) at 5 minutes: seed 42 10% and 0.003 mph, seed 43 50% and 0.052, seed 44 40% and 0.027. At 15 minutes: 0.004, 0.030 and 0.022.

**What a direct linear path from the 12 readings to the forecast could repair** (one set of weights for all sensors, first half to second half, gain beyond a constant shift):

| Mean of 3 seeds | average | 5 min | 10 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|---|---|
| METR-LA base | 0.017 | 0.011 | 0.009 | 0.014 | 0.019 | 0.015 |
| METR-LA lags | 0.011 | 0.009 | 0.005 | 0.008 | 0.012 | 0.009 |
| PEMS-BAY base | **0.024** | 0.027 | 0.019 | 0.020 | 0.027 | 0.022 |
| PEMS-BAY lags | 0.012 | **0.031** | 0.016 | 0.012 | 0.010 | 0.008 |

By seed at 5 minutes on PEMS-BAY: 0.005 (42), 0.054 (43), 0.023 (44). The road-graph run gains most (0.037 average, 0.059 at 5 minutes).

Scripts: `e8_short.py`, `e8b_skip.py`. Results: `json/e8_*.json`, `json/e8b_*.json`.

## 11. What follows for the next model

"Upper bound" is the measured gain above. A trained model will usually reach only part of it. The bounds overlap, so they must not be added up.

| Id | Change | Measured upper bound, average MAE unless noted | Data sets | Cost |
|---|---|---|---|---|
| E-C1 | Correction head: a small network on V19's forecast and the 12 readings, fed as differences, fitted on training windows after V19 is finished | METR-LA 0.04 to 0.05 (fitted on validation: 0.045 at 15 min, 0.036 at 60). PEMS-BAY 0.03 (good seed), 0.09 (bad seed), 0.05 (lag ensemble) | both | minutes |
| E-C2 | Direct path inside the model: predict the change from the last reading, add a 12-to-12 linear skip, add "difference to the last reading" as an input channel | linear skip alone 0.017 METR-LA, 0.024 PEMS-BAY. At 5 minutes 0.011 and 0.027. Bad seed at 5 minutes 0.054 | both, mostly PEMS-BAY | none |
| E-C3 | Better history for PEMS-BAY: day lag, week lag, 14-day profile and training average, all as differences to the current level | over V19: 0.035 / 0.067 / 0.136 at 15 / 30 / 60 min. Over the lag models: 0.008 / 0.016 / 0.033 | PEMS-BAY only | about 1% |
| E-C4 | Less seed noise in one model: average the weights over the last epochs (EMA) | 0.062 METR-LA, 0.058 PEMS-BAY, 0.035 with lags. Weight averaging may reach only part of it | both | none |
| E-C5 | Missing-reading flag plus the last valid reading carried forward | 0.030 [0.010, 0.053] METR-LA, 0 PEMS-BAY | METR-LA | none |
| E-C6 | Keep units alive: no weight decay on embeddings, norms and biases, decoupled decay, GELU | no bound measured | both | none |
| E-C7 | Stop bad PEMS-BAY runs at epoch 10 by their validation MAE | saves about 75% of a bad run, no accuracy | PEMS-BAY | negative |

**Order I recommend:** E-C1 first, because it needs no GPU and shows how much of fact 1 is real for all 12 checkpoints. Then one training round with E-C2 and E-C4 on both data sets, plus E-C3 on PEMS-BAY.

## 12. What contradicts what

- **History on PEMS-BAY: my numbers are larger than those of the long-history agent.** Its best set gives seed 43 0.007 mph at 15 minutes and 0.018 at 60 (notes 03, section 7). I get 0.030 and 0.106 when I fit on validation windows. With its kind of fit, on training windows, I get 0.022 and 0.076. The form of the input explains about half of what remains: absolute speeds give me 0.010 and 0.041. The rest is probably its shorter fit (three epochs, one network for all horizons). The trained lag models support the larger numbers: they gained 0.099 at 60 minutes. So I do not share its conclusion that richer history adds nothing beyond the plain lags.
- **We agree on the rest.** That agent also finds that V19's forecasts are "bent" and that a small correction brings bad seed 43 to the level of seed 42. The recipe agent finds the same offset on training windows and also finds bf16 harmless.
- **METR-LA lags.** Trained with lags, METR-LA got worse by 0.056. My correction test says history cannot hurt and may give 0.01 to 0.04 at 60 minutes. The information is weak. The way it is fed (raw zeros, absolute speeds) is the likely cause of the damage.
- **Dead units.** Bad PEMS-BAY seeds have two to three times as many dead units as the good one. But the best lag model has 577, and on METR-LA the worst base seed has the fewest (98). Dead units are waste, not the cause of bad seeds.
- **"The largest gap is at the short horizon" (FACTS.md) holds.** After removing seed noise it is even clearer.

## 13. Limits, and what I could not check

- **Diagnosis, not results.** E4, E5, E6 and E8 fit corrections on the first half of the test period unless a row says "validation" or "training". Those numbers must never be published or used to choose a model.
- **The bounds overlap.** They must not be added.
- **Three seeds only.** The intervals cover the choice of days, not the choice of seeds. The value for infinitely many seeds is an extrapolation from three.
- **The correction network is small and was fitted for a short time.** The true bounds may be higher.
- **The cause of the pulled forecasts is not known.** Dropout, bf16 and drift are ruled out as main causes. The recipe agent works on it.
- **Not possible without training:** how much of each bound a trained model reaches, the effect of skip connections, EMA, weight decay settings and GELU.
- **Not done, because of a memory limit:** validation forecasts for the lag runs, so their corrections were only tested half against half. The nested table for more than one seed. E7 uses 40 validation windows, the block test 48 test windows.
- **Two jobs ran out of memory.** I rewrote them in a smaller form and ran them again. No number here comes from an unfinished job.

## 14. Files

Everything is in `scratchpad/work/our-errors/`: scripts `e0_align.py` to `e8b_skip.py`, shared code `common.py`, `lean.py`, `feats.py`, `v19cpu.py`, results in `json/`, printed tables in `*.log`. `denorm.py` counts the near-zero weights. `queue.sh` runs jobs one at a time. The validation forecasts come from `work/recipe/out/`, the training-window forecasts from `work/long-history/preds/`. I checked their labels or their MAE against the record before using them.
