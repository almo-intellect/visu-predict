# 03. Long history: what V19 can gain from more than one hour of input

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Written 22 December 2026 by the agent "long-history". All errors are test MAE in mph unless stated. "15 / 30 / 60" means the three usual horizons in minutes, "avg" means all 12 steps. V19 is our model (12 input steps). A "lag" is the reading at the same clock time one day or one week before the target step.

## 1. Answer in short

**A pre-trained long-history encoder is not the best next step for V19.**

1. **PEMS-BAY: the simple lags already deliver the long-history gain.** They cut the average error by 0.058 (1.583 to 1.525). The pre-trained models are only slightly better than V19 with lags: STEP by 0.03 and 0.01 at 30 and 60 minutes, STD-MAE by 0.05 and 0.03. Point 3 covers most of that without any new history.
2. **METR-LA: I found no usable long-history signal in V19's errors.** In my test, lags, weekly averages, the last 24 hours and two more hours of input each change the average validation error by 0.001 or less. STD-MAE itself does not beat STAEformer (12 steps) on METR-LA at 30 and 60 minutes.
3. **A larger and cheaper gain turned up on the way.** Most V19 runs produce forecasts that are systematically bent (too low in free flow, too high in the 45 to 60 mph range). A tiny correction network, trained in seconds on frozen forecasts, lowers the three PEMS-BAY lag models from 1.526 to 1.489 on average. That is the level of STEP (1.48 in an independent table). Fix this before spending GPU money on pre-training.
4. **STEP's released encoder explained none of V19's error when I tested it** (section 7). Two plain lag channels did better on PEMS-BAY, and nothing helped on METR-LA.
5. **With a Transformer as the forecaster, pre-training adds little.** STD-MAE's own table: Graph WaveNet gains 5.0% and 7.6%, STAEformer only 1.6% and 1.2% (PEMS04 and PEMS08). Nobody has published this test on METR-LA or PEMS-BAY.
6. **The closest published design to V19 needs no pre-training.** LHMformer (CIKM 2025) is STAEformer plus a small branch that reads the last 24 hours. It reports 2.62 / 2.95 / 3.31 on METR-LA and 1.28 / 1.57 / 1.80 on PEMS-BAY.

## 2. What I read

| Source | Link | What I used |
|---|---|---|
| STEP, KDD 2022 | [arXiv 2206.09113](https://arxiv.org/abs/2206.09113), [code](https://github.com/GestaltCogTeam/STEP) (commit 566e273) | paper tables 2 to 4, configs, training logs, issues, released encoder weights |
| STD-MAE, IJCAI 2024 | [arXiv 2312.00516](https://arxiv.org/abs/2312.00516), [code](https://github.com/Jimmy-7664/STD-MAE) (commit 29fba76) | paper tables 2 to 7, configs, logs, issues |
| BasicTS benchmark | [arXiv 2310.06119](https://arxiv.org/abs/2310.06119) | table V: STEP re-run next to 12-step models |
| STOT, September 2026 | [arXiv 2609.35021](https://arxiv.org/abs/2609.35021) | table 4: STD-MAE re-run with one day of history |
| LHMformer, CIKM 2025 | [code](https://github.com/viciousness-light/LHMformer), DOI 10.1145/3746252.3760966 | model code, configs, result tables in the README images. The paper is behind a paywall, not read |
| SIMBAD, NeurIPS 2026 | [arXiv 2611.09015](https://arxiv.org/abs/2611.09015) | tables 4, 5, 11 and appendix G |
| ST-SSDL, NeurIPS 2025 | [arXiv 2510.04908](https://arxiv.org/abs/2510.04908), [code](https://github.com/Jimmy-7664/ST-SSDL) (commit a98331d) | tables 2 and 3, how the weekly anchor is built |
| LSTTN, KBS 2024 | [arXiv 2403.16495](https://arxiv.org/abs/2403.16495), [code](https://github.com/GeoX-Lab/LSTTN) (commit 68185aa) | tables 2 and 3, metric code |
| LMHR | [arXiv 2505.14737](https://arxiv.org/abs/2505.14737) | table III (PEMS-BAY only) |
| Traffic Transformer, 2020 | [NSF PAR 10191796](https://par.nsf.gov/biblio/10191796) | tables 3 and 4 |
| CycleNet, NeurIPS 2024 | [arXiv 2409.18479](https://arxiv.org/abs/2409.18479) | text and appendix C.5 |
| HyperD | [arXiv 2511.09275](https://arxiv.org/abs/2511.09275) | table 1 |
| RAST | [arXiv 2508.16623](https://arxiv.org/abs/2508.16623) | tables 1 to 3 |
| PM-MemNet, ICLR 2022 | [arXiv 2110.10380](https://arxiv.org/abs/2110.10380) | table 6 |
| HUTFormer | [arXiv 2307.14596](https://arxiv.org/abs/2307.14596) | table 3 |
| Extralonger | [arXiv 2411.00844](https://arxiv.org/abs/2411.00844) | table 5 (data sets) |
| PatchSTG, KDD 2025 | [arXiv 2412.09972](https://arxiv.org/abs/2412.09972) | input length and data sets |
| Torch-MTS, by STAEformer's authors | [code](https://github.com/XDZhelheim/Torch-MTS), `logs/results_long.csv` | STAEformer on METR-LA: 2.654 / 2.960 / 3.346, avg 2.934 |
| MiniST, IJCAI 2026 | [PDF](https://www.ijcai.org/proceedings/2026/0298.pdf) | table 2 |
| BigST, VLDB 2024 | [PDF](https://www.vldb.org/pvldb/vol17/p1081-han.pdf) | data sets only |
| Weekly pattern plus linear regression | [arXiv 2203.02954](https://arxiv.org/abs/2203.02954) | tables VII and VIII |

Our own evidence: `pack/runs` (stored predictions and weights), `pack/data`, `pack/repo`.

## 3. STEP and STD-MAE: exact settings from the code

| | STEP, METR-LA | STEP, PEMS-BAY | STD-MAE, METR-LA | STD-MAE, PEMS-BAY |
|---|---|---|---|---|
| History read | 2,016 steps (1 week) | 2,016 steps | 864 steps (3 days) | 864 steps |
| Patch, number of patches | 12 steps, 168 | 12, 168 | 12, 72 | 12, 72 |
| Masked share in pre-training | 75% of the patches | 75% | 25%, once over time (T-MAE), once over sensors (S-MAE) | 25%, same |
| Encoder / decoder | 4 / 1 layers, width 96, 4 heads, feed-forward 384, dropout 0.1 | same | same, two separate networks | same |
| Position code | learned | learned | fixed sine over time and sensor | same |
| Pre-training | Adam 5e-4, batch 8, 100 epochs, 1 GPU | Adam 1e-3, batch 16 on each of 2 GPUs, 100 epochs | Adam 5e-4, batch 8, 200 epochs for each of the two networks | Adam 1e-3, batch 8, 200 epochs each |
| Learning-rate drop, clipping | x0.5 at epoch 50, clip 5 | same | same | same |
| Forecaster | Graph WaveNet plus learned graph | same | Graph WaveNet | same |
| Forecasting | Adam 5e-3, batch 32 on each of 2 GPUs, 100 epochs | Adam 1e-3, same batch, 100 epochs | Adam 5e-3, batch 8, 100 epochs | Adam 1e-3, batch 8, 120 epochs |
| Drops, decay, clipping | x0.5 at epochs 1, 18, 36, 54, 72; 1e-5; 3 | same | same | same |
| Curriculum (horizons added one by one) | one more step every 6 epochs | after 30 epochs, then every 3 | every 6 epochs | every 6 epochs |

Files: `STEP/step/TSFormer_*.py`, `STEP/step/STEP_*.py`, `STD-MAE/stdmae/{TMAE,SMAE,STDMAE}_*.py`.

- **What is frozen.** The whole pre-trained encoder, in both (`step.py` line 35, `stdmae.py` lines 38 and 40).
- **How it is fused.** Only the vector of the LAST patch is used: 96 numbers per sensor. It passes through a two-layer network (96 to 512 to 256) and is added to Graph WaveNet's 256-wide skip signal just before the output layers (`graphwavenet/model.py`, STEP lines 75 and 215, STD-MAE lines 73 to 74 and 206 to 209). STD-MAE does this twice, once per encoder.
- **Training windows.** None are dropped in the forecasting stage. Windows without a full history get an all-zero history (`forecasting_dataset.py` lines 66 to 67). That is the first 2,004 windows for STEP and 852 for STD-MAE. Our lag option drops 2,004 windows instead.
- **Test windows.** Unchanged: 6,850 for METR-LA and 10,419 for PEMS-BAY are fixed in the data scripts (line 49).
- **Leakage.** I found none. Pre-training uses windows that end at the same row as the normal training split.
- **Paper against code.** The STEP paper says AdamW for pre-training, the code uses Adam. The METR-LA config says learning rate 5e-3, the released log shows 3.5e-3.

**Time and memory**

| Step | Measured in the released logs | Hardware |
|---|---|---|
| STEP pre-training, METR-LA | 501 s per epoch, 15.8 h in total | one RTX 3090 (authors, issue 30) |
| STEP forecasting, METR-LA | 497 s per epoch, 18.2 h | two RTX 3090 |
| STEP pre-training, PEMS-BAY | 664 s per epoch, 23.5 h | two GPUs |
| STEP forecasting, PEMS-BAY | 856 s per epoch, 37.1 h | two GPUs |
| STD-MAE on PEMS04 (307 sensors, about a quarter of PEMS-BAY's training windows) | T-MAE 10.4 h, S-MAE 17.4 h, forecasting 14.0 h for the 229 epochs in the log | RTX 3090 server (paper) |

- So one seed of STEP costs about 52 GPU-hours on METR-LA and 121 on PEMS-BAY. At $0.17 to 0.20 per RTX 3090 hour that is about $9 to 10 and $21 to 24.
- Scaling the PEMS04 logs by windows and epochs, one seed of STD-MAE on PEMS-BAY needs well over 100 GPU-hours of the same kind (my estimate).
- STD-MAE publishes no log or weights for METR-LA or PEMS-BAY. The author wrote in December 2024 ([issue 21](https://github.com/Jimmy-7664/STD-MAE/issues/21)) that the weights are on a server he can no longer reach, and in December 2025 ([issue 43](https://github.com/Jimmy-7664/STD-MAE/issues/43)) that they were not re-trained.
- Larger batches slow the learning. A user reports in [issue 16](https://github.com/Jimmy-7664/STD-MAE/issues/16) that T-MAE on PEMS03 is much worse after the same number of epochs with batch 64 or 128 than with batch 4. Speeding up the recipe is therefore not free.
- Memory: one user saw 22.5 GB per GPU for STEP on METR-LA because of a set-up error ([issue 24](https://github.com/GestaltCogTeam/STEP/issues/24)). I found no clean memory figure.

## 4. What pre-training and long history add

**Same forecaster without and with it (published)**

| Data set | Graph WaveNet | with STEP | with STD-MAE | gain of STEP | gain of STD-MAE |
|---|---|---|---|---|---|
| METR-LA 15 / 30 / 60 | 2.69 / 3.07 / 3.53 | 2.61 / 2.96 / 3.37 | 2.62 / 2.99 / 3.40 | 0.08 / 0.11 / 0.16 | 0.07 / 0.08 / 0.13 |
| PEMS-BAY 15 / 30 / 60 | 1.30 / 1.63 / 1.95 | 1.26 / 1.55 / 1.79 | 1.23 / 1.53 / 1.77 | 0.04 / 0.08 / 0.16 | 0.07 / 0.10 / 0.18 |

Sources: STEP table 2; STD-MAE tables 3 and 4. STD-MAE quotes Graph WaveNet slightly differently (PEMS-BAY 1.99 at 60 minutes, METR-LA 3.08 and 3.51).

- The gain grows with the horizon, as expected from history.
- The released STEP logs confirm the paper: METR-LA 2.608 / 2.968 / 3.372 (best validation epoch 71), PEMS-BAY 1.262 / 1.548 / 1.781 (epoch 98).
- STEP also learns a sensor graph, so its gain is not history alone. The ablation is only shown as a bar chart (figure 4a), without numbers.
- On METR-LA both are level with STAEformer, which reads 12 steps (2.65 / 2.97 / 3.34).

**Average over 12 steps, one common pipeline** (BasicTS table V, partly the same authors as STEP)

| | Graph WaveNet | D2STGNN | STEP | V19 | V19 + lags |
|---|---|---|---|---|---|
| METR-LA | 3.03 | 2.88 | 2.93 | 2.979 | 3.035 |
| PEMS-BAY | 1.59 | 1.52 | 1.48 | 1.583 | 1.525 |

**With a Transformer as the forecaster** (STD-MAE table 5, traffic flow, average MAE)

| Forecaster | PEMS04 without / with | gain | PEMS08 without / with | gain |
|---|---|---|---|---|
| Graph WaveNet | 18.74 / 17.80 | 5.0% | 14.55 / 13.44 | 7.6% |
| STID | 18.35 / 17.93 | 2.3% | 14.21 / 13.53 | 4.8% |
| STAEformer | 18.22 / 17.92 | 1.6% | 13.46 / 13.30 | 1.2% |

There is no such row for METR-LA or PEMS-BAY. The likely reason for the small gain: STAEformer's time-of-day, day-of-week and per-sensor embeddings already store the typical week.

**Independent re-runs**

- STOT ran STD-MAE with only one day of history and got 3.42 on METR-LA and 1.79 on PEMS-BAY. The table does not name the horizon; the other rows match 60-minute values. The published values with three days are 3.40 and 1.77. So one day gives almost everything. The STEP row in that table equals the published numbers, so I do not count it as a re-run.
- STD-MAE's own length study agrees: one day instead of the best length costs 0.02 to 0.70 flow units, or 0.1% to 3.8% (table 6).
- One user re-ran STD-MAE's forecaster comparison and reports results close to the paper ([issue 39](https://github.com/Jimmy-7664/STD-MAE/issues/39)). That table covers PEMS04 and PEMS08 only.
- One user could not repeat STEP's pre-training and got results "a little lower" than the paper ([issue 48](https://github.com/GestaltCogTeam/STEP/issues/48)).

## 5. Cheaper alternatives

| Idea | Evidence on METR-LA | Evidence on PEMS-BAY | Verdict |
|---|---|---|---|
| Last 24 h through a small convolution branch, added to a STAEformer (LHMformer) | 2.62 / 2.95 / 3.31 against 2.65 / 2.97 / 3.34 (own table). Re-run by SIMBAD: 2.66 / 2.97 / 3.34 against 2.76 / 3.09 / 3.48 | 1.28 / 1.57 / 1.80 against 1.31 / 1.62 / 1.88. Re-run: 1.34 / 1.66 / 1.93 against 1.36 / 1.67 / 1.96 | best published fit for V19, no pre-training |
| Day and week lags, weighted by how similar today is to that day (SIMBAD) | worse: 2.79 / 3.18 / 3.66 against STAEformer 2.76 / 3.09 / 3.48 in the same table | better: 1.28 / 1.58 / 1.84 against 1.36 / 1.67 / 1.96 | same split as ours: helps PEMS-BAY, not METR-LA |
| The same module added to STAEformer (flow data) | not tested | not tested | PEMS03 -3.8%, PEMS04 +0.3%, PEMS07 -0.5%, PEMS08 -1.3% |
| Weekly average as an extra input (ST-SSDL) | RMSE 6.09 to 6.02 when the whole method is added | RMSE 3.54 to 3.51 | about 1%, on a recurrent network |
| Day and week segments joined to the input (Traffic Transformer, 2020) | RMSE 5.07 / 6.18 / 7.30 to 4.73 / 5.61 / 6.68 | only the final model: MAE 1.22 / 1.59 / 1.77 | never repeated by others, contradicts SIMBAD and us |
| Two weeks through a masked Transformer (LSTTN) | not comparable | not comparable | see section 10 |
| Learned daily or weekly cycles (CycleNet, HyperD) | no result | no result | HyperD is level with STAEformer on flow data (18.20 against 18.22 on PEMS04, 13.59 against 13.46 on PEMS08); CycleNet is far behind in the same table (23.34 on PEMS04). A fixed cycle cannot follow drift, which is what lags fix |
| Retrieval of similar windows (RAST, LMHR) | no result | LMHR 1.25 / 1.53 / 1.75 with one week of history, trained end to end without pre-training (own paper only) | RAST is worse than STAEformer on PEMS04 and PEMS08. LMHR shows that the pre-training step itself is not essential |
| Average daily patterns as a memory (PM-MemNet) | 2.65 / 3.03 / 3.46 | 1.27 / 1.62 / 1.95 | no better than STAEformer |
| Very long input and output (HUTFormer, Extralonger) | HUTFormer 3.59 at 60 minutes | 1.93 at 60 minutes | built for forecasts of up to one day; worse at one hour. Extralonger uses neither data set |
| Statistical normalisation (ST-Norm, 12 steps) | 2.81 / 3.18 / 3.57 (ST-SSDL's table 2) | 1.33 / 1.65 / 1.92 | worse than STAEformer |
| PatchSTG | not tested | not tested | not a long-history model: 12 input steps, the patches group sensors |
| MiniST | 3.51 average, but its STAEformer row says 3.63 (normally 2.93) | not used | different protocol, not comparable |

Notes.

- ST-SSDL's anchor averages the training AND validation period (until 3 June 2012 and 24 May 2017 in its data scripts). The test set is clean, but its validation error is flattered. The anchor is aligned with the input steps, not with the target steps.
- An average that contains the target week itself leaks during training. Any anchor we build must use past days only, or leave the current week out.
- A weekly average plus a linear regression reaches 3.28 / 3.68 / 4.02 on METR-LA and 1.54 / 1.91 / 2.22 on PEMS-BAY (arXiv 2203.02954). The weekly pattern carries much of the signal, but V19 already has it.

## 6. Why the lags failed on METR-LA

All numbers here are my calculations from `pack/data` and `pack/runs`. Test windows are used for diagnosis only.

**6.1 The lag inputs are often empty on METR-LA, and more often in the test period than in training**

| METR-LA, share of valid targets | training | validation | test |
|---|---|---|---|
| yesterday's reading missing | 6.3% | 5.2% | 8.9% |
| last week's reading missing | 7.4% | 3.1% | 14.0% |
| at least one of the two missing | 13.5% | 8.1% | 21.8% |
| sensor-window with at least one empty cell among its 24 lag cells | 20.1% | 12.2% | 31.9% |

Missing readings enter as raw zeros, which is 2.8 standard deviations below the mean and looks like a full stop. On PEMS-BAY nothing is missing.

**6.2 The damage sits where the lags are empty, but not only there** (3 seeds each)

| METR-LA test cells | share | V19 avg | with lags avg | difference avg | difference at 60 min |
|---|---|---|---|---|---|
| all | 100% | 2.979 | 3.035 | +0.056 | +0.081 |
| both lags present | 78.2% | 3.043 | 3.075 | +0.032 | +0.041 |
| last week missing | 14.0% | 2.685 | 2.822 | +0.138 | +0.219 |
| yesterday missing | 8.9% | 2.894 | 3.063 | +0.170 | +0.270 |

Empty lags explain a little under half of the loss. Even with both lags present, the lags do not help.

**6.3 The lags are poor predictors on METR-LA, and averaging helps**

MAE of each simple predictor of the target step, on whole test days (validation days in brackets):

| Predictor | METR-LA | PEMS-BAY |
|---|---|---|
| yesterday | 5.49 (5.93) | 3.37 (3.40) |
| last week | 5.17 (5.04) | 2.82 (2.58) |
| mean of the last 4 weeks | 4.31 (4.43) | 2.44 (2.28) |
| mean of the last 8 weeks | 4.17 (4.33) | 2.37 (2.30) |
| mean of the last 5 days of the same type | 4.55 (5.06) | 2.45 (2.25) |
| half 4 weeks, half 5 same-type days | 4.21 (4.57) | 2.32 (2.14) |
| fixed average of the training period | 4.18 (4.31) | 2.64 (2.47) |

- "Same type" means Monday to Friday, or weekend.
- "Yesterday" is worst on Mondays and Saturdays: 6.7 and 7.5 on METR-LA, 4.9 and 4.8 on PEMS-BAY.
- **Key contrast.** On PEMS-BAY recent averages beat the fixed training average by 12 to 13%: the typical week drifts. On METR-LA they do not: the week is stable but noisy. V19 already stores the fixed weekly pattern (feeding it in again changes nothing, section 7), so lags bring news only where there is drift.
- The drift shows in the results. The PEMS-BAY lag gain grows with the distance from training: 0.036, 0.039, 0.052, 0.067, 0.085 in test weeks 1 to 5, and 0.130 in the last days.

**6.4 Lost training windows.** Lags drop 2,004 windows: 8.4% of METR-LA's and 5.5% of PEMS-BAY's. I could not measure the effect without training.

**6.5 A small error in the lag option.** Lags are counted in rows, not in clock time. PEMS-BAY has a one-hour hole on 12 March 2017 (summer time). For the week after it, the week lag is one hour off: 2,016 training windows (5.9%), and 288 windows (0.8%) for the day lag. METR-LA fills the missing hour with zeros, so it is not affected.

## 7. How much of V19's remaining error can long history explain?

**Method.** I froze V19 and its forecasts. A small network (two hidden layers of 128) learns a correction from the forecast, the 12 inputs, the calendar and a sensor code, with or without one group of history features. It is fitted on thinned training windows, ranked on validation, and confirmed on test. The table shows the change against the same network without history. Negative is better.

| History given to the correction network | METR-LA validation avg (60 min) | METR-LA test avg | PEMS-BAY validation avg (60 min) | PEMS-BAY test avg |
|---|---|---|---|---|
| day and week lags as fed today | -0.000 (-0.001) | -0.001 | -0.007 (-0.012) | -0.009 |
| lags with missing flag, gaps filled | -0.000 (-0.002) | -0.002 | -0.007 (-0.012) | -0.009 |
| three-hour windows around the lags | -0.000 (-0.003) | -0.001 | -0.006 (-0.013) | -0.009 |
| mean of the last 4 weeks | +0.001 (-0.001) | 0.000 | -0.003 (-0.003) | -0.003 |
| four single weeks with flags | +0.001 (-0.002) | +0.001 | -0.004 (-0.008) | -0.005 |
| mean of the last 5 same-type days | 0.000 (-0.003) | -0.001 | -0.006 (-0.009) | -0.008 |
| fixed training average | +0.001 (-0.002) | +0.001 | 0.000 (+0.001) | +0.001 |
| two more hours of input | -0.001 (-0.001) | 0.000 | 0.000 (0.000) | 0.000 |
| last 24 hours in 30-minute means | -0.001 (-0.003) | -0.001 | -0.003 (-0.006) | -0.004 |
| 4-week mean, 5-day mean and lag windows | 0.000 (-0.004) | -0.002 | -0.008 (-0.016) | -0.011 |
| everything | -0.002 (-0.006) | -0.003 | -0.008 (-0.017) | -0.011 |

METR-LA seed 42, PEMS-BAY seed 43, one network seed. Differences below about 0.002 are noise.

- **METR-LA: nothing.** No history feature lowers the average validation error by more than 0.002, which is noise.
- **PEMS-BAY: the plain lags carry almost all of it.** Richer history adds at most 0.002 on average and 0.005 at 60 minutes. A missing flag, a window around the lag, or several weeks do not beat the two single lags.
- **Limits.** The test sees each sensor alone, and it corrects a finished model. It finds only about a sixth of the lag gain that full training finds on PEMS-BAY (0.009 against 0.058). Use it to rank ideas, not to predict sizes.

**Test of STEP's own pre-trained encoder.** STEP ships trained encoder weights for METR-LA and PEMS-BAY. I rebuilt the encoder from them and let it read the week before each window. I then gave its last-patch vector, the 96 numbers that STEP hands to its forecaster, to the same correction network.

| Extra input | METR-LA validation avg (60 min) | METR-LA test avg | PEMS-BAY validation avg (60 min) | PEMS-BAY test avg |
|---|---|---|---|---|
| *Short fit (4 passes), encoder vector reduced to 16 main components* | | | | |
| day and week lags | 0.000 (-0.001) | 0.000 | -0.004 (-0.006) | -0.007 |
| pre-trained encoder | 0.000 (0.000) | -0.001 | 0.000 (0.000) | 0.000 |
| both | 0.000 (0.000) | -0.001 | -0.005 (-0.008) | -0.008 |
| *Longer fit (8 passes), all 96 numbers* | | | | |
| day and week lags | -0.001 (-0.002) | 0.000 | -0.008 (-0.013) | -0.012 |
| pre-trained encoder | +0.007 (+0.003) | +0.003 | +0.003 (-0.002) | +0.002 |
| both | +0.007 (+0.003) | +0.005 | -0.004 (-0.010) | -0.008 |

V19 seed 42 on both data sets. METR-LA: 400 training, 200 validation and 200 test windows. PEMS-BAY: 260, 120 and 140. Two or three seeds of the correction network.

- **The pre-trained encoder explains none of V19's error, on either data set.** Two plain lag channels do better on PEMS-BAY. The full 96 numbers overfit a little.
- A likely reason: the vector mostly tells the forecaster which hour of which day it is and what is normal then. Graph WaveNet in STEP does not get the day of the week as an input. V19 has learned embeddings for the time of day, the day and the sensor.
- Limits: few windows, one V19 seed, one sensor at a time. Joint training could find more, as it does for the lags. I tested STEP's encoder only; STD-MAE has released none for these data sets.

## 8. Side finding (H-C4): V19's forecasts are bent, and fixing that is worth more than history

The correction network WITHOUT any history already helped a lot. So I looked at why.

| Run | test avg | after a small network that sees only the 12 forecast values | after the full correction (no history) | validation avg, before and after |
|---|---|---|---|---|
| PEMS-BAY V19, seed 42 | 1.553 | 1.551 | 1.551 | 1.519, 1.518 |
| PEMS-BAY V19, seed 43 | 1.602 | 1.565 | 1.545 | 1.596, 1.537 |
| PEMS-BAY V19 + lags, seed 42 | 1.536 | 1.505 | 1.498 | 1.548, 1.503 |
| PEMS-BAY V19 + lags, seed 43 | 1.525 | 1.489 | 1.480 | 1.551, 1.501 |
| PEMS-BAY V19 + lags, seed 44 | 1.518 | 1.494 | 1.489 | 1.531, 1.497 |
| METR-LA V19, seed 42 | 2.961 | 2.935 | 2.933 | 2.776, 2.745 |
| METR-LA V19 + lags, seed 42 | 2.992 | 2.977 | 2.972 | 2.772, 2.749 |

Thinned windows (160 to 1,303 for validation, 1,042 to 2,084 for test), so the first column differs slightly from the official numbers. Fitted on 480 to 2,154 training windows.

- **Mean of the three PEMS-BAY lag models: 1.326 / 1.587 / 1.802, avg 1.526, becomes 1.281 / 1.554 / 1.776, avg 1.489.** The gain is largest at 15 minutes, where V19's gap to the best models is largest.
- **What is wrong.** Between 65 and 70 mph (half of all PEMS-BAY forecasts) seed 43 is typically 0.35 mph too low. Between 45 and 60 mph it is 0.4 to 0.9 mph too high. METR-LA seed 42 is 0.3 to 0.4 mph too low in free flow.
- **The best PEMS-BAY seed does not have the defect.** Correcting seed 43 brings it to seed 42's level. So much of the seed spread on PEMS-BAY is this defect.
- **It is not caused by dropout.** On 32 validation windows, evaluation mode gives 1.591 and the mean of four passes with dropout gives 1.593.
- **The lag gain is real.** After correction, PEMS-BAY stands at 1.548 without lags (two seeds) and 1.489 with lags (three seeds): still 0.059.
- On METR-LA the lags still do not help after correction (2.972 against 2.933, seed 42).
- **What to do.** Cheapest: keep the trained V19, compute its forecasts for about 500 to 2,000 training windows, and fit the small network on them (about 30,000 parameters, last layer started at zero, 3 to 5 passes). This is a CPU job of minutes per run. Choose on validation. The lasting fix is to find the cause, or to give V19 a non-linear output head.
- The agent on the training recipe studies the cause. I only report the size here.

## 9. Designs for V19

Common rules: 3 seeds per data set, choose on validation only, keep all training windows.

### H-C1. Clean seasonal channels (replaces `--history-lags 288 2016`)

- **Where it plugs in.** `WindowBatcher` gets a new key `hist`, shape (batch, 12, sensors, 8), aligned with the 12 target steps.
- **Channels.** (1) mean of the last 4 same weekdays at that clock time, (2) mean of the last 5 days of the same type, (3) last week, (4) yesterday, (5, 6) missing flags for 3 and 4, (7) share of valid weeks, (8) current input minus its own 4-week mean. Channels 3 and 4 fall back to 1 and 2 when empty. All use clock time and past days only.
- **Model.** `hist_proj = Linear(8, 24)`, started at zero and added to the 24-wide value projection. The model width stays 152, so V19 checkpoints still load. Also a direct path: 4 weights per horizon from channels 1 to 4 to the output, started at zero. About 260 new parameters.
- **Early windows.** Keep them, with filled values and flags. Hide `hist` in 10% of training samples so the model can live without it.
- **Memory.** Two extra arrays (steps x sensors): 28 MB for METR-LA and 68 MB for PEMS-BAY in half precision.
- **GPU time.** Under 1% more per step. Six runs are about 5 to 9 GPU-hours on an RTX 4090.
- **Expected.** PEMS-BAY: the known 0.058 plus 0 to 0.015. METR-LA: removes most of today's damage, probably no net gain.

### H-C2. One-day side branch (LHMformer's module)

- **Where it plugs in.** New key `long`, shape (batch, 288, sensors, 3): the last 24 hours up to the last input, with speed, time of day and day of week. Fill gaps and add a missing flag as a fourth channel.
- **Module, per sensor.** 11 residual blocks of 1-D convolutions (kernel 3, dilation doubling, 3 channels, last block 24), then a linear map from 288 to 12 time slots, giving (batch, 12, sensors, 24). Join V19's adaptive embedding (12, sensors, 80), flatten to 1,248, then an MLP 1,248 to 256 to 256 to 256 to 12 with dropout 0.3. Add the result to V19's forecast. About 0.46 M parameters.
- **Windows.** Only the first 276 lack a full day. Fill and flag them.
- **GPU time.** 8 to 9% more arithmetic per step. No cache needed.
- **Expected.** METR-LA 0 to 0.03. PEMS-BAY 0 to 0.01 on top of the lags.

### H-C3. Frozen pre-trained encoder (STEP or STD-MAE style), only if H-C1 and H-C2 leave a gap

- **Encoder.** 168 patches of 12 steps (or 72), width 96, 4 layers, 4 heads, feed-forward 384. The STEP repository ships trained weights for METR-LA and PEMS-BAY (8 MB each, Apache 2.0). My test in section 7 used them and found no gain.
- **Cache.** Store the last-patch vector for every time step and sensor in half precision: 1.36 GB for METR-LA and 3.25 GB for PEMS-BAY, per encoder. It fits in the memory of a 24 GB card.
- **Fusion.** New key `mem`, shape (batch, sensors, 96). MLP 96 to 256 to 128, joined to V19's flattened 1,824-wide vector before the output layer. Use a learned "no history" vector for early windows.
- **GPU time.** With the cache, under 1% per step. Our own pre-training would cost 2.8 to 3.0 times V19's arithmetic per window with STEP's settings, or 5.1 to 5.2 times for STD-MAE's two networks. I estimate 1.5 to 5 GPU-hours on an RTX 4090 per encoder and data set for 30 to 50 epochs with bf16. The official recipes use 100 and 2 x 200 epochs.
- **Expected.** PEMS-BAY 0 to 0.01 on top of the lags. METR-LA 0 to 0.02, with low confidence.

**How I estimated GPU time.** I counted multiplications for V19 (48.5 billion per batch of 16 on METR-LA, 82.9 on PEMS-BAY, forward pass) and for each addition, and scaled the measured A100 epochs (55 s, and 65 to 87 s). I assumed an RTX 4090 needs 1.0 to 1.5 times the A100 time. Nobody has timed V19 on an RTX 4090.

### Order I recommend

1. Fix the bent forecasts (H-C4), on both data sets.
2. Keep lags on PEMS-BAY, off on METR-LA. Swap in H-C1 when the lag code is touched anyway.
3. Try H-C2 on METR-LA with 3 seeds. Stop if validation improves by less than 0.02.
4. Leave pre-training out of this round. If it is ever tried, start from STEP's released weights with the cache, which costs one V19 run per seed.

## 10. What contradicts what

- **Do periodic inputs help METR-LA?** Yes: Traffic Transformer (2020), STEP, LHMformer. No: SIMBAD, and our three seeds. The positive cases either use an older forecaster or gain 0.03 or less over STAEformer.
- **SIMBAD's re-runs.** Its STAEformer (2.76 / 3.09 / 3.48) is clearly worse than published (2.65 / 2.97 / 3.34); the paper does not say why. So LHMformer's lead in that table is probably too large.
- **LSTTN cannot be used.** It reports 2.42 / 2.65 / 2.96 on METR-LA. Its Graph WaveNet row (2.58 / 2.83 / 3.14) is copied from another benchmark and does not match the usual 2.69 / 3.07 / 3.53, while its STID row does match the usual definition. The text also gives the split as 7:2:1, not 7:1:2.
- **SpecLST** ([arXiv 2610.36393](https://arxiv.org/abs/2610.36393)) reports 1.16 / 1.40 / 1.68 on PEMS-BAY and lists LSTTN's numbers beside normal ones. I did not check its metric code. Treat it as not comparable.
- **STOT** says it re-ran STEP with one day of history, but its STEP row equals the published one-week numbers.

## 11. What I could not check

- LHMformer's paper (paywall), including any ablation. I used its code and README.
- STD-MAE on METR-LA and PEMS-BAY: no logs, no weights.
- Whether STD-MAE or STEP helps a STAEformer-type model on our two data sets when trained together. No source reports it, and my test only corrects a finished V19.
- The effect of the 2,004 dropped windows, and every design in section 9: they need training.
- GPU time on an RTX 4090.
- The correction test covers one METR-LA base seed and one METR-LA lag seed. I stopped there.

## 12. Files

Scripts and outputs are in `scratchpad/work/long-history/`: `scripts/lagstats.py` (6.1), `lag_vs_base.py` (6.2), `anchors.py` (6.3), `dst.py` (6.5), `stack.py` (7), `tsformer_feats.py` and `stack_tsf.py` (7, encoder), `control.py`, `calib_all.py`, `slope.py`, `mcdrop.py` (8). Results: `stack_*.txt`, `control_*.txt`, `calib_all.jsonl`. The STEP weights are in `scratchpad/code/long-history/STEP_ckpt/`.
