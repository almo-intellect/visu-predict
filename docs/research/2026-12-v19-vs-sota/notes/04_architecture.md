# 04. Architecture: which components would lower V19's error?

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Date: 22 December 2026. Agent name: "architecture", id prefix "A".
All errors are mean absolute errors (MAE) in mph, lower is better. "15 / 30 / 60" means steps 3, 6 and 12. "Average" means all 12 steps pooled.

---

## 1. Short answer

1. **Much of the 15-minute gap on METR-LA is not about architecture.**
   - MegaCRN's public script scores in a different way, which lowers METR-LA errors by about 0.10. Scored that way, V19 has 2.59, not 2.70, against MegaCRN's 2.52. Pooled re-runs of MegaCRN give 2.62 and 2.65.
   - TESTAM's 2.54 did not hold up in an independent three-seed re-run (2.69 ± 0.05).
   - V19 equals STAEformer as re-run by others with three seeds (2.72 / 3.03 / 3.38 on METR-LA, 1.33 / 1.64 / 1.91 on PEMS-BAY). V19 is not a faulty copy.
2. **D2STGNN is the one model whose 15-minute lead survives.** Independent authors, using the official code and settings, got 2.555 on METR-LA and 1.253 on PEMS-BAY. V19 has 2.698 and 1.352.
3. **That lead is part architecture, part training.** D2STGNN's own ablation gives 0.10 to its "decoupling" and 0.06 to curriculum learning at 15 minutes. In two other tables where one team re-ran many models (NexuSQN, ReLearner), its METR-LA lead is gone.
4. **V19 leaves almost no simple information unused.** I tested its residuals on validation data. Its own last readings, the best leading sensors and sensor-by-time patterns add nothing on METR-LA and nothing on the good PEMS-BAY seed. The weak PEMS-BAY seed is different: it is badly converged, not badly designed.
5. **Layer order does not matter.** Interleaved and sequential stacks tie in five-run averages on both data sets.
6. **So no single V19 component is a safe bet for more than about 0.03 mph.** The best-supported use of GPU money in this part is to train D2STGNN as a second model, for its short-horizon skill and as an ensemble partner. Recipe changes should be tested before network changes.

---

## 2. What I read and ran

### Papers (numbers were read in the paper's own tables, in this session)

| Paper | Link | Used for |
|---|---|---|
| STAEformer | https://arxiv.org/abs/2308.10425 | ablation (flow data only) |
| D2STGNN | https://arxiv.org/abs/2206.09112 | ablation on METR-LA, decoupling on both data sets |
| MegaCRN, valid version | https://arxiv.org/abs/2211.14701 (v4) | ablation. **The id in the brief, 2212.05989, is a withdrawn paper with leaking results** (METR-LA 1.93 at 15 min). Do not cite it. |
| TESTAM | https://arxiv.org/abs/2403.02600 | ablation on both data sets |
| HimNet | https://arxiv.org/abs/2405.10800 | ablation on both data sets |
| ST-SSDL | https://arxiv.org/abs/2510.04908 | ablation (RMSE only), pooled MegaCRN re-run |
| MLCAFormer | https://pmc.ncbi.nlm.nih.gov/articles/PMC12404550/ | ablation on METR-LA |
| PDFormer | https://arxiv.org/abs/2301.07945 | ablation only as a figure, on PeMS04 and NYCTaxi |
| DGCRN, MTGNN, Graph WaveNet | https://arxiv.org/abs/2104.14917, https://arxiv.org/abs/2005.11650, https://arxiv.org/abs/1906.00121 | ablations on METR-LA |
| Taming Local Effects | https://arxiv.org/abs/2302.04071 | layer order and sensor-specific parts, 5 runs each |
| STTN, GMAN, PM-MemNet, SimST | https://arxiv.org/abs/2001.02908, https://arxiv.org/abs/1911.08415, https://arxiv.org/abs/2110.10380, https://arxiv.org/abs/2301.12603 | decoder and block ablations |
| SEAGNN | https://arxiv.org/abs/2305.06827 | time information inside each layer |
| NexuSQN | https://arxiv.org/abs/2307.01482 | METR-LA ablations, D2STGNN re-run |
| BasicTS+ | https://arxiv.org/abs/2310.06119 | one-pipeline averages and training times |
| SAGT | https://arxiv.org/abs/2610.25140 | **three-seed re-run of STAEformer and TESTAM** |
| STKAN, ReLearner, FUSE-Traffic | https://arxiv.org/abs/2607.13108, https://arxiv.org/abs/2602.02563, https://arxiv.org/abs/2510.16053 | further re-runs |
| Loss-function study | https://arxiv.org/abs/2308.15464 | **independent reproduction of D2STGNN** |
| GC-MoE, TESTAM+ | https://arxiv.org/abs/2605.30486, https://arxiv.org/abs/2510.07426 | combining experts |
| ST-GFM, GAMMA-Net, TITAN, T-Graphormer | https://arxiv.org/abs/2611.03512, https://arxiv.org/abs/2604.16859, https://arxiv.org/abs/2409.17440, https://arxiv.org/abs/2501.13274 | checked, not used (section 9) |

### Official code (read, never run)

| Repository | Commit | Licence |
|---|---|---|
| github.com/XDZhelheim/STAEformer | fc49d39 (2025-11-15) | none stated |
| github.com/GestaltCogTeam/D2STGNN | 82c2d38 (2022-09-16) | none stated. The same model is in BasicTS (Apache-2.0), config read at tag v0.5.8 |
| github.com/deepkashiwa20/MegaCRN | 5158190 (2023-12-23) | MIT |
| github.com/HyunWookL/TESTAM | 20ee781 (2024-08-13) | MIT |
| github.com/XDZhelheim/HimNet | 2a9aa44 (2024-09-04) | none stated |
| github.com/Jimmy-7664/ST-SSDL | a98331d (2026-03-09) | MIT |
| github.com/BUAABIGSCity/PDFormer | f8c8f6a (2023-10-13) | not checked. Attention and delay code read. No METR-LA or PEMS-BAY configuration in it |
| MLCAFormer-for-traffic, STGM, PM-MemNet | single files, default branch | |

### My own scripts

They are in `work/architecture/scripts/`. All use V19's stored forecasts or checkpoints. Choices are judged on validation data only. Test forecasts were used only to compare scoring rules.

---

## 3. Are the 15-minute gaps real?

### 3.1 MegaCRN is scored by a different rule

- MegaCRN's script averages the masked error batch by batch (64 windows). Its function returns **0.0 for a batch without any valid label** (`model/utils.py` lines 126-133, `model/traintest_MegaCRN.py` lines 72-93).
- The METR-LA test set has 4 such batches out of 108 at each of the three horizons. They count as perfect forecasts.
- I scored V19's stored forecasts with that exact function (`megacrn_metric.py`).

| METR-LA, V19 | 15 | 30 | 60 |
|---|---|---|---|
| Pooled rule (standard), mean of 3 seeds | 2.698 | 3.008 | 3.382 |
| MegaCRN's rule, same forecasts | **2.588** | **2.904** | **3.249** |
| MegaCRN as published | 2.52 | 2.93 | 3.38 |
| MegaCRN re-run and pooled, by ST-SSDL | 2.62 | 3.01 | 3.48 |
| MegaCRN re-run and pooled, by HimNet | 2.65 | 3.04 | 3.51 |

On equal terms V19 is 0.07 behind MegaCRN at 15 minutes and **ahead** at 30 and 60 minutes. PEMS-BAY has almost no missing data, so the rule changes nothing there.

Models whose public code pools errors as V19 does: STAEformer, D2STGNN, TESTAM, HimNet, ST-SSDL, PM-MemNet. MLCAFormer also pools its forecasts, but its metric file is missing from the repository.

Note for the coordinator: another agent's table shows "batch-64 mean" as 2.688. That version skips the empty batches. MegaCRN's own function does not skip them.

### 3.2 Independent re-runs

METR-LA:

| Model | Own paper | Re-runs by others |
|---|---|---|
| STAEformer | 2.65 / 2.97 / 3.34 | 2.72 ± 0.05 / 3.03 ± 0.07 / 3.38 ± 0.06, average 2.99 ± 0.05 (SAGT, 3 seeds). 2.65 / 2.96 / 3.33, average 2.93 (STKAN, 1 run). Average 3.02 (ReLearner) |
| TESTAM | 2.54 / 2.96 / 3.36 | 2.69 ± 0.05 / 3.03 ± 0.06 / 3.43 ± 0.05, average 2.99 ± 0.05 (SAGT). Average 3.14 (TESTAM+) |
| D2STGNN | 2.56 / 2.90 / 3.35 | 2.555 / 2.903 / 3.350 (loss-function study, official setup). 2.57 / 2.99 / 3.42 (FUSE-Traffic). 2.74 / 3.08 / 3.47 (NexuSQN). Averages 2.88 (BasicTS+, same first author as D2STGNN), 3.01 (ReLearner) |
| **V19** | | **2.698 ± 0.032 / 3.008 ± 0.020 / 3.382 ± 0.015, average 2.979 ± 0.023** |

PEMS-BAY:

| Model | Own paper | Re-runs by others |
|---|---|---|
| STAEformer | 1.31 / 1.62 / 1.88 | 1.33 ± 0.01 / 1.64 ± 0.02 / 1.91 ± 0.02, average 1.57 ± 0.02 (SAGT). 1.30 / 1.61 / 1.87, average 1.54 (STKAN) |
| TESTAM | 1.29 / 1.59 / 1.85 | 1.30 ± 0.00 / 1.60 ± 0.01 / 1.85 ± 0.01, average 1.53 ± 0.01 (SAGT). Average 1.72 (TESTAM+) |
| D2STGNN | 1.24 / 1.55 / 1.85 | 1.253 / 1.566 / 1.881 (loss-function study). 1.34 / 1.69 / 2.00 (FUSE-Traffic). 1.30 / 1.60 / 1.89 (NexuSQN). Average 1.52 (BasicTS+) |
| **V19** | | **1.352 ± 0.039 / 1.648 ± 0.027 / 1.902 ± 0.018, average 1.583 ± 0.027.** Best seed (42): 1.309 / 1.617 / 1.881 |

Sources: SAGT Tables IV and V, STKAN Table 2, ReLearner Table V, NexuSQN Table II, BasicTS+ Table V, loss-function study Table 1, FUSE-Traffic Table 5, TESTAM+ main table.
SAGT keeps each model's own learning rate and batch size but uses one learning-rate schedule for all, so TESTAM did not get its own warm-up and cosine schedule.

### 3.3 Why are those four models better at 15 minutes?

| Model | Reason |
|---|---|
| MegaCRN | Mostly the scoring rule (about 0.10). |
| TESTAM | Not confirmed on METR-LA. Confirmed on PEMS-BAY: 0.03 to 0.06 better than STAEformer in the same pipeline. |
| D2STGNN | Confirmed with its own recipe. The recipe favours short horizons strongly. On METR-LA the loss covers only step 1 for 6 epochs and grows by one step every 6 epochs. All 12 steps are trained only from about epoch 67 of 79 (`configs/METR-LA.yaml`, `models/trainer.py`). |
| HimNet, ST-SSDL | Step-by-step decoders trained with scheduled sampling. Against STAEformer they gain 0.05 at 15 minutes and nothing at 60 (2.60 / 2.95 / 3.37 and 2.60 / 2.96 / 3.37 against 2.65 / 2.97 / 3.34). This is a shift between horizons, not a clear overall gain. |

---

## 4. What V19 leaves unused (my measurements)

Idea: if a component would bring new information, a small correction that uses this information should already reduce V19's validation error. Changes in MAE are listed at 5 / 15 / 30 / 60 minutes. Negative is better.

### 4.1 Corrections fitted on training forecasts, scored on validation (`lead_probe.py`)

One small regression per sensor, on every second (METR-LA) or third (PEMS-BAY) sensor.

| Added to V19 | METR-LA seed 42 | PEMS-BAY seed 42 (good) | PEMS-BAY seed 43 (weak) |
|---|---|---|---|
| Offset only | -0.034 / -0.039 / -0.016 / -0.050 | 0.000 / 0.000 / 0.000 / +0.001 | -0.039 / -0.044 / -0.036 / -0.020 |
| + own recent readings | -0.041 / -0.042 / -0.018 / -0.049 | +0.002 / +0.002 / +0.002 / +0.002 | -0.064 / -0.059 / -0.046 / -0.027 |
| + 10 best leading sensors | -0.039 / -0.036 / -0.012 / -0.037 | +0.007 / +0.011 / +0.011 / +0.009 | -0.068 / -0.059 / -0.047 / -0.028 |
| + 10 random sensors (control) | -0.035 / -0.035 / -0.009 / -0.041 | +0.011 / +0.013 / +0.011 / +0.011 | -0.065 / -0.057 / -0.043 / -0.027 |

- Neighbour information adds nothing in any run. Leading sensors do no better than random ones, within 0.004.
- Own recent readings help only the weak seed, by a further 0.015 to 0.025 at 5 and 15 minutes.
- The offset helps two of the three models. A model trained on absolute error should have a median error of zero, so this is a sign of incomplete convergence.

### 4.2 Second check on METR-LA seed 42 (`residual_probe.py`)

Fitted on three validation blocks, scored on the fourth, all 207 sensors.

| Added to V19 | Change |
|---|---|
| Offset only | -0.012 / -0.018 / -0.006 / -0.006 |
| Own last 12 readings | -0.023 / -0.025 / -0.017 / -0.019 |
| Own + road neighbours, both directions, 6 lags | -0.025 / -0.025 / -0.017 / -0.020 |
| Own + 8 leading sensors | -0.023 / -0.026 / -0.016 / -0.018 |
| Missing-reading flags | -0.003 / -0.002 / +0.020 / +0.045 |

### 4.3 Sensor-by-time patterns (`sensor_time_probe.py`, all sensors, fitted on training forecasts)

| Offset per | METR-LA seed 42 | PEMS-BAY seed 42 | PEMS-BAY seed 43 |
|---|---|---|---|
| Sensor | -0.021 / -0.026 / -0.014 / -0.027 | 0.000 at all four | -0.037 / -0.041 / -0.031 / -0.016 |
| Sensor x 3 hours x weekend | -0.017 / -0.023 / -0.010 / -0.015 | +0.003 / +0.003 / +0.003 / +0.002 | -0.057 / -0.054 / -0.042 / -0.030 |

### 4.4 Results from other agents that change my conclusions

| Finding | Where |
|---|---|
| A small correction network fitted on frozen forecasts gains 0.028 average test MAE on METR-LA seed 42 and 0.057 on PEMS-BAY seed 43, but **0.002 on PEMS-BAY seed 42**. | `work/long-history/control_*.txt` |
| PEMS-BAY seed 42 has its best epoch at learning rate 1e-5 and a median error near 0. Seeds 43 and 44 have it at 1e-4 and are off by about 0.2 mph, on training data too. | `work/recipe/out/e5b.log` |
| Dropout does not cause the offset: it is 0.213 with dropout off and 0.208 with it on. My first guess was wrong. | `work/recipe/out/e5_bay.log` |
| At 5 minutes, PEMS-BAY seed 43 loses to "repeat the last reading" on 128 of 325 sensors, seed 42 on 11. | `work/our-errors/e8_pems.log` (test data) |
| If windows with missing inputs were as easy as clean ones, METR-LA would gain about 0.03 at most: 0.030 (interval 0.010 to 0.053) or 0.036 (0.017 to 0.061), depending on how windows are matched. | `work/our-errors/e2.log` (test data) |

**Reading.** A well-converged V19 uses its inputs well. The weak PEMS-BAY seeds need better optimisation first.

---

## 5. Evidence by component

"Cost of removal" is how much the error rises when the part is taken out. METR-LA at 15 / 30 / 60 minutes unless stated. Most ablations are single runs or do not state the number of runs. V19's seed spread is 0.02 to 0.03, so effects below about 0.03 are weak evidence.

### 5.1 The full D2STGNN ablation (Table 5, METR-LA)

| Variant | 15 | 30 | 60 | Rise |
|---|---|---|---|---|
| Full model | 2.56 | 2.90 | 3.35 | |
| Without decoupling (gate and residual) | 2.66 | 3.04 | 3.51 | +0.10 / +0.14 / +0.16 |
| **Without curriculum learning (training)** | 2.62 | 2.96 | 3.38 | +0.06 / +0.06 / +0.03 |
| Without gate | 2.60 | 2.96 | 3.44 | +0.04 / +0.06 / +0.09 |
| Without residual links | 2.60 | 2.93 | 3.37 | +0.04 / +0.03 / +0.02 |
| Without dynamic graph | 2.59 | 2.93 | 3.38 | +0.03 / +0.03 / +0.03 |
| Without recurrent unit | 2.59 | 2.94 | 3.38 | +0.03 / +0.04 / +0.03 |
| Without temporal attention | 2.59 | 2.93 | 3.37 | +0.03 / +0.03 / +0.02 |
| Without autoregressive forecast | 2.59 | 2.94 | 3.39 | +0.03 / +0.04 / +0.04 |
| Without adaptive graph | 2.58 | 2.93 | 3.40 | +0.02 / +0.03 / +0.05 |
| Order of the two blocks switched | 2.56 | 2.91 | 3.35 | 0.00 / +0.01 / 0.00 |

Table 4 repeats the decoupling test with a static graph. PEMS-BAY goes from 1.31 / 1.63 / 1.94 to 1.25 / 1.55 / 1.85.

### 5.2 By component

| Component | Evidence | Verdict for V19 |
|---|---|---|
| **Last-value anchor, input skip** | No ablation found on these data sets. Mine: at most 0.007 beyond an offset at 15 minutes on METR-LA, nothing on the good PEMS-BAY seed, 0.015 on the weak one. | Cheap insurance against weak seeds, not a source of skill |
| **Instance normalisation** | No ablation found on these data sets. ST-Norm, which is built on normalisation, scores 2.81 / 3.18 / 3.57 in STAEformer's table, worse than Graph WaveNet (2.69 / 3.08 / 3.51). | Do not add |
| **Decoupling (gate + residual)** | Largest effect found, see 5.1. Only shown inside D2STGNN. | Worth one test (A-C2) |
| **Learned or dynamic graph** | DGCRN without dynamic graph: +0.09 / +0.13 / +0.20 (Table IV). Graph WaveNet, average: adaptive graph only 3.10, road graph 3.08, both 3.04 (Table 3). MTGNN on validation, 10 runs: learned graph 2.7715 ± 0.012, road graph 2.9017 ± 0.008 (Table 5). | These models have no attention over all sensors. V19 does |
| **Road graph on top of a learned mixer** | NexuSQN: average 2.95 with and without it (Table VII). DGCRN: +0.02 / +0.03 / +0.03 without it. V19's own hop bias: +0.002 on METR-LA, +0.079 on PEMS-BAY. | No |
| **Meta-graph (MegaCRN)** | Average with / without: 2.89 / 3.01 on METR-LA, 1.54 / 1.61 on PEMS-BAY (Table 3). | Scored by MegaCRN's rule, 12-step average only |
| **Experts** | TESTAM, average: attention expert alone 3.00 and 1.58, soft mixture 2.98 and 1.56, full model 2.93 and 1.53 (METR-LA and PEMS-BAY, Table 2). GC-MoE: a plain average of three different models gives 3.046 and 1.590, learned routing 3.043 and 1.577, best single model 3.103 and 1.630. | Diversity helps, routing adds little |
| **Sensor-specific parameters** | HimNet, average, without spatial meta-parameters: 3.53 against 2.92 on METR-LA, 1.75 against 1.51 on PEMS-BAY (Table 4). But "Taming Local Effects" shows that plain sensor embeddings (3.08) do as well as sensor-specific weights (3.09) on METR-LA (Table 1, 5 runs). | V19 already has the embeddings |
| **Temporal unit** | SimST, average on METR-LA: WaveNet 3.19, GRU 3.16, causal attention 3.11 (Table 1). D2STGNN: recurrent unit and attention are worth 0.03 each. | No clear winner |
| **Windowed causal attention** | MLCAFormer without it: +0.07 at 60 minutes on METR-LA (Table 6). The table does not name the horizon, but the values match the 60-minute column. | Weak. The released data loader drops the day-of-week channel that the model then reads, so that code cannot run as published |
| **Delay modelling** | PDFormer matches the last 3 steps of each sensor to 16 typical shapes and adds the match to the attention keys. Its ablation is only a figure, on flow data. Its METR-LA re-runs are poor: 2.83 / 3.20 / 3.62 in STAEformer's table, 2.78 / 3.14 / 3.52 in SAGT. | No evidence |
| **Decoder** | Autoregressive against direct on PeMSD7(M), 15 / 30 / 45 min: STTN 2.19 / 2.97 / 3.54 against 2.14 / 2.75 / 3.12 (Table III), so direct wins. PM-MemNet on METR-LA: recurrent decoder 2.68 / 3.06 / 3.46, convolutional 2.63 / 3.01 / 3.41, own 2.66 / 3.02 / 3.40 (Table 2). TESTAM without target-time attention: +0.06 on METR-LA, +0.05 on PEMS-BAY, average. GMAN reports that attention to target times helps "especially in the long-term horizon" (figure). | A plain step-by-step decoder is not worth it. A target-time decoder is possible (A-C4) |
| **Embeddings** | STAEformer without the adaptive embedding: 18.22 to 21.63 on PEMS04 (Table 4). MLCAFormer, sensor embedding instead of the adaptive one: +0.07 at 60 minutes on METR-LA. | Keep |
| **Depth and width** | STTN: 1, 2, 3 blocks give 2.17, 2.13, 2.13 at 15 minutes on PeMSD7(M) (Table VI). T-Graphormer gets worse from width 128 to 192 on both data sets. MLCAFormer finds 3 layers best. | Do not grow the model |
| **Missing readings** | None of the leaders' code gives the network a "missing" flag. All feed z-scored zeros, as V19 does. | So this does not explain their lead. Upper bound 0.03 on METR-LA (A-C5) |
| **Deviation from the usual week (ST-SSDL)** | RMSE, average: 6.09 to 6.02 on METR-LA, 3.54 to 3.51 on PEMS-BAY (Table 3). On METR-LA its weekly average is built from training and validation days, up to 3 June 2012 (`generate_training_data_his_LA.py`), so its validation scores are slightly optimistic. | Small. Belongs to the long-history part |

One difference between V19 and its model: official STAEformer feeds **three** channels to the input layer (speed, time of day as a fraction, day number: `input_dim: 3`). V19 feeds one. No ablation exists. The implementation-gap agent covers it. A-C5 would close it as well.

---

## 6. Question (c): layer order and sensor-by-time interaction

**Interleaving: no benefit.**

| Test | Interleaved | Sequential |
|---|---|---|
| METR-LA average, isotropic / anisotropic message passing (Taming Local Effects, Table 4, 5 runs) | 3.10 ± .01 / 3.07 ± .02 | 3.08 ± .01 / 3.06 ± .01 |
| PEMS-BAY average, same source | 1.59 ± .00 / 1.59 ± .00 | 1.58 ± .00 / 1.58 ± .01 |
| PeMSD7(M) at 15 / 30 / 45 min (STTN, Table VI) | 2.13 / 2.71 / 3.04 | 2.13 / 2.72 / 3.05 |

D2STGNN also finds that switching its two blocks changes nothing.

**Parallel branches.** Two designs exist. TESTAM runs three experts side by side, which helps in its own ablation (section 5.2). PDFormer puts temporal, near-road and similar-pattern attention heads side by side in one layer, and is worse than STAEformer on METR-LA in both re-runs. So parallel branches as such are not proven.

**Sensor-by-time interaction.**
- For: SEAGNN mixes time and sensor information into every layer. It improves MTGNN by 0.031 / 0.048 / 0.073 on METR-LA and 0.014 / 0.028 / 0.050 on PEMS-BAY (Table II). NexuSQN loses 0.12 average without its time-modulated sensor embedding (Table VIII).
- Against: in both cases the time information itself is added or removed. V19 already has it. V19's residuals show no sensor-by-time pattern on METR-LA or on the good PEMS-BAY seed (section 4.3).
- Verdict: not worth its own experiment. It is part of A-C2 and A-C4 anyway.

---

## 7. Question (d): architecture effect or training effect?

| Apparent architecture gain | What is behind it |
|---|---|
| MegaCRN at 15 min on METR-LA | Scoring rule, about 0.10 |
| D2STGNN at 15 min | Curriculum 0.06 (own ablation). Also clipping at 5 and a learning rate that is halved seven times in 79 epochs instead of divided by ten twice |
| DGCRN | Curriculum is worth only 0.01 / 0.01 / 0.03 when scheduled sampling stays on |
| MTGNN | Curriculum is worth 0.011, with a run spread of 0.011 (validation, 10 runs) |
| MegaCRN, HimNet, ST-SSDL | Scheduled sampling and clipping at 5. No ablation of either |
| TESTAM | Published command uses dropout 0.0, warm-up with cosine restarts and clipping at 5. Every expert has its own loss |
| MLCAFormer | Learning-rate drops at epochs 10 and 20 and at most 30 epochs on METR-LA, against 20 and 30 for STAEformer |

D2STGNN, MegaCRN, TESTAM, HimNet and ST-SSDL all clip gradients at 5. STAEformer and V19 do not clip.

**Consequence.** Test the D2STGNN recipe on V19 (clipping, gentler learning-rate steps, horizon curriculum) before any network change. This belongs to the recipe agent. If the recipe fixes the weak seeds, A-C1 loses most of its value.

---

## 8. Candidates

I built each network option on V19's own classes and checked its shapes (`prototypes.py`). V19's parameter counts are reproduced exactly (1,258,932 and 1,372,212). "Work" counts the matrix multiplications of one training step (PyTorch's operation counter). It is not measured time. No option was trained. All are off by default.

| Id | Option | Extra parameters METR-LA / PEMS-BAY | Extra work |
|---|---|---|---|
| A-C1 | Input skip + correction head | +38,280 / +42,056 (+3%) | +0% |
| A-C2 | Decoupled blocks | +900,307 / +904,083 (+72% / +66%) | +18% / +17% |
| A-C3 | Gated graph branch, all 3 spatial layers | +371,646 / +382,974 (+30% / +28%) | +50% / +57% |
| | same, 1 layer | about one third of that | about +17% / +19% |
| A-C4 | Target-time decoder | +193,729 / +197,505 (+15% / +14%) | +15% / +14% |
| A-C5 | Input channels for missing readings | +96 | +0% |
| A-C6 | D2STGNN as a second model | 0.39 M / 0.40 M in total | 152 / 374 s per epoch on an RTX 3090 (BasicTS+) |

### Order in which I would spend money

1. **A-C6 on METR-LA**, one run. About 3.4 to 4.2 hours on an RTX 3090, 0.60 to 0.85 USD at 0.17 to 0.20 USD per hour. PEMS-BAY needs 8.3 to 10.4 hours, 1.40 to 2.10 USD.
2. **A-C1 on the stored checkpoints first.** It can be fitted on frozen forecasts on a CPU. No rental is needed to decide.
3. **A-C2**, one run per data set, after the recipe tests.
4. **A-C4, A-C3, A-C5** only if money is left.

Rule for going on: with one seed, validation MAE must beat the baseline mean by at least 0.03. Today's means of the best validation MAE are 2.785 on METR-LA and 1.575 on PEMS-BAY. On PEMS-BAY also compare with the good seed (1.530), because the baseline seeds differ by 0.07. Confirm with three seeds. Never choose on test data.

### A-C6. D2STGNN as a second model (`--model d2stgnn`)

- **What.** Port the model from BasicTS (Apache-2.0). Five decoupled layers, width 32, forecast width 256, 3-step space-time kernel, 2 diffusion hops, autoregression in chunks of 3 steps. Needs the road graph (`adj_*.pkl`), which we have. Use V19's data pipeline and scoring.
- **Recipe matters.** Adam 0.002, weight decay 1e-5, clipping at 5, learning rate halved after epochs 1, 30, 38, 46, 54, 62, 70 and 80, horizon curriculum (6 epochs per step on METR-LA; on PEMS-BAY 30 full epochs, then 3 per step). The authors use batch 32 and 80 epochs. BasicTS uses batch 16 and 100 epochs.
- **Why.** It is the only model with an independently reproduced lead at 15 minutes on both data sets. A different kind of model is also a good ensemble partner: in GC-MoE a plain average of three different models beats the best of them by 0.057 on METR-LA and 0.040 on PEMS-BAY.
- **Expected, as a single model against V19's three-seed mean.** METR-LA: -0.14 at 15 minutes and -0.10 on average if the official result is reproduced (2.88). No gain on average if we end up like the other re-runs (3.00 to 3.05). PEMS-BAY: -0.10 at 15 minutes and -0.06 on average, or -0.03 against our good seed. An ensemble with V19 should be better than either.
- **Risk.** Other re-runs reach only 3.00 to 3.05 average on METR-LA. The authors' trained weights are no longer online (404 today), so a training run is needed.

### A-C1. Input skip and correction head (`--refine-head`)

- **What.** After the linear head: `y = y0 + AR(x) + MLP([y0 + AR(x) - last, x - last, sensor embedding 32, time-of-day 24, day 24])`. `x` holds the 12 readings, with missing ones replaced by the last valid value. `AR` is a 12 x 12 linear layer that starts as "repeat the last reading". The MLP has two hidden layers of 128 and a last layer that starts at zero. Run it in fp32 like the head. No weight decay on `AR`.
- **Checked.** Without the skip, the output equals V19 exactly at the start. With the skip and a zeroed linear head, it equals persistence.
- **Second mode.** Freeze V19 and fit only the MLP on cached training forecasts.
- **Expected.** METR-LA -0.01 to -0.03. PEMS-BAY -0.06 for a weak seed and 0 for a good one, so about -0.02 to -0.04 for the mean, with less spread.
- **Risk.** It repairs poor convergence. Weight averaging or a longer low learning rate may give the same for free.

### A-C2. Decoupled blocks (`--decouple`)

- **What.** Three blocks replace "3 temporal then 3 spatial". In each block:
  1. gate = sigmoid(MLP(time-of-day, day, two sensor embeddings of 16)), one value per token;
  2. s = spatial layer(gate x h), then h = LayerNorm(h - ReLU(W s));
  3. u = temporal layer(h), then h = LayerNorm(h - ReLU(W' u)).
  Both s and u also feed the forecast: Linear 152 to 32 per token, flatten 12 x 32, Linear to 256, summed over all branches, then ReLU, 512, ReLU, 12.
- **Expected.** METR-LA 0 to -0.05, PEMS-BAY 0 to -0.03.
- **Risk.** The effect was shown only in a small graph network without V19's embeddings. V19's residuals show no missing neighbour information.

### A-C4. Target-time decoder (`--horizon-decoder 1`)

- **What.** One query per target step and sensor, built from the time-of-day and day embeddings of the **target** step (reuse the tables), a sensor embedding (32), a step embedding (16) and the last reading. One cross-attention layer over the sensor's 12 encoded tokens, feed-forward 256, Linear to 1, starting at zero, added to the linear head.
- **Expected.** 0 to -0.03 on both data sets.
- **Risk.** The linear head already sees the time of day. The gain may be zero.

### A-C3. Gated graph branch (`--graph-branch-layers 1`)

- **What.** Next to spatial attention: Linear from tokens at t, t-1, t-2 to 64, two-hop diffusion on two learned graphs (softmax(relu(E1 E2ᵀ)) and its reverse, embeddings of 16) and the two road graphs, own sensor excluded, Linear to 152. Two sigmoid gates per token weigh attention and graph. Both small means "keep the temporal signal". It starts as attention only.
- **Expected.** METR-LA 0 to -0.02, PEMS-BAY 0 to -0.04 (TESTAM against STAEformer in the SAGT re-run).
- **Risk.** Road-graph information has already failed once in V19. This is the most expensive option.

### A-C5. Input channels for missing readings (`--input-mask`)

- **What.** `input_dim` 5: speed with gaps filled by the last valid value, missing flag, age of the last valid reading / 12, time of day as a fraction, day / 6. The last two match official STAEformer.
- **Expected.** METR-LA 0 to -0.03 (measured upper bound, section 4.4), PEMS-BAY 0.
- **Risk.** Too small to prove with three seeds.

---

## 9. Excluded, and why

| Source | Reason |
|---|---|
| arXiv 2212.05989 (MegaCRN) | Withdrawn in April 2023. Results from a leaking model |
| ST-GFM (2611.03512) | Its "15 / 30 / 60 minutes" are averages over steps 1-3, 1-6 and 1-12. Proof: its persistence row (3.557 / 4.153 / 5.145 and 1.301 / 1.649 / 2.173) equals our running means (3.555 / 4.149 / 5.140 and 1.298 / 1.647 / 2.173). On that basis V19 has 2.508 / 2.710 / 2.979 against its 2.554 / 2.800 / 3.098 on METR-LA, and 1.148 / 1.357 / 1.583 against 1.098 / 1.325 / 1.576 on PEMS-BAY. V19 is better on METR-LA and close to level on PEMS-BAY at 60 minutes |
| GAMMA-Net (2604.16859) | The repository has no scoring code. Its PEMS-BAY values (1.12 / 1.34 / 1.59) look like running means. Suspicion, not proof |
| TITAN, T-Graphormer | No fingerprint was possible. Left to the leaderboard agent |
| STGM | Divides the masked error by all entries, missing ones included, which makes it too low. Its dataset code also compares the input window with the **future** window |
| ASTTN (2207.05064) | METR-LA 3.10 at 30 and 3.13 at 60 minutes is not plausible |

---

## 10. What contradicts what

- **D2STGNN.** Reproduced with the official setup (2.555), not in NexuSQN's table (2.74). The papers do not explain the difference. The recipe is my reading.
- **TESTAM.** Strong on PEMS-BAY in SAGT (1.53), weak in the TESTAM+ paper (1.72). SAGT reports a numerical fault in the released TESTAM code that can record a broken state as the best validation score.
- **Attention only.** The attention expert reaches 3.00 in TESTAM's ablation, but 3.65 in the TESTAM+ paper.
- **Offset on PEMS-BAY seed 43.** The size depends on the sample: median 0.43 mph on 82 sensors in an early light test of mine, 0.20 over all sensors in another agent's. I use the all-sensor results.
- **Decoupling against my probes.** D2STGNN's ablation says decoupling matters a lot. My probes find no unused neighbour information in V19. Both can be true: linear probes cannot see non-linear effects.

---

## 11. What I could not check

- **No option was trained.** All expected gains are estimates.
- **Some jobs were stopped early for lack of memory.** Not measured: METR-LA seeds 43 and 44 and PEMS-BAY seed 44 in the tables of sections 4.1 and 4.3, and non-linear probes of any kind.
- **Time per epoch** of the options on a GPU. Only operation counts are known.
- **PDFormer and GMAN ablations** exist only as figures. I did not read values off them.
- **No ablation found** for dropout, pre-normalisation, last-value anchoring or missing flags on METR-LA or PEMS-BAY.
- **Seeds behind most published ablations** are not stated.
- **HimNet and ST-SSDL:** I found no independent re-run of either.

---

## 12. Files

| File (under `work/architecture/` unless the path says otherwise) | Content |
|---|---|
| `scripts/megacrn_metric.py` | V19 scored with MegaCRN's own function |
| `scripts/metric_conventions.py` | pooled against batch-averaged scoring, several batch sizes |
| `scripts/horizon_fingerprint.py` | persistence and V19 at step k and as running means |
| `scripts/lead_probe.py`, `sensor_time_probe.py`, `residual_probe.py`, `probe_light.py` | residual probes of section 4 |
| `scripts/prototypes.py` | shape-checked code of A-C1 to A-C5, parameters and operations |
| `scripts/infer.py`, `preds/la_s42_val.npz` | METR-LA seed 42 on validation: 2.7765, recorded 2.7761 |
| `preds/lead_*.txt`, `preds/sensor_time.txt` | probe outputs |
| `papers/` | downloaded papers and their text |
| `code/architecture/commits.txt` | exact versions of the code read |
