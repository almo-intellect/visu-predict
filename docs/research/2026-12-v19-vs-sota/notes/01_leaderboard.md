# 01. The state of the art on METR-LA and PEMS-BAY, and how far V19 is from it

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: "leaderboard", id prefix "L". Date: 22 December 2026.

**How to read the numbers**

- All errors are test MAE in miles per hour (mph) unless stated. Lower is better.
- "15 / 30 / 60" are the errors at steps 3, 6 and 12, each step taken alone. "Average" means all 12 steps pooled.
- "Cumulative" means something else: the mean over steps 1 to h. Many papers print it without saying so.
- A "re-run" means that somebody trained the model again.
- Every published number below was read in its source during this work. All rows, with links, are in [`leaderboard.json`](../data/leaderboard.json).

**V19 today** (stored runs, mean of three seeds ± standard deviation)

| Version | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| METR-LA | 2.698 ± 0.032 | 3.008 ± 0.020 | 3.382 ± 0.015 | 2.979 ± 0.023 |
| METR-LA, three seeds averaged | 2.662 | 2.966 | 3.330 | 2.937 |
| PEMS-BAY | 1.352 ± 0.039 | 1.648 ± 0.027 | 1.902 ± 0.018 | 1.583 ± 0.027 |
| PEMS-BAY with day and week lags | 1.326 ± 0.011 | 1.584 ± 0.011 | 1.803 ± 0.011 | 1.525 ± 0.010 |
| The same, three seeds averaged | 1.310 | 1.560 | 1.771 | 1.502 |

---

## 1. Short answer

1. **Section 3 of FACTS.md is copied correctly.** I opened every source again and every value matches. Two rows need a note. MegaCRN's METR-LA row (2.52) is not comparable. STID's own paper has no METR-LA result.
2. **METR-LA frontier, confirmed by other teams: about 2.56 / 2.90 / 3.34, average 2.91 to 2.93.** D2STGNN leads at 15 and 30 minutes. STAEformer, V19's parent, leads at 60 minutes.
3. **PEMS-BAY frontier, confirmed by other teams: about 1.25 / 1.57 / 1.85 with one hour of input.** With one week of input STEP reaches 1.26 / 1.55 / 1.78, average 1.484. That comes from its public log. The lowest reviewed values are 1.23 / 1.52 / 1.74 (kNN-MTS). They look valid, but nobody has repeated them.
4. **Our real gap is smaller than FACTS.md says.** On METR-LA it is 0.14 / 0.10 / 0.04 mph, not 0.18 / 0.11 / 0.08. On PEMS-BAY it is 0.10 / 0.08 / 0.05 against models with the same input, not 0.12 / 0.12 / 0.13.
5. **The largest real gap is at 15 minutes on both data sets.** It is 5.6% on METR-LA and 7.9% on PEMS-BAY. At 60 minutes it is only 1 to 3%.
6. **Part of that gap is our own training, not the model.** Four other teams and the authors get STAEformer to an average of 2.93 to 2.94 on METR-LA. V19, a re-implementation of the same model, gets 2.979. The loss is 0.04 to 0.05 mph at every horizon. On PEMS-BAY it is 0.02 to 0.04 mph.
7. **Almost every claim far below the frontier uses a different ruler.** On the same ruler V19 beats most of them. The exceptions are LSTTN and, on METR-LA, GAMMA-Net. Section 4 shows the evidence for each.
8. **Models that lead at 15 minutes** carry a state from step to step, mix it over a sensor graph, and mostly forecast step by step.
9. **Models that lead at 60 minutes** know which sensor and which time of the week they look at. On METR-LA most output all 12 steps at once. On PEMS-BAY they read at least one day of history.
10. **What this means for the GPU money.** Train D2STGNN once on METR-LA and average it with V19. Also find the 0.045 mph that our training loses. More history is unlikely to help on METR-LA. On PEMS-BAY a lookup in the training set gives a small extra gain without training (measured, section 8).

---

## 2. The real gap

### 2.1 Frontier by strength of evidence

**METR-LA**

| Evidence | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| Confirmed by an independent team, 12-step input | **2.555** D2STGNN | **2.903** D2STGNN | **3.343 ± 0.004** STAEformer, 4 seeds | **2.91** D2STGNN, 5 runs. 2.933 STAEformer |
| Public log, 1 week of input | 2.608 STEP | 2.968 STEP | 3.372 STEP | 2.925 STEP |
| Reviewed, not confirmed by others | 2.60 HimNet, ST-SSDL | 2.93 MLCAFormer | 3.30 MLCAFormer. 3.27 STOT (1 day of input) | 2.92 HimNet |
| Reviewed, but doubtful or with extra input | 2.49 ST-Hyper, 2.53 FUSE-Traffic, 2.54 TESTAM | 2.86 ST-Hyper, 2.90 FUSE-Traffic | 3.27 ST-Hyper | 2.93 TESTAM |
| Ensembles (student project, valid metric) | 2.604 (24 models), 2.620 (4 seeds) | 2.904, 2.922 | 3.260, 3.292 | 2.874, 2.895 |
| **V19 / V19 ensemble** | 2.698 / 2.662 | 3.008 / 2.966 | 3.382 / 3.330 | 2.979 / 2.937 |

**PEMS-BAY**

| Evidence | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| Confirmed by an independent team, 12-step input | **1.253** D2STGNN | **1.566** D2STGNN | **1.85 ± 0.01** TESTAM, 3 seeds. 1.855 STAEformer | **1.53 ± 0.01** TESTAM. 1.532 STAEformer |
| Public log, 1 week of input | **1.262** STEP | **1.548** STEP | **1.781** STEP | **1.484** STEP |
| Reviewed, only partly confirmed, 3 days of input | 1.23 STD-MAE | 1.53 STD-MAE | 1.77 STD-MAE (1.79 in another team's 1-day version) | not reported |
| Reviewed, not confirmed, 1 week of input and a lookup in the training set | 1.23 kNN-MTS | 1.52 kNN-MTS | 1.74 kNN-MTS | not reported |
| Reviewed, not confirmed, 12-step input | 1.26 ST-SSDL | 1.56 AutoSTF | 1.81 AutoSTF | 1.51 HimNet |
| **V19 / with lags / lags ensemble** | 1.352 / 1.326 / 1.310 | 1.648 / 1.584 / 1.560 | 1.902 / 1.803 / 1.771 | 1.583 / 1.525 / 1.502 |

Three remarks.

- **D2STGNN is strong but not easy to repeat.** On METR-LA at 15 minutes, two of three independent re-runs land at 2.555 and 2.57. The third gets 2.74. At 30 minutes only one matches (2.903). The others get 2.99 and 3.08. On PEMS-BAY only one of three (1.253) matches the paper. The others get 1.30 and 1.34.
- **AutoSTF's lead is not safe.** In the AgentCity benchmark (KDD 2026) it has an average of 1.544 on PEMS-BAY, behind STAEformer with 1.532.
- **V19's lag ensemble is close to the best published 60-minute values on PEMS-BAY.** It has 1.771. STD-MAE prints 1.77, LMHR 1.75 (not reviewed) and kNN-MTS 1.74. Ours is an ensemble of three, so it must be reported as such.

### 2.2 The gap, split into training and model

METR-LA, V19's three-seed mean:

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Gap as FACTS.md has it | 0.18 | 0.11 | 0.08 |
| **Real gap to the best confirmed value** | **0.143 (5.6%)** | **0.105 (3.6%)** | **0.039 (1.2%)** |
| Part that is training: V19 minus STAEformer trained elsewhere (4 seeds) | 0.046 | 0.045 | 0.039 |
| Part that is the model: STAEformer minus D2STGNN | 0.097 | 0.060 | none |

PEMS-BAY, V19's three-seed mean without lags:

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Gap as FACTS.md has it (against 3 days of input) | 0.12 | 0.12 | 0.13 |
| **Real gap to the best confirmed 12-step value** | **0.099 (7.9%)** | **0.082 (5.2%)** | **0.047 (2.5%)** |
| Part that is training: V19 minus STAEformer trained elsewhere (at least 3 seeds) | 0.042 | 0.033 | 0.021 |
| Part that is the model | 0.057 | 0.049 | 0.026 |
| V19 with lags against STEP's log (1 week of input) | 0.064 (5.1%) | 0.036 (2.3%) | 0.022 (1.2%) |

How sure is the training part?

- **METR-LA: probably real, not proven.** All four outside seeds beat all three V19 seeds at every horizon. Their worst seed has 2.662 / 2.968 / 3.347. Our best has 2.678 / 2.991 / 3.372. If both groups were equal, this would happen by chance in 1 of 35 cases.
- **The other test window does not explain it.** That project cuts the series before making windows, so its test starts 18 windows later. On those windows V19 scores 0.0035 worse, not better.
- **PEMS-BAY: weaker.** One V19 seed (1.309 / 1.617 / 1.881) matches the outside mean (1.310 / 1.615 / 1.881). The other two are worse by 0.06 to 0.07 at 15 minutes. So it looks like unstable training.
- **Against the middle of all re-runs the training part is smaller.** Twelve STAEformer re-runs on METR-LA have a median average of 2.96, and V19 has 2.979. Ten on PEMS-BAY have a median of 1.556, and V19 has 1.583. Several of those teams used their own recipe.

---

## 3. What the leaders have in common

**At 15 minutes.** With valid scores only: D2STGNN, HimNet, ST-SSDL, STEP, DGCRN, STD-MAE and MegaCRN (pooled). MLCAFormer (both sets) and AutoSTF (PEMS-BAY) are the exceptions, with attention or searched layers.

| Trait | Who has it |
|---|---|
| A recurrent state or a gated convolution that moves from step to step | D2STGNN, HimNet, ST-SSDL, DGCRN and MegaCRN (recurrent). STEP and STD-MAE (Graph WaveNet) |
| Diffusion over a road graph or a learned graph in the same block | all seven |
| Graph weights that change over time, or network weights per sensor | D2STGNN, DGCRN, MegaCRN (graph), HimNet (weights) |
| Forecast made step by step | DGCRN, HimNet, MegaCRN, ST-SSDL. D2STGNN in chunks of 3 steps |
| Training that starts with near horizons, or feeds true values at first | D2STGNN, DGCRN, STEP (horizon curriculum). MegaCRN, HimNet, ST-SSDL, DGCRN (scheduled sampling) |

V19 has none of these, with one half exception: its spatial attention also changes with the input.

ST-SSDL is a useful comparison. It has the same kind of sensor-and-step embedding as V19, but a recurrent graph encoder and decoder instead of attention. It gains 0.05 at 15 minutes and loses 0.03 at 60 minutes against STAEformer (papers' values).

**At 60 minutes on METR-LA.** MLCAFormer, STAEformer, D2STGNN, AutoSTF and NexuSQN. All five know which sensor they look at and what time of the day and week it is. Four of them output all 12 steps at once. D2STGNN forecasts in chunks.

**At 60 minutes on PEMS-BAY.** kNN-MTS (1.74), LMHR (1.75), STD-MAE (1.77), STEP (1.78), LHMformer (1.80) and V19 with lags (1.80). All of them read history from one day up to one week. kNN-MTS and LMHR also look for similar situations. The first model with only one hour of input is AutoSTF at 1.81.

**The shape of the error curve says the same.** The ratio of the 60-minute to the 15-minute error on METR-LA is 1.30 to 1.33 for the recurrent graph models (D2STGNN 1.31, DGCRN 1.31, HimNet 1.30, MegaCRN pooled 1.33). It is 1.25 to 1.26 for the attention models (V19 1.25, STAEformer 1.26, MLCAFormer 1.26). So V19 is a long-horizon model. It loses on the first steps.

**Long history does not help on METR-LA.** STEP: 3.37 at 60 minutes. STD-MAE: 3.40, re-run 3.42. V19 with lags: 3.463, worse than without. SIMBAD with two weeks: 3.66. LHMformer (last 24 hours) prints 3.31, a re-run gives 3.34, and STAEformer itself has 3.34. A student project added a pre-trained one-week encoder to STAEformer: 3.48 to 3.52 instead of 3.34. The hints in the other direction are small or not confirmed: LHMformer's own 3.31, and STOT with one day (3.27).

---

## 4. Why some published numbers are too low

I applied each rule to V19's stored forecasts. The forecasts stay the same. Only the ruler changes.

| Rule | Who uses it | How I know | V19 on METR-LA under this rule |
|---|---|---|---|
| Correct: masked, pooled, single step | STAEformer, HimNet, D2STGNN, STEP, ST-SSDL, TESTAM, MLCAFormer, AutoSTF, kNN-MTS, V19 | code | 2.698 / 3.008 / 3.382 |
| **Cumulative horizons.** "60 min" is the mean of steps 1 to 12 | NSTformer, ST-GFM, LSTTN, GTS (first version), T-Graphormer. Very likely TITAN, GAMMA-Net, STEI-PCN, TESTAM+ | see 4.1 | 2.508 / 2.710 / 2.979 |
| **All-missing batches count as zero error**, batch 64 | GTS, MegaCRN, SAGDFN | code | 2.589 / 2.897 / 3.250 |
| The same, batch 32 | very likely ST-Hyper | numbers only | 2.554 / 2.860 / 3.205 |
| The same, batch 12 | ST-Sheaf | code | 2.506 / 2.793 / 3.152 |
| **Missing readings stay in the denominator** | STGM | code. Not certain for its table | 2.371 / 2.643 / 2.972 |
| Cumulative and missing readings in the denominator | T-Graphormer | code | 2.205 / 2.382 / 2.618 |

PEMS-BAY has almost no missing test labels. Only the cumulative rule changes its numbers. V19 then has 1.148 / 1.357 / 1.583 instead of 1.352 / 1.648 / 1.902.

### 4.1 Proof for the cumulative claims

| Paper | Evidence |
|---|---|
| NSTformer (arXiv 2024) | The authors' own log has 2.808 / 3.154 / 3.494 at single steps. The mean over steps 1 to h of the same log is 2.585 / 2.821 / 3.095. The paper prints 2.58 / 2.82 / 3.09 |
| ST-GFM (arXiv Nov 2026) | The paper's "repeat the last value" row is 3.557 / 4.153 / 5.145. I computed 3.555 / 4.149 / 5.140 cumulative and 4.017 / 5.094 / 6.795 single-step. A second paper (MDPI Computers 2026, 15(8), 548) gives 4.02 / 5.10 / 6.80 |
| GTS (ICLR 2021) | The authors published a correction: 2.39 / 2.65 / 2.99 became 2.64 / 3.01 / 3.41, "to be consistent with the official DCRNN results" |
| T-Graphormer (arXiv 2025) | `src/utils/misc.py`, `forecasting_acc`: it cuts the output to the first P steps and takes the mean over all entries, missing ones included |
| LSTTN (Knowledge-Based Systems 2024) | Its "60 min" rows for DCRNN, Graph WaveNet and MTGNN are 3.08 / 3.14 / 3.00. Those are 12-step averages (3.08 / 3.02 / 3.01 in Torch-MTS), not 60-minute errors. AgentCity also compares its 12-step average with LSTTN's 2.96 |
| TITAN (withdrawn from ICLR 2025) | `model.py` says "coming soon". `test.py` names separate 3-, 6- and 12-step checkpoints with validation errors 2.21 / 2.49 / 2.83. The printed 2.41 / 2.72 / 3.08 are 1.09 times these. V19 cumulative is 2.508 / 2.710 / 2.979 |
| GAMMA-Net (arXiv 2026) | No evaluation code. Its RMSE (4.54 / 5.20 / 5.99) and MAPE (6.22 / 7.06 / 8.16) are within 2% of V19's cumulative values (4.62 / 5.24 / 6.03 and 6.26 / 7.04 / 8.14) |

**On this ruler V19's average of 2.979 beats T-Graphormer (3.19), ST-GFM (3.098), NSTformer (3.09) and TITAN (3.08).** Only GAMMA-Net (2.87) and LSTTN (2.96) print lower values. GAMMA-Net has released no evaluation code, and 2.87 would only equal D2STGNN (2.86 to 2.91). LSTTN reads two weeks of history, and the AgentCity re-run gives it 3.08.

PEMS-BAY looks the same. V19's average of 1.583 beats T-Graphormer (1.63), TITAN (1.69), STEI-PCN (1.62) and NSTformer (1.60). It ties with GAMMA-Net (1.59) and ST-GFM (1.576). V19 with lags (1.525) beats all of them. Only LSTTN prints less (1.48), which is STEP's level. Both read long history.

### 4.2 Proof for the empty-batch rule

- The function returns 0 when a batch has no valid label. The script then takes the plain mean over batches. So an empty batch counts as a perfect forecast.
- On METR-LA 4 of 108 test batches of 64 are empty. With batches of 12 it is 43 to 45 of 571. PEMS-BAY has none.
- **GTS** has it in `model/pytorch/supervisor.py` (lines 163 to 213). **SAGDFN** uses the identical `loss.py`. **MegaCRN** has it in `model/traintest_MegaCRN.py`. **ST-Sheaf** has it in `traintest_ST-Sheaf.py` (lines 163 to 203).
- MegaCRN's authors know. A user reported it in 2023 ([issue 3](https://github.com/deepkashiwa20/MegaCRN/issues/3)). They added a pooled script, but the paper's table stayed. In [issue 9](https://github.com/deepkashiwa20/MegaCRN/issues/9) (2025) another user fails to reach 2.52.
- **The correction works.** I divided the printed values by the ratio that I measured on V19. MegaCRN becomes 2.63 / 3.04 / 3.52, and pooled re-runs give 2.62 to 2.65 / 3.01 to 3.04 / 3.48 to 3.52. GTS becomes 2.75 / 3.13 / 3.55, and a pooled re-run gives 2.75 / 3.14 / 3.59.
- **On their own ruler V19 beats all four papers at 30 and 60 minutes.** With batches of 64 V19 has 2.897 / 3.250. MegaCRN prints 2.93 / 3.38, SAGDFN 2.94 / 3.37 and GTS 3.01 / 3.41. With batches of 12 V19 has 2.793 / 3.152 and ST-Sheaf prints 2.96 / 3.25. At 15 minutes V19 beats GTS and ST-Sheaf, but not MegaCRN (2.52 against 2.589) or SAGDFN (2.56).
- **ST-Hyper (CIKM 2025) very likely has it too.** It claims 2.49 / 2.86 / 3.27, the lowest reviewed values. Its code link holds only an 11-byte README. On PEMS-BAY it equals MegaCRN. It trains with batches of 32. Undoing the rule at that size gives about 2.63 / 3.01 / 3.45, which is MegaCRN again.

### 4.3 How to spot these errors quickly

1. Look for a "repeat the last value" row on PEMS-BAY. At 60 minutes it must be near 3.0. If it is near 2.2, the horizons are cumulative. METR-LA is less clear, because the value depends on how gaps are filled: 6.8 with raw readings, 5.4 with filled gaps, 5.1 if cumulative.
2. A 15-minute error below 1.2 on PEMS-BAY is cumulative, or shifted by a step.
3. A low METR-LA value next to an ordinary PEMS-BAY value points to the empty-batch rule.
4. An "average" must be close to the 30-minute error. If the "60 min" value is close to other people's 30-minute value, it is an average.

**TESTAM has a different problem.** The SAGT authors found that TESTAM's released code can divide by zero. The error function turns the result into 0, and the broken state can be saved as the best validation score.

---

## 5. Check of FACTS.md Section 3

| Row | Values | Remark |
|---|---|---|
| DCRNN | match | Later re-runs are better than the paper: 2.72 / 3.12 / 3.59 |
| Graph WaveNet | match | Confirmed by at least six groups |
| STID | match | PEMS-BAY from its own paper. The METR-LA values are STAEformer's re-run, as FACTS.md says |
| D2STGNN | match | Confirmed on both sets by an independent team |
| MegaCRN | match | **METR-LA not comparable** (section 4.2). Use 2.62 / 3.01 / 3.48. PEMS-BAY is fine |
| STAEformer | match | Confirmed on both sets |
| TESTAM | match | **METR-LA not confirmed.** Two re-runs give 2.69 / 3.03 / 3.43 and 2.65 / 2.99 / 3.39. PEMS-BAY confirmed |
| HimNet | match | Re-run only by its own first author: 2.61 / 2.96 / 3.38 and 1.27 / 1.58 / 1.86 |
| MLCAFormer | match | No independent run found. Its baselines are copied, its metric code is correct |
| ST-SSDL | match | The weekly mean uses the first 95 days, which includes validation. The test period is clean. Validation scores are slightly too good |
| STEP | match | Confirmed by its public logs |
| STD-MAE | match | No logs or weights exist for these two sets ([issue 21](https://github.com/Jimmy-7664/STD-MAE/issues/21)). Re-runs on METR-LA are worse |

---

## 6. Leaderboard

Status letters: **A** reviewed, valid metric, confirmed by another run or a public log. **B** reviewed, not confirmed. **C** not peer reviewed. "Comparable" judges split, horizon and metric.

### 6.1 METR-LA, single models

| Model | Where | Input | Status | MAE | RMSE | MAPE % | Average | Seeds | Comparable |
|---|---|---|---|---|---|---|---|---|---|
| [STAEformer](https://arxiv.org/html/2308.10425) | CIKM 2023 | 12 steps | A | 2.65 / 2.97 / 3.34 | 5.11 / 6.00 / 7.02 | 6.85 / 8.13 / 9.70 | - | not stated | yes |
| [D2STGNN](https://arxiv.org/html/2206.09112) | VLDB 2022 | 12 steps | A | 2.56 / 2.90 / 3.35 | 4.88 / 5.89 / 7.03 | 6.48 / 7.78 / 9.40 | - | t-test reported, number of runs not stated | yes |
| [STEP](https://arxiv.org/html/2206.09113) | KDD 2022 | 1 week | A | 2.61 / 2.96 / 3.37 | 4.98 / 5.97 / 6.99 | 6.60 / 7.96 / 9.61 | - | t-test reported, number of runs not stated | yes |
| [DGCRN](https://arxiv.org/html/2104.14917) | arXiv 2021 (journal version 2023) | 12 steps | A | 2.62 / 2.99 / 3.44 | 5.01 / 6.05 / 7.19 | 6.63 / 8.02 / 9.73 | - | mean of 5 runs | yes |
| [MTGNN](https://arxiv.org/html/2005.11650) | KDD 2020 | 12 steps | A | 2.69 / 3.05 / 3.49 | 5.18 / 6.17 / 7.23 | 6.86 / 8.19 / 9.87 | - | not stated | yes |
| [Graph WaveNet](https://arxiv.org/html/1906.00121) | IJCAI 2019 | 12 steps | A | 2.69 / 3.07 / 3.53 | 5.15 / 6.22 / 7.37 | 6.90 / 8.37 / 10.01 | - | not stated | yes |
| [DCRNN](https://arxiv.org/html/1707.01926) | ICLR 2018 | 12 steps | A | 2.77 / 3.15 / 3.60 | 5.38 / 6.45 / 7.59 | 7.3 / 8.8 / 10.5 | - | not stated | yes |
| [RGDAN](https://arxiv.org/html/2409.17440) (quoted) | Neural Networks 2024 | 12 steps | B | 2.69 / 2.99 / 3.26 | 5.20 / 5.98 / 7.02 | 7.14 / 8.07 / 9.73 | - | not stated | unclear |
| [STOT](https://arxiv.org/html/2609.35021) | Pattern Recognition 2026 | 1 day | B | - / - / 3.27 | - / - / 6.75 | - / - / 9.15 | - | not stated | partly |
| [ST-Hyper](https://arxiv.org/html/2509.02217) | CIKM 2025 | 12 steps | B | 2.49 / 2.86 / 3.27 | 4.90 / 5.95 / 7.08 | 6.34 / 7.77 / 9.37 | - | mean of 5 seeds | unclear |
| [MLCAFormer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12404550/) | PLOS One 2025 | 12 steps | B | 2.62 / 2.93 / 3.30 | 5.05 / 5.96 / 6.97 | 6.72 / 7.95 / 9.47 | - | not stated | yes |
| [LHMformer](https://github.com/viciousness-light/LHMformer) | CIKM 2025 | 12 steps + last 24 hours | B | 2.62 / 2.95 / 3.31 | 5.07 / 5.99 / 6.96 | 6.78 / 8.05 / 9.56 | - | not stated | yes |
| [AutoSTF](https://arxiv.org/html/2409.16586) | KDD 2025 | 12 steps | B | 2.65 / 2.99 / 3.35 | 5.10 / 6.10 / 7.09 | 6.80 / 8.10 / 9.58 | - | not stated | yes |
| [TESTAM](https://arxiv.org/html/2403.02600) | ICLR 2024 | 12 steps | B | 2.54 / 2.96 / 3.36 | 4.93 / 6.04 / 7.09 | 6.42 / 7.92 / 9.67 | 2.93 | not stated | yes |
| [NexuSQN](https://arxiv.org/html/2307.01482) | IEEE T-ITS 2024 | 12 steps | B | 2.66 / 2.99 / 3.36 | - | - | 2.95 | not stated | yes |
| [HimNet](https://arxiv.org/html/2405.10800) | KDD 2024 | 12 steps | B | 2.60 / 2.95 / 3.37 | 5.02 / 6.06 / 7.22 | 6.70 / 8.11 / 9.79 | 2.92 | not stated | yes |
| [ST-SSDL](https://arxiv.org/html/2510.04908) | NeurIPS 2025 | 12 steps + weekly mean | B | 2.60 / 2.96 / 3.37 | 5.02 / 6.04 / 7.17 | 6.62 / 7.92 / 9.48 | - | not stated | yes |
| [HIEST](https://arxiv.org/html/2309.11284) | CIKM 2023 | 12 steps | B | 2.46 / 2.89 / 3.37 | 4.91 / 6.02 / 7.16 | 6.19 / 7.76 / 9.54 | - | not stated | unclear |
| [TASSGN](https://pmc.ncbi.nlm.nih.gov/articles/PMC12404550/) (quoted) | venue not checked | 12 steps | B | 2.72 / 3.03 / 3.39 | 5.27 / 6.05 / 7.01 | 7.14 / 8.22 / 9.78 | - | not stated | unclear |
| [FUSE-Traffic](https://arxiv.org/html/2510.16053) | ACM SIGSPATIAL 2025 | 12 steps + event texts | B | 2.53 / 2.90 / 3.39 | 4.93 / 5.89 / 7.28 | 6.54 / 8.02 / 9.84 | - | not stated | partly |
| [STD-MAE](https://arxiv.org/html/2312.00516) | IJCAI 2024 | 3 days | B | 2.62 / 2.99 / 3.40 | 5.02 / 6.07 / 7.07 | 6.70 / 8.04 / 9.59 | - | not stated | yes |
| [AdpSTGCN](https://arxiv.org/html/2409.17440) (quoted) | Knowledge-Based Systems 2024 | 12 steps | B | 2.59 / 2.96 / 3.40 | 5.11 / 6.08 / 7.21 | 6.68 / 8.02 / 9.45 | - | not stated | unclear |
| [Weaver (default T)](https://arxiv.org/html/2511.08888) | Transportation Research Part C 2026 | 12 steps | B | 2.72 / 3.04 / 3.41 | 5.27 / 6.18 / 7.09 | 7.10 / 8.37 / 9.87 | 3.00 | mean of 10 seeds (95% CI 0.01) | yes |
| [Trafformer](https://arxiv.org/html/2611.03512) (quoted) | AAAI 2023 | 12 steps | B | 2.78 / 3.05 / 3.41 | 5.35 / 6.18 / 7.17 | 7.32 / 8.67 / 9.96 | - | not stated | unclear |
| [PM-MemNet](https://arxiv.org/html/2110.10380) | ICLR 2022 | 12 steps | B | 2.65 / 3.03 / 3.46 | 5.29 / 6.29 / 7.29 | 7.01 / 8.42 / 9.97 | 2.99 | not stated | yes |
| [CIGF](https://www.mdpi.com/2076-3417/16/24/12513) | Applied Sciences Dec 2026 | 12 steps | B | 2.763 / 3.096 / 3.500 | - | - | - | mean of 5 seeds | yes |
| [SIMBAD](https://arxiv.org/html/2611.09015) | NeurIPS 2026 | 1 hour + 1 day + 2 weeks | B | 2.79 / 3.18 / 3.66 | 5.49 / 6.55 / 7.57 | 7.33 / 8.88 / 10.66 | - | not stated | yes |
| [GC-MoE](https://arxiv.org/html/2605.30486) | MDM 2026 | 12 steps | B | - | - | - | 3.043 | not stated | yes |
| [AdaST](https://arxiv.org/html/2609.36119) | NeurIPS 2026 | 12 steps | B | - | - | - | 3.128 | single run | partly |
| [TAEGCN](https://arxiv.org/html/2505.00302) | arXiv May 2025 | 12 steps | C | 2.64 / 2.83 / 3.19 | 5.03 / 5.33 / 6.41 | 6.72 / 7.70 / 8.73 | - | not stated | unclear |
| [STEP + CompFormer](https://arxiv.org/html/2309.09074) | arXiv 2023 | 1 week + bank of all training data | C | 2.58 / 2.85 / 3.27 | 4.94 / 5.82 / 6.76 | 6.47 / 7.80 / 9.46 | - | not stated | unclear |
| [ST-MambaSync](https://arxiv.org/html/2404.15899) | arXiv 2024 | 12 steps | C | 2.63 / 2.91 / 3.31 | 5.05 / 6.07 / 7.02 | 6.80 / 8.08 / 9.70 | - | not stated | unclear |
| [LESTformer](https://github.com/xiao-t-sys/LESTformer) | GitHub only, Sep 2025 | 12 steps | C | 2.642 / 2.957 / 3.330 | 5.11 / 6.00 / 6.98 | 6.81 / 8.04 / 9.49 | 2.927 | single run (log) | yes |
| [ST-Mamba](https://arxiv.org/html/2404.13257) | arXiv 2024 | 12 steps | C | 2.64 / 3.00 / 3.33 | 5.17 / 6.18 / 7.10 | 6.61 / 8.06 / 9.56 | - | not stated | unclear |
| [PH-FC-Att](https://arxiv.org/html/2503.14240) | arXiv Mar 2025 | 12 steps | C | 2.50 / 2.82 / 3.34 | 4.77 / 5.60 / 6.75 | 6.74 / 7.89 / 9.76 | - | not stated | unclear |
| [Strada-LLM](https://arxiv.org/html/2410.20856) | arXiv 2024 | 12 steps + lags | C | 2.45 / 2.97 / 3.35 | 4.71 / 5.84 / 6.73 | 6.42 / 7.87 / 9.47 | - | not stated | unclear |
| [STKAN](https://arxiv.org/html/2607.13108) | arXiv Jul 2026 | 12 steps | C | 2.69 / 2.99 / 3.39 | 5.13 / 6.08 / 7.14 | 6.98 / 8.25 / 9.71 | 2.97 | not stated | yes |
| [DSTCGCN](https://arxiv.org/html/2307.00518) | arXiv 2023, venue not checked | 12 steps | C | 2.57 / 2.96 / 3.42 | 4.92 / 5.94 / 7.15 | 6.39 / 7.94 / 9.70 | - | not stated | unclear |
| [SHR](https://arxiv.org/html/2610.21414) | arXiv Oct 2026 | 12 steps | C | 2.694 ± 0.015 / 3.046 ± 0.016 / 3.424 ± 0.022 | - | - | 3.003 ± 0.017 | mean of at least 3 seeds | yes |
| [Chronos-2, zero-shot](https://arxiv.org/html/2602.24238) | arXiv Feb 2026 | 1 week | C | 3.31 / 3.95 / 4.72 | 5.90 / 6.89 / 7.98 | 8.16 / 9.94 / 12.03 | - | single evaluation | partly |

### 6.2 PEMS-BAY, single models

| Model | Where | Input | Status | MAE | RMSE | MAPE % | Average | Seeds | Comparable |
|---|---|---|---|---|---|---|---|---|---|
| [STEP](https://arxiv.org/html/2206.09113) | KDD 2022 | 1 week | A | 1.26 / 1.55 / 1.79 | 2.73 / 3.58 / 4.20 | 2.59 / 3.43 / 4.18 | - | t-test reported, number of runs not stated | yes |
| [D2STGNN](https://arxiv.org/html/2206.09112) | VLDB 2022 | 12 steps | A | 1.24 / 1.55 / 1.85 | 2.60 / 3.52 / 4.30 | 2.58 / 3.49 / 4.37 | - | t-test reported, number of runs not stated | yes |
| [TESTAM](https://arxiv.org/html/2403.02600) | ICLR 2024 | 12 steps | A | 1.29 / 1.59 / 1.85 | 2.77 / 3.65 / 4.33 | 2.61 / 3.56 / 4.31 | 1.53 | not stated | yes |
| [MegaCRN](https://arxiv.org/html/2211.14701) | AAAI 2023 | 12 steps | A | 1.28 / 1.60 / 1.88 | 2.72 / 3.68 / 4.42 | 2.67 / 3.57 / 4.41 | 1.54 | not stated | yes |
| [STAEformer](https://arxiv.org/html/2308.10425) | CIKM 2023 | 12 steps | A | 1.31 / 1.62 / 1.88 | 2.78 / 3.68 / 4.34 | 2.76 / 3.62 / 4.41 | - | not stated | yes |
| [DGCRN](https://arxiv.org/html/2104.14917) | arXiv 2021 (journal version 2023) | 12 steps | A | 1.28 / 1.59 / 1.89 | 2.69 / 3.63 / 4.42 | 2.66 / 3.55 / 4.43 | - | mean of 5 runs | yes |
| [STID](https://arxiv.org/html/2208.05233) | CIKM 2022 | 12 steps | A | 1.30 / 1.62 / 1.89 | 2.81 / 3.72 / 4.40 | 2.73 / 3.68 / 4.47 | 1.55 | not stated | yes |
| [MTGNN](https://arxiv.org/html/2005.11650) | KDD 2020 | 12 steps | A | 1.32 / 1.65 / 1.94 | 2.79 / 3.74 / 4.49 | 2.77 / 3.69 / 4.53 | - | not stated | yes |
| [Graph WaveNet](https://arxiv.org/html/1906.00121) | IJCAI 2019 | 12 steps | A | 1.30 / 1.63 / 1.95 | 2.74 / 3.70 / 4.52 | 2.73 / 3.67 / 4.63 | - | not stated | yes |
| [DCRNN](https://arxiv.org/html/1707.01926) | ICLR 2018 | 12 steps | A | 1.38 / 1.74 / 2.07 | 2.95 / 3.97 / 4.74 | 2.9 / 3.9 / 4.9 | - | not stated | yes |
| [kNN-MTS](https://arxiv.org/html/2505.11625) | IEEE TNNLS, early access Nov 2024 | 1 week + store of all training windows | B | 1.23 / 1.52 / 1.74 | 2.64 / 3.49 / 4.15 | 2.58 / 3.38 / 4.07 | - | t-test reported, number of runs not stated | yes |
| [STD-MAE](https://arxiv.org/html/2312.00516) | IJCAI 2024 | 3 days | B | 1.23 / 1.53 / 1.77 | 2.62 / 3.53 / 4.20 | 2.56 / 3.42 / 4.17 | - | not stated | yes |
| [LHMformer](https://github.com/viciousness-light/LHMformer) | CIKM 2025 | 12 steps + last 24 hours | B | 1.28 / 1.57 / 1.80 | 2.72 / 3.60 / 4.20 | 2.72 / 3.59 / 4.29 | - | not stated | yes |
| [AutoSTF](https://arxiv.org/html/2409.16586) | KDD 2025 | 12 steps | B | 1.27 / 1.56 / 1.81 | 2.70 / 3.59 / 4.25 | 2.64 / 3.48 / 4.23 | - | not stated | yes |
| [RGDAN](https://arxiv.org/html/2409.17440) (quoted) | Neural Networks 2024 | 12 steps | B | 1.31 / 1.56 / 1.82 | 2.79 / 3.55 / 4.20 | 2.77 / 3.47 / 4.28 | - | not stated | unclear |
| [STOT](https://arxiv.org/html/2609.35021) | Pattern Recognition 2026 | 1 day | B | - / - / 1.83 | - / - / 4.20 | - / - / 4.16 | - | not stated | partly |
| [HimNet](https://arxiv.org/html/2405.10800) | KDD 2024 | 12 steps | B | 1.27 / 1.57 / 1.84 | 2.68 / 3.60 / 4.32 | 2.64 / 3.52 / 4.33 | 1.51 | not stated | yes |
| [SIMBAD](https://arxiv.org/html/2611.09015) | NeurIPS 2026 | 1 hour + 1 day + 2 weeks | B | 1.28 / 1.58 / 1.84 | 2.76 / 3.67 / 4.32 | 2.72 / 3.59 / 4.40 | - | not stated | yes |
| [Weaver (default T)](https://arxiv.org/html/2511.08888) | Transportation Research Part C 2026 | 12 steps | B | 1.32 / 1.61 / 1.85 | 2.79 / 3.67 / 4.27 | 2.77 / 3.63 / 4.36 | 1.54 | mean of 10 seeds (95% CI 0.00) | yes |
| [STGM](https://github.com/Mouradost/STGM) | Expert Systems with Applications 2023 | 12 steps | B | 1.254 / 1.584 / 1.857 | 2.62 / 3.69 / 4.37 | 2.70 / 3.70 / 4.34 | - | not stated | yes |
| [MLCAFormer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12404550/) | PLOS One 2025 | 12 steps | B | 1.28 / 1.59 / 1.86 | 2.73 / 3.63 / 4.30 | 2.66 / 3.50 / 4.30 | - | not stated | yes |
| [ST-SSDL](https://arxiv.org/html/2510.04908) | NeurIPS 2025 | 12 steps + weekly mean | B | 1.26 / 1.57 / 1.86 | 2.65 / 3.59 / 4.34 | 2.60 / 3.49 / 4.35 | - | not stated | yes |
| [NexuSQN](https://arxiv.org/html/2307.01482) | IEEE T-ITS 2024 | 12 steps | B | 1.30 / 1.60 / 1.86 | - | - | 1.54 | not stated | yes |
| [TASSGN](https://pmc.ncbi.nlm.nih.gov/articles/PMC12404550/) (quoted) | venue not checked | 12 steps | B | 1.29 / 1.59 / 1.86 | 2.73 / 3.60 / 4.34 | 2.71 / 3.58 / 4.32 | - | not stated | unclear |
| [ST-Hyper](https://arxiv.org/html/2509.02217) | CIKM 2025 | 12 steps | B | 1.28 / 1.60 / 1.87 | 2.71 / 3.68 / 4.42 | 2.68 / 3.59 / 4.47 | - | mean of 5 seeds | yes |
| [Trafformer](https://arxiv.org/html/2611.03512) (quoted) | AAAI 2023 | 12 steps | B | 1.31 / 1.61 / 1.88 | 2.83 / 3.74 / 4.38 | 2.92 / 3.82 / 4.59 | - | not stated | unclear |
| [FUSE-Traffic](https://arxiv.org/html/2510.16053) | ACM SIGSPATIAL 2025 | 12 steps + event texts | B | 1.27 / 1.59 / 1.88 | 2.68 / 3.63 / 4.34 | 3.71 / 4.48 / 4.91 | - | not stated | partly |
| [DFDGCN](https://arxiv.org/html/2312.11933) | ICASSP 2024 | 12 steps | B | 1.30 / 1.61 / 1.90 | 2.72 / 3.66 / 4.39 | 2.70 / 3.62 / 4.44 | 1.55 | not stated | yes |
| [GTS (corrected)](https://arxiv.org/html/2101.06861) | ICLR 2021 | 12 steps | B | 1.32 / 1.64 / 1.91 | 2.62 / 3.41 / 3.97 | 2.8 / 3.6 / 4.4 | - | not stated | partly |
| [UniST-Pred](https://arxiv.org/html/2602.14049) | IJCAI 2026 | 1 week | B | - / - / 1.91 | - / - / 4.20 | - / - / 4.52 | - | not stated | partly |
| [AdpSTGCN](https://arxiv.org/html/2409.17440) (quoted) | Knowledge-Based Systems 2024 | 12 steps | B | 1.29 / 1.64 / 1.92 | 2.75 / 3.69 / 4.49 | 2.69 / 3.67 / 4.62 | - | not stated | unclear |
| [HIEST](https://arxiv.org/html/2309.11284) | CIKM 2023 | 12 steps | B | 1.30 / 1.63 / 1.93 | 2.74 / 3.68 / 4.44 | 2.69 / 3.63 / 4.50 | - | not stated | yes |
| [PM-MemNet](https://arxiv.org/html/2110.10380) | ICLR 2022 | 12 steps | B | 1.27 / 1.62 / 1.95 | 2.80 / 3.65 / 4.51 | 2.75 / 3.66 / 4.64 | 1.55 | not stated | yes |
| [GC-MoE](https://arxiv.org/html/2605.30486) | MDM 2026 | 12 steps | B | - | - | - | 1.577 | not stated | yes |
| [STEP + CompFormer](https://arxiv.org/html/2309.09074) | arXiv 2023 | 1 week + bank of all training data | C | 1.24 / 1.46 / 1.69 | 2.70 / 3.49 / 4.08 | 2.48 / 3.37 / 4.05 | - | not stated | unclear |
| [LMHR](https://arxiv.org/html/2505.14737) | arXiv May 2025 | 1 week | C | 1.25 / 1.53 / 1.75 | 2.68 / 3.54 / 4.18 | 2.57 / 3.38 / 4.13 | - | t-test reported, number of runs not stated | unclear |
| [Strada-LLM](https://arxiv.org/html/2410.20856) | arXiv 2024 | 12 steps + lags | C | 1.28 / 1.53 / 1.76 | 2.77 / 3.14 / 3.94 | 2.61 / 3.37 / 4.09 | - | not stated | unclear |
| [LESTformer](https://github.com/xiao-t-sys/LESTformer) | GitHub only, Sep 2025 | 12 steps | C | 1.27 / 1.56 / 1.81 | - / - / 4.12 | - / - / 3.83 | - | 3 seeds claimed, no log | unclear |
| [DSTCGCN](https://arxiv.org/html/2307.00518) | arXiv 2023, venue not checked | 12 steps | C | 1.26 / 1.63 / 1.84 | 2.67 / 3.60 / 4.30 | 2.64 / 3.51 / 4.34 | - | not stated | unclear |
| [STKAN](https://arxiv.org/html/2607.13108) | arXiv Jul 2026 | 12 steps | C | 1.29 / 1.61 / 1.87 | 2.73 / 3.68 / 4.33 | 2.70 / 3.62 / 4.35 | 1.54 | not stated | yes |
| [ST-MambaSync](https://arxiv.org/html/2404.15899) | arXiv 2024 | 12 steps | C | 1.30 / 1.63 / 1.87 | 2.75 / 3.62 / 4.30 | 2.75 / 3.61 / 4.40 | - | not stated | unclear |
| [ST-Mamba](https://arxiv.org/html/2404.13257) | arXiv 2024 | 12 steps | C | 1.30 / 1.61 / 1.88 | 2.89 / 3.32 / 4.38 | 2.94 / 3.56 / 4.40 | - | not stated | unclear |
| [SHR](https://arxiv.org/html/2610.21414) | arXiv Oct 2026 | 12 steps | C | 1.308 ± 0.007 / 1.620 ± 0.010 / 1.888 ± 0.008 | - | - | 1.556 ± 0.008 | mean of at least 3 seeds | yes |
| [PH-FC-Att](https://arxiv.org/html/2503.14240) | arXiv Mar 2025 | 12 steps | C | 1.23 / 1.51 / 1.90 | 2.47 / 3.24 / 4.24 | 2.52 / 3.24 / 4.37 | - | not stated | unclear |
| [ST-MLP](https://arxiv.org/html/2308.07496) | arXiv 2023 | 12 steps | C | 1.32 / 1.62 / 1.90 | 2.78 / 3.65 / 4.34 | 2.77 / 3.67 / 4.45 | 1.56 | not stated | yes |
| [Chronos-2, zero-shot](https://arxiv.org/html/2602.24238) | arXiv Feb 2026 | 1 week | C | 1.46 / 1.71 / 1.95 | 2.81 / 3.34 / 3.78 | 3.2 / 3.9 / 4.7 | - | single evaluation | partly |
| [TAEGCN](https://arxiv.org/html/2505.00302) | arXiv May 2025 | 12 steps | C | 1.23 / 1.63 / 1.98 | 2.46 / 3.43 / 4.43 | 2.48 / 3.73 / 4.63 | - | not stated | unclear |
| [M2Net](https://arxiv.org/html/2610.24516) | arXiv Oct 2026 | not stated | C | - | - | - | 1.52 | not stated | partly |

### 6.3 Not comparable as printed

| Model | Where | Data | Printed MAE | Why it is not comparable |
|---|---|---|---|---|
| [COOL](https://arxiv.org/html/2403.01091) | Information Fusion 2024 | METR-LA | 2.57 / 3.01 / 3.43 | Looks shifted by one step, see PEMS-BAY |
| [GAMMA-Net](https://arxiv.org/html/2604.16859) | arXiv Apr 2026 | METR-LA | 2.39 / 2.60 / 2.87 | Evaluation code not released. RMSE and MAPE are within 2% of V19's cumulative values (4.62 / 5.24 / 6.03 and 6.26 / 7.04 / 8.14) |
| [GTS (corrected)](https://arxiv.org/html/2101.06861) | ICLR 2021 | METR-LA | 2.64 / 3.01 / 3.41 | Confirmed in code: the metric averages over batches of 64 and counts all-missing batches as zero error. V19 under the same rule: 2.589 / 2.897 / 3.250. Undoing the rule gives 2.75 / 3.13 / 3.55, and a pooled re-run gives 2.75 / 3.14 / 3.59 |
| [GTS (first version)](https://arxiv.org/html/2101.06861) | ICLR 2021 | METR-LA | 2.39 / 2.65 / 2.99 | The authors corrected these cumulative values "to be consistent with the official DCRNN results" |
| [LSTTN](https://arxiv.org/html/2403.16495) | Knowledge-Based Systems 2024 | METR-LA | 2.42 / 2.65 / 2.96 | Cumulative horizons: its DCRNN "60 min" (3.08) equals DCRNN's 12-step average. So 2.96 is an average, against 2.979 for V19 |
| [MegaCRN](https://arxiv.org/html/2211.14701) | AAAI 2023 | METR-LA | 2.52 / 2.93 / 3.38 | Metric averages over batches of 64 and counts 4 of 108 all-missing test batches as zero error. V19 under the same rule: 2.589 / 2.897 / 3.250 |
| [NSTformer](https://arxiv.org/html/2408.09158) | arXiv 2024 | METR-LA | 2.58 / 2.82 / 3.09 | The published log gives 2.808 / 3.154 / 3.494 at single steps and 2.585 / 2.821 / 3.095 as cumulative means |
| [SAGDFN](https://arxiv.org/html/2406.12282) | ICDE 2024 | METR-LA | 2.56 / 2.94 / 3.37 | Same metric file as GTS: all-missing batches of 64 count as zero error. V19 under the same rule: 2.589 / 2.897 / 3.250. No PEMS-BAY result |
| [ST-GFM](https://arxiv.org/html/2611.03512) | arXiv Nov 2026 | METR-LA | 2.554 / 2.800 / 3.098 | Its own persistence row (3.557 / 4.153 / 5.145) equals the cumulative persistence we computed (3.555 / 4.149 / 5.140), not the single-step one (4.017 / 5.094 / 6.795) |
| [ST-Sheaf](https://arxiv.org/html/2604.11275) | arXiv Apr 2026 | METR-LA | 2.56 / 2.96 / 3.25 | Code counts all-missing batches as zero error, with a default batch size of 12. V19 under the same rule: 2.506 / 2.793 / 3.152 (RMSE 5.01 / 5.87 / 6.86). No PEMS-BAY result |
| [STGM](https://github.com/Mouradost/STGM) | Expert Systems with Applications 2023 | METR-LA | 2.569 / 2.857 / 3.229 | The public metric counts missing readings as zero error, which lowers METR-LA by about 12% (V19: 2.371 / 2.643 / 2.972). Whether the paper's table used it is not confirmed |
| [T-Graphormer](https://arxiv.org/html/2501.13274) | arXiv 2025 (v3) | METR-LA | 2.62 / 2.90 / 3.19 | Code pools steps 1 to P and divides by all readings, so the 12.1% missing labels count as zero error. V19 under the same rule: 2.205 / 2.382 / 2.618 |
| [TESTAM+](https://arxiv.org/html/2510.07426) | IEEE ICTAI 2025 | METR-LA | - / - / 3.10 | Titled "60-minute horizon", but its TESTAM row (3.14) only fits a 12-step average. Baselines are true 60-min values |
| [TITAN](https://arxiv.org/html/2409.17440) | withdrawn from ICLR 2025 | METR-LA | 2.41 / 2.72 / 3.08 | model.py says "coming soon". test.py names separate 3-, 6- and 12-step checkpoints with validation 2.21 / 2.49 / 2.83, so the horizons look cumulative. V19 cumulative: 2.508 / 2.710 / 2.979 |
| [COOL](https://arxiv.org/html/2403.01091) | Information Fusion 2024 | PEMS-BAY | 1.13 / 1.53 / 1.84 | Values match V19 seed 42 at steps 2 and 5 (1.130 and 1.538), and its PDFormer re-run is 1.16 where others get 1.32. Inferred from numbers, not from code |
| [GAMMA-Net](https://arxiv.org/html/2604.16859) | arXiv Apr 2026 | PEMS-BAY | 1.12 / 1.34 / 1.59 | Same pattern. V19 cumulative: 1.148 / 1.357 / 1.583 |
| [GTS (first version)](https://arxiv.org/html/2101.06861) | ICLR 2021 | PEMS-BAY | 1.12 / 1.34 / 1.58 | Corrected by the authors |
| [LSTTN](https://arxiv.org/html/2403.16495) | Knowledge-Based Systems 2024 | PEMS-BAY | 1.06 / 1.26 / 1.48 | Cumulative horizons. So 1.48 is an average, equal to STEP's 1.484 |
| [NSTformer](https://arxiv.org/html/2408.09158) | arXiv 2024 | PEMS-BAY | 1.14 / 1.36 / 1.60 | The published log gives 1.368 / 1.679 / 1.941 at single steps |
| [ST-GFM](https://arxiv.org/html/2611.03512) | arXiv Nov 2026 | PEMS-BAY | 1.098 / 1.325 / 1.576 | Same. Persistence row 1.301 / 1.649 / 2.173 equals our cumulative 1.298 / 1.647 / 2.173 |
| [STEI-PCN with constraints](https://arxiv.org/html/2504.08061) | arXiv 2025, revised 2026 | PEMS-BAY | 1.14 / 1.37 / 1.62 | One model per output length T_p = 3, 6, 12, scored over all its steps. V19 cumulative: 1.148 / 1.357 / 1.583 |
| [STGAtt](https://arxiv.org/html/2508.16685) | arXiv Aug 2025 | PEMS-BAY | 1.13 / 1.38 / 1.67 | Uses January to March 2017 only, about half of the data set |
| [T-Graphormer](https://arxiv.org/html/2501.13274) | arXiv 2025 (v3) | PEMS-BAY | 1.16 / 1.38 / 1.63 | Same pooling. V19 cumulative: 1.148 / 1.357 / 1.583 |
| [TESTAM+](https://arxiv.org/html/2510.07426) | IEEE ICTAI 2025 | PEMS-BAY | - / - / 1.65 | Same mix; its TESTAM row is 1.72 where TESTAM's 60-min value is 1.85 |
| [TITAN](https://arxiv.org/html/2409.17440) | withdrawn from ICLR 2025 | PEMS-BAY | 1.12 / 1.46 / 1.69 | Checkpoints named 1.1 / 1.47 / 1.64. V19 cumulative: 1.148 / 1.357 / 1.583 |

---

## 7. Independent re-runs and public logs

This is the most important evidence, because it shows what a model gives when somebody else trains it. "Seeds" is what the source states.

### 7.1 METR-LA

| Model | Which run | MAE | RMSE | MAPE % | Average | Seeds |
|---|---|---|---|---|---|---|
| [D2STGNN](https://raw.githubusercontent.com/zezhishao/BasicTS/abdd2056a37cc86abb01872115f2da3d74e38306/results/results.png) | re-run 2023. BasicTS; same first author as D2STGNN, so not independent | 2.55 / 2.90 / 3.34 | 4.89 / 5.91 / 7.03 | 6.50 / 7.90 / 9.65 | 2.86 | not stated |
| [D2STGNN](https://arxiv.org/html/2308.15464) | re-run 2023. Independent team (Argonne / UPenn), authors' code and settings, 80 epochs | 2.555 / 2.903 / 3.350 | 4.893 / 5.901 / 7.080 | 6.485 / 7.870 / 9.757 | - | not stated |
| [D2STGNN](https://arxiv.org/html/2510.16053) | re-run 2025. FUSE-Traffic authors, BasicTS | 2.57 / 2.99 / 3.42 | 4.96 / 6.02 / 7.31 | 7.12 / 9.44 / 9.99 | - | not stated |
| [D2STGNN](https://arxiv.org/html/2307.01482) | re-run 2024. Weaker re-run by the NexuSQN authors; shows the recipe matters | 2.74 / 3.08 / 3.47 | - | - | 3.05 | not stated |
| [D2STGNN](https://arxiv.org/html/2310.06119) | re-run in BasicTS+, TKDE. Average only | - | - | - | 2.88 | not stated |
| [D2STGNN](https://arxiv.org/html/2308.12899) | re-run 2023. LibCity evaluation, 12-step average only | - | - | - | 2.91 | mean of 5 runs |
| [D2STGNN](https://arxiv.org/html/2602.02563) | re-run 2026. ReLearner paper, average only | - | - | - | 3.01 | not stated |
| [STAEformer](https://arxiv.org/html/2607.13108) | re-run 2026. STKAN paper | 2.65 / 2.96 / 3.33 | 5.11 / 6.01 / 7.02 | 6.90 / 8.20 / 9.77 | 2.93 | not stated |
| [STAEformer](https://github.com/iab131/City-Scale-AI) | re-run May 2026. Student team's repository, not reviewed | 2.652 ± 0.007 / 2.963 ± 0.005 / 3.343 ± 0.004 | - | - | 2.933 | mean of 4 seeds (average: one seed) |
| [STAEformer](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.65 / 2.96 / 3.35 | 5.10 / 6.00 / 7.04 | 6.92 / 8.18 / 9.78 | 2.93 | not stated |
| [STAEformer](https://arxiv.org/html/2610.25140) | re-run 2026. One shared data pipeline and metric | 2.72 ± 0.05 / 3.03 ± 0.07 / 3.38 ± 0.06 | 5.26 / 6.19 / 7.12 | 7.16 / 8.47 / 9.92 | 2.99 ± 0.05 | mean of 3 seeds |
| [STAEformer](https://arxiv.org/html/2610.21414) | re-run 2026. SHR paper, MAE only | 2.722 ± 0.028 / 3.056 ± 0.032 / 3.451 ± 0.003 | - | - | 3.021 ± 0.020 | mean of at least 3 seeds |
| [STAEformer](https://arxiv.org/html/2409.16586) | re-run in AutoSTF, KDD 2025. Its PEMS-BAY row is copied from STAEformer's paper | 2.74 / 3.07 / 3.46 | 5.33 / 6.28 / 7.28 | 7.11 / 8.42 / 9.97 | - | not stated |
| [STAEformer](https://arxiv.org/html/2611.09015) | re-run in SIMBAD, NeurIPS 2026. Batch size 64 for all models | 2.76 / 3.09 / 3.48 | 5.41 / 6.39 / 7.05 | 7.23 / 8.57 / 10.14 | - | not stated |
| [STAEformer](https://arxiv.org/html/2511.08888) | re-run 2025. Trained with the Weaver authors' own recipe (at most 50 epochs), not STAEformer's | 2.85 / 3.21 / 3.58 | 5.58 / 6.62 / 7.55 | 7.60 / 9.08 / 10.55 | 3.16 | mean of 10 seeds (95% CI 0.02 to 0.03) |
| [STAEformer](https://arxiv.org/html/2406.16992) | re-run in DCST, IJCAI 2024. Average only | - | - | - | 2.94 | not stated |
| [STAEformer](https://arxiv.org/html/2611.21562) | re-run in a shift study, IEEE BigData 2026. Standard test split, average only | - | - | - | 2.94 | not stated |
| [STAEformer](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. AgentCity on LibCity: first of 22 models | - | - | - | 2.962 | not stated |
| [STAEformer](https://arxiv.org/html/2612.17974) | re-run 2026. Used as the base of a diffusion model, average only | - | - | - | 2.963 | single run |
| [STAEformer](https://arxiv.org/html/2602.02563) | re-run 2026. ReLearner paper, average only | - | - | - | 3.02 | not stated |
| [STAEformer](https://arxiv.org/html/2604.16084) | re-run in Transportation Research Part C 2026. Own recipe: 20 epochs, batch 8 | - | - | - | 3.04 | not stated |
| [HimNet](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.61 / 2.96 / 3.38 | 5.04 / 6.09 / 7.26 | 6.71 / 8.15 / 9.97 | 2.93 | not stated |
| [HimNet](https://arxiv.org/html/2609.36119) | re-run in AdaST, NeurIPS 2026. All models in that table score 3.13 to 3.15, so the pipeline looks weak | - | - | - | 3.131 | single run |
| [TESTAM](https://github.com/HyunWookL/TESTAM/issues/5) | user re-run 2024. Official code with 5 warm-up epochs | 2.650 / 2.986 / 3.393 | 5.14 / 6.11 / 7.18 | 6.80 / 8.15 / 9.83 | 2.957 | single run |
| [TESTAM](https://arxiv.org/html/2610.25140) | re-run 2026 | 2.69 ± 0.05 / 3.03 ± 0.06 / 3.43 ± 0.05 | 5.25 / 6.22 / 7.24 | 6.97 / 8.33 / 9.90 | 2.99 ± 0.05 | mean of 3 seeds |
| [MegaCRN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.62 / 3.01 / 3.48 | 5.04 / 6.13 / 7.31 | 6.68 / 8.18 / 9.98 | 2.98 | not stated |
| [MegaCRN](https://arxiv.org/html/2405.10800) | re-run in HimNet, KDD 2024. Pooled metric | 2.65 / 3.04 / 3.51 | 5.08 / 6.18 / 7.39 | 6.73 / 8.22 / 10.01 | - | not stated |
| [MegaCRN](https://github.com/deepkashiwa20/MegaCRN/issues/9) | user re-run 2025. User of the official code reports failure to reach the paper's numbers | 2.643 / 3.034 / 3.522 | 5.05 / 6.15 / 7.38 | 6.68 / 8.04 / 9.65 | 3.002 | single run |
| [STEP](https://github.com/GestaltCogTeam/STEP/tree/github/training_logs) | official log 2022. Epoch 71 of 100, chosen on validation (validation MAE 2.6856) | 2.608 / 2.968 / 3.372 | 4.98 / 5.98 / 6.96 | 6.64 / 8.08 / 9.87 | 2.925 | single run, seed 0 |
| [STEP](https://arxiv.org/html/2310.06119) | re-run in BasicTS+, TKDE. Average only | - | - | - | 2.93 | not stated |
| [STD-MAE](https://arxiv.org/html/2609.35021) | re-run in STOT 2026. Pre-training length cut to 288 steps | - / - / 3.42 | - / - / 7.08 | - / - / 9.62 | - | not stated |
| [STD-MAE](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. Automated migration to LibCity; pre-training may be reduced | - | - | - | 3.096 | not stated |
| [LSTTN](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. AgentCity compares its 12-step average with the paper's 2.96, which confirms that 2.96 is an average | - | - | - | 3.08 | not stated |
| [DGCRN](https://arxiv.org/html/2307.00495) | re-run 2023. STG4Traffic benchmark | 2.63 / 2.99 / 3.48 | 5.01 / 6.01 / 7.18 | 6.78 / 8.09 / 9.90 | - | not stated |
| [DGCRN](https://arxiv.org/html/2307.01482) | re-run 2024. NexuSQN authors | 2.73 / 3.10 / 3.54 | - | - | 3.07 | not stated |
| [Graph WaveNet](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.68 / 3.06 / 3.50 | 5.13 / 6.15 / 7.23 | 6.90 / 8.34 / 9.98 | 3.02 | not stated |
| [Graph WaveNet](https://arxiv.org/html/2511.08888) | re-run 2025. Weaver authors' pipeline, 50 epochs | 2.73 / 3.13 / 3.61 | 5.19 / 6.22 / 7.34 | 7.04 / 8.61 / 10.50 | 3.09 | mean of 10 seeds (95% CI 0.01 to 0.04) |
| [MTGNN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.67 / 3.04 / 3.49 | 5.16 / 6.19 / 7.30 | 6.78 / 8.14 / 9.83 | 3.01 | not stated |
| [DCRNN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.72 / 3.12 / 3.59 | 5.31 / 6.43 / 7.61 | 7.02 / 8.55 / 10.44 | 3.08 | not stated |
| [GMAN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, AAAI 2020 model, re-run 2025 | 2.84 / 3.11 / 3.46 | 5.66 / 6.42 / 7.28 | 7.84 / 8.94 / 10.40 | 3.10 | not stated |
| [STID](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.81 / 3.17 / 3.55 | 5.55 / 6.60 / 7.55 | 7.74 / 9.34 / 10.94 | 3.11 | not stated |
| [GTS](https://arxiv.org/html/2405.10800) | re-run in HimNet, KDD 2024. Pooled metric | 2.75 / 3.14 / 3.59 | 5.27 / 6.33 / 7.44 | 7.12 / 8.62 / 10.25 | - | not stated |
| [GTS](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 2.77 / 3.20 / 3.68 | 5.32 / 6.40 / 7.52 | 7.22 / 8.91 / 10.85 | 3.16 | not stated |
| [LHMformer](https://arxiv.org/html/2611.09015) | CIKM 2025 model, re-run in SIMBAD. Weaker than its own table (see the CIKM 2025 row) | 2.66 / 2.97 / 3.34 | 5.16 / 6.06 / 7.05 | 6.86 / 8.11 / 9.63 | - | not stated |
| [NSTformer](https://github.com/XinyuNing/STformer-and-NSTformer) | official log 2024. True single-step errors from the authors' log, best validation epoch | 2.808 / 3.154 / 3.494 | 5.51 / 6.52 / 7.39 | 7.59 / 9.09 / 10.57 | 3.095 | single run |
| [PDFormer](https://arxiv.org/html/2610.25140) | AAAI 2023 model, re-run 2026. PDFormer's own paper does not test these two data sets | 2.78 / 3.14 / 3.52 | 5.39 / 6.36 / 7.32 | 7.35 / 8.82 / 10.40 | 3.09 ± 0.04 | mean of 3 seeds |
| [PatchSTG](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2025 model, KDD 2026 benchmark. AgentCity on LibCity, average only | - | - | - | 3.127 | not stated |
| [STDN](https://arxiv.org/html/2610.21414) | AAAI 2025 model, re-run 2026 | 2.767 / 3.095 / 3.457 | - | - | 3.050 ± 0.007 | mean of at least 3 seeds |
| [STDN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, AAAI 2025 model, re-run 2025 | 2.83 / 3.21 / 3.57 | 5.84 / 6.92 / 7.80 | 7.78 / 9.40 / 10.98 | 3.15 | not stated |
| [STWave](https://arxiv.org/html/2607.13108) | ICDE 2023 model, re-run 2026 | 2.83 / 3.22 / 3.58 | 5.63 / 6.71 / 7.60 | 7.72 / 9.49 / 11.03 | 3.15 | not stated |
| [24 mixed models + test-time calibration](https://github.com/iab131/City-Scale-AI) | re-run May 2026. Lowest documented 60 min value on METR-LA with a valid metric | 2.604 / 2.904 / 3.260 | - | - | 2.874 | ensemble of 24 models |
| [4 STAEformer seeds + test-time calibration](https://github.com/iab131/City-Scale-AI) | re-run May 2026. The calibration keeps learning from test labels that have already passed | 2.611 / 2.918 / 3.283 | 4.97 / 5.83 / 6.81 | 6.78 / 8.06 / 9.61 | 2.888 | ensemble of 4 seeds |
| [4 STAEformer seeds averaged](https://github.com/iab131/City-Scale-AI) | re-run May 2026. An ensemble, not a single model | 2.620 / 2.922 / 3.292 | - | - | 2.895 | ensemble of 4 seeds |

### 7.2 PEMS-BAY

| Model | Which run | MAE | RMSE | MAPE % | Average | Seeds |
|---|---|---|---|---|---|---|
| [D2STGNN](https://raw.githubusercontent.com/zezhishao/BasicTS/abdd2056a37cc86abb01872115f2da3d74e38306/results/results.png) | re-run 2023. BasicTS; same first author as D2STGNN, so not independent | 1.26 / 1.57 / 1.85 | 2.70 / 3.63 / 4.32 | 2.62 / 3.53 / 4.32 | 1.51 | not stated |
| [D2STGNN](https://arxiv.org/html/2308.15464) | re-run 2023. Independent team (Argonne / UPenn), authors' code and settings, 80 epochs | 1.253 / 1.566 / 1.881 | 2.631 / 3.578 / 4.354 | 2.621 / 3.539 / 4.361 | - | not stated |
| [D2STGNN](https://arxiv.org/html/2307.01482) | re-run 2024. Weaker re-run by the NexuSQN authors | 1.30 / 1.60 / 1.89 | - | - | 1.55 | not stated |
| [D2STGNN](https://arxiv.org/html/2510.16053) | re-run 2025. FUSE-Traffic authors, BasicTS | 1.34 / 1.69 / 2.00 | 2.80 / 3.84 / 4.54 | 3.94 / 4.87 / 5.24 | - | not stated |
| [D2STGNN](https://arxiv.org/html/2310.06119) | re-run in BasicTS+, TKDE. Average only | - | - | - | 1.52 | not stated |
| [D2STGNN](https://arxiv.org/html/2308.12899) | re-run 2023. LibCity evaluation, 12-step average only | - | - | - | 1.56 | mean of 5 runs |
| [D2STGNN](https://arxiv.org/html/2610.24516) | re-run 2026. M2Net paper, average only | - | - | - | 1.62 | not stated |
| [STAEformer](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.30 / 1.60 / 1.85 | 2.78 / 3.66 / 4.31 | 2.73 / 3.57 / 4.33 | 1.53 | not stated |
| [STAEformer](https://arxiv.org/html/2607.13108) | re-run 2026. STKAN paper | 1.30 / 1.61 / 1.87 | 2.77 / 3.68 / 4.34 | 2.74 / 3.63 / 4.41 | 1.54 | not stated |
| [STAEformer](https://arxiv.org/html/2610.21414) | re-run 2026. SHR paper, MAE only | 1.310 ± 0.007 / 1.615 ± 0.013 / 1.881 ± 0.005 | - | - | 1.552 ± 0.008 | mean of at least 3 seeds |
| [STAEformer](https://arxiv.org/html/2610.25140) | re-run 2026. One shared data pipeline and metric | 1.33 ± 0.01 / 1.64 ± 0.02 / 1.91 ± 0.02 | 2.81 / 3.70 / 4.35 | 2.83 / 3.73 / 4.51 | 1.57 ± 0.02 | mean of 3 seeds |
| [STAEformer](https://arxiv.org/html/2511.08888) | re-run 2025. Trained with the Weaver authors' own recipe (at most 50 epochs), not STAEformer's | 1.36 / 1.68 / 1.95 | 2.92 / 3.90 / 4.56 | 2.99 / 3.93 / 4.73 | 1.61 | mean of 9 seeds (95% CI 0.01 to 0.02) |
| [STAEformer](https://arxiv.org/html/2611.09015) | re-run in SIMBAD, NeurIPS 2026. Batch size 64 for all models | 1.36 / 1.67 / 1.96 | 2.90 / 3.86 / 4.56 | 2.90 / 3.82 / 4.69 | - | not stated |
| [STAEformer](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. AgentCity on LibCity: first of 22 models | - | - | - | 1.532 | not stated |
| [STAEformer](https://arxiv.org/html/2611.21562) | re-run in a shift study, IEEE BigData 2026. Standard test split, average only | - | - | - | 1.54 | not stated |
| [STAEformer](https://arxiv.org/html/2406.16992) | re-run in DCST, IJCAI 2024. Average only | - | - | - | 1.56 | not stated |
| [STAEformer](https://arxiv.org/html/2604.16084) | re-run in Transportation Research Part C 2026. Own recipe: 20 epochs, batch 8 | - | - | - | 1.56 | not stated |
| [STAEformer](https://arxiv.org/html/2610.24516) | re-run 2026. M2Net paper, average only | - | - | - | 1.65 | not stated |
| [HimNet](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.27 / 1.58 / 1.86 | 2.69 / 3.63 / 4.37 | 2.67 / 3.58 / 4.42 | 1.52 | not stated |
| [TESTAM](https://arxiv.org/html/2610.25140) | re-run 2026 | 1.30 ± 0.00 / 1.60 ± 0.01 / 1.85 ± 0.01 | 2.79 / 3.70 / 4.34 | 2.75 / 3.62 / 4.35 | 1.53 ± 0.01 | mean of 3 seeds |
| [TESTAM](https://github.com/HyunWookL/TESTAM/issues/5) | user re-run 2024. Official code with 5 warm-up epochs | 1.385 / 1.687 / 1.952 | - | - | - | single run |
| [MegaCRN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.28 / 1.60 / 1.89 | 2.71 / 3.68 / 4.45 | 2.67 / 3.59 / 4.48 | 1.54 | not stated |
| [MegaCRN](https://arxiv.org/html/2405.10800) | re-run in HimNet, KDD 2024. Pooled metric | 1.28 / 1.60 / 1.90 | 2.71 / 3.69 / 4.49 | 2.67 / 3.60 / 4.53 | - | not stated |
| [STEP](https://github.com/GestaltCogTeam/STEP/tree/github/training_logs) | official log 2022. Epoch 98 of 100, chosen on validation (validation MAE 1.5194) | 1.262 / 1.548 / 1.781 | 2.69 / 3.54 / 4.16 | 2.61 / 3.45 / 4.21 | 1.484 | single run, seed 0 |
| [STEP](https://arxiv.org/html/2310.06119) | re-run in BasicTS+, TKDE. Average only | - | - | - | 1.48 | not stated |
| [STD-MAE](https://arxiv.org/html/2609.35021) | re-run in STOT 2026. Pre-training length cut to 288 steps | - / - / 1.79 | - / - / 4.21 | - / - / 4.17 | - | not stated |
| [STD-MAE](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. Automated migration to LibCity; pre-training may be reduced | - | - | - | 1.579 | not stated |
| [AutoSTF](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2026 benchmark. On METR-LA the same benchmark got 3.977, which looks like a failed run | - | - | - | 1.544 | not stated |
| [DGCRN](https://arxiv.org/html/2307.00495) | re-run 2023. STG4Traffic benchmark | 1.29 / 1.62 / 1.92 | 2.70 / 3.65 / 4.42 | 2.66 / 3.53 / 4.40 | - | not stated |
| [DGCRN](https://arxiv.org/html/2307.01482) | re-run 2024. NexuSQN authors | 1.33 / 1.65 / 1.95 | - | - | 1.59 | not stated |
| [Graph WaveNet](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.30 / 1.64 / 1.96 | 2.74 / 3.72 / 4.53 | 2.71 / 3.67 / 4.61 | 1.58 | not stated |
| [Graph WaveNet](https://arxiv.org/html/2511.08888) | re-run 2025. Weaver authors' pipeline, 50 epochs | 1.30 / 1.63 / 1.96 | 2.73 / 3.67 / 4.45 | 2.69 / 3.63 / 4.59 | 1.58 | mean of 10 seeds (95% CI 0.00 to 0.01) |
| [MTGNN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.32 / 1.64 / 1.94 | 2.79 / 3.73 / 4.47 | 2.76 / 3.67 / 4.51 | 1.58 | not stated |
| [DCRNN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.32 / 1.65 / 1.96 | 2.78 / 3.77 / 4.60 | 2.74 / 3.72 / 4.68 | 1.59 | not stated |
| [GMAN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, AAAI 2020 model, re-run 2025 | 1.35 / 1.63 / 1.87 | 2.91 / 3.72 / 4.27 | 2.88 / 3.69 / 4.39 | 1.58 | not stated |
| [STID](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.31 / 1.63 / 1.91 | 2.78 / 3.72 / 4.41 | 2.75 / 3.66 / 4.44 | 1.56 | not stated |
| [GTS](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, re-run 2025 | 1.35 / 1.70 / 2.03 | 2.86 / 3.82 / 4.56 | 2.82 / 3.83 / 4.81 | 1.64 | not stated |
| [GTS](https://arxiv.org/html/2405.10800) | re-run in HimNet, KDD 2024. Pooled metric | 1.37 / 1.72 / 2.06 | 2.92 / 3.86 / 4.60 | 2.85 / 3.88 / 4.88 | - | not stated |
| [LHMformer](https://arxiv.org/html/2611.09015) | CIKM 2025 model, re-run in SIMBAD. Weaker than its own table (see the CIKM 2025 row) | 1.34 / 1.66 / 1.93 | 2.83 / 3.79 / 4.44 | 2.85 / 3.79 / 4.57 | - | not stated |
| [NSTformer](https://github.com/XinyuNing/STformer-and-NSTformer) | official log 2024. True single-step errors from the authors' log, best validation epoch | 1.368 / 1.679 / 1.941 | 2.89 / 3.77 / 4.39 | 2.91 / 3.81 / 4.57 | - | single run |
| [PDFormer](https://arxiv.org/html/2610.25140) | AAAI 2023 model, re-run 2026. PDFormer's own paper does not test these two data sets | 1.33 / 1.65 / 1.91 | 2.81 / 3.75 / 4.41 | 2.83 / 3.73 / 4.48 | 1.58 ± 0.01 | mean of 3 seeds |
| [PatchSTG](https://bigscity.ai/downloads/papers/paper-db-251a147562e0.pdf) | KDD 2025 model, KDD 2026 benchmark. AgentCity on LibCity, average only | - | - | - | 1.589 | not stated |
| [STDN](https://arxiv.org/html/2610.21414) | AAAI 2025 model, re-run 2026 | 1.335 / 1.649 / 1.914 | - | - | 1.584 ± 0.005 | mean of at least 3 seeds |
| [STDN](https://github.com/XDZhelheim/Torch-MTS) | Torch-MTS, AAAI 2025 model, re-run 2025 | 1.36 / 1.69 / 1.95 | 2.96 / 3.94 / 4.58 | 2.91 / 3.81 / 4.54 | 1.62 | not stated |
| [STWave](https://arxiv.org/html/2607.13108) | ICDE 2023 model, re-run 2026 | 1.32 / 1.63 / 1.89 | 2.80 / 3.71 / 4.35 | 2.76 / 3.66 / 4.44 | 1.56 | not stated |

How much to trust each source:

- **Torch-MTS** is run by a co-author of STAEformer and HimNet. It is one pipeline with full logs. I checked my values against its `logs/results.csv`.
- **Argonne / UPenn loss study** is independent. It used D2STGNN's own code and settings.
- **City-Scale-AI** is a student project, not reviewed. I read its metric code. It is masked and pooled over 6,832 windows (ours: 6,850).
- **SAGT** is careful and uses three seeds, but one learning-rate schedule for all models. Some come out badly: MegaCRN 4.19 ± 0.24 and DCRNN 3.59 ± 0.39 on METR-LA. So its TESTAM value alone would not be enough. A user who ran the official code got almost the same.
- **M2Net, Weaver and SIMBAD** have weak re-runs across the board. They show how much is lost with another recipe.

---

## 8. Candidates that follow from this comparison

### L-C1. D2STGNN as a second model, averaged with V19

- **What.** Port the official model (Apache-2.0 copy in BasicTS). Train it in our own pipeline. Average its forecast with V19's. Choose one weight per horizon on validation data.
- **Settings from the official code.** Batch 32, width 32, sensor and time codes of 10, dropout 0.1, Adam with learning rate 0.002 and weight decay 1e-5, gradient clipping at 5. The learning rate halves after epochs 1, 30, 38, 46, 54, 62, 70 and 80. The horizon grows by one step every 6 epochs. 80 epochs. On PEMS-BAY: codes of 12, 30 warm-up epochs, then one step every 3 epochs.
- **Why.** It is the only model with an independently confirmed lead at 15 minutes. It is built differently, so its errors should differ from V19's. That last point is an assumption.
- **Evidence for averaging.** GC-MoE averages three different frozen models: 0.057 better than the best of them on METR-LA (3.046 against 3.103) and 0.040 on PEMS-BAY (1.590 against 1.630). Our own three-seed ensembles gain 0.042 and 0.038. Four STAEformer seeds elsewhere gain 0.038 (2.933 to 2.895).
- **Evidence against a large gain.** The student project went from 4 seeds to 24 mixed models and gained only 0.02 more (2.895 to 2.874). Its extra models were weaker than STAEformer. D2STGNN is stronger at 15 and 30 minutes, which is the reason to expect more here. A single D2STGNN (average 2.86 to 2.91) is already as good as that 24-model ensemble.
- **Expected on METR-LA.** 0.05 to 0.13 better on average than one V19 run. 0.01 to 0.09 better than the V19 ensemble. Most of it at 15 minutes. The low end applies if we end up like the weaker re-runs (average 3.00 to 3.05).
- **Expected on PEMS-BAY.** 0 to 0.02 better than the lag ensemble. So METR-LA comes first.
- **Cost.** On an RTX 3090 one epoch takes 152 s on METR-LA and 374 s on PEMS-BAY (BasicTS+ table). That is about 3.4 h and 8.3 h, or 0.6 and 1.5 USD at 0.17 to 0.20 USD per hour.
- **Note.** The architecture notes reach the same proposal on their own (A-C6).

### L-C2. Look up similar situations in the training set (PEMS-BAY only, no training)

- **What.** For each sensor and each forecast, find the 50 most similar training windows of the same sensor. Similar means: close last 12 readings, close time of day, same kind of day (workday or weekend). Average what followed. Then mix: `y = (1 - w) * V19 + w * lookup`, with one weight per horizon, fitted on validation data.
- **Why.** The lowest reviewed PEMS-BAY values come from this idea. kNN-MTS prints 1.23 / 1.52 / 1.74. STEP has 1.26 / 1.55 / 1.79 in the same table. On PEMS04 (flow data) the lookup lowers the error of a trained Graph WaveNet by 3.0 / 3.5 / 5.1%.
- **Measured on V19.** I ran it on the CPU. The weights (0.10 / 0.12 / 0.15) were fitted on validation with the plain seed 42. I then applied them unchanged to the stored test forecasts, every fourth window.

| PEMS-BAY, average test MAE | Before | After | Change |
|---|---|---|---|
| Plain, seeds 42 / 43 / 44 | 1.549 / 1.598 / 1.594 | 1.541 / 1.581 / 1.579 | -0.008 / -0.018 / -0.016 |
| Plain, three seeds averaged | 1.542 | 1.538 | -0.004 |
| With lags, seeds 42 / 43 / 44 | 1.534 / 1.524 / 1.514 | 1.522 / 1.515 / 1.509 | -0.012 / -0.009 / -0.006 |
| With lags, three seeds averaged | 1.501 | 1.498 | -0.003 |

- **METR-LA: no gain.** On validation the average gets worse by 0.003 to 0.007.
- **A second test, on validation.** I corrected V19 with its own training errors in similar situations. The weak PEMS-BAY seed 43 improves by 0.041 (0.060 at 15 minutes). The good seed 42 and METR-LA improve by 0.001. So the weak seeds make errors that can be learned away. That fits the training problem in L-C3.
- **Room for more.** My lookup compares raw readings. kNN-MTS compares the inner state of the model. That may find better matches. I did not measure it.
- **Expected.** 0.003 on the lag ensemble, 0.005 to 0.012 on a single lag model. Nothing on METR-LA. Small, but free.
- **Cost.** No GPU time. A few minutes on a CPU.

### L-C3. Recover the training loss against other STAEformer runs

- **What.** Two changes, tested one at a time with three seeds. (1) METR-LA: compute the scaler from observed readings only. Mean and deviation become about 58.6 and 12.8 instead of 54.4 and 19.5. (2) PEMS-BAY: clip the gradient norm at 5. Start four or five seeds and continue the best one by validation.
- **Evidence, METR-LA.** The four-seed project uses the same model, learning rate, drops, weight decay, batch size and bf16 as V19. It gets 2.652 ± 0.007 / 2.963 ± 0.005 / 3.343 ± 0.004. The implementation-gap notes (file 02) compared the settings. What is left are the scaler, `torch.compile` and small loader details. They name the scaler as the first suspect (I-C1). It is not proven.
- **Evidence, PEMS-BAY.** The spread between seeds at 15 minutes is 0.007 (SHR) and 0.01 (SAGT, clipping at 5). Ours is 0.039. In the student project three STAEformer seeds have validation errors of 1.569 / 1.566 / 1.567. Ours have 1.530 / 1.599 / 1.596.
- **Expected.** 0 to 0.045 on METR-LA. 0 to 0.03 on PEMS-BAY, most of it at 15 minutes.
- **Why it matters even with L-C1.** The gain should carry over into every ensemble. The outside four-seed ensemble has an average of 2.895, V19's three-seed ensemble 2.937.
- **Cost.** None per run. Three seeds for each change.

### Looked at, but not proposed: teaching the near steps first (horizon curriculum)

Most 15-minute leaders do it, so it was an obvious idea. The evidence is thin. D2STGNN without it has 2.62 / 2.96 / 3.38 instead of 2.56 / 2.90 / 3.35. But DGCRN has 2.63 / 3.00 / 3.47 instead of 2.62 / 2.99 / 3.44, and MTGNN gains 0.011 on validation, as much as its noise. STAEformer and MLCAFormer lead at 60 minutes without it. I expect 0 to 0.03 on METR-LA, which three seeds cannot show.

If somebody tests it, there is a trap. STAEformer's code has the option, switched off. It adds a step every 2,500 batches. At our batch size step 12 would arrive after 18 epochs on METR-LA and 12 on PEMS-BAY. That collides with our learning-rate drops at epochs 20 and 10.

**Good practice, no GPU needed.** Print three extra rows next to V19's results: "repeat the last value", the cumulative values, and the empty-batch value. Then readers can compare V19 with any paper on that paper's ruler.

---

## 9. What contradicts what

- **STAEformer on METR-LA.** Averages from 2.93 to 3.16 between teams. The authors' own pipeline and the four-seed project use the original recipe and get 2.93. SAGT (2.99), a Transportation Research paper (3.04) and Weaver (3.16) changed the schedule, the batch size or the number of epochs. For the others the recipe is not stated.
- **D2STGNN on METR-LA.** Averages of 2.86, 2.88 and 2.91 in three sources, but 3.01 and 3.05 in two others.
- **TESTAM.** Some reports quote 3.14 at 60 minutes on METR-LA. TESTAM's paper says 3.36. The 3.14 comes from the TESTAM+ table, where it only fits a 12-step average.
- **STGormer.** The student report says that its paper claims 3.10 at 60 minutes on METR-LA. The arXiv text does not mention METR-LA at all. The student re-run gave 3.58.
- **STDN.** 2.83 / 3.21 / 3.57 in Torch-MTS and 2.77 / 3.10 / 3.46 in SHR, but 2.67 / 3.00 / 3.33 in the ST-Sheaf paper, which uses the empty-batch rule.
- **LHMformer.** Its own table has 2.62 / 2.95 / 3.31 and 1.28 / 1.57 / 1.80. SIMBAD's re-run has 2.66 / 2.97 / 3.34 and 1.34 / 1.66 / 1.93.
- **RGDAN.** Quoted with 3.26 at 60 minutes in one paper and 3.36 in another. Its authors lost the original code and say that the new code may not match.
- **LESTformer.** The README prints 2.76 at 15 minutes on METR-LA. Its log says 2.64.
- **HIEST.** All its METR-LA re-runs are 1 to 8% lower than elsewhere. I first suspected the empty-batch rule. Its public code pools correctly, so I was wrong. The cause is unknown.
- **V19 and STAEformer.** I first concluded that V19 equals a normal re-run. After finding the four-seed project and three more re-runs at 2.94, I changed that. V19 is close to the middle of all re-runs, but about 0.045 behind the five best.

---

## 10. What I searched and read

**Searches**

- Semantic Scholar: 1,367 papers that cite the main models. arXiv: 1,062 traffic papers from the listing. OpenAlex: the 200 most relevant. OpenReview: submissions with these data sets.
- From these I downloaded 202 arXiv papers that mention METR-LA or PEMS-BAY and extracted their tables with a script. A second script then listed every row at frontier level and every re-run of the key models. That second pass found ST-Hyper, ST-Sheaf, SAGDFN and several more re-runs.
- A last check looked for papers whose main table my script had missed. I went through 50 papers again. Three had been missed: kNN-MTS, LMHR and ST-MLP. The long-history notes (file 03) had pointed me to LMHR and LHMformer.
- A script compared my rows with the source text. Of 211 rows, 154 match automatically. The other 57 come from images, logs, PDFs, web pages or tables that the script cannot read. Of these I checked the 20 Torch-MTS rows against its CSV file. The rest I read by eye.

**Code read, not run**

| Repository | What I looked at |
|---|---|
| [STAEformer](https://github.com/XDZhelheim/STAEformer), [Torch-MTS](https://github.com/XDZhelheim/Torch-MTS), [HimNet](https://github.com/XDZhelheim/HimNet) | metric, curriculum option, result logs |
| [D2STGNN](https://github.com/zezhishao/D2STGNN), [STEP](https://github.com/GestaltCogTeam/STEP), [BasicTS](https://github.com/GestaltCogTeam/BasicTS) | metric, settings, training logs |
| [MegaCRN](https://github.com/deepkashiwa20/MegaCRN), [GTS](https://github.com/chaoshangcs/GTS), [SAGDFN](https://github.com/JIANGYUE61610306/SAGDFN) | empty-batch rule |
| [ST-Sheaf](https://anonymous.4open.science/r/ST-SheafGNN-6523/), [ST-Hyper](https://anonymous.4open.science/r/ST-Hyper-83E7) | empty-batch rule. The second link holds only a README. Both pages need a browser. I read them through the site's file interface |
| [T-Graphormer](https://github.com/rdh1115/T-Graphormer), [TITAN](https://github.com/sqlcow/TITAN), [NSTformer](https://github.com/XinyuNing/STformer-and-NSTformer), LSTTN, [GAMMA-Net](https://github.com/hdy6438/GAMMA-Net), [STGM](https://github.com/Mouradost/STGM) | horizon definition, masking, logs |
| [TESTAM](https://github.com/HyunWookL/TESTAM), ST-SSDL, MLCAFormer, AutoSTF, [STD-MAE](https://github.com/Jimmy-7664/STD-MAE) | metric, issues, missing logs |
| [City-Scale-AI](https://github.com/iab131/City-Scale-AI) | metric, windows, scaler, reports |
| [kNN-MTS](https://github.com/hlhang9527/KNN-MTS), [LHMformer](https://github.com/viciousness-light/LHMformer) | metric and content of the store, result tables (images) |
| [HIEST](https://github.com/VAN-QIAN/CIKM23-HIEST), [FUSE-Traffic](https://github.com/GeoAICenter/FUSE-Traffic_Sigspatial2025), [LESTformer](https://github.com/xiao-t-sys/LESTformer), RGDAN, AgentCity | evaluation, README notes, logs |

**Leads that do not report these data sets in their own paper:** STGormer, PM-DMNet, ST-ReP, Extralonger, STPFormer, STDN, SCNN, PatchSTG, TimeFilter, STMAE, HyperD, RAST. PDFormer tests other data sets as well. For STDN, PDFormer, STWave and PatchSTG I list re-runs by others.

**Time-series foundation models.** Chronos-2 without training gets 3.31 / 3.95 / 4.72 on METR-LA. That is far behind every trained model.

---

## 11. What I could not check

- **No model was trained or re-run by me.** Everything rests on papers, logs and code.
- **ST-Hyper's metric.** No code. My reading rests on the pattern of its numbers.
- **The cause of the 0.045 mph training loss.** Only training runs can settle it.
- **Most papers do not say how many seeds are behind a number.** The JSON says "not stated" for those.
- **Pages that block automated reading:** AAAI proceedings (STPGNN, Trafformer), ACM pages (MSSTAN), OpenReview forum pages.
- **Paid articles:** RGDAN, AdpSTGCN, TASSGN and several 2025 and 2026 journal papers. Their rows are quotes from later papers and are marked so. LHMformer's article is also paid, but its tables are in its repository.
- **How kNN-MTS chose its mixing weight.** The paper uses a weight that depends on distance. The public code uses a fixed one. I do not know on which data it was chosen.
- **Claims in a 2024 review (arXiv 2410.22377) that I did not open:** MCFGNN 2.31, PAHNN 2.51, AMGCN 2.52, SLCNN 2.53, AutoSTS 2.57 and DualGraph 2.62 at 15 minutes on METR-LA.
- **BiST and SSTBAN** were not opened. AgentCity's live leaderboard loads its data with a script that I could not read.
- **Code not inspected:** TAEGCN, STEI-PCN, COOL, PH-FC-Att, Strada-LLM, STKAN, SHR, LMHR. DSTCGCN's repository is gone.
- **V19 and D2STGNN together.** I have no D2STGNN forecasts, so the gain from averaging the two is an estimate.
- **STGM.** The metric code counts missing readings as zero error. I could not confirm that its table used it.

---

## 12. Files

- [`leaderboard.json`](../data/leaderboard.json): all rows, with caveats and links.
- `work/leaderboard/scripts/`: `eval_quirks.py`, `megacrn_metric.py` and `batch_rule.py` (section 4), `horizon_check.py` and `nst_check.py` (4.1), `shift18.py` (2.2), `sweep_reruns.py` and `sweep_frontier.py` (second pass), `missed_tables.py` (last check), `verify_rows.py` and `check_torchmts.py` (checks of the rows), `knn_offline.py` and `knn_transfer.py` (L-C2).
- Results next to them in `work/leaderboard/`: `eval_quirks.txt`, `batch_rule.txt`, `megacrn_metric.txt`, `horizon_check.txt`, `nst_check.txt`, `verify_rows.txt`, `check_torchmts.txt`, `knn_offline_*.txt`, `knn_transfer.txt`.
- `work/leaderboard/tables/` and `scan_tables/`: the tables extracted from the papers. `code/leaderboard/`: the code that I read.
