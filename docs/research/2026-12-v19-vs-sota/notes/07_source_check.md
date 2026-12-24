# 07. Independent check of the published facts

> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: "check-sources". Date: 22 December 2026, finished shortly after midnight.
All errors are test MAE in miles per hour (mph) unless a line says otherwise. "15 / 30 / 60" are minutes ahead, each step taken alone. "Average" pools all 12 steps. A "running mean" or "cumulative" value is the mean over steps 1 to h.

## 1. Short answer

I checked 39 claims of the other agents. I opened every published source again myself. Where a claim rests on our own data, I wrote my own script and measured it again.

| Verdict | Number | Which |
|---|---|---|
| Confirmed | 35 | all others |
| Partly right | 4 | L1, A5, R4, R8 |
| Wrong | 0 | |
| Could not check | 0 | |

I also checked all 211 rows of the leaderboard, not only ten. Every MAE value matches its source. Section 5 lists the small errors around the values.

**What changes for the decisions**

1. **The wrong-gradient fault in PyTorch lasts longer than claim R8 says.** The claim ends it at version 2.13.0. The faulty line is still in 2.14.0 and 2.14.1, and Colab ships 2.14.1. The first repaired version is 2.15.0. V19 does not meet all known conditions of this fault, so it is a risk and not a finding.
2. **The dropout fault (claim R4) is not shown for our kind of training either.** The report proves it in two cases: a compiled forward pass without gradients, and activation checkpointing. V19 uses neither. An ordinary training pass was clean in the report. The safe choice is the same for both faults: version 2.15.0 or later, or no `torch.compile`.
3. **Somebody has already tried pre-training on a STAEformer for METR-LA. It made the model worse.** City-Scale-AI got 3.48 to 3.52 at 60 minutes in four variants, against 3.34 without it. File 03 says nobody has published this test. It is not peer reviewed, and each variant is one run.
4. **SpeedCast-LA now has test results.** Its STAEformer reaches 2.650 / 2.962 / 3.335, average 2.931. File 02 still says "test not run".
5. **The 0.05 mph gap to these two projects is real.** Both publish how many valid targets they scored. My own counts agree to the last target. On their windows V19 averages 2.982 and 2.980 against their 2.933 and 2.931.
6. **The two gains that need no new training hold up.** I repeated both with my own code and my own random windows (section 4.8). The extra steps at 1e-5 give -0.033 and -0.019 on METR-LA and -0.027 on PEMS-BAY, scored on about 430 test windows each. The small correction network lowers the three PEMS-BAY lag runs from 1.525 to 1.490 on the full test set. Both seem to repair the same fault. I did not test them together, so do not add the gains.
7. **D2STGNN is confirmed by one outside team, but two others missed it.** See section 6. This matters before renting a GPU for it.
8. **STEP's released encoder adds nothing measurable to V19's finished forecasts.** I repeated this test with another design (section 4.9). A model trained together with the encoder was not tested.

## 2. How I checked

- **Papers:** I downloaded the HTML and PDF of each paper again and read the tables with my own extractor. Where HTML and PDF text seemed to differ, I compared the row order.
- **Repositories:** cloned or fetched file by file, read only, never executed. From STEP I also loaded the released weights, as plain numbers. Versions are in section 9.
- **Our own data:** scripts in `work/check-sources/scripts/`. They rebuild the labels from the CSV files. The stored labels agree with the CSV within 0.028 mph (rounding of the stored format), and the missing cells are identical.
- **Traps I looked for:** wrong data set, wrong horizon, average taken for a horizon, a number quoted instead of measured, an ablation from another data set, a configuration for another data set.

## 3. Verdict per claim

### 3.1 Leaderboard (file 01)

| Id | Verdict | What the source says | Remark |
|---|---|---|---|
| L1 | **partly right** | V19 under MegaCRN's rule: 2.588 / **2.904** / 3.249. 4 of 108 test batches are empty at each horizon. GTS and SAGDFN use the same code | The claim has 2.897 at 30 minutes. MegaCRN's loader fills the last batch with copies of the last window. The claim's script did not. Conclusions do not change. That the printed 2.52 came from this code is likely, not proven |
| L2 | confirmed | 2.555 / 2.903 / 3.350 and 1.253 / 1.566 / 1.881 | All model files are byte-identical to the authors' repository. Only the start script, the loss, the training wrapper and the logging were changed. Preprint, number of runs and seed not given |
| L3 | confirmed | 2.652 ± 0.007 / 2.963 ± 0.005 / 3.343 ± 0.004. Pooled, masked, single step, 6,832 windows | The ensemble average of 2.895 comes from a second campaign with four newly trained models. The first campaign has 3.290 at 60 minutes. A fifth seed with the same settings got 3.351 at 60 minutes |
| L4 | confirmed | SHR: 2.722 / 3.056 / 3.451 (3.021) and 1.310 / 1.615 / 1.881 (1.552). SAGT: 2.99 ± 0.05 and 1.57 ± 0.02 | SHR says "at least three" runs. Its PDF text shifts the 30-minute column by two rows. A careless reader gets 3.120 |
| L5 | confirmed | NSTformer's log at its best validation epoch (22): 2.808 / 3.154 / 3.494. The paper prints the running means | ST-GFM's persistence row can be reproduced exactly (section 4.2). Its STAEformer row does not fit, so the paper contradicts itself |
| L6 | confirmed | Epoch 98, validation 1.5194, test 1.2621 / 1.5484 / 1.7809, average 1.4836 | |
| L7 | confirmed | SAGT 2.69 / 3.03 / 3.43. User 2.6497 / 2.9856 / 3.3931 | The user's run is from July 2024. The authors repaired the routing code in August 2024. I found no METR-LA re-run with the repaired code. On PEMS-BAY SAGT does reproduce TESTAM |
| L8 | confirmed | 1.23 / 1.52 / 1.74. Store built from training windows only. Test labels touch only a plotting branch | The repository has no PEMS-BAY configuration for the final model and no logs. The code mixes with a fixed weight of 0.75, the paper describes another rule. Nobody can repeat the number from the public files |

### 3.2 Implementation gap (file 02)

| Id | Verdict | What the source says | Remark |
|---|---|---|---|
| I1 | confirmed | `input_dim: 3` at lines 28 and 65. The author: "our paper's description of C=1 is not accurate" | The authors' logs show 96 parameters in the first layer. That fits 3 inputs, not 1 |
| I2 | confirmed | 2.65383 / 2.96008 / 3.34571, average 2.93405, validation 2.75380. PEMS-BAY 1.30011 / 1.59779 / 1.85461, average 1.53390 | One run per data set. These runs stopped after 10 epochs without progress, not 30 and 20 |
| I3 | confirmed | Tables IV and V as claimed. Clipping at 5, drops at 25, 45, 65 | The model file equals the official one except for comments and unused arguments. The run settings are not published, so nobody can see how many inputs it used. This pipeline gives poor results for MegaCRN (4.19) and DCRNN (3.59), so it is a weak reference |
| I4 | confirmed | bf16, speed-only projection, scaler fitted on non-zero readings | No `torch.compile`, torch 2.4.1. A missing input becomes -4.57 there and -2.79 in V19. The scaler is not proven to be the cause: the authors' own log reaches 2.934 with zeros in the scaler |
| I5 | confirmed | 1.301 / 1.649 / 2.173 | I get 1.298 / 1.647 / 2.173 as running means and 1.594 / 2.175 / 3.044 at single steps |
| I6 | confirmed | Largest difference 0.000024 mph | I wrote the official formula again myself and ran no downloaded code. The six trained V19 checkpoints agree too (0.00002 mph at most) |
| I7 | confirmed | Validation 2.736687 at epoch 21, scaler 58.584 / 12.823, gaps filled with the last reading | Test results exist since 17 December 2026 (section 6) |

### 3.3 Long history (file 03)

| Id | Verdict | What the source says | Remark |
|---|---|---|---|
| H-L1 | confirmed | Table 5 as claimed. Only PEMS04 and PEMS08 | The "before" row of STAEformer is a quote. All six values (MAE, RMSE, MAPE) equal STAEformer's own Table 3. So its gain compares two different set-ups. Graph WaveNet's row does not match that paper, so it was measured or taken from elsewhere |
| H-L2 | confirmed | 0.000 and 0.000 for the encoder, -0.004 for the lags on PEMS-BAY | My own test with another design gives +0.0004 and -0.0004 for the encoder, no better than shuffled data, and -0.003 for the lags (section 4.9). Both tests only ask what a small network can add to V19's finished forecast. They do not train a full model with the encoder |
| H-L3 | confirmed | 1.526 to 1.489 on every 5th test window | My own network on the full test set: 1.525 to 1.490 |
| H-L4 | confirmed | 2.62 / 2.95 / 3.31 and 1.28 / 1.57 / 1.80. `T_long = 288`, no pre-training | A re-run in SIMBAD gives 2.66 / 2.97 / 3.34 and only 1.34 / 1.66 / 1.93. The PEMS-BAY part is not reproduced |
| H-L5 | confirmed | Table 11 as claimed | SIMBAD is a different network, not STAEformer plus lags. Its STAEformer re-run is weaker than published. The support is indirect |
| H-L6 | confirmed | 14.0% against 7.4%. +0.138 and +0.032 | Missing lags explain a little over half of the loss. Of the total +0.056, about 0.025 comes from cells where both lags are present. Cleaner lags alone are therefore unlikely to make the lag model better than V19 on METR-LA |
| H-L7 | confirmed | 500.8, 496.6, 664.3 and 856.3 seconds. 52 and 121 GPU-hours | The hours include a validation and a test pass after every epoch. Training alone is about 41.5 and 84.5 GPU-hours (RTX 3090) |
| H-L8 | confirmed | STEP 2.93 / 1.48, Graph WaveNet 3.03 / 1.59, D2STGNN 2.88 / 1.52 | |

### 3.4 Architecture (file 04)

| Id | Verdict | What the source says | Remark |
|---|---|---|---|
| A1 | confirmed | 2.588 / 2.904 / 3.249 | Exactly my result. Leaving out the empty batches gives 2.688 / 3.016 / 3.374 |
| A2 | confirmed | As L2. 80 epochs | |
| A3 | confirmed | Tables IV and V | "One shared pipeline" is right, but learning rate and batch size follow each author |
| A4 | confirmed | Table 5: 2.56 / 2.90 / 3.35, 2.66 / 3.04 / 3.51, 2.62 / 2.96 / 3.38 | Single values without a spread |
| A5 | **partly right** | All eight numbers are right | The two "interleaved" models are recurrent networks (GRU) with message passing inside the cell. They are not alternating attention layers. In the same table Graph WaveNet, which does alternate time and space layers, is best on METR-LA (2.99 ± 0.02 with embeddings). So this is weak evidence against interleaving V19's layers |
| A6 | confirmed | 2.88 / 1.52, 152.33 and 374.32 seconds per epoch, RTX 3090 | Measured with batch size 64, halved if memory ran out. D2STGNN's own setting is 32, so its real epochs may take longer |
| A7 | confirmed | -0.028, -0.057, -0.002 | My own network, full test set: -0.029, -0.054, -0.001 |
| A8 | confirmed | As I5, for both data sets | Largest difference 0.005 |

### 3.5 Training recipe (file 05)

| Id | Verdict | What the source says | Remark |
|---|---|---|---|
| R1 | confirmed | 2.992 to 2.958, 2.962 to 2.945, 1.612 to 1.595 | Repeated with other batches and other test windows (section 4.8). The runs also used five warm-up batches at rate 0, which the claim leaves out |
| R2 | confirmed | 54 to 61%, and 50 to 52% for PEMS-BAY 42 | My windows: 55 to 62%, and 50 to 51% |
| R3 | confirmed | 2.99 ± 0.05 and 1.57 ± 0.02 | |
| R4 | **partly right** | The code path exists in 2.13.0, 2.14.0 and 2.14.1. It is off by default in 2.15.0 and 2.16.0. Colab lists 2.14.1 | Two corrections. There is a way to turn it off: `align_random_eager = True`. And the fault is shown only without gradients or with activation checkpointing |
| R5 | confirmed | Same table as A4 | |
| R6 | confirmed | 3.343 against 3.339, mixup 3.379, ensemble 3.290 against 3.343 | The averaging test also changed the loss weights, so averaging alone was never tested. Mixup had three settings, 3.37 to 3.42. All single runs |
| R7 | confirmed | Largest difference 0.010 | True for D2STGNN only. For Graph WaveNet in the same table the three losses differ by up to 0.055. Single runs |
| R8 | **partly right** | Conditions as claimed. 2.9.1 is clean, 2.10.0, 2.11.0 and 2.13.0 fail | The faulty line is also in 2.12.0, 2.14.0 and 2.14.1. The repair of 21 August 2026 first appears in 2.15.0 |

## 4. The numbers behind the verdicts

### 4.1 MegaCRN's scoring rule (L1, A1)

Source: https://github.com/deepkashiwa20/MegaCRN , `model/utils.py` lines 126 to 133, `model/traintest_MegaCRN.py` lines 50 to 99, issue 3.

The function returns 0 for a batch without a valid label, and the script averages the batch values. In issue 3 a user reports this. The owner answered on 21 November 2023 with a new script, `traintestv1_MegaCRN.py`. That one pools all windows first.

V19, mean of three seeds, METR-LA:

| Rule | 15 | 30 | 60 | Average |
|---|---|---|---|---|
| Standard, pooled | 2.698 | 3.008 | 3.382 | 2.979 |
| MegaCRN, batches of 64, last batch filled up | 2.588 | 2.904 | 3.249 | 2.864 |
| Same, last batch not filled up (claim L1) | 2.589 | 2.897 | 3.250 | |
| Empty batches left out | 2.688 | 3.016 | 3.374 | |
| Batches of 32 | 2.554 | 2.863 | 3.204 | |
| STGM's public metric (missing readings count as zero error) | 2.371 | 2.643 | 2.972 | |

A missing label is still exactly 0 after MegaCRN's scaling and unscaling, so its mask works. On PEMS-BAY the rule changes nothing (1.352 / 1.647 / 1.901).

New: MegaCRN's own ablation (Table 3) gives 2.89 as its METR-LA average. Under the same rule V19 has 2.864.

### 4.2 Running means instead of single steps (L5, I5, A8)

NSTformer (https://github.com/XinyuNing/STformer-and-NSTformer, `nstformer_metrla.out`), at the epoch with the lowest validation error:

| | 15 | 30 | 60 |
|---|---|---|---|
| Single steps in the log | 2.808 | 3.154 | 3.494 |
| Running means from the log | 2.585 | 2.821 | 3.095 |
| Printed in the paper (arXiv 2408.09158, Table 1) | 2.58 | 2.82 | 3.09 |

ST-GFM (arXiv 2611.03512, Table 8) prints the simplest forecast, "repeat the last reading":

| METR-LA | 15 | 30 | 60 |
|---|---|---|---|
| Printed | 3.557 | 4.153 | 5.145 |
| My running means, windows inside the last 20% of the data | **3.557** | **4.153** | **5.145** |
| My running means, usual 6,850 windows | 3.555 | 4.149 | 5.140 |
| My single steps, usual windows | 4.017 | 5.094 | 6.795 |

The first match is exact. That settles how this row was scored.

**A contradiction inside ST-GFM.** The table says all models use the same windows, code and mask. Its STAEformer row is 2.55 / 2.86 / 3.21 and 1.26 / 1.56 / 1.81. The running means of the STAEformer authors' own log are 2.476 / 2.671 / 2.934 and 1.095 / 1.305 / 1.534. So that row looks like single steps, about 2% to 4% too low. On METR-LA the factor equals the effect of the empty-batch rule in section 4.1, but on PEMS-BAY that rule has no effect. I found no explanation. Either way the paper cannot be compared. On the running-mean ruler ST-GFM (1.098 / 1.325 / 1.576) is no better than STAEformer on PEMS-BAY, and worse on METR-LA.

### 4.3 The two small STAEformer projects (L3, I4, I7, R6)

| | City-Scale-AI | SpeedCast-LA | V19 |
|---|---|---|---|
| Link | https://github.com/iab131/City-Scale-AI | https://github.com/MorningMartin111/SpeedCast-LA | |
| METR-LA 15 / 30 / 60 | 2.652 / 2.963 / 3.343 (4 seeds) | 2.650 / 2.962 / 3.335 (1 seed) | 2.698 / 3.008 / 3.382 (3 seeds) |
| Average | 2.933 (1 seed) | 2.931 | 2.979 |
| V19 average on their windows | 2.982 | 2.980 | |
| Valid targets, published | 14,910,564 | 14,940,228 | |
| Valid targets, my count | 14,910,564 | 14,940,228 | |
| Scaler | non-zero readings | non-zero readings | all readings |
| Missing inputs | become -4.57 | filled with the last reading | become -2.79 |
| Precision | bf16 | bf16 | bf16 |
| `torch.compile` | no | no | yes |

What this proves: both projects score the right data with the right mask. The gap is real. What it does not prove: that the scaler is the reason. At least two things differ from V19 at once, the scaler and `torch.compile`. The STAEformer authors reach 2.934 with zeros in the scaler and without compile.

### 4.4 D2STGNN (L2, A2, A4, R5, R7)

Source: https://arxiv.org/abs/2308.15464 , Table 1, and its repository. I compared file fingerprints with https://github.com/GestaltCogTeam/D2STGNN . 24 of 28 Python files are identical, including every file of the network itself. `main.py`, `trainer.py`, `losses.py` and `log.py` differ, to allow other losses. The settings differ only in the start mode, the device and a data cache. The test function pools all windows and scores single steps.

| D2STGNN, MAE | METR-LA | PEMS-BAY |
|---|---|---|
| MAE loss | 2.555 / 2.903 / 3.350 | 1.253 / 1.566 / 1.881 |
| Quantile loss | 2.557 / 2.908 / 3.355 | 1.253 / 1.565 / 1.876 |
| Huber loss | 2.559 / 2.906 / 3.360 | 1.258 / 1.572 / 1.879 |
| "MAE-focal" loss (not in the claim) | 2.595 / 2.945 / 3.395 | 1.284 / 1.604 / 1.932 |

### 4.5 STEP (L6, H-L7)

Source: `training_logs/` in https://github.com/GestaltCogTeam/STEP/tree/github .

| Log | Seconds per training epoch | Wall clock | GPUs (config) | GPU-hours |
|---|---|---|---|---|
| TSFormer METR-LA | 500.8 | 15.8 h | 1 | 15.8 |
| STEP METR-LA | 496.6 | 18.2 h | 2 | 36.4 |
| TSFormer PEMS-BAY | 664.3 | 23.5 h | 2 | 47.0 |
| STEP PEMS-BAY | 856.3 | 37.1 h | 2 | 74.2 |

STEP on METR-LA at its best validation epoch (71): 2.6079 / 2.9677 / 3.3724, average 2.9246.

### 4.6 The two PyTorch faults (R4, R8)

| Version | Wrong gradients in chained LayerNorm blocks (#193061) | Faulty 4x random path for dropout (#198333) |
|---|---|---|
| 2.9.1 | clean (tested in the issue) | not present |
| 2.10.0, 2.11.0 | fails (tested) | not present |
| 2.12.0 | faulty line present, not tested in the issue | not present |
| 2.13.0 | fails (tested) | present |
| 2.14.0, 2.14.1 | **faulty line present**, not tested in the issue | present |
| 2.15.0, 2.16.0 | repaired | present, off by default |

I read `torch/_inductor/codegen/simd.py`, `codegen/triton.py` and `config.py` at each release tag. Colab's package list (https://github.com/googlecolab/backend-info, 17 December 2026) has torch 2.14.1.

- **#193061** needs two chained normalisation blocks whose shift and scale are slices of one shared tensor, and about 16,000 tokens or more per batch. V19 has 39,744 and 62,400 tokens but no shared slices. The report tested independent parameters and found them clean. `TORCHINDUCTOR_MIX_ORDER_REDUCTION=0` switches the faulty path off.
- **#198333** has two proven symptoms. First, repeated dropout masks in a compiled pass without gradients. A second reporter (#201046) could not repeat this one on two other GPUs. Second, wrong gradients under activation checkpointing, seen by both. The report says of an ordinary training pass that it "compiles to a different kernel and is clean at this shape". V19 has no activation checkpointing (I searched its code), and dropout is off when it forecasts.
- I have no GPU here, so I tested neither fault on V19.

### 4.7 Interleaving (A5)

Source: https://arxiv.org/abs/2302.04071 , Table 4, right half, five runs.

| Model | Type | METR-LA | PEMS-BAY |
|---|---|---|---|
| T&S-IMP, T&S-AMP | GRU with message passing inside | 3.10 ± .01, 3.07 ± .02 | 1.59, 1.59 |
| TTS-IMP, TTS-AMP | GRU first, message passing after | 3.08 ± .01, 3.06 ± .01 | 1.58, 1.58 |
| Graph WaveNet with embeddings | time and space layers alternate | **2.99 ± .02** | 1.58 |

### 4.8 My own repeats of the no-retraining gains (R1, R2, H-L3, A7)

**Extra steps at rate 1e-5 (R1).** CPU, full precision, Adam, batch 16, my own random training batches, five warm-up batches at rate 0. Test windows are shifted by five against the first experiment.

| Checkpoint | Steps | Test windows | Before | After | Change | First experiment |
|---|---|---|---|---|---|---|
| METR-LA 44 | 33 | 428 | 3.001 | 2.968 | -0.033 ± 0.004 | -0.034 |
| METR-LA 42 | 30 | 428 | 2.957 | 2.939 | -0.019 ± 0.002 | -0.017 |
| PEMS-BAY 43 | 30 | 434 | 1.579 | 1.551 | -0.027 ± 0.002 | -0.018 |

At 15 minutes the gains are 0.050, 0.023 and 0.028. There the share of test readings above the forecast falls from 59%, 56% and 56% to 50%. My random validation windows improve as well (-0.060, -0.033 and -0.028). The size of the gain depends somewhat on which training batches are drawn: on PEMS-BAY 43 my batches gave half as much again as the first experiment.

**Small correction network (H-L3, A7).** One hidden layer, fitted on 300 to 800 random training windows, stopped on validation windows that are not used for the reported validation number. Scored on the full test set.

| Run | Test average before | After | Change | First experiment |
|---|---|---|---|---|
| PEMS-BAY + lags, 42 | 1.535 | 1.499 | -0.036 | -0.038 |
| PEMS-BAY + lags, 43 | 1.525 | 1.480 | -0.045 | -0.046 |
| PEMS-BAY + lags, 44 | 1.516 | 1.490 | -0.026 | -0.029 |
| **mean of the three** | **1.525** | **1.490** | -0.036 | -0.038 |
| METR-LA 42 | 2.966 | 2.937 | -0.029 | -0.028 |
| PEMS-BAY 43 | 1.600 | 1.546 | -0.054 | -0.057 |
| PEMS-BAY 42 | 1.552 | 1.551 | -0.001 | -0.002 |

The mean of the lag runs by horizon: 1.326 / 1.584 / 1.803 before, 1.284 / 1.552 / 1.779 after. STEP's log has 1.262 / 1.548 / 1.781.

**Share of readings above the forecast on training windows (R2)**, at 5 / 15 / 30 / 60 minutes, in percent:

| Run | Share | | Run | Share |
|---|---|---|---|---|
| METR-LA 42 | 55 / 57 / 55 / 56 | | PEMS-BAY 42 | **51 / 51 / 50 / 50** |
| METR-LA 43 | 56 / 56 / 57 / 57 | | PEMS-BAY 43 | 56 / 60 / 58 / 56 |
| METR-LA 44 | 58 / 62 / 59 / 57 | | PEMS-BAY 44 | 60 / 59 / 59 / 58 |

New: the three PEMS-BAY lag runs show the same fault (53 to 62%).

These gains repair unfinished training. The one healthy checkpoint, PEMS-BAY 42, gains nothing. So they must not be added to the gain of a new, properly finished training run.

### 4.9 Long-history encoder (H-L2)

First I read the other agent's script against STEP's code (`tsformer.py`, `patch.py`, `positional_encoding.py`, `step.py`, `forecasting_dataset.py`). Window, scaling, patches and the choice of the last patch are right.

Then I ran my own version. I wrote the encoder again and read only the weights from STEP's released file. Differences: random windows, all 96 encoder features instead of 16 principal components, the stopping epoch chosen on held-out training windows, four random starts. I added a placebo: the same encoder values, shuffled between windows. It shows what "no information" looks like. The lags are the positive control.

Change in the average validation error against the same small network without history, V19 seed 42, ± standard error over windows:

| Added input | METR-LA (360 training, 160 validation windows) | PEMS-BAY (200 training, 110 validation windows) |
|---|---|---|
| STEP's encoder | +0.0004 ± 0.0006 | -0.0004 ± 0.0003 |
| Placebo (shuffled encoder) | +0.0004 ± 0.0008 | +0.0005 ± 0.0002 |
| Day and week lags, gaps filled | -0.0019 ± 0.0005 | -0.0028 ± 0.0006 |

The encoder adds at most about 0.001 mph. Plain lags do better on both data sets, but they add only 0.002 to 0.003 here.

Limit: this measures what is left to add to a finished V19 forecast. It does not prove that a model trained together with the encoder gains nothing. The only public test of that on METR-LA is City-Scale-AI's, and it was negative (section 6, point 2).

### 4.10 Where the lag model loses on METR-LA (H-L6)

| Cells | Share of valid targets | V19 | Lag model | Difference | Part of the total |
|---|---|---|---|---|---|
| All | 100% | 2.979 | 3.035 | +0.056 | 0.056 |
| Both lags present | 78.2% | 3.043 | 3.075 | +0.032 | 0.025 |
| At least one lag missing | 21.8% | | | about +0.14 | 0.031 |
| Week lag missing | 14.0% | 2.685 | 2.822 | +0.138 | |
| Day lag missing | 8.9% | 2.894 | 3.063 | +0.170 | |

## 5. Leaderboard check

I compared all 211 rows with their sources, not only the frontier. 159 rows have an arXiv source, 52 have another one (repositories, logs, table images, journal pages).

- MAE: 130 arXiv rows were matched by a script and 29 by eye, because their tables use one model per column. The 52 other rows were checked by eye. **All values match.**
- RMSE and MAPE: 86 rows matched by script. Two more were flagged, and both are right. For the others the table layout did not allow an automatic test.

**Frontier rows checked by eye**

| Row | Model, data set | Value | Source |
|---|---|---|---|
| L-R026, L-R027 | D2STGNN re-run | 2.555 / 2.903 / 3.350, 1.253 / 1.566 / 1.881 | arXiv 2308.15464, Table 1 |
| L-R024, L-R025 | D2STGNN | 2.56 / 2.90 / 3.35, 1.24 / 1.55 / 1.85 | arXiv 2206.09112, Table 3 |
| L-R028, L-R029 | D2STGNN in BasicTS | 2.55 / 2.90 / 3.34, 1.26 / 1.57 / 1.85 | results.png |
| L-R034 | MegaCRN, METR-LA | 2.52 / 2.93 / 3.38 | arXiv 2211.14701, Table 2 |
| L-R055 | TESTAM, METR-LA | 2.54 / 2.96 / 3.36 | arXiv 2403.02600, Table 1 |
| L-R061, L-R062 | HimNet | 2.60 / 2.95 / 3.37, 1.27 / 1.57 / 1.84 | arXiv 2405.10800, Table 3 |
| L-R066 | MLCAFormer, METR-LA | 2.62 / 2.93 / 3.30 | PMC12404550, Table 3 |
| L-R069 | ST-SSDL, PEMS-BAY | 1.26 / 1.57 / 1.86 | arXiv 2510.04908, Table 2 |
| L-R073 | STEP log, PEMS-BAY | 1.262 / 1.548 / 1.781 | STEP_PEMS-BAY.log |
| L-R075 | STD-MAE, PEMS-BAY | 1.23 / 1.53 / 1.77 | arXiv 2312.00516, Table 3 |
| L-R091 | STOT, METR-LA | 3.27 at 60 minutes | arXiv 2609.35021, Table 4 |
| L-R131 | STGM, PEMS-BAY | 1.254 / 1.584 / 1.857 | Results.png |
| L-R155 | HIEST, METR-LA | 2.46 / 2.89 / 3.37 | arXiv 2309.11284, Table 3 |
| L-R160 | STAEformer, 4 seeds | 2.652 / 2.963 / 3.343 | REPORT.md |
| L-R164 | FUSE-Traffic, METR-LA | 2.53 / 2.90 / 3.39 | arXiv 2510.16053, Table 5 |
| L-R186 | ST-Hyper, METR-LA | 2.49 / 2.86 / 3.27 | arXiv 2509.02217, Table 4 |
| L-R205 | kNN-MTS, PEMS-BAY | 1.23 / 1.52 / 1.74 | arXiv 2505.11625, Table II |
| L-R206 | LMHR, PEMS-BAY | 1.25 / 1.53 / 1.75 | arXiv 2505.14737, Table III |
| L-R207, L-R208 | LHMformer | 2.62 / 2.95 / 3.31, 1.28 / 1.57 / 1.80 | images in its repository |

**Errors and gaps around the values**

1. `v19_reference` and the note of L-R034: V19 under the batch rule at 30 minutes is 2.904, not 2.897 (batch 64). For batch 32 it is 2.863, not 2.860. The last batch was not filled up.
2. L-R195 and L-R196 (PH-FC-Att) show only one variant. Another variant in the same table is lower at 15 minutes: 2.47 / 2.83 / 3.40 and 1.20 / 1.51 / 1.94. These rows are not reviewed, so the confirmed frontier does not change.
3. L-R117 and L-R118 (ST-GFM): the note should say that the paper's STAEformer row does not fit the running-mean reading.
4. L-R205 (kNN-MTS): the note should say that there is no public PEMS-BAY configuration or log for the final model.
5. L-R160: the average of 2.933 belongs to one model of the second campaign, not to the four seeds in the row. The row says "average: one seed" but not that it is another campaign.
6. A row is missing: SpeedCast-LA, STAEformer, METR-LA, 2.650 / 2.962 / 3.335, average 2.931, RMSE 5.953 (average), one seed, 6,844 windows.

## 6. New facts that the other notes do not have

1. **SpeedCast-LA test results** (`reports/final/test_metrics.csv`, commit of 17 December 2026): 2.6499 / 2.9619 / 3.3347, average 2.9307. Trained in bf16 on a laptop GPU (RTX 4060) in 74 minutes, 31 epochs, torch 2.11.0, no compile.
2. **Pre-training a STAEformer on METR-LA was tried and failed.** City-Scale-AI, `RESEARCH_LOG.md`, 60 minutes, one run each: 3.480 with a frozen encoder, 3.499 with a trainable one, 3.500 with half of the patches hidden, 3.520 with a larger encoder. Without pre-training: 3.339 to 3.351. The encoder read one week, like STEP.
3. **The wrong-gradient fault of PyTorch reaches 2.14.1.** First repaired release: 2.15.0.
4. **Outside re-runs of D2STGNN disagree:**

| Who | METR-LA | PEMS-BAY |
|---|---|---|
| Loss-function study (arXiv 2308.15464) | 2.555 / 2.903 / 3.350 | 1.253 / 1.566 / 1.881 |
| FUSE-Traffic (arXiv 2510.16053) | 2.57 / 2.99 / 3.42 | 1.34 / 1.69 / 2.00 |
| NexuSQN (arXiv 2307.01482) | 2.74 / 3.08 / 3.47 | 1.30 / 1.60 / 1.89 |
| LibCity study (arXiv 2308.12899), average only | 2.91 | 1.56 |

5. **City-Scale-AI and SpeedCast-LA score exactly the standard test targets** (section 4.3).
6. **LHMformer's PEMS-BAY result is not reproduced** in the only re-run I know (1.34 / 1.66 / 1.93). Its METR-LA result nearly is.
7. **The PEMS-BAY lag runs have the same unfinished-training fault** as the base runs.

## 7. What contradicts what

- **How good is a normal STAEformer on METR-LA?** The authors' schedule: 2.93 (authors' log, City-Scale-AI, SpeedCast-LA). STKAN, inside BasicTS, also gets 2.93. SAGT changed the schedule and added clipping: 2.99 ± 0.05. SHR gets 3.02 and does not spell out its recipe. So claims I3 and L3 pull in opposite directions. The recipe is the simplest difference between the two groups, but nobody has tested it. V19 uses the official recipe and still gets 2.979. That fits the finding that V19's training stopped too early (R1, R2).
- **Two values for the same rule** (L1 and A1): settled in favour of A1.
- **File 05 against the PyTorch source:** the fault in chained LayerNorm blocks does not end with 2.13.0.
- **File 03 against City-Scale-AI:** see section 6, point 2.
- **ST-GFM against itself:** section 4.2.

## 8. What I could not check

- Whether MegaCRN's printed table was made with the old scoring script. The code and the size of the effect suggest it.
- LHMformer's paper is behind a paywall. I read the tables in its repository.
- kNN-MTS, City-Scale-AI and SAGT publish no training logs for the numbers used here. I checked tables, code and target counts only.
- Both PyTorch faults on a real GPU with V19.
- Why HIEST's re-runs of other models are so low on METR-LA.


## 9. Files

- My scripts: `work/check-sources/scripts/`. Outputs: `work/check-sources/out_*.txt`, `queue.log`, `queue2.log`, `queue3.log`.
- Papers and web pages: `work/check-sources/papers/`, `work/check-sources/web/`. Code: `code/check-sources/`. I deleted the PDF files and the cached arrays at the end to free disk space. The scripts make the arrays again.
- Versions read: MegaCRN 5158190, GTS 8ed45ff, SAGDFN fbe735d, STAEformer fc49d39, Torch-MTS 2db4de3, STEP 566e273, D2STGNN 82c2d38, loss-function study 97d3d3c, SAGT 15a4901, City-Scale-AI a69988e, SpeedCast-LA cb6ba88, NSTformer 384979f, TESTAM 20ee781, KNN-MTS 3aee305, LHMformer 7811c07, STGM 2cf7ef7, LESTformer 5dff8b1, backend-info 443fd74.
