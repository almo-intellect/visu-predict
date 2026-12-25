# V19 against the state of the art

Research of 22 and 23 December 2026. It asks why V19 is behind the best published models and
what the next version should change. No model was trained for it. The experiments that followed
from it are in [experiments.md](experiments.md), and their outcome comes first.

## Outcome of the experiments, 23 to 25 December 2026

1. **The training fault (finding 2) was `--compile`.** PyTorch 2.11 compiled a wrong training pass for V19
   ([the proof](experiments.md#stage-a-23-december-2026---compile-spoilt-the-training)).
2. **Trained without it, V19 closes about half of the gap,** and at 60 minutes on METR-LA all of it. Difference
   to the best confirmed values at 15 / 30 / 60 minutes (minus: V19 is better):

   | | Before | Now |
   |---|---|---|
   | METR-LA | 0.143 / 0.105 / 0.039 | **0.086 / 0.050 / -0.013** |
   | PEMS-BAY, one hour of input | 0.099 / 0.082 / 0.047 | **0.051 / 0.038 / 0.018** |
   | PEMS-BAY with history, against STEP | 0.064 / 0.036 / 0.022 | **0.005 / -0.015 / -0.030** |

3. **V19's network did not get better.** None of the five changes to V19 in the table below reached its mark, which
   was set before the first run.
4. **A second network closes the gap at 15 minutes.** D2STGNN, trained here with three seeds per dataset, about repeats
   the errors of its paper. Averages of it and one V19, in the terms of the table above
   ([stage E](experiments.md#stage-e-23-december-2026-d2stgnn-beside-v19),
   [stage F](experiments.md#stage-f-23-december-2026-d2stgnn-beside-v19-on-pems-bay),
   [stage G](experiments.md#stage-g-24-december-2026-three-seeds-of-d2stgnn)):

   | | Test error at 15 / 30 / 60 | Difference to the best confirmed values |
   |---|---|---|
   | METR-LA | 2.555 / 2.884 / 3.277 | 0.000 / -0.019 / -0.066 |
   | PEMS-BAY, one hour of input | 1.253 / 1.551 / 1.819 | 0.000 / -0.015 / -0.036 |
   | PEMS-BAY with history, against STEP | 1.227 / 1.499 / 1.728 | -0.035 / -0.049 / -0.053 |

   They are averages of two models, so they do not count as single models in a ranking.
5. **On average over the hour, V19 is a better partner for D2STGNN than a second D2STGNN only on PEMS-BAY, and only when it reads
   older days.** Average test error of one of each against two D2STGNN: 1.440 against 1.462 with history. On METR-LA two D2STGNN
   are better even then (2.831 against 2.855). With one hour of input there is little between them: 1.493 against 1.492 on PEMS-BAY, 2.850 against
   2.841 on METR-LA. They were compared after the test set had been scored, but validation says the same.
6. **History as input helps D2STGNN only a little.** One model gets from 1.480 to 1.467, the pair with V19 from 1.440 to 1.437.
   Both miss the marks that were set before
   ([stage H](experiments.md#stage-h-24-december-2026-d2stgnn-with-days-of-history-as-input)).
7. **In another city a start from California is worth it while data are scarce.** In Cape Town it lowers the test error by 15%
   with one week of local readings, by 4% with two, and with nine only for forecasts of 24 hours, by 3%
   ([stage I](experiments.md#stage-i-24-december-2026-from-california-to-cape-town-and-maputo)).
8. **V19 and D2STGNN use the other sensors differently,** on both datasets. V19 draws more on distant sensors, D2STGNN more on
   near ones, and two trainings of the same network are more alike than one of each. A slowdown downstream counts for more
   than one upstream in D2STGNN, and in V19 only on METR-LA. On PEMS-BAY, V19 hardly follows the road
   ([METR-LA](inside/README.md), [stage
   J](experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside)).
9. **The gain of V20 holds on the test period.** There it is better than each of its two networks in all four settings, with 95%
   intervals that cover the choice of the test days and the trainings: by 0.025 mph (0.014 to 0.035) against the better one on
   METR-LA, by 0.019 mph (0.006 to 0.032) on PEMS-BAY and by 0.030 mph (0.022 to 0.038) there with history. On the validation
   period of METR-LA its gain over D2STGNN is not certain (0.010 mph (-0.005 to 0.024)), nor is it at 15 minutes with one hour of
   input. D2STGNN is ahead where traffic slows down, V19 adds most where it stays as it is.
10. **Days of history do not help on METR-LA as input.** V20 gets worse with them on validation, from 2.658 to 2.673. The
    correction with history alone helps a little (2.653). On PEMS-BAY that correction alone brings about half of what history
    brings.
11. **The weights of the learned graph bring nothing in the finished D2STGNN.** They are almost even, and with exactly even ones in
    their place the error stays the same. Whether the branch itself is of use was not tested. What counts are the gate, the two
    subtractions, the vectors of the sensors and of the time of day, and the roads.

Expected and measured gain in average MAE (minus: worse). Changes were judged on validation:

| Idea | Expected | Measured |
|---|---|---|
| Correction of the finished models | METR-LA 0.028, PEMS-BAY 0.030 | 0.031 and 0.033 on test |
| Training without `--compile`, on top of the correction | METR-LA 0.017, PEMS-BAY 0.015 | 0.023 and 0.008 on test |
| Input scaler without the zeros (METR-LA) | 0.010 | 0.008 (mark: 0.010) |
| History correction fitted on unseen days (PEMS-BAY) | 0.008 | -0.003 |
| Near steps first (METR-LA) | 0 to 0.03 | -0.007 |
| Decoupled blocks inside V19 (METR-LA) | 0 to 0.05 | -0.060 |
| One-day branch (METR-LA) | 0 to 0.03 | -0.190 trained from scratch, 0.006 added to a finished V19 |
| One D2STGNN averaged with V19, against V19 models alone (METR-LA) | 0.02 to 0.06 | 0.039, and 0.037 on test |
| The same on PEMS-BAY, with one hour of input / with history | 0.01 to 0.04 / 0 to 0.02 | 0.030 / 0.025, and 0.034 / 0.019 on test |
| Three D2STGNN averaged with all V19, against V19 models alone: METR-LA, PEMS-BAY, PEMS-BAY with history | not stated | 0.065, 0.040 and 0.034, and on test 0.055, 0.043 and 0.024 |
| History as input of D2STGNN, on top of the correction (PEMS-BAY) | 0.007 to 0.027 | 0.007, and 0.013 on test |

**From here on, the text is as it was before the experiments.** "V19" means the models of version 0.2.0.

**How to read the numbers.** Errors are mean absolute errors (MAE) in mph on the test set,
unless a line says otherwise. Lower is better. "15 / 30 / 60" are minutes ahead, each step
taken alone. "Average" pools all 12 steps. V19 values are means of three seeds.

## Main findings

1. **V19 loses most at 15 minutes.** Against the best confirmed values it is behind by
   0.143 / 0.105 / 0.039 mph on METR-LA and 0.099 / 0.082 / 0.047 on PEMS-BAY.
2. **Part of that gap is a training fault, not the network.** 11 of the 12 V19 models we could
   test make the same mistake, even on the data they were trained on: their forecasts are too
   low in free-flowing traffic. This costs about 0.03 mph. The compiled GPU training pass
   (`--compile`) is the main suspect. It is not proven; a GPU test of under an hour can settle it.
3. **The fault can be repaired without new training.** A small correction, fitted on training
   data only, lowers the average error from 2.979 to about 2.95 (METR-LA), from 1.583 to about
   1.55 (PEMS-BAY) and from 1.525 to about 1.49 (PEMS-BAY with history lags). The one healthy
   model does not change.
4. **What is left at 15 minutes belongs to the network.** At 60 minutes on METR-LA, V19's
   network is as good as the best. At 15 minutes D2STGNN is about 0.10 mph better. No single
   building block explains that with strong evidence.
5. **More history helps PEMS-BAY, not METR-LA.** The day and week lags that V19 already has
   bring most of it. A pre-trained history encoder adds nothing measurable.
6. **Several well-known numbers use another ruler.** MegaCRN's METR-LA result counts batches
   without any valid reading as perfect. Scored that way, V19 has 2.588 at 15 minutes instead
   of 2.698.

## 1. Where V19 stands

### Models that read the last hour

| | METR-LA 15 / 30 / 60 | PEMS-BAY 15 / 30 / 60 |
|---|---|---|
| V19 | 2.698 / 3.008 / 3.382 | 1.352 / 1.648 / 1.902 |
| Best confirmed value (re-run by others, or public log) | 2.555 / 2.903 / 3.343 | 1.253 / 1.566 / 1.855 |
| **Gap** | **0.143 / 0.105 / 0.039** | **0.099 / 0.082 / 0.047** |
| of which: training fault | 0.032 / 0.031 / 0.019 | 0.037 / 0.031 / 0.020 |
| of which: rest of the training recipe | 0.014 / 0.014 / 0.020 | 0.005 / 0.002 / 0.001 |
| of which: network | 0.097 / 0.060 / 0.000 | 0.057 / 0.049 / 0.026 |

- **Leaders.** D2STGNN at 15 and 30 minutes on both datasets, re-run by another team
  ([arXiv 2308.15464](https://arxiv.org/abs/2308.15464), Table 1). STAEformer at 60 minutes:
  four seeds from [City-Scale-AI](https://github.com/iab131/City-Scale-AI) on METR-LA (a student
  project, not reviewed), and its authors' own log on PEMS-BAY
  ([Torch-MTS](https://github.com/XDZhelheim/Torch-MTS)).
- **How the gap is split.** V19 has the same network as STAEformer, apart from two calendar
  channels that the official code adds to its input (note [02](notes/02_implementation_gap.md)). "Training fault" is what the
  correction of section 2 gives back. "Rest of the recipe" is what then remains to STAEformer
  trained elsewhere: 2.652 / 2.963 / 3.343 (City-Scale-AI) and 1.310 / 1.615 / 1.881
  ([SHR](https://arxiv.org/abs/2610.21414), Table 7). "Network" is STAEformer against the leader,
  each with its own recipe.
- **Noise.** The standard error of V19's three-seed mean is 0.018 / 0.012 / 0.009 on METR-LA and
  0.023 / 0.016 / 0.010 on PEMS-BAY.
- **D2STGNN is hard to repeat.** Its 12-step average on METR-LA is 2.88 to 2.91 in two tables
  of other papers and 3.00 to 3.05 in three more.

### PEMS-BAY models that read days of history

| | 15 / 30 / 60 |
|---|---|
| V19 without lags | 1.352 / 1.648 / 1.902 |
| V19 with day and week lags | 1.326 / 1.584 / 1.803 |
| STEP, one week of input ([public log](https://github.com/GestaltCogTeam/STEP/tree/github/training_logs), one seed) | 1.262 / 1.548 / 1.781 |
| **Gap of V19 without lags** | **0.090 / 0.100 / 0.121** |
| of which: training fault | 0.037 / 0.031 / 0.020 |
| of which: missing history | 0.027 / 0.058 / 0.100 |
| of which: left after lags and correction | 0.026 / 0.011 / 0.001 |

[kNN-MTS](https://arxiv.org/abs/2505.11625) prints lower values (1.23 / 1.52 / 1.74). They look
valid, but nobody has repeated them, and the public files do not allow it.

All 232 collected results, each with its source, are in
[data/leaderboard.json](data/leaderboard.json). On 25 December 2026, 20 results of twelve models were added after a check
against a [review](https://arxiv.org/abs/2410.22377). One of them, Traffic Transformer (2020), has lower errors on METR-LA
than every model named above (2.43 / 2.79 / 3.28); nobody has repeated them.

## 2. The training fault

*The question at the end of this section is answered in
[experiments.md](experiments.md#stage-a-23-december-2026---compile-spoilt-the-training): the cause is `--compile`.*

### What the stored models show

A model trained on absolute error should have half of the readings above its forecast and half
below, at every speed. Eleven of the twelve V19 models we could test do not. Each line below is one of them.

![Typical reading minus forecast, by forecast speed, for 12 stored runs](figures/forecast_bias.png)

Share of training readings above the forecast (50% is right):

| | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| METR-LA, V19 | 55.1% | 55.1% | 58.6% |
| METR-LA, V19 with lags | 55.2% | 60.4% | 55.5% |
| PEMS-BAY, V19 | **50.1%** | 57.3% | 59.0% |
| PEMS-BAY, V19 with lags | 57.8% | 58.3% | 55.7% |

The data behind the figure are in [data/forecast_bias_by_speed.csv](data/forecast_bias_by_speed.csv).
The four runs with road graph or weather were checked on test windows only. On PEMS-BAY both
show the same curve, and the road-graph run shows the strongest of all. On METR-LA they do not
show it clearly.

### Why this is not bad luck

- **Same direction.** All 11 biased models have more readings above the forecast than below.
  If the direction were random, that would happen in about 1 of 1,000 cases.
- **Same shape and size.** The five biased PEMS-BAY models follow almost the same curve. The
  sixth has no bias at all.
- **A little ordinary training removes it.** About 30 extra steps on a CPU, in full precision
  and without `--compile`, cut the test error by 0.034, 0.017 and 0.018 mph on the three models
  tried. The original GPU run of one of them (METR-LA seed 44) had already made 10,500 steps at
  the same low learning rate without removing it.
- **The GPU's own record does not fit.** For one model (PEMS-BAY with lags, seed 42) the GPU
  wrote down a training loss that is 0.019 ± 0.003 mph lower than its saved weights give in an
  ordinary pass. For the healthy model the two agree within 0.001.

### What could cause it

| Suspect | For | Against | Status |
|---|---|---|---|
| `torch.compile` in the training pass | All V19 runs used it. Three outside sources trained the same network without it and reach averages of 2.931 to 2.934 on METR-LA | The healthy V19 model used it too | **Main suspect, not proven** |
| GPU type (A100) | In epochs 1 to 5 on METR-LA, two runs on an L4 GPU (one with the road graph) matched the training curve of STAEformer's authors: 0.002 and 0.020 mph ahead. Two runs on an A100 were 0.039 and 0.072 behind | The healthy PEMS-BAY model trained on the A100 from epoch 3. Only two runs against two | Open |
| bf16 precision | All V19 runs used it | Two of the three outside sources used it too. On a CPU it moves the error by 0.003 mph at most | Unlikely alone |
| Dropout | Weights are trained with it and used without it | The bias is the same with dropout on and off | Ruled out in an ordinary pass |
| V19's model code | It was written anew | With the same weights, V19 and the official code agree within 0.00003 mph | Ruled out |
| Zeros in the input scaler | Two healthy outside projects leave them out | PEMS-BAY has no zeros and shows the fault too | Not the cause. Worth its own test on METR-LA |

PyTorch has had two confirmed faults of this kind:
[#193061](https://github.com/pytorch/pytorch/issues/193061) (wrong gradients in compiled
LayerNorm chains, repaired in 2.15.0) and
[#198333](https://github.com/pytorch/pytorch/issues/198333) (wrong dropout masks,
2.13.0 to 2.14.1). V19 does not meet all known conditions of either. The second session of the
V19 runs is recorded as PyTorch 2.11.0 on an A100-SXM4-80GB.

**Train without `--compile`** until the test is done. It saves little: on an L4 GPU a PEMS-BAY
step takes 109 ms without it and 87 ms with it (bf16, batch 16).

### Repairing the stored models

Drop in average test MAE. Everything was fitted on training windows only.

| Method | METR-LA | PEMS-BAY | PEMS-BAY with lags |
|---|---|---|---|
| Small correction network, mean of three seeds | 0.028 | 0.030 | 0.032 |
| The same idea, second implementation | 0.029 (seed 42) | 0.001 and 0.054 (seeds 42, 43) | 0.036 |
| The same idea, third implementation | 0.028 (seed 42) | 0.002 and 0.057 (seeds 42, 43) | 0.038 |
| Plain table: forecast speed in, typical miss out | 0.023 | 0.021 | 0.030 |
| About 30 extra training steps | 0.017 and 0.034 (seeds 42, 44) | 0.018 (seed 43) | not tested |

- **The healthy model gains nothing** (0.000 to 0.002). So the correction repairs a fault. It is
  not a new source of skill, and its gain must not be added to that of better training.
- **It also calms the seeds.** The standard deviation of the three PEMS-BAY seeds falls from 0.027
  to 0.005 with the network and 0.009 with the plain table.
- **These are estimates.** The first choice of inputs was made while looking at test data. The
  final correction must be chosen on validation and scored once on the test set.

### What this changes for older results

Earlier comparisons between V19 variants partly measured how strong the fault was in each run.
The verdict "the road graph makes PEMS-BAY worse by 0.079 mph" needs a second look, because that
run has the strongest bias on PEMS-BAY. The verdict on lags for METR-LA stands: after the repair they are
still about 0.05 mph worse.

## 3. The network at 15 minutes

**D2STGNN is the only model whose lead at 15 minutes another team has reproduced on both
datasets.** Its own ablation on METR-LA ([arXiv 2206.09112](https://arxiv.org/abs/2206.09112),
Table 5) shows what each part is worth:

| Part removed from D2STGNN | Error rises by, 15 / 30 / 60 |
|---|---|
| Decoupling: separate paths for a sensor's own traffic and for what spreads from its neighbours | 0.10 / 0.14 / 0.16 |
| Curriculum: training starts with the near steps | 0.06 / 0.06 / 0.03 |
| Dynamic graph | 0.03 / 0.03 / 0.03 |
| Step-by-step forecast | 0.03 / 0.04 / 0.04 |
| Temporal attention | 0.03 / 0.03 / 0.02 |

What the leaders at 15 minutes share, and V19 lacks: a state that moves from step to step,
diffusion over a sensor graph in the same block, and in most cases training that starts with
near steps or feeds true values at first.

**The evidence that this would help V19 is thin.**

- **V19 leaves no simple information unused.** A sensor's own last readings, the best leading
  sensors and sensor-by-time patterns explain nothing more of the healthy model's error.
- **The curriculum is worth far less elsewhere:** about 0.01 in DGCRN
  ([Table IV](https://arxiv.org/abs/2104.14917)) and MTGNN
  ([Table 4](https://arxiv.org/abs/2005.11650)).
- **The order of the layers does not matter.** D2STGNN with its two blocks switched is equal.
- **A road graph on top of learned mixing** brought nothing in NexuSQN
  ([Table VII](https://arxiv.org/abs/2307.01482)) and nothing in V19 so far.
- **TESTAM's lead on METR-LA was not confirmed:** 2.69 ± 0.05 in a three-seed re-run
  ([SAGT](https://arxiv.org/abs/2610.25140), Table IV) against 2.54 in its paper.

So a change to the network is a bet with a small chance and a small price.
[experiments.md](experiments.md) tests three of them.

## 4. History

| Question | Answer |
|---|---|
| Do day and week lags help PEMS-BAY? | Yes, by 0.058 on average and 0.099 at 60 minutes. After the repair the gain is the same |
| Why only there? | The typical week on PEMS-BAY drifts, so recent days carry news. On METR-LA it is stable but noisy, and V19 already stores it |
| Why do lags hurt METR-LA? | About half of the damage comes from empty lag readings, which enter as zeros. Where both lags are present they still do not help |
| Is richer history better? | It adds 0.008 / 0.016 / 0.033 at 15 / 30 / 60 minutes over the lag models at best |
| Is a pre-trained encoder worth it? | No. STEP's released encoder explained none of V19's error in two separate tests. City-Scale-AI tried one on a STAEformer for METR-LA: 3.48 to 3.52 at 60 minutes instead of 3.34 |
| What is the closest published design? | LHMformer: STAEformer plus a small branch that reads the last 24 hours. It reports 2.62 / 2.95 / 3.31 on METR-LA. A re-run gives 2.66 / 2.97 / 3.34 against 2.76 / 3.09 / 3.48 for STAEformer in the same table ([SIMBAD](https://arxiv.org/abs/2611.09015), Table 11) |

A useful detail: on windows that V19 has already seen, it knows the typical week by heart, so
history looks useless there. A correction that should learn from history must be fitted on days
that V19 has not seen.

## 5. Published numbers that cannot be compared with ours

The same V19 forecasts for METR-LA, scored with other people's rules:

| Rule | Found in | V19 at 15 / 30 / 60 | V19 trained again (added later) |
|---|---|---|---|
| **Standard:** missing readings left out, all windows pooled, each step alone | STAEformer, D2STGNN, HimNet, STEP, ST-SSDL, TESTAM and others | 2.698 / 3.008 / 3.382 | 2.641 / 2.953 / 3.330 |
| Batches without a valid reading count as zero error | code of MegaCRN, GTS and SAGDFN | 2.588 / 2.904 / 3.249 | 2.533 / 2.850 / 3.197 |
| "60 minutes" is the mean of steps 1 to 12 | NSTformer, ST-GFM, LSTTN, T-Graphormer | 2.508 / 2.710 / 2.979 | 2.461 / 2.660 / 2.925 |
| Missing readings count as zero error | code of STGM | 2.371 / 2.643 / 2.972 | 2.321 / 2.596 / 2.927 |

- **MegaCRN** re-run with the standard rule gives 2.62 to 2.65 / 3.01 to 3.04 / 3.48 to 3.51.
  V19 is behind it at 15 minutes and ahead at 60.
- **A quick test for PEMS-BAY papers:** "repeat the last reading" must have an error near 3.04 at
  60 minutes. A value near 2.17 means that the horizons are running means.
- For NSTformer, ST-GFM and T-Graphormer the rule was shown with their own logs, tables or code.
  For LSTTN it follows from the values it quotes for other models. ST-Hyper, TITAN and GAMMA-Net
  probably belong here too, but their code does not allow a check.

## 6. Ideas: what to test and what to leave

"Gain" is the expected drop in average MAE on top of the free correction. "Chance" is a
judgement, not a calculation.

| Idea | Gain | Chance | Decision |
|---|---|---|---|
| Correction after training | METR-LA 0.028, PEMS-BAY 0.030 (measured, against today's V19) | 95% | **Now.** Freeze it on validation |
| Train without `--compile`, with a quiet last phase | METR-LA 0.017, PEMS-BAY 0.015 | 50%, 35% | **Now** |
| Input scaler without the zeros (METR-LA) | 0.010 | 35% | **Now**, together with the line above |
| History correction fitted on unseen days (PEMS-BAY) | 0.008 | 50% | **Now** |
| Near steps first (curriculum) | 0 to 0.03, most at 15 minutes | under 10% | **Test**, two runs |
| Decoupled blocks inside V19 | 0 to 0.05 | under 10% | **Test**, two runs |
| One-day branch as in LHMformer (METR-LA) | 0 to 0.03 | under 10% | **Test**, two runs |
| D2STGNN trained here and averaged with V19 | 0.02 to 0.06 for the average of models on METR-LA | 55% | **Later.** It is a second network, not a better V19 |
| Clean history channels by clock time | 0.008 on PEMS-BAY | 30% | Only if the history correction fails |
| One model taught by the average of several | 0.010 | 20% | Later |
| Pre-trained history encoder | 0 | 2% | Rejected (section 4) |
| Stop or drop "bad" seeds | none | | Rejected. After the repair the three PEMS-BAY seeds are equal |
| Lookup of similar past situations | 0.001 | | Rejected. The history correction holds the same information |
| Road-graph branch, target-time decoder | up to 0.015 | 3 to 10% | Not now |
| Flags for missing readings | at most 0.03 on METR-LA | 7% | Not now |
| Gradient clipping, mixup, Huber or quantile loss, more weight on 60 minutes, larger model | none | | Rejected. Others tested them on STAEformer or D2STGNN without a gain |

The three network tests have the smallest chances in the list. They are included because they are
cheap, and because only they can show whether V19's network itself can get better at 15 minutes.

Notes [04](notes/04_architecture.md), [05](notes/05_training_recipe.md) and
[08](notes/08_challenge.md) hold the full case for and against each idea.

## 7. How the research was done, and its limits

**Method.** Nine automated research passes, each with its own task and written note:

| Pass | Note |
|---|---|
| Published results and how they are scored | [01](notes/01_leaderboard.md) |
| V19 against the official STAEformer code | [02](notes/02_implementation_gap.md) |
| Long history | [03](notes/03_long_history.md) |
| Network parts | [04](notes/04_architecture.md) |
| Training and inference | [05](notes/05_training_recipe.md) |
| Where V19's own error comes from | [06](notes/06_error_analysis.md) |
| Check of the published facts: 39 claims re-read at the source, 35 right, 4 partly right | [07](notes/07_source_check.md) |
| Check of our own measurements, and the case against every idea | [08](notes/08_challenge.md) |
| First plan | [09](notes/09_plan.md) |

After that, four points were checked again for this report: the shape of the bias, the plain
correction table, the training curves by GPU type, and the original training logs.

**Limits**

- **Nothing was trained and nothing ran on a GPU.** Every expected gain from new training is an
  estimate. The cause of the training fault is not known.
- **The test set was used for diagnosis**, by several passes and many times. Results taken from
  this research are therefore slightly optimistic. The experiments choose on validation only.
- **Three seeds per setup.** They show a difference of about 0.03 mph, not one of 0.01.
- **Some measurements are partial.** The extra-steps repair was tried on three models with about
  30 steps. The probes for unused information (note 04) cover METR-LA seed 42 and PEMS-BAY seeds
  42 and 43. The test of STEP's encoder used a few hundred windows.
- **Some sources are weak.** City-Scale-AI and SpeedCast-LA are small projects without review or
  raw logs for every number. Many papers do not say how many runs are behind a value.
- **Not read:** papers behind a paywall, among them LHMformer. Its tables come from its
  repository.

## 8. Corrections to the notes

The notes are kept as written. These points in them are out of date or wrong:

| Note | It says | Correct |
|---|---|---|
| 01 | V19 has 2.897 at 30 minutes under MegaCRN's rule | 2.904. Corrected in the data file |
| 01 | LMHR, ST-MambaSync and ST-MLP are not peer-reviewed | They were already published in journals. Corrected in the data file, and counted on the [leaderboard](../../leaderboard.md) |
| 02 | SpeedCast-LA has no test result | It has: 2.650 / 2.962 / 3.335, average 2.931 |
| 02, 09 | The standard deviation of V19's METR-LA input scaler is 19.50 | 19.49 |
| 02, 08 | V19's speed without `--compile` is unknown | Measured once on an L4 GPU: 109 against 87 ms per step (PEMS-BAY) |
| 03 | Nobody has tried pre-training on a STAEformer for METR-LA | City-Scale-AI has, and it made the model worse |
| 04 | Decoupled blocks add 900,307 (METR-LA) and 904,083 (PEMS-BAY) weights | 876,747 and 880,523 in the package. The other 23,560 weights of the prototype had no effect on the forecast |
| 05 | The fault in compiled LayerNorm chains ends with PyTorch 2.13.0 | It is still in 2.14.1 and repaired in 2.15.0 |
| 05, 09 | The PyTorch version of the V19 runs was not recorded | It was for the second session: 2.11.0, on an A100-SXM4-80GB |
| 05 | The bias is mostly an accident of when the weights were saved | The equal shape and direction in 11 models speak against that |
| 06 | History must be fed as differences, which doubles its value | Only with a short fit. With a longer one both forms are equal |
| 09 | The weights of the road-graph and weather runs are missing | They are stored with the other runs |

## 9. Files

- [experiments.md](experiments.md): what was run, the decision rules and the results.
- [results/experiments_2026_12.json](../../../results/experiments_2026_12.json): every run of stages B to H and J with its options
  and metrics.
- [results/transfer_2026_12.json](../../../results/transfer_2026_12.json): the errors of stage I, Cape Town and Maputo.
- [notes/](notes): the nine research notes.
- [data/leaderboard.json](data/leaderboard.json): 232 published results and re-runs, with sources
  and remarks.
- [data/forecast_bias_by_speed.csv](data/forecast_bias_by_speed.csv): data behind the figure.
- [data/pairs_of_two.json](data/pairs_of_two.json): errors of the averages of two networks, for every pair of trainings.
- [inside/](inside/README.md): measurements inside the trained networks on METR-LA, with maps, logs and scripts.
- [stage_j/](stage_j/README.md): V20 by day and by traffic state, and measurements inside the networks on PEMS-BAY, with
  intervals, maps and scripts.
