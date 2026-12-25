# Experiments after the December 2026 research

What was trained, how it was judged, and what came out. The plan was written before the first run. The reasons
are in the [report](README.md).

**Status, 25 December 2026: stages A to J are done.** What came out, in short ([all results](#results)):

1. **What went wrong?** `--compile`. PyTorch 2.11.0 compiled a wrong training pass for V19.
2. **How good is V19 without the fault?** Average test error 2.925 instead of 2.979 on METR-LA, 1.542 instead
   of 1.583 on PEMS-BAY, and 1.469 instead of 1.525 on PEMS-BAY with lags.
3. **Can its network get better?** Not with the changes tested here. None of them passed.
4. **Does a second network beside it help?** Yes, on both datasets, and three seeds confirm it. D2STGNN about reaches its
   published errors here. Averaged with a single V19 it brings the test error from 2.925 to 2.850 on METR-LA, from
   1.542 to 1.493 on PEMS-BAY, and from 1.469 to 1.440 on PEMS-BAY with history. With one hour of input, though, two
   D2STGNN do at least as well: 2.841 and 1.492.
5. **Is D2STGNN better with days of history as input?** A little: 1.467 instead of 1.480 on PEMS-BAY, less than the mark
   that was set before. So the pair of V19 and D2STGNN stays the best choice.
6. **Does a start from California help in a city with little data?** In Cape Town clearly with one week of readings, a little with
   two to four. With nine it makes no difference for the next 12 hours, and 3 to 4% for the next 24. In Maputo, where there are
   only surveys of about an hour, simple smoothing is better than any network.
7. **How sure is the gain of V20?** On the test period it is better than each of its networks in all four settings, with intervals
   that cover days and trainings, and with one hour of input the mean of the three pairs is better on every single test day
   ([stage J](#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside)). On the validation period of METR-LA its
   gain over D2STGNN is not certain. D2STGNN is ahead where traffic slows down, V19 adds most where it stays as it is. Older
   readings as input do not help on METR-LA.
8. **Cost:** stages A to G took 29 full trainings, six short ones, about 11.6 hours of rented GPU time and USD 5.27, stage H 3.1
   hours and USD 1.44, stage I 3.0 hours and USD 1.41, stage J 0.7 hours and USD 0.32. That is USD 8.44 as billed. The limits were
   6.00 for stages A to G, 2.00 for stage H, 1.50 for stage I and 1.50 for stage J.

## Questions, in order

1. What went wrong when V19 was trained?
2. How good is V19 when it is trained properly?
3. Can its network or recipe get better, above all at 15 minutes?
4. Added after stage D: is an average with another kind of network better than V19 alone?
5. Added after stage G: does D2STGNN get better when it also reads yesterday and last week?
6. Added after stage G: are the models of use in another city, with little data of its own?
7. Added after stage I: how sure is the gain of V20, in which traffic does it arise, and what do its two networks rely on?

## Overview

| Stage | What | Runs | GPU hours | USD |
|---|---|---|---|---|
| A | Find the training fault, time the code, freeze the correction for the stored models | 0 | 0.75 | 0.45 |
| B | V19 trained without `--compile`: both datasets, with and without lags, two input scalers | 12 | 4.4 | 2.20 |
| C | Three changes to V19 on METR-LA, one history test on PEMS-BAY | 7 | 2.7 | 1.35 |
| D | More seeds for what works, then one look at the test set | up to 4 | 1.6 | 0.80 |
| | Set-up, idle time, traffic (15%) | | | 0.70 |
| | **Total** | **up to 23** | **about 9.5** | **about 5.50, limit 6.00** |

Stages E and F (D2STGNN on METR-LA and on PEMS-BAY) were added after stage D: one run each, up to 3 GPU hours and USD 1.60,
then up to 2 hours and USD 1.00, inside the same limit.
Stage G, two more seeds of D2STGNN on each dataset, followed on 24 December: four runs, up to 4.4 GPU hours and USD 2.05.
Stage H, D2STGNN with days of history as input, has a limit of its own: three runs, USD 2.00.
Stage I, the test in Cape Town and Maputo, has USD 1.50 more: about a hundred small trainings on a second machine.
Stage J, the closer look at V20, has a limit of its own, too: three trainings and many forecasts, about 2 hours, USD 1.50.

**Where the times come from.** They are calculated, not measured on the card that will be used.
Known: 109 ms per PEMS-BAY step without `--compile` on an L4 GPU, and 64 s per PEMS-BAY epoch
with it on an A100. Planned: 45 s per METR-LA epoch and 80 s per PEMS-BAY epoch at USD 0.50 per
hour, storage included. Stage A corrects this. If an epoch costs more than planned, tests are
dropped in this order: C3, C2, the extra seeds of stage D.

## Rules for every run

1. **Same protocol as [docs/results.md](../../results.md):** 12 steps in, 12 out, same windows,
   same masked error.
2. **Training runs do not read the test set** (`--no-test`). All choices use validation.
3. **All variants are compared after the correction** (below), because it removes most of the seed
   noise. Raw validation errors are written down too.
4. **No `--compile`.** Same PyTorch version as the old runs (2.11.0), so that only one thing
   changes.
5. **Every started run is reported**, also the bad ones, with PyTorch version, GPU and code version.
6. **Neighbouring periods share labels.** Before anything is fitted on a period, its last 23
   windows are left out.
7. **The rules on this page are fixed before the results are known.** A change needs a written
   reason.

**Settings, unless a line says otherwise.** Adam 0.001, batch 16, dropout 0.1, bf16, no clipping,
seed set before the model is built, best validation epoch kept. METR-LA: weight decay 3e-4,
learning rate divided by 10 after epochs 20 and 22, 24 epochs. PEMS-BAY: weight decay 1e-4, after
epochs 10 and 14, 16 epochs. The old runs show no validation gain beyond that point. The short
schedule itself is new.

**Run lists.** [`configs/experiments_2026_12/`](../../../configs/experiments_2026_12) has the exact options of
stages B to H and J. The scripts of stage I read private tables and are not here. Its starting
models, learning rates and schedules are in
[`results/transfer_2026_12.json`](../../../results/transfer_2026_12.json). The rest was not as
above:

- **Every training in Cape Town.** fp32, input scaler without the zeros, weight decay 3e-4, batch 16 (64 at the one station), at
  most 200 epochs, stopped after 30 without a gain. With 1, 2 or 4 weeks the settings found with all data were kept, and the
  training windows were repeated until an epoch had as many steps as with all data (93).
- **Models of the Californian data.** fp32, the same scaler and weight decay, learning rate 0.001, stopped after 10 epochs without
  a gain. Hourly: divided by 10 after epochs 20 and 30, at most 40 epochs. For Maputo: divided by 10 after epochs 10 and 15, at
  most 20 epochs of 1,000 steps.
- **Missing readings.** A model from California kept the input value that it had learned for them.

**The correction.** A network with two hidden layers of 96 and about 13,000 weights, the same for
all sensors. It reads V19's 12 forecasts and the older readings, both minus the last valid
reading, and the distance to the sensor's usual speeds. Its output is added to the forecast and
starts at zero. It is fitted on training windows with absolute error. On PEMS-BAY with lags it
also reads yesterday, last week, a 14-day profile and the training average, never the day of the
target itself.

**Health check.** Share of training readings above the forecast, and the typical miss per speed
band. Healthy: a share between 49% and 51.5%, and no band above 40 mph with a typical miss of more
than 0.15 mph.

## Stage A. What went wrong in training?

On an A100, the card of the old runs, for about 45 minutes.

| Step | What | Expected if all is well |
|---|---|---|
| A1 | Replay two stored models on validation | 2.776 (METR-LA) and 1.530 (PEMS-BAY), within 0.002 |
| A2 | Training loss of all 16 final models with dropout on, four ways: plain and compiled, bf16 and fp32. Compare with the loss the old run recorded in its last epoch | All four equal the record within 0.003 |
| A3 | Gradients on fixed batches with dropout off, the same four ways, weight by weight | Compiled equals plain within 1% in fp32 |
| A4 | 300 more steps at rate 1e-5 from two biased models, plain and compiled | Both remove the bias |
| A5 | Time 300 training steps on both datasets | |
| A6 | Fit and freeze the correction for all stored models, including the road-graph and weather runs. History goes into it only for the PEMS-BAY runs with lags, because it gained nothing on METR-LA | |

| Result | Consequence |
|---|---|
| The compiled pass differs from the plain one | `--compile` is at fault. Remove it from the documentation and mark the old results |
| bf16 differs from fp32 without `--compile` | Train in full precision, about 1.8 times slower |
| Nothing differs | The cause lies elsewhere. Stage B shows whether plain training is healthy |
| A1 is off by more than 0.002 | Stop. Data or environment are wrong |

## Stage B. V19 trained properly

| Id | Setup | Seeds | Question |
|---|---|---|---|
| B1 | METR-LA, V19 as published | 42, 43, 44 | Do we reach the 2.93 of other teams? |
| B2 | METR-LA, input scaler computed without the zeros (58.58 and 12.82 mph instead of 54.41 and 19.49) | 42, 43, 44 | Does the scaler matter? |
| B3 | PEMS-BAY, V19 as published | 42, 43, 44 | Do we reach about 1.54? |
| B4 | PEMS-BAY, V19 with day and week lags | 42, 43, 44 | How far do lags go with healthy training? |

- **Check after the first two runs.** If neither is healthy, stop and look for the cause while the
  GPU is there.
- **Choice of scaler.** B2 wins if its mean validation error is at least 0.010 lower. Otherwise the
  old scaler stays.
- **Correction.** It is kept for new models only if it still gains 0.005 or more on validation.

## Stage C. Can V19 itself get better?

METR-LA with the scaler chosen in stage B, seeds 42 and 43 first. If B2 wins, `--scaler observed` is
first added to the six METR-LA runs of the list.

| Id | Change | Setup |
|---|---|---|
| C1 | **Near steps first.** The loss starts with step 1 and takes in one more step every 2,000 batches. Step 12 arrives in epoch 15 | Learning-rate drops after epochs 24 and 28, 30 epochs |
| C2 | **Decoupled blocks.** Three blocks replace "3 temporal, then 3 spatial" layers. In each, a gate passes on the part of the signal that spreads between sensors. The rest goes through temporal attention. Both parts feed the forecast | As B |
| C3 | **One-day branch.** A small convolution branch reads the last 24 hours, as in LHMformer. Its result is added to the forecast. Such a model must be listed with one day of input | As B |
| C4 | **PEMS-BAY: history correction from unseen days.** V19 with lags is trained without the last 19 training days, forecasts them, and the correction is fitted there | One run, compared with B4 seed 42 |

- **C1 to C3.** A change gets a third seed and a PEMS-BAY run if its two-seed mean is at least
  0.015 better on validation, or at least 0.03 better at 15 minutes without a worse average.
  Otherwise it ends there.
- **Adopted** if three seeds are at least 0.015 better on METR-LA, and PEMS-BAY gets no worse than
  0.005.
- **C4** gets seeds 43 and 44 if it gains 0.005 or more, and is adopted if all three agree.
- **How reliable is this?** With the expected spread between seeds (0.010), a useless change passes
  the 0.015 mark in about 1 of 20 cases. A true gain of 0.02 is found in about 7 of 10.

## Stage D. Final result

1. Extra seeds for the adopted changes, as far as the budget allows.
2. Before the test set is opened, write down the final setups and the members of each average.
3. Score everything once: single models as mean ± standard deviation over seeds, averages of models
   as their own row, and the stored V19 models with the frozen correction. The commands are in
   [docs/architecture.md](../../architecture.md#choosing-on-validation-scoring-test-once).
4. Update [docs/results.md](../../results.md), whatever comes out.

**Extra seeds, decided on 23 December 2026 at 12:53 UTC, before they started.** No change of stage C
passed, so nothing needs a third seed. The four extra runs go to the one question that is still open:
seeds 45 and 46 for B1 and for B2. B2 missed its mark by 0.0002 mph, while three seeds leave an
uncertainty of about 0.005 in that difference. With five seeds each, the same mark (0.010, after the
correction) is applied once more, and that is final. The better setup becomes the main one for METR-LA.

**C3 repeated, decided on 23 December 2026 at 12:58 UTC, before it started.** In C3 the branch took over the
forecast and V19 stopped using its neighbours (see the results), so the test did not answer its question.
In the repeat, called C3b, the branch is added to a finished V19 (B1, seeds 42 and 43). It starts at zero,
and both train on for 7 epochs: V19 at rate 1e-4 and the branch at 1e-3, divided by 10 after epochs 4 and 6.
The control is the same V19 with the same 7 epochs and no branch. The mark stays: 0.015 better than the
control, mean of two seeds.

**Once more without weight decay on the branch, decided at 13:40 UTC.** In C3b the branch stayed at
0.01 mph: weight decay pulls a branch that starts at zero back to zero. The third run, C3c, is C3b with
weight decay only on V19's part. Same control, same mark.

**Final setups, written down on 23 December 2026 at 13:40 UTC, before the test set was opened at 13:41.** All
choices were made on validation.

| | Setup | Seeds | Correction |
|---|---|---|---|
| METR-LA, main | B1 | 42 to 46 | none |
| METR-LA, second row | B2, scaler without zeros | 42 to 46 | none |
| PEMS-BAY, one hour of input | B3 | 42, 43, 44 | none |
| PEMS-BAY, main | B4, day and week lags | 42, 43, 44 | with 14 days of history |
| Stored V19 models | all 16 | as stored | frozen in stage A |

Averages of models, equal weights: the five B1, the five B2, all ten of them (lowest on validation, 2.688),
the three B3, the three B4, and the three seeds of each stored V19 setup. Adding C1, C2 or C4, or mixing B3
and B4, gained 0.001 or nothing on validation, so they stay out. Everything is scored once and reported.

## Stage E. D2STGNN, averaged with V19

**Planned on 23 December 2026 at 15:20 UTC, before its training started.** Stage C did not make V19's network
better, and D2STGNN is still 0.08 mph ahead of it at 15 minutes on METR-LA. It is built differently: it
follows the road graph and moves through time step by step. The question: **is an average of both better than
V19 alone?**

- **Network.** [`d2stgnn.py`](../../../src/visu_predict/d2stgnn.py), written after the authors' code. Before
  training, both get the same weights and must give the same forecasts and gradients.
- **Training.** Once, on METR-LA, seed 42, with the authors' settings: batch 32, Adam 0.002, weight decay
  1e-5, clipping at 5, 79 epochs, learning rate halved after epochs 1, 30, 38, 46, 54, 62 and 70. Near steps
  first: the loss takes in one more step every 6 epochs, so all 12 count from epoch 67 on. Full precision, no
  `--compile`. The epoch with the lowest validation error is kept.
- **Correction.** The rule of stage B: only if it gains 0.005 or more on validation.
- **Is it a better partner than another V19?** One V19 averaged with D2STGNN (mean over the five B1) against
  two V19 averaged (mean over the ten pairs of B1). Equal weights, on validation.
- **Final average.** All ten V19 models of stage D plus D2STGNN. D2STGNN gets the weight among 0, 0.1, ... 1 with
  the lowest validation error, the ten share the rest equally.
- **Mark.** The final average must be at least 0.015 better on validation than the ten V19 alone (2.688),
  the best average so far. A single training says nothing about smaller differences.
- **Test set.** Once, after the choice is written down here: D2STGNN alone, one V19 with D2STGNN (mean over
  the five), and the final average. All three are reported, whatever comes out.
- **Expectation before the run:** a gain with a chance of 55%, most likely 0.02 to 0.06 mph.

**Choice, written down on 23 December 2026 at 16:04 UTC, before the test set was opened for this stage.**

- **D2STGNN without correction.** The correction changes nothing (validation error 2.677 with and without).
- **Final average: weight 0.6 for D2STGNN and 0.04 for each of the ten V19.** It passes the mark: 2.649 on
  validation against 2.688 for the ten V19 alone, 0.039 better.

## Stage F. D2STGNN on PEMS-BAY

**Planned on 23 December 2026 at 16:17 UTC, after stage E and before its training started.** The same question on
PEMS-BAY, where V19 also has a version that reads days of history.

- **Training.** Once, seed 42, one hour of input, with the authors' settings for this dataset. They differ from stage E
  in three points: embeddings of 12 instead of 10, 30 epochs on all steps first, and then a fresh start of the learning
  rate at 0.002 with one more forecast step every 3 epochs. So all 12 steps count again from epoch 64 on. Before
  training, the rate and the number of steps in every epoch are compared with the authors' own training code.
- **Correction.** Two are fitted on training windows. The one without history is used under the old rule, if it gains
  0.005 or more. The one with history (yesterday, last week, the last 14 days) is meant for the average with the V19
  models that read history, and is used there if it gains 0.005 or more.
- **Averages.** One hour of input and history are judged separately, because they are ranked separately:

  | | One hour of input | With history |
  |---|---|---|
  | V19 models | the three B3 | the three B4 with their correction |
  | Partner test, half each | D2STGNN and one V19 against two V19 | the same |
  | Final average | the three V19 and D2STGNN | the same |
  | Best so far on validation | 1.512 | 1.473 |

- **Weight.** As in stage E: the one among 0, 0.1, ... 1 with the lowest validation error.
- **Mark.** At least 0.010 better than the best so far, for each column alone. It is lower than on METR-LA (0.015)
  because the errors are only about half as large.
- **Test set.** Once, after the choice is written down here.
- **Expectation before the run.** D2STGNN alone near 1.25 / 1.57 / 1.88, as another team measured it (its paper: 1.24 /
  1.55 / 1.85). The final averages gain 0.01 to 0.04 with one hour of input and 0 to 0.02 with history.

**Choice, written down on 23 December 2026 at 17:42 UTC, before the test set was opened for this stage.** Both final
averages pass the mark on validation:

| | One hour of input | With history |
|---|---|---|
| D2STGNN | without correction (it gains 0.002) | with the history correction (it gains 0.026) |
| Weights | 0.5 for D2STGNN, 1/6 for each of the three B3 | 0.5 for D2STGNN, 1/6 for each of the three B4 |
| Validation error | 1.483 against 1.512, **0.030 better** | 1.448 against 1.473, **0.025 better** |

## Stage G. More seeds for D2STGNN

**Planned on 24 December 2026 at 12:14 UTC, before its trainings started.** Stages E and F trained D2STGNN once per
dataset, so part of their gain could be luck. Does it hold with three seeds, and how much do the seeds differ?

- **Trainings.** Seeds 43 and 44 on METR-LA and on PEMS-BAY, everything else as in stages E and F. Every run counts, also
  a bad one.
- **What is reported.** D2STGNN: mean ± standard deviation over seeds 42, 43 and 44. V19 + D2STGNN, two models: the three
  pairs with the same seed number, half each, mean ± standard deviation. On PEMS-BAY both with one hour of input and
  with history, where every D2STGNN gets its own history correction.
- **Averages of all models.** The three D2STGNN together get the weight among 0, 0.1, ... 1 with the lowest validation
  error, the V19 models share the rest: the ten on METR-LA, the three B3 or the three B4 on PEMS-BAY.
- **Nothing is chosen between setups,** so there is no mark to reach. The results replace those of one seed on the
  results page, whatever they are.
- **Test set.** Once, after the weights are written down here.
- **Expectation before the runs.** D2STGNN's seeds differ about as much as V19's (0.005 to 0.015). The gain of two models
  over one V19 stays within 0.010 of what stages E and F measured: 0.074 on METR-LA, 0.051 on PEMS-BAY and 0.030 with
  history.

**Choice on validation, written down on 24 December 2026 at 15:08 UTC, before the test set was scored.** Weight of the three
D2STGNN together: 0.8 on METR-LA (validation error 2.623), 0.7 on PEMS-BAY (1.472) and 0.6 on PEMS-BAY with history (1.439).

## Stage H. D2STGNN with days of history, the first test for V20

**Planned on 24 December 2026 at 16:12 UTC, before its trainings started.** On PEMS-BAY V19 gets 0.043 mph better on validation
when it also reads yesterday and last week (B4 against B3). D2STGNN has never been trained that way. So far it gets its history
only from the correction. Can one model do what takes two today?

- **Trainings.** D2STGNN on PEMS-BAY with `--history-lags 288 2016`, seeds 42, 43 and 44, everything else as in stages F and
  G. The older readings are two more channels of every input step. The graphs that are made from each window do not use
  them. As for B4, the windows of the first week drop out (5% of the training windows).
- **Correction.** With 14 days of history, fitted on training windows for every model on its own, as for the three B4.
- **What is reported.** The single models with and without the correction, and the pairs of equal seeds with the three B4,
  half each: mean ± standard deviation. The average of all six, where the three D2STGNN together get the weight among 0,
  0.1, ... 1 with the lowest validation error.
- **Mark 1, the network of V20.** One model with its correction has to be at least 0.015 better on validation than the best
  single model with history so far, which is D2STGNN with the correction alone (1.482; V19 has 1.487). Then D2STGNN with
  history as input becomes the network of V20. Otherwise V20 is today's pair, V19 and D2STGNN with history.
- **Mark 2, the pair.** The average with one V19 replaces today's pair (1.450) if it is at least 0.005 better on validation.
- **Test set.** Once, after the outcome of both marks is written down here.
- **Expectation before the runs.** 1.455 to 1.475 on validation for one model, with a chance of 60% for mark 1 and of 70%
  for mark 2.

## Stage I. From California to Cape Town and Maputo

**Planned on 24 December 2026 at 17:37 UTC,** and written into this file at 18:01 UTC. No model had seen a reading from either
city by then, and of their data only the last reading and the week before had been scored as forecasts.

Does a model that learned on the public Californian data forecast better in a city with little data than the same model trained
only there? How many weeks of local data does it take? The network is V19. D2STGNN needs a road graph, and the Cape Town stations
come without positions.

- **Cape Town, main test.** Hourly mean speeds, April to June 2022, 113 of 127 stations (the others have readings in less than
  half of the training hours), 19% of the readings missing. 12 hours in, 12 hours out, split 70 / 10 / 20 in time as everywhere.
- **Cape Town, one station.** Four lanes in steps of 5 minutes, one month of 2025. Reported, without a goal.
- **Maputo.** Traffic surveys: 45 blocks of about an hour at 16 sites, mean speeds per road section in steps of 5 minutes.
  Forecasts for 5 to 30 minutes from at least 30 minutes of readings. Each site is forecast by models that never saw it.
- **Compared.** *Transfer*: V19 trained on hourly means of METR-LA or PEMS-BAY, new station vectors, all weights trained further.
  *Frozen*: only the station vectors are trained. *Scratch*: the same network from random weights. All three get the same search
  on validation (three learning rates, two schedules). *Zero*: a V19 without station vectors, not trained in the city at all.
  Simple forecasts: last reading, mean of the same hour and weekday, one week earlier; in Maputo also the mean of 30 minutes,
  smoothing and a linear model.
- **Little data.** Everything again with the last 1, 2 and 4 weeks of the training period. Validation and test hours stay the
  same, and nothing of the weeks left out is used, neither for the scaler nor for the means.
- **Goal 1.** Cape Town with all local data (about 9 weeks): transfer at least 2% better than scratch on validation, average over
  12 hours and three seeds, and better in every seed.
- **Goal 2.** Cape Town with 2 weeks: transfer at least 5% better than scratch, and better than the mean of the same hour and
  weekday.
- **Goal 3.** Maputo after 15 minutes: the better pretrained variant beats the best simple forecast, and the 95% interval over
  sites excludes zero.
- **Test period of Cape Town.** Once, after the choice is written down here.

## Stage J. V20 by day, by traffic state and from the inside

**Planned on 25 December 2026 at 13:26 UTC, before any of its runs** (measure of J4 changed at 13:29, also before; first script at
13:29:49). The networks of V20 are finished and stay as they are, with one exception (J5). So far they were compared by averages
over whole test periods, and looked into on METR-LA only. This stage asks how sure the gain of V20 is, in which traffic it arises,
and what both networks rely on. [What came out](#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside).

**What is done**

- **J1. Every network forecasts again,** validation and test period of both datasets: V19 and D2STGNN, seeds 42 to 44, in the
  settings below, and their averages of two within each setting (two V19, two D2STGNN, one of each). Check: the recorded MAE of
  every single network (15, 30 and 60 minutes and average) comes back within 0.0005 mph. Kept are the sums of the absolute and
  of the squared errors and the number of readings, by day, forecast step, traffic state and part of the day, and the absolute
  errors by sensor. For every average of two it is also kept how often the two errors have opposite signs, and their squared
  difference. Repeating the last reading is scored as well, for comparison.
- **J2. Inside the networks on PEMS-BAY,** with the [measurements made on METR-LA](inside/README.md): influence maps of V19 and
  D2STGNN with one hour and with older readings as input (60 windows, networks without correction; only the last hour is slowed,
  the older readings stay as they are), V19 with parts that carry no information, its learned vectors and its attention along
  time. Road distances come from the list released with DCRNN. The same scripts measure METR-LA again as a check, and there also
  the maps of the three V19 of J5.
- **J3. D2STGNN with parts that carry no information,** both datasets, the three trainings with one hour, on every fourth
  validation window. Nothing is trained again. What counts is the rise of the average error. One at a time is replaced: the
  vectors of the sensors, of the time of day and of the weekday by their mean; the two road graphs, the learned graph, and all
  three, by a graph in which every sensor listens to all others alike; the weights that the road graphs get from the window by
  even ones; the gate by its mean; the recurrent unit by one that starts anew at every step; attention along time by even
  weights; what each of the two subtractions takes away by its mean.
- **J4. Influence by traffic state,** both datasets, networks with one hour: the maps for slowed sensors in free and in
  congested traffic, from 240 windows. They are drawn like the 60 of J2: at random from the test period, Monday to Friday, last
  reading between 6:00 and 20:00. Only windows count in which the slowed sensor has all twelve readings and the sensor that is
  forecast has its last one. The maps are also kept by the state of the sensor that is forecast.
- **J5. Days of history on METR-LA.** V19 with `--history-lags 288 2016`, seeds 42 to 44, everything else as in B1
  ([stage_j.json](../../../configs/experiments_2026_12/stage_j.json)). As for B4, the windows of the first week drop out (8% of
  the training windows). Corrections with 14 days of history for these three, for B1 with the same seeds and for the three
  D2STGNN.
- **J6. What the correction alone brings.** Corrections with history for the three B3 on PEMS-BAY, so that a V20 can be made
  from corrections only, without older readings as input. On METR-LA the corrections of J5 allow the same. As a control, every
  network of both datasets also gets a correction that is fitted in the same way (60,000 pairs of window and sensor, 10 passes)
  without the four sources of history.

**How it is read**

- **Settings.** V20 is the average of a V19 and a D2STGNN with the same seed, half each. *One hour:* both read the last hour,
  without correction. *History:* V19 with older readings as input, D2STGNN without them, both with the history correction (on
  METR-LA with the V19 of J5). *Older readings for both:* the same with the D2STGNN of stage H, on PEMS-BAY only. *Corrections
  only:* both read the last hour, both have the history correction. *Control:* both read the last hour, both have the control
  correction of J6.
- **What is compared,** in MAE and RMSE, over the whole hour and at 15, 30 and 60 minutes, in every setting and in both periods:
  V20 with each of its networks; one V19 and one D2STGNN (mean of all nine pairs) with two D2STGNN and with two V19 (mean of
  three pairs each); V20 in every other setting with V20 in the setting *one hour*; and the *extra saving*. Averaging two
  networks saves the mean of their errors minus the error of their average. The extra saving is what one of each saves more than
  two D2STGNN. There are many such differences and no correction for their number, so the expectations below name the ones that
  count.
- **Intervals.** An error is always a sum over all readings divided by their number. The variance of a difference is the sum of
  two. *Days:* its variance over 10,000 draws of whole days with replacement, with the networks as they are. A day is the
  calendar day of the reading to be forecast, and every draw has as many days as the period. *Trainings:* the squared standard
  error of the mean over the three pairs of equal seeds. Where pairs share networks, it is the jackknife for two samples of
  three: one of the six networks at a time is left out with all its pairs. The 95% interval uses Student's t with the degrees of
  freedom after Satterthwaite, from 2 for the trainings (in both cases) and the number of days minus 1 for the days. It is never
  narrower than the interval from the trainings alone. A difference counts as resolved if the interval excludes zero. As a
  check, blocks of three calendar days are drawn instead of single days. If they give another answer, this is reported and the
  difference does not count as resolved.
- **Traffic states.** A sensor is in free traffic if its speed is at least 75% of the 85th percentile of its training readings
  (without the missing ones), otherwise congested. Two readings count: the last one there is in the hour before the forecast,
  and the one to be forecast. *Free:* both free. *Slowing:* free, then congested. *Congested:* both congested. *Recovering:*
  congested, then free. Where a sensor has no reading in that hour, the state is *unknown*; these cases count in the totals and
  are listed on their own. The share of a state in a gain is its part of the absolute errors that V20 saves, summed over the
  whole hour and the three pairs. Intervals are given for states that occur on at least ten days. Parts of the day: Monday to
  Friday from 6:00 to 9:00 and from 15:00 to 19:00, public holidays included, against all other hours. Day and part of the day
  are those of the reading to be forecast.
- **J2 confirms METR-LA** if, for the six networks with one hour and 30 minutes ahead, (1) the lowest correlation between the
  maps of two trainings of one network lies above the highest between V19 and D2STGNN, (2) sensors at most 5 km away have a
  larger share of the influence in every D2STGNN than in every V19, and (3) the forecast falls more for a slower sensor
  downstream than for one upstream in each network. A sensor's influence on its own forecast is left out everywhere. The share
  in (2) is that of the absolute changes, and the distance is the shorter of the two ways by road. In (3) the mean falls over
  two groups of pairs are compared: a sensor lies downstream if the drive to it is at most 5 km and the way back more than 5 km
  longer, and upstream if it is the other way round. Each point is judged on its own.
- **J4:** with these two groups, the direction of the influence is the angle atan2(downstream, upstream), where both are mean
  falls over all pairs and windows of the group, 30 minutes ahead. It is 45 degrees if both sides count alike, 90 if only
  downstream counts, and more if a slower sensor upstream even raises the forecast. The direction follows the traffic if, in all
  three trainings of a network, it is larger when the slowed sensor is congested at its last reading than when it is in free
  traffic.
- **Mark for J5.** V20 uses history on METR-LA if the average error of the three pairs of equal seeds with history (V19 with
  older readings and correction, D2STGNN with correction) is at least 0.015 lower on validation than that of today's pairs
  (2.658, computed again in J1). Otherwise it stays with one hour.
- **Test period.** The networks of stages B to H have been scored on it before. New on it are the three V19 of J5 and all
  forecasts with the new corrections of J5 and J6. They are scored once: on PEMS-BAY after its validation results stand in the
  log of the runs, on METR-LA after its validation results and the outcome of J5 stand there. No network, correction or weight
  is chosen with the test period. Only one worked example is taken from it, by a fixed rule: V20 with history on PEMS-BAY, seed
  42; of all cases with all 24 readings, free at the last one before the forecast and congested 30 minutes later, the one whose
  error (mean over the twelve steps) is closest to their median and whose four sources of history are known at all steps.

**Expectations before the runs.** If no period is named, the test period is meant. Average MAE is the MAE over the whole hour.

| | Chance |
|---|---|
| The extra saving in average MAE is above zero and resolved in all four settings (METR-LA with one hour; PEMS-BAY with one hour, with history, with older readings for both) | 85% |
| METR-LA, one hour: one of each against two D2STGNN is not resolved in average MAE | 60% |
| METR-LA, one hour: the same at 60 minutes is resolved, in favour of one of each | 65% |
| METR-LA, one hour: more than half of V20's gain over D2STGNN comes from slowing, congested and recovering traffic together | 75% |
| J2: all three points hold on PEMS-BAY | 80% |
| J3: in D2STGNN, even road graphs raise the average error more than an even learned graph, in all three trainings and on both datasets | 60% |
| J4: the direction follows the traffic, in both networks on METR-LA | 60% |
| J5: the mark is reached | 35% |
| J6: the pairs of equal seeds from corrections only are less than 0.010 worse on validation than today's V20 with history (1.450), in average MAE | 60% |
| J6: the control lowers the average MAE on validation by less than 0.003, mean over all 21 networks of both datasets | 80% |

## Not in this round

| Idea | Why not now | Cost |
|---|---|---|
| D2STGNN trained in this pipeline, alone and averaged with V19 | A second network with its own code, not a better V19. It is the best next step if stage C shows that V19's network cannot get better at 15 minutes | about USD 1.20 to 1.60 for one seed on METR-LA |
| Clean history channels by clock time | Only if C4 fails | about USD 0.60 |
| Last epochs on recent weeks only (PEMS-BAY) | Small expected gain (0.005) | about USD 0.10 |
| One model taught by the average of several | Needs the final average first | about USD 0.50 |

**After stage C** the first two conditions are met: V19's network did not get better, and C4 failed. So D2STGNN
came next (stage E). The clean history channels are the candidate after it.

## Results

### Stage A, 23 December 2026: `--compile` spoilt the training

**In short.** With dropout on, `torch.compile` of PyTorch 2.11.0 gives V19 another training pass than
the model that is evaluated. Training makes the weights right for that pass, and they are biased in
use. 13 of the 16 stored models show exactly this.

**A1. Replay.** The stored models give back their validation errors on the rented machine: METR-LA
seed 42 2.7765 (recorded 2.7761), PEMS-BAY seed 42 1.5298 (1.5298).

**A2. Training loss of the final models, dropout on, bf16.** In brackets: share of readings above the
forecast. A finished model should have about 50% there, in the pass it was trained with. Bold: the
pass that fits the old record.

| Stored model | Recorded loss | Plain pass | Compiled pass |
|---|---|---|---|
| METR-LA V19, seed 42 | 2.643 | 2.624 (55.2%) | **2.640 (49.8%)** |
| METR-LA V19, seed 43 | 2.660 | 2.643 (56.9%) | **2.657 (49.7%)** |
| METR-LA V19, seed 44 | 2.691 | 2.679 (58.8%) | see below |
| METR-LA with lags, seed 42 | 2.638 | 2.624 (55.7%) | **2.637 (50.3%)** |
| METR-LA with lags, seed 43 | 2.667 | 2.679 (60.9%) | **2.667 (49.7%)** |
| METR-LA with lags, seed 44 | 2.657 | 2.680 (60.1%) | **2.656 (50.5%)** |
| METR-LA with road graph | 2.679 | 2.648 (58.6%) | **2.674 (50.5%)** |
| METR-LA with weather | 2.455 | **2.453 (50.4%)** | 2.528 (44.0%) |
| PEMS-BAY V19, seed 42 | 1.297 | **1.296 (50.0%)** | 1.408 (40.3%) |
| PEMS-BAY V19, seed 43 | 1.356 | 1.374 (57.4%) | **1.354 (49.8%)** |
| PEMS-BAY V19, seed 44 | 1.341 | 1.357 (60.1%) | **1.341 (49.7%)** |
| PEMS-BAY with lags, seed 42 | 1.356 | 1.373 (58.0%) | **1.355 (49.6%)** |
| PEMS-BAY with lags, seed 43 | 1.365 | 1.383 (58.4%) | **1.363 (50.2%)** |
| PEMS-BAY with lags, seed 44 | 1.352 | 1.368 (56.6%) | **1.351 (50.1%)** |
| PEMS-BAY with road graph | 1.361 | 1.399 (63.6%) | **1.359 (50.5%)** |
| PEMS-BAY with weather | 1.299 | 1.274 (53.2%) | 1.287 (52.6%) |

- **Two models are healthy** and fit the plain pass: PEMS-BAY seed 42 and METR-LA with weather. Why
  their training was spared is not known.
- **Two loose ends.** METR-LA seed 44 showed nothing in the first compiled pass (58.8%), but was
  balanced in all six repeats with an empty compiler cache (50.3%, loss about 0.005 below the
  record). PEMS-BAY with weather fits neither pass.
- **bf16 is not to blame.** Plain bf16 and plain fp32 agree within 0.001 mph.

**A3. Gradients.** With dropout off, the compiled gradients equal the plain ones (0.002% in fp32).
With dropout on, the average over 256 batches differs by as much as a whole gradient (97 and 99% in
the worst tensors), while two plain passes differ by chance only. So the fault needs dropout.

**A4. 300 more training steps at rate 1e-5.** Validation error on 512 fixed windows, and share above
the forecast:

| Stored model | At the start | Plain steps | Compiled steps | Compiled, faulty step off |
|---|---|---|---|---|
| METR-LA seed 44, biased | 2.813 (58.7%) | 2.754 (50.3%) | 2.817 (59.2%) | 2.755 (50.4%) |
| PEMS-BAY seed 43, biased | 1.601 (57.3%) | 1.540 (50.1%) | 1.601 (57.8%) | 1.541 (50.3%) |
| PEMS-BAY seed 42, healthy | 1.530 (49.6%) | 1.529 (50.0%) | 1.573 (61.0%) | not tested |

Ordinary steps repair a biased model. Compiled steps do not, and they spoil a healthy one.

**Which part of the compiler?** Loss of METR-LA seed 44 and PEMS-BAY seed 42, compiled minus plain:

| PyTorch 2.11.0 with | METR-LA | PEMS-BAY |
|---|---|---|
| its own settings | 8.5 points of share, 0.007 mph | 9.7 points, 0.111 mph |
| ordinary random numbers (`fallback_random`) | 0.01 points | 0.00 points |
| no merging of operations (`max_fusion_size=1`) | 0.02 points | 0.04 points |
| **no loop reordering after merging (`loop_ordering_after_fusion=False`)** | **0.02 points** | **0.04 points** |
| no split reductions (`split_reductions=False`) | 8.6 points | 9.7 points |
| no mix-order reduction (the known fault [#193061](https://github.com/pytorch/pytorch/issues/193061)) | 8.7 points | 9.7 points |

So the fault lies in the order of the loops that draw the dropout masks. In small test networks it does
not appear. We found no public report of it.

**Which PyTorch versions?** The same two models, dropout on, bf16, PyTorch's own settings. Training
loss, compiled minus plain:

| PyTorch | METR-LA | PEMS-BAY | With loop reordering switched off |
|---|---|---|---|
| 2.9.1, 2.10.0 | -0.003 | 0.000 | not needed |
| **2.11.0** | **0.007 (8.5 points of share)** | **0.111 (9.7 points)** | right |
| **2.12.1** | **2.318** | **0.860** | still wrong: 0.179 and 0.086 |
| **2.13.0** | **0.565** | **0.711** | still wrong: 1.900 and 1.810 |
| 2.14.1, 2.15.0 | -0.004 | 0.000 | not needed |
| 2.16.0 | -0.002 | 0.000 | not needed |

So the package now switches the step off, and refuses `--compile` with 2.12 and 2.13. With the step
off, version 2.11.0 passed all checks: loss, average gradient with dropout on, and 300 steps.

**A5. Speed on this machine** (A100-SXM4, Xeon Silver 4110 at 2.1 GHz), one run alone, without
`--compile`: 39.5 ms per METR-LA step (61 s per epoch), 42.2 ms per PEMS-BAY step (100 s). `--compile`
saves 9 and 18%. The plan expected 45 and 80 s. METR-LA is hardly faster than PEMS-BAY, because the slow
processor holds both back.

**The machine of stages B and C** is an RTX 5090 with a 5.1 GHz processor: 15.6 ms per METR-LA step and
24.8 ms per PEMS-BAY step, alone. Three runs share it through NVIDIA's sharing service (MPS), which is
25% faster than one after the other. Two runs without it gained 6%.

**A6. Correction of the stored models**, frozen. Validation error, mean of three seeds: METR-LA
2.786 to 2.753, PEMS-BAY 1.575 to 1.541, PEMS-BAY with lags (and 14 days of history) 1.542 to 1.498. The
two healthy models gain nothing.

### Stage B, 23 December 2026: V19 without the fault

**In short.** Trained without `--compile`, V19 is healthy and clearly better on validation: by 0.050 mph on
METR-LA, 0.038 on PEMS-BAY and 0.048 on PEMS-BAY with lags. The seeds also lie much closer together.

Validation error, mean of seeds 42, 43 and 44 (± standard deviation of the average):

| Setup | 15 min | 30 min | 60 min | Average | Old V19 | Old V19, corrected |
|---|---|---|---|---|---|---|
| B1 METR-LA, V19 | 2.457 | 2.757 | 3.135 | **2.736 ± 0.006** | 2.786 | 2.753 |
| B2 METR-LA, scaler without zeros | 2.455 | 2.747 | 3.117 | **2.726 ± 0.006** | | |
| B3 PEMS-BAY, V19 | 1.317 | 1.601 | 1.847 | **1.537 ± 0.005** | 1.575 | 1.541 |
| B4 PEMS-BAY, V19 with lags | 1.298 | 1.561 | 1.773 | **1.494 ± 0.001** | 1.542 | 1.498 |
| B4 with the history correction | 1.291 | 1.554 | 1.762 | **1.487 ± 0.001** | | |

- **Health check after the first two runs:** passed. 50.0% above the forecast in both, largest typical miss
  0.07 (METR-LA) and 0.13 mph (PEMS-BAY). Over all twelve runs the share lies between 48.3 and 50.0%.
- **Choice of scaler.** B2 is 0.0098 better after the correction. The rule asks for 0.010, so the old
  scaler stays, by a hair. Both setups will be scored on the test set, with B1 as the main one.
- **Correction.** Without history it gains nothing any more (-0.001 to 0.001) and is dropped for B1 to B3, as
  planned. With history it gains 0.007 on B4 and stays there.

### Stage C, 23 December 2026: no change makes V19 better

**In short.** None of the three changes passes, and neither does the history test. V19's network stays as
it is. The gain of this round comes from the repaired training.

Validation error after the correction. C1 to C3: mean of seeds 42 and 43, next to B1 (three seeds):

| Setup | 15 min | 30 min | 60 min | Average | Against B1 |
|---|---|---|---|---|---|
| B1, control | 2.454 | 2.759 | 3.139 | 2.736 | |
| C1 near steps first | 2.467 | 2.767 | 3.140 | 2.743 | 0.007 worse |
| C2 decoupled blocks | 2.507 | 2.822 | 3.213 | 2.796 | 0.060 worse |
| C3 one-day branch | 2.595 | 2.973 | 3.378 | 2.927 | 0.190 worse |

- **C1** learns about as well as V19, takes six more epochs, and is not better at 15 minutes either.
- **C2** fits the training months better than V19 (training loss 2.60 to 2.61 against 2.63 to 2.65) and
  forecasts the validation weeks worse. It has 70% more weights and overfits.
- **C3** is worse even in training (2.92 against 2.64), which an added branch should not cause. A check of
  the trained models shows why. The branch makes nearly the whole forecast, and V19's part has all but
  switched off. When the readings of all other sensors are swapped for those of another window, V19's error
  rises by 0.84 mph, but that of the C3 models by only 0.01 to 0.02. So this model hardly looks at its
  neighbours, and C3 says nothing about the use of the last day. Hence the two repeats below.

**C3b and C3c, the branch on a finished V19.** Validation error without correction, mean of seeds 42 and 43:

| Setup | 15 min | 30 min | 60 min | Average | Against the control |
|---|---|---|---|---|---|
| Control: V19 trained on for 7 epochs, no branch | 2.455 | 2.756 | 3.134 | 2.735 | |
| C3b: the same with the branch | 2.455 | 2.757 | 3.133 | 2.735 | 0.000 |
| C3c: no weight decay on the branch | 2.448 | 2.751 | 3.127 | 2.729 | 0.006 better |

In C3b the branch moves the forecast by 0.01 mph, in C3c by 0.28 mph. So C3c is the fair test. The last 24 hours
gain 0.005 and 0.008 mph in the two seeds. The noise of this comparison is below 0.001, as C3b shows, so the gain is
probably real, but it is well below the mark of 0.015.

**C4, PEMS-BAY with lags, seed 42:**

| Setup | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| B4, correction fitted on training days (control) | 1.291 | 1.553 | 1.759 | **1.486** |
| Trained without the last 19 days, no correction | 1.317 | 1.591 | 1.815 | 1.524 |
| The same, correction fitted on training days | 1.311 | 1.586 | 1.803 | 1.518 |
| The same, correction fitted on the 19 unseen days | 1.306 | 1.577 | 1.790 | 1.509 |
| B4 with the correction from the row above | 1.296 | 1.556 | 1.756 | 1.489 |

- Unseen days are the better place to fit a correction: it gains 0.014 there and 0.006 on training days.
- But a model that misses the last 19 days is 0.029 worse to begin with, and on the full model that
  correction gains nothing. So C4 ends here.
- **For use in practice:** leaving out the last 19 days (16% of the training windows) costs 2% in accuracy. The
  test cannot tell whether that is because they are recent or because there is less data. Either way, a
  model in daily use gains from being trained again when new data has come in.

### Stage D, 23 December 2026: the test set

**The scaler question.** With five seeds each, B2 is 0.008 better on validation (2.727 against 2.735). The mark was
0.010, so B1 stays the main setup, and that is final. On the test set they differ by 0.003.

**Test error of the final models**, mean ± standard deviation over seeds:

| Setup | 15 min | 30 min | 60 min | Average | V19 as published |
|---|---|---|---|---|---|
| **METR-LA**, B1, five seeds | 2.641 ± 0.006 | 2.953 ± 0.008 | 3.330 ± 0.012 | **2.925 ± 0.008** | 2.979 ± 0.023 |
| METR-LA, B2, five seeds | 2.636 ± 0.008 | 2.949 ± 0.010 | 3.332 ± 0.018 | 2.922 ± 0.012 | |
| **PEMS-BAY**, B3, three seeds | 1.304 ± 0.006 | 1.604 ± 0.010 | 1.873 ± 0.015 | **1.542 ± 0.010** | 1.583 ± 0.027 |
| **PEMS-BAY with lags**, B4 with correction, three seeds | 1.267 ± 0.002 | 1.533 ± 0.002 | 1.751 ± 0.006 | **1.469 ± 0.002** | 1.525 ± 0.010 |
| The same without correction | 1.272 ± 0.002 | 1.539 ± 0.003 | 1.761 ± 0.006 | 1.475 ± 0.003 | |

**Averages of models:**

| Average of | 15 min | 30 min | 60 min | Average | As published |
|---|---|---|---|---|---|
| METR-LA, the five B1 | 2.605 | 2.909 | 3.275 | 2.882 | 2.937 (three seeds) |
| METR-LA, the five B2 | 2.601 | 2.904 | 3.274 | 2.877 | |
| METR-LA, all ten | 2.599 | 2.901 | 3.267 | 2.874 | |
| PEMS-BAY, the three B3 | 1.290 | 1.581 | 1.836 | 1.519 | 1.545 |
| PEMS-BAY with lags, the three B4 with correction | 1.257 | 1.518 | 1.728 | 1.454 | 1.502 |

**The stored models of version 0.2.0 with the frozen correction**, average test error:

| Setup | As published | With correction | Trained again |
|---|---|---|---|
| METR-LA, three seeds | 2.979 | 2.948 | 2.925 |
| METR-LA with lags, three seeds | 3.035 | 2.995 | |
| METR-LA with road graph, seed 42 | 2.969 | 2.942 | |
| METR-LA with weather, seed 42 | 3.041 | 3.041 | |
| PEMS-BAY, three seeds | 1.583 | 1.550 | 1.542 |
| PEMS-BAY with lags, three seeds | 1.525 | 1.485 | 1.469 |
| PEMS-BAY with road graph, seed 42 | 1.631 | 1.542 | |
| PEMS-BAY with weather, seed 42 | 1.571 | 1.557 | |

- **The question of stage B is answered.** Other teams reach 2.931 to 2.934 with this network on METR-LA. V19
  now has 2.925.
- **Both repairs work.** The correction gives back more than half of what the fault cost, and training again
  gives back all of it.
- **The seeds agree far better.** Their standard deviation fell from 0.023 to 0.008 on METR-LA and from 0.027 to
  0.010 on PEMS-BAY.
- **The road graph is not harmful.** Its old verdict on PEMS-BAY, 0.079 worse than V19, was the fault.
  Corrected, both runs are level with V19: 1.542 against 1.550 and 2.942 against 2.938 (seed 42).
- **Weather still does not help,** and lags still make METR-LA worse.

Where this puts V19 among published models: [docs/results.md](../../results.md#comparison-with-published-models).
Every run with all its numbers: [results/experiments_2026_12.json](../../../results/experiments_2026_12.json).

### Stage E, 23 December 2026: D2STGNN beside V19

**In short.** D2STGNN reaches its published errors in this pipeline. Averaged with V19 it gives the best METR-LA
result up to then, and two models are nearly as good as eleven.

**The network is that of the authors.** With the same weights, both codes give the same forecasts and gradients on
METR-LA windows, to 1e-13 mph and 1e-14 (relative) in double precision. With dropout on, the average and the spread
of 3,840 forecasts agree as well as two series of the authors' own code. The start weights follow the same
distributions. Our version needs 34 ms per training step, theirs 58.

**Training.** 79 epochs in 37 minutes on an RTX 5090, for USD 0.37 with set-up and scoring. The last epoch has the
lowest validation error, 2.677; from epoch 67 on it was never above 2.682. The model is healthy: 50.3% of the
training readings above the forecast, largest typical miss 0.11 mph.

**Validation error**, on which the choice was made:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| One V19 (mean of the five B1) | 2.456 | 2.753 | 3.131 | 2.733 |
| Two V19 averaged (mean of the ten pairs) | 2.437 | 2.731 | 3.103 | 2.711 |
| Ten V19 averaged | 2.420 | 2.708 | 3.072 | 2.688 |
| D2STGNN | 2.369 | 2.699 | 3.133 | 2.677 |
| D2STGNN and one V19, half each (mean over the five) | 2.375 | 2.685 | 3.081 | 2.662 |
| **D2STGNN, weight 0.6, and ten V19** | 2.360 | 2.672 | 3.071 | **2.649** |

- **D2STGNN is a far better partner than another V19.** With it, two models have an error 0.048 mph lower.
- **The exact weight hardly matters.** Between 0.4 and 0.7 the error changes by 0.003.

**Test error**, scored once:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| One V19 (mean of the five B1) | 2.641 | 2.953 | 3.330 | 2.925 |
| Ten V19 averaged | 2.599 | 2.901 | 3.267 | 2.874 |
| D2STGNN | 2.556 | 2.905 | 3.349 | 2.875 |
| D2STGNN as published | 2.56 | 2.90 | 3.35 | |
| D2STGNN and one V19, half each (mean over the five) | 2.554 | 2.882 | 3.281 | 2.851 |
| **D2STGNN, weight 0.6, and ten V19** | 2.538 | 2.868 | 3.272 | **2.837** |

- **The gain is what was expected before the run:** 0.037 mph over the ten V19, in the range of 0.02 to 0.06. It is
  0.061 at 15 minutes and 0.033 at 30. At 60 minutes there is none (0.005 worse).
- **Two models are enough for most of it.** D2STGNN with a single V19 is 0.023 better than ten V19, and 0.014 behind
  all eleven models.
- **Limits.** This is one training of D2STGNN, so how much its seeds differ is not known (V19's differ by 0.008).
  Stage G has two more.

### Stage F, 23 December 2026: D2STGNN beside V19 on PEMS-BAY

**In short.** The same picture as on METR-LA, and it also holds for the version with days of history.

**Checks before training.** With the settings for this dataset, both codes again give the same forecasts and gradients. The
learning rate and the number of forecast steps are the same as in the authors' training code in all 79 epochs, on both
datasets.

**Training.** 79 epochs in 78 minutes on an RTX 5090, for USD 0.68 with set-up and scoring. Lowest validation error in epoch
72; from epoch 64 on it lay between 1.511 and 1.523. After the first 30 epochs it had been 1.539. 51.2% of the training
readings lie above the forecast (healthy). The largest typical miss above 40 mph is 0.154, just over the limit of 0.15.

**Validation error**, on which the choice was made:

| Model | One hour: 15 / 30 / 60 min | Average | With history: 15 / 30 / 60 min | Average |
|---|---|---|---|---|
| One V19 (mean of three) | 1.317 / 1.601 / 1.847 | 1.537 | 1.291 / 1.554 / 1.762 | 1.487 |
| Two V19 averaged (mean of three pairs) | 1.307 / 1.583 / 1.817 | 1.518 | 1.284 / 1.543 / 1.746 | 1.476 |
| Three V19 averaged | 1.303 / 1.577 / 1.807 | 1.512 | 1.281 / 1.539 / 1.740 | 1.473 |
| D2STGNN | 1.270 / 1.574 / 1.840 | 1.511 | 1.257 / 1.550 / 1.790 | 1.485 |
| D2STGNN and one V19, half each (mean over the three) | 1.267 / 1.551 / 1.797 | 1.489 | 1.247 / 1.515 / 1.731 | 1.451 |
| **D2STGNN, weight 0.5, and three V19** | 1.263 / 1.545 / 1.786 | **1.483** | 1.244 / 1.511 / 1.726 | **1.448** |

"With history": the V19 models with lags and their correction, and D2STGNN with the history correction, although it
was trained on one hour of input.

**Test error**, scored once:

| Model | One hour: 15 / 30 / 60 min | Average | With history: 15 / 30 / 60 min | Average |
|---|---|---|---|---|
| One V19 (mean of three) | 1.304 / 1.604 / 1.873 | 1.542 | 1.267 / 1.533 / 1.751 | 1.469 |
| Three V19 averaged | 1.290 / 1.581 / 1.836 | 1.519 | 1.257 / 1.518 / 1.728 | 1.454 |
| D2STGNN | 1.252 / 1.565 / 1.852 | 1.509 | 1.239 / 1.538 / 1.794 | 1.478 |
| D2STGNN and one V19, half each (mean over the three) | 1.252 / 1.549 / 1.816 | 1.491 | 1.226 / 1.498 / 1.727 | 1.439 |
| **D2STGNN, weight 0.5, and three V19** | 1.248 / 1.543 / 1.806 | **1.485** | 1.224 / 1.494 / 1.721 | **1.435** |

- **D2STGNN repeats published numbers here too:** its paper has 1.24 / 1.55 / 1.85, a re-run by another team 1.253 / 1.566 /
  1.881.
- **The gains lie in the expected ranges.** Over the three V19: 0.034 mph with one hour of input (expected 0.01 to 0.04) and
  0.019 with history (0 to 0.02).
- **Two models are nearly as good as four,** 0.006 and 0.004 behind.
- **History can be added after training.** The correction with 14 days of history lowers D2STGNN's test error from 1.509 to
  1.478. That is nearly half of what the lags bring V19 (0.067).
- **Limits.** One training again, so the spread between seeds of D2STGNN is not known. Stage G has two more.

### Stage G, 24 December 2026: three seeds of D2STGNN

**In short.** The gain of stages E and F was not luck. With three seeds the average errors move by at most 0.004 mph. But the
new seeds also show what one seed could not: with one hour of input, a second D2STGNN is worth as much as a V19. The two
networks belong together when days of history are used on PEMS-BAY. On METR-LA they do not, as stage J showed later.

**Training.** Four trainings at once on an RTX 5090, with NVIDIA's sharing service: 166 minutes, where one after the other
would take about 230. USD 1.44 with set-up and scoring. In all four models 50.0 to 50.4% of the training readings lie above
the forecast (healthy). One model exceeds the other limit: METR-LA seed 43 has a typical miss of 0.17 mph around 47 mph
(limit 0.15).

**Validation error**, average over the 12 steps, seeds 42 to 44 (All V19: ten on METR-LA, three on PEMS-BAY):

| Model | METR-LA | PEMS-BAY | PEMS-BAY with history |
|---|---|---|---|
| One V19 | 2.736 ± 0.006 | 1.537 ± 0.005 | 1.487 ± 0.001 |
| One D2STGNN | 2.667 ± 0.010 | 1.510 ± 0.001 | 1.482 ± 0.003 |
| V19 and D2STGNN, half each | 2.658 ± 0.006 | 1.489 ± 0.001 | 1.450 ± 0.001 |
| Three D2STGNN | 2.628 | 1.482 | 1.457 |
| All V19 | 2.688 | 1.512 | 1.473 |
| **All V19 and three D2STGNN** | **2.623** | **1.472** | **1.439** |

**Test error**, scored once. The last column has the average with the single seed of stages E and F:

| Model | 15 min | 30 min | 60 min | Average | One seed |
|---|---|---|---|---|---|
| METR-LA: D2STGNN | 2.557 ± 0.001 | 2.907 ± 0.004 | 3.347 ± 0.002 | 2.875 ± 0.003 | 2.875 |
| METR-LA: V19 and D2STGNN, half each | 2.555 ± 0.003 | 2.884 ± 0.003 | 3.277 ± 0.003 | 2.850 ± 0.003 | 2.851 |
| METR-LA: all models | 2.518 | 2.854 | 3.260 | 2.820 | |
| PEMS-BAY: D2STGNN | 1.256 ± 0.005 | 1.570 ± 0.004 | 1.856 ± 0.004 | 1.512 ± 0.003 | 1.509 |
| PEMS-BAY: V19 and D2STGNN, half each | 1.253 ± 0.001 | 1.551 ± 0.001 | 1.819 ± 0.004 | 1.493 ± 0.002 | 1.491 |
| PEMS-BAY: all models | 1.236 | 1.533 | 1.797 | 1.476 | |
| PEMS-BAY with history: D2STGNN | 1.241 ± 0.004 | 1.541 ± 0.003 | 1.797 ± 0.005 | 1.480 ± 0.002 | 1.478 |
| PEMS-BAY with history: V19 and D2STGNN, half each | 1.227 ± 0.002 | 1.499 ± 0.002 | 1.728 ± 0.002 | 1.440 ± 0.002 | 1.439 |
| PEMS-BAY with history: all models | 1.217 | 1.489 | 1.718 | 1.430 | |

- **The gain over one V19 is as expected:** 0.075 mph on METR-LA, 0.049 on PEMS-BAY and 0.029 with history. Stages E and F
  had 0.074, 0.051 and 0.030.
- **The seeds of D2STGNN lie close together,** on the test set closer than the expected 0.005 to 0.015: 0.003, 0.003 and
  0.002. On validation the spread is 0.010, 0.001 and 0.003.

**Which two models?** Three D2STGNN without any V19 came close to the average of all models. So two of the same kind were
compared with one of each, half each. This was not in the plan and came after the test set had been scored. Nothing was
chosen with it. Average error over all pairs of the three seeds, validation | test:

| | Two V19 | | V19 and D2STGNN | | Two D2STGNN | |
|---|---|---|---|---|---|---|
| | validation | test | validation | test | validation | test |
| METR-LA | 2.713 | 2.898 | 2.658 | 2.850 | 2.639 | 2.841 |
| PEMS-BAY | 1.518 | 1.525 | 1.488 | 1.493 | 1.489 | 1.492 |
| PEMS-BAY with history | 1.476 | 1.458 | 1.450 | 1.440 | 1.464 | 1.462 |

- **With one hour of input V19 adds little to D2STGNN.** On average two D2STGNN are level with one of each on PEMS-BAY and better
  on METR-LA (0.019 on validation, 0.009 on test). At 60 minutes one of each is ahead on both. Beside three D2STGNN, the V19
  models lower the test error by 0.010 and 0.008 mph.
- **With history they need each other:** one of each is 0.018 better than two V19 and 0.022 better than two D2STGNN. All V19 beside
  three D2STGNN bring 0.025.
- **Mixing always gains most over its members** (METR-LA: 0.050 mph, against 0.033 with two D2STGNN and 0.027 with two V19). With
  one hour of input this only makes up for V19 being the weaker of the two.
- **What stage E said about partners stays true:** beside a V19, a D2STGNN helps far more than another V19.

### Stage H, 24 December 2026: D2STGNN with days of history as input

**Outcome on validation, written down at 19:14 UTC, before the test set was scored.** Average over the 12 steps, seeds 42 to 44:

| Model | 15 min | 30 min | 60 min | Average | Mark |
|---|---|---|---|---|---|
| D2STGNN, history only in the correction (stage G) | | | | 1.482 ± 0.003 | |
| D2STGNN with lags | 1.260 | 1.554 | 1.804 | 1.491 ± 0.010 | |
| **D2STGNN with lags and correction** | 1.248 | 1.536 | 1.781 | **1.475 ± 0.006** | 1.467: missed |
| V19 with lags and correction | 1.291 | 1.554 | 1.762 | 1.487 ± 0.001 | |
| V19 with lags and D2STGNN without, both with correction, half each (stage G) | | | | 1.450 ± 0.001 | |
| **V19 and D2STGNN, both with lags and correction, half each** | 1.245 | 1.512 | 1.733 | **1.450 ± 0.002** | 1.445: missed |
| Three D2STGNN with lags and correction | 1.229 | 1.508 | 1.746 | 1.448 | |
| All six, weight 0.7 for the three D2STGNN | 1.229 | 1.497 | 1.723 | 1.437 | |

- **Mark 1 is missed.** With the older readings as input, one model gets 0.007 better than with the correction alone. The mark
  asked for 0.015. So V20, the next version, is today's pair: V19 with lags and D2STGNN without them, both with the history
  correction, half each.
- **Mark 2 is missed.** The pair with the new models is as good as the pair with the old ones.

**Test error**, scored once at 19:15 UTC. The last column has the same model with history only in the correction (stage G):

| Model | 15 min | 30 min | 60 min | Average | Stage G |
|---|---|---|---|---|---|
| D2STGNN with lags | 1.240 ± 0.005 | 1.543 ± 0.012 | 1.803 ± 0.009 | 1.483 ± 0.009 | |
| D2STGNN with lags and correction | 1.231 ± 0.002 | 1.528 ± 0.008 | 1.779 ± 0.010 | 1.467 ± 0.006 | 1.480 |
| V19 and D2STGNN, both with lags and correction, half each | 1.225 ± 0.001 | 1.497 ± 0.002 | 1.726 ± 0.003 | 1.437 ± 0.002 | 1.440 |
| Three D2STGNN with lags and correction | 1.212 | 1.499 | 1.743 | 1.440 | |
| **All six, weight 0.7 for the three D2STGNN** | 1.211 | 1.485 | 1.717 | **1.426** | 1.430 |

- **Small gains everywhere, none as large as asked for.** One model gains 0.013 mph, the pair 0.003 and the average of all six
  0.004. The new average of six has the lowest error on PEMS-BAY in this project.
- **History as input is worth less to D2STGNN than to V19.** V19 gained 0.043 on validation, D2STGNN 0.019 (1.510 to 1.491),
  and most of that it also gets from the correction.
- **The trainings are less even.** The spread over seeds is 0.010 on validation, against 0.001 without lags. Two of the three
  models are outside the limits of the health check: 52.4% and 48.6% of the training readings above the forecast (limits 49 and
  51.5%), and one typical miss of 0.28 mph (limit 0.15).
- **V19 stays in the pair.** Two D2STGNN with lags reach 1.455 on validation and 1.447 on the test set, one of each kind 1.450 and
  1.437. This comparison came after the scoring, and nothing was chosen with it.
- **The expectation before the runs** was 1.455 to 1.475 for one model on validation (1.475), with a chance of 60% for mark 1 and
  70% for mark 2.
- **Cost:** 3.1 hours of an RTX 5090, USD 1.44 as billed. For about 10 minutes another training slowed these three down.

### Stage I, 24 December 2026: from California to Cape Town and Maputo

**In short.** With one week of readings from Cape Town, a V19 that starts from a Californian model is 13% better on validation and
15% better on the test period than one that starts from random weights. With two weeks it is 8% and 4%. With nine it makes no
difference for the next 12 hours, and 4% and 3% for the next 24. Without any training in the city the model fails. In Maputo,
simple smoothing is better than every network.

**Outcome on validation, written down at 21:06 UTC, before the test period of Cape Town was scored.** All errors are in km/h. For
Cape Town they are averages over 12 hours and seeds 42 to 44.

**Chosen on validation** (seed 42, all local data, 19:44 UTC):

| Data | Variant | Starts from | Learning rate | Lowered at epochs |
|---|---|---|---|---|
| Cape Town | Scratch | random weights | 0.001 | 20, 30 |
| Cape Town | Transfer | V19 on hourly means of PEMS-BAY | 0.0003 | 60, 90 |
| Cape Town | Frozen | V19 on hourly means of PEMS-BAY | 0.001 | 60, 90 |
| Cape Town | Zero | V19 on hourly means of METR-LA | | |
| One station | Scratch | random weights | 0.0001 | 60, 90 |
| One station | Transfer | V19 on METR-LA | 0.0001 | 60, 90 |

**Cape Town, validation:**

| Local data | Last reading | Same hour and weekday | Zero | Frozen | Scratch | Transfer | Transfer against scratch |
|---|---|---|---|---|---|---|---|
| All (about 9 weeks) | 6.410 | 2.542 | 5.947 | 2.901 ± 0.019 | 2.219 ± 0.045 | **2.199 ± 0.041** | 0.9% better |
| 4 weeks | 6.410 | 2.556 | | 2.897 ± 0.029 | 2.281 ± 0.015 | **2.226 ± 0.012** | 2.4% better |
| 2 weeks | 6.423 | 2.943 | | 3.050 ± 0.010 | 2.754 ± 0.045 | **2.535 ± 0.044** | 8.0% better |
| 1 week | 6.423 | 3.340 | | 3.299 ± 0.055 | 3.200 ± 0.082 | **2.798 ± 0.038** | 12.6% better |

- **Goal 1 is missed.** With all local data, transfer is 0.9% better than scratch and better in two of three seeds. The goal
  asked for 2% and every seed.
- **Goal 2 is reached.** With two weeks, transfer is 8.0% better than scratch and 13.9% better than the mean of the same hour and
  weekday.
- **Goal 3 is missed.** In Maputo after 15 minutes the best pretrained variant (transfer) has an error of 2.01 km/h, exponential
  smoothing 1.55. The difference is 0.45 km/h, 95% interval over sites 0.03 to 1.25, so the simple forecast is better.

**Test error of Cape Town**, scored once at 21:06 UTC. In brackets: 95% interval, from drawing whole days again:

| Local data | Last reading | Same hour and weekday | Zero | Frozen | Scratch | Transfer | Transfer against scratch |
|---|---|---|---|---|---|---|---|
| All (about 9 weeks) | 6.666 | 3.618 | 6.652 ± 0.200 | 4.022 ± 0.082 | **3.194 ± 0.034** | 3.247 ± 0.111 | 1.6% worse (4.5 worse to 0.9 better) |
| 4 weeks | 6.666 | 3.635 | | 4.062 ± 0.071 | 3.314 ± 0.045 | **3.210 ± 0.046** | 3.1% better (0.7 to 5.7) |
| 2 weeks | 6.666 | 4.336 | | 4.327 ± 0.046 | 3.789 ± 0.050 | **3.629 ± 0.034** | 4.2% better (0.8 to 7.0) |
| 1 week | 6.666 | 4.465 | | 4.462 ± 0.156 | 4.446 ± 0.179 | **3.764 ± 0.008** | 15.3% better (11.4 to 19.0) |

On validation the intervals are 1.1 worse to 3.3 better, 0.7 to 4.1, 6.2 to 10.6 and 7.8 to 18.5%.

The third simple forecast of the plan, the reading of one week earlier, is not in the tables. It is worse than the mean of the
same hour and weekday (2.849 and 4.532 with all data), except on validation with one week of readings. There it has 3.154, which
is also better than scratch. All its errors are in the results file.

- **One week: the start from California is worth it,** in both periods and with every seed. It is worth about one more week of
  readings: transfer with one week has the error of scratch with two (2.798 against 2.754, on the test period 3.764 against 3.789).
- **Two and four weeks: a small gain.** With two weeks it is 4.2% on the test period, so the 5% of goal 2 are reached on
  validation only.
- **Nine weeks: no difference.** Both intervals contain zero. One of the three transfer models is weak on the test period (3.375,
  the others 3.171 and 3.196).
- **More local readings are worth more than a better start.** With one week and random weights the error is 3.200, and 4.446 on
  the test period. The start from California lowers it to 2.798 and 3.764, eight more weeks of readings lower it to 2.219 and
  3.194.
- **All weights have to be trained further.** With only the station vectors trained (frozen), the model is about as good as the
  mean of the same hour and weekday with one or two weeks, and 11 to 14% worse with four or nine. Not trained in the city at all
  (zero), it is about as bad as repeating the last reading.
- **With all data both kinds of V19 beat the simple forecasts.** The best of those, the mean of the same hour and weekday, has 2.542
  and 3.618. The roads are fast, 90.5 km/h on average, so an error of 2.2 km/h is about 2.4%.
- **The test period is harder for every method.** Heavy rain flooded roads in the city on
  [13 and 14 June 2022](https://www.timeslive.co.za/news/south-africa/2022-06-14-cape-roads-flooding-as-heavy-rains-herald-winter-season/),
  and 16 June is a public holiday. On 13 June the traffic was 6.5 km/h slower than usual. Without 13 to 16 June, transfer is 1.1%
  worse than scratch with all data, and 0.8, 1.9 and 14.6% better with four weeks, two weeks and one. These four days explain
  about half of the difference: with all data, transfer has 2.71 without them, against 2.20 on validation and 3.25 on the whole
  test period.
- **"One week" is not all it takes.** Every trained model also used the nine days of the validation period, to decide when to
  stop. For transfer the best moment came after 200 to 400 steps with one or two weeks, and after 1,300 to 2,000 with nine.

**Two more tests in Cape Town**, without a goal, all local data:

| Data | Period | Last reading | Same hour and weekday | Scratch | Transfer |
|---|---|---|---|---|---|
| Hourly, 24 hours in and 24 out | Validation | 6.554 | 2.561 | 2.312 ± 0.013 | **2.224 ± 0.007** |
| | Test | 6.843 | 3.601 | 3.333 ± 0.010 | **3.242 ± 0.033** |
| One station, four lanes, steps of 5 minutes | Validation | 5.972 | 4.900 | 4.141 ± 0.110 | 4.132 ± 0.175 |
| | Test | 5.815 | 5.895 | 4.275 ± 0.049 | **4.210 ± 0.024** |

For 24 hours transfer is better even with nine weeks, by 3.8% and 2.7% and in every seed. It also beats the mean of the same hour
and weekday, by 13% and 10%.

**Maputo**, 16 sites, each forecast by models that never saw it. The network here is V19 without station vectors. Zero and
transfer start from a training on METR-LA in steps of 5 minutes, where the first 1 to 6 steps were missing in half of the windows,
as at the start of a survey. Transfer and scratch are then trained at the other 15 sites. Three of those decide on the learning
rate (0.001 or 0.0001) and the number of epochs (at most 200):

| Forecast | 5 min | 15 min | 30 min | All steps | Without the fastest site |
|---|---|---|---|---|---|
| Last reading | 1.66 | 1.81 | 1.89 | 1.76 | 1.58 |
| Mean of 30 minutes | 1.43 | 1.59 | 1.82 | 1.57 | 1.41 |
| **Exponential smoothing** | 1.40 | 1.55 | 1.76 | **1.53** | 1.38 |
| Ridge regression | 1.41 | 1.57 | 1.79 | 1.54 | 1.38 |
| Zero | 2.48 | 2.70 | 2.91 | 2.65 | 1.62 |
| Transfer | 1.86 | 2.01 | 2.12 | 1.97 | 1.44 |
| Scratch | 1.99 | 2.12 | 2.25 | 2.10 | 1.63 |

- **One site makes most of the gap.** Traffic there is much faster than at the others. Transfer, trained at the slower sites,
  misses it by 6.74 km/h, smoothing by 2.83. Without it, transfer (1.44) beats the last reading (1.58), but not the other three
  simple forecasts (1.38 to 1.41).
- **Surveys of about an hour are too short.** Within an hour the speeds mostly scatter around one level, so a smoothed level is hard
  to beat. V19 needs the pattern of the day, and that takes readings over days.
- **The start from California helps a little here too.** Transfer is better than scratch at 13 of the 16 sites.

**What follows for a new city.** Collect readings without breaks: at least one week to train on, and about another to decide when
to stop. Start from a model of a large network and train all its weights further on these readings
([how](../../architecture.md#transfer-to-another-network)). With two months of readings the start matters little.

- **Runs:** 103 trainings, of which 18 on the Californian data, 63 in Cape Town and 22 at the one station, and the Maputo test with
  three seeds for each of the 16 sites.
- **Cost:** 3.0 hours of an RTX 5090, USD 1.41 as billed.

### Stage J, 25 December 2026: V20 by day, by traffic state and from the inside

**In short.** On the test period V20 is better than each of its two networks in all four settings, with intervals that also cover
the choice of the test days. D2STGNN is ahead of V19 where traffic slows down, V19 adds most where it stays as it is. Averaging
one of each saves 0.011 to 0.016 mph more over its members than averaging two D2STGNN does, but on average over the hour its error
is lower only on PEMS-BAY, and only if V19 also reads older days. On PEMS-BAY, V19 hardly follows the road. The weights of the
learned graph of D2STGNN are almost even and bring nothing. Older readings as input make V20 worse on METR-LA on validation (0.015
mph); on the test period the difference (0.005) is not resolved. Five of the ten expectations came true.

**Check.** The recorded MAE of every network came back within 0.00015 mph (limit: 0.0005). The influence maps and the parts of V19
were measured again on METR-LA and agree with the [earlier ones](inside/README.md): maps within 0.0001 mph, parts within 0.001.

**J1. How sure is the gain?** Differences in average test error, MAE in mph, with 95% intervals over days and trainings. Below
zero, the first is better, and an extra saving is good above zero. Bold: resolved.

|  | METR-LA, one hour | PEMS-BAY, one hour | PEMS-BAY, history | PEMS-BAY, older readings for both |
|---|---|---|---|---|
| V20 against V19 | **-0.075 (-0.093 to -0.057)** | **-0.049 (-0.068 to -0.030)** | **-0.030 (-0.038 to -0.022)** | **-0.032 (-0.043 to -0.022)** |
| V20 against D2STGNN | **-0.025 (-0.035 to -0.014)** | **-0.019 (-0.032 to -0.006)** | **-0.040 (-0.050 to -0.030)** | **-0.030 (-0.041 to -0.018)** |
| One of each against two V19 | **-0.048 (-0.063 to -0.033)** | **-0.032 (-0.041 to -0.022)** | **-0.018 (-0.025 to -0.011)** | **-0.021 (-0.029 to -0.013)** |
| One of each against two D2STGNN | 0.009 (-0.001 to 0.018) | 0.002 (-0.010 to 0.013) | **-0.022 (-0.030 to -0.014)** | **-0.009 (-0.018 to -0.0004)** |
| Extra saving over two D2STGNN | **0.016 (0.010 to 0.023)** | **0.013 (0.008 to 0.019)** | **0.016 (0.014 to 0.019)** | **0.011 (0.009 to 0.013)** |

The same 60 minutes ahead:

|  | METR-LA, one hour | PEMS-BAY, one hour | PEMS-BAY, history | PEMS-BAY, older readings for both |
|---|---|---|---|---|
| V20 against V19 | **-0.051 (-0.074 to -0.028)** | **-0.054 (-0.084 to -0.025)** | **-0.023 (-0.034 to -0.012)** | **-0.026 (-0.046 to -0.005)** |
| V20 against D2STGNN | **-0.070 (-0.080 to -0.060)** | **-0.037 (-0.055 to -0.019)** | **-0.069 (-0.086 to -0.052)** | **-0.053 (-0.071 to -0.035)** |
| One of each against two V19 | -0.017 (-0.034 to 0.001) | **-0.027 (-0.040 to -0.014)** | -0.006 (-0.015 to 0.004) | -0.008 (-0.022 to 0.006) |
| One of each against two D2STGNN | **-0.024 (-0.034 to -0.014)** | -0.006 (-0.024 to 0.012) | **-0.044 (-0.058 to -0.030)** | **-0.026 (-0.041 to -0.012)** |
| Extra saving over two D2STGNN | **0.014 (0.004 to 0.024)** | **0.015 (0.007 to 0.023)** | **0.021 (0.017 to 0.025)** | **0.013 (0.010 to 0.015)** |

- **V20 against its networks.** On the test period it is better on average in all four settings, also in squared error (RMSE lower
  by 0.097 to 0.203 mph, all resolved). With one hour of input it is better than both on each of the 24 test days of METR-LA and
  each of the 37 of PEMS-BAY (mean of the three pairs). With history it beats V19 on 34 of the 37 days and D2STGNN on all of them.
- **Where its gain over D2STGNN is not resolved.** On validation on METR-LA with one hour: -0.010 (-0.024 to 0.005), better on 11
  of 13 days. With the corrections only: -0.005 (-0.020 to 0.011). All other average gains of the four settings on validation are
  resolved. On the test period at 15 minutes with one hour of input: -0.002 (-0.008 to 0.003) on METR-LA and -0.002 (-0.015 to
  0.010) on PEMS-BAY. In the setting *history* on METR-LA (J5): 0.015 (-0.007 to 0.037) on validation, -0.007 (-0.021 to 0.007) on
  the test period; at 15 minutes V20 is worse than D2STGNN there, by 0.024 and 0.012, both resolved.
- **One of each, or two D2STGNN?** With one hour of input the average error does not decide it: on METR-LA two D2STGNN are ahead
  at 15 minutes (by 0.025) and one of each at 60 (by 0.024), on validation two D2STGNN on average, too (by 0.019, resolved). With
  history on PEMS-BAY one of each is better. This comes from the older readings of V19: with the corrections only, so with the
  same history for both, the difference is 0.005 (-0.006 to 0.015) on PEMS-BAY and **0.011 (0.001 to 0.022)** on METR-LA.
- **At 60 minutes** V19 has the lower error in three of the four settings on the test period, resolved only on PEMS-BAY with
  history. On validation it has it in the two settings with older readings, both resolved. Against two networks of the better
  kind, one of each is ahead by 0.006 to 0.017, in no setting resolved on the test period.
- **The extra saving is above zero everywhere:** in all four settings, on average and at every horizon, and in both periods. It is
  so on every single day of the validation and test periods, and at 99 to 100% of the sensors on test. Only one of the 32 values
  is not resolved (METR-LA, 60 minutes, validation). With history on METR-LA it is even 0.025 and 0.030, but V19 is so far behind
  there that two D2STGNN are better by 0.042 and 0.024 (validation and test, resolved).
- **Errors in opposite directions:** one of each in 9.6% of the forecasts on METR-LA and 12.1% on PEMS-BAY, two D2STGNN in 7.8 and
  9.6%, two V19 in 7.2 and 9.1% (one hour of input).
- **Blocks of three days** give another answer than single days for 9 of the 992 differences of the plan, 8 of them on validation,
  and for 3 of the 456 added later. None of them is in a table on this page. The intervals are the wider ones of the two (change
  20 below).
- **Repeating the last reading** of the hour has an error of 4.21 mph on METR-LA and 2.17 on PEMS-BAY. This leaves out the 0.8% of
  the METR-LA readings that have no reading in the hour before. The 5.14 for METR-LA on the [results page](../../results.md)
  includes them and takes every missing last reading as 0 mph.

**J1. In which traffic does the gain arise?** Test error over the whole hour. METR-LA with one hour of input:

| Traffic, from the last reading to the one to be forecast | Readings | V19 | D2STGNN | V20 | V20 against V19 | V20 against D2STGNN |
|---|---|---|---|---|---|---|
| Free, stays free | 81.1% | 1.78 | 1.78 | 1.76 | **-0.02 (-0.03 to -0.01)** | **-0.02 (-0.03 to -0.01)** |
| Slowing: free, then congested | 3.4% | 14.30 | 13.77 | 13.83 | **-0.47 (-0.55 to -0.39)** | 0.07 (-0.02 to 0.15) |
| Congested, stays so | 11.1% | 6.17 | 5.95 | 5.89 | **-0.28 (-0.40 to -0.16)** | -0.06 (-0.14 to 0.02) |
| Recovering: congested, then free | 3.5% | 7.51 | 7.29 | 7.24 | **-0.27 (-0.41 to -0.14)** | -0.05 (-0.25 to 0.16) |

PEMS-BAY with history:

| Traffic, from the last reading to the one to be forecast | Readings | V19 | D2STGNN | V20 | V20 against V19 | V20 against D2STGNN |
|---|---|---|---|---|---|---|
| Free, stays free | 90.6% | 0.98 | 1.00 | 0.97 | **-0.01 (-0.01 to -0.004)** | **-0.03 (-0.03 to -0.02)** |
| Slowing: free, then congested | 1.8% | 10.84 | 10.55 | 10.48 | **-0.36 (-0.42 to -0.29)** | **-0.07 (-0.13 to -0.01)** |
| Congested, stays so | 5.8% | 4.82 | 4.92 | 4.68 | **-0.14 (-0.22 to -0.05)** | **-0.23 (-0.32 to -0.15)** |
| Recovering: congested, then free | 1.8% | 5.80 | 5.37 | 5.39 | **-0.42 (-0.52 to -0.31)** | 0.02 (-0.06 to 0.09) |

- **D2STGNN is ahead where traffic slows down.** Its error there is lower than V19's in all four settings, by 0.29 to 0.53, all
  resolved. In recovering traffic it is lower, too (by 0.22 to 0.61), but this is resolved only on PEMS-BAY with one hour and with
  history. On METR-LA it is also ahead in congestion that stays (0.22, 0.01 to 0.42). On the test period V20 is close to D2STGNN
  where traffic changes (0.07 better to 0.13 worse). On validation it is worse in 4 of the 8 cases, and in two of them this is
  resolved: in slowing traffic on METR-LA (0.26, 0.11 to 0.42) and in recovering traffic on PEMS-BAY with one hour of input (0.16,
  0.01 to 0.31).
- **V19 adds most where traffic stays as it is.** On METR-LA, 71% of what V20 gains over D2STGNN comes from free traffic and 28%
  from congestion that stays. On PEMS-BAY it is 47 and 70%, with history 64 and 34% (more than 100% together means that V20 loses
  a little where traffic changes). On validation the gain on METR-LA comes from free traffic (150%), and congestion that stays
  brings nothing (-10%).
- **Over V19 the gain is spread over all states.** On METR-LA 22% of it comes from free traffic, 41% from congestion that stays,
  and 34% from slowing and recovering traffic, which has only 7% of the readings. On PEMS-BAY it is 51, 15 and 33%, with history
  26, 27 and 47% (4% of the readings).
- **No reading in the last hour** (0.8% of METR-LA, not in the table): V19 4.72, D2STGNN 4.57, V20 4.46, no difference resolved.
- **Rush hours.** On the test period V20 is better than both networks in the rush hours and outside them, in all four settings.
  With one hour of input its error is 3.77 against 2.57 on METR-LA and 2.54 against 1.22 on PEMS-BAY. In the rush hours of the
  METR-LA validation period D2STGNN is ahead (3.82 against 3.83).

These states are defined with the reading to be forecast. That favours a model that readily changes its forecast where the traffic
changed, and a cautious one where it did not. So the errors were also grouped by the last reading alone, which is known when the
forecast is made (added when the results were known):

| Setting | At the last reading | Readings | V19 | D2STGNN | V20 | V20 against V19 | V20 against D2STGNN | V19 against D2STGNN |
|---|---|---|---|---|---|---|---|---|
| METR-LA, one hour | free | 84.6% | 2.29 | 2.27 | 2.25 | **-0.038 (-0.047 to -0.029)** | **-0.018 (-0.022 to -0.014)** | **0.020 (0.010 to 0.031)** |
|  | congested | 14.6% | 6.49 | 6.27 | 6.21 | **-0.277 (-0.339 to -0.216)** | **-0.058 (-0.087 to -0.030)** | **0.219 (0.140 to 0.298)** |
| PEMS-BAY, one hour | free | 92.4% | 1.24 | 1.22 | 1.21 | **-0.035 (-0.050 to -0.021)** | **-0.009 (-0.017 to -0.001)** | **0.027 (0.004 to 0.049)** |
|  | congested | 7.6% | 5.19 | 5.12 | 4.97 | **-0.214 (-0.286 to -0.142)** | **-0.146 (-0.230 to -0.061)** | 0.069 (-0.087 to 0.225) |
| PEMS-BAY, history | free | 92.4% | 1.17 | 1.19 | 1.16 | **-0.015 (-0.020 to -0.011)** | **-0.029 (-0.036 to -0.023)** | **-0.014 (-0.023 to -0.005)** |
|  | congested | 7.6% | 5.05 | 5.03 | 4.85 | **-0.203 (-0.259 to -0.147)** | **-0.173 (-0.233 to -0.114)** | 0.030 (-0.083 to 0.143) |
| PEMS-BAY, older readings for both | free | 92.4% | 1.17 | 1.18 | 1.16 | **-0.018 (-0.025 to -0.011)** | **-0.019 (-0.026 to -0.013)** | -0.001 (-0.015 to 0.012) |
|  | congested | 7.6% | 5.05 | 5.00 | 4.85 | **-0.208 (-0.263 to -0.153)** | **-0.155 (-0.222 to -0.088)** | 0.053 (-0.067 to 0.173) |

- **V20 is better than each of its networks for free and for congested sensors,** in all four settings, and all 16 differences are
  resolved.
- **With one hour of input D2STGNN is ahead of V19 for free sensors, too.** With history on PEMS-BAY it is behind there (by 0.014;
  on validation by 0.003, not resolved): its lead in slowing traffic is paid for with larger errors where the traffic stays free.
  On METR-LA it is ahead for free sensors with history, too (0.050, 0.021 to 0.078).

**J2. Which sensors move a forecast?** Maps of 60 windows, 30 minutes ahead, range over three trainings, networks with one hour of
input:

|  | METR-LA, V19 | METR-LA, D2STGNN | PEMS-BAY, V19 | PEMS-BAY, D2STGNN |
|---|---|---|---|---|
| Fall of the forecast when the sensor's own readings are 10 mph lower (mph) | 2.5 to 2.9 | 3.4 to 3.9 | 6.7 to 7.3 | 7.1 to 7.4 |
| Influence of the other sensors that comes from at most 5 km away (9 and 3% of the pairs) | 29 to 36% | 41 to 45% | 4 to 5% | 27 to 32% |
| from 5 to 10 km (23 and 7%) | 22 to 24% | 27 to 29% | 7% | 13 to 15% |
| from farther away (68 and 89%) | 41 to 48% | 27 to 30% | 88 to 89% | 53 to 60% |
| Mean fall for one sensor at most 5 km downstream (mph) | 0.159 to 0.188 | 0.219 to 0.266 | 0.006 to 0.016 | 0.086 to 0.099 |
| Mean fall for one sensor at most 5 km upstream (mph) | 0.072 to 0.085 | 0.025 to 0.074 | 0.007 to 0.019 | 0.019 to 0.040 |
| Correlation of the maps of two trainings of the same network | 0.76 to 0.82 | 0.69 to 0.74 | 0.22 to 0.33 | 0.55 to 0.56 |
| Correlation with a training of the other network | 0.53 to 0.65 | 0.53 to 0.65 | 0.05 to 0.10 | 0.05 to 0.10 |

Pairs that the list of distances does not contain (65% on METR-LA, 86% on PEMS-BAY) count as farther than 10 km, and a way back
that it does not contain counts as more than 5 km longer. That is so for 194 of the 618 downstream pairs on METR-LA and 1,421 of
the 1,494 on PEMS-BAY. The entries of the list thin out beyond 10 km.

- **Two of the three points of METR-LA hold on PEMS-BAY.** Two trainings of one network are again more alike than one of each, and
  D2STGNN again draws more on near sensors. The third point fails: V19 does not react more to a slower sensor downstream than
  upstream there.
- **V19 hardly follows the road on PEMS-BAY.** Sensors at most 5 km away are 3.5% of the pairs and bring 4 to 5% of the influence.
  Its learned vectors do know the neighbourhood: for 72 to 75% of the sensors, the most similar vector belongs to a sensor at most
  5 km away (by chance 3.5%).
- **Attention across sensors is worth much less there** (next table), and two trainings of V19 agree less on which sensors count.
- **With older readings as input** the picture stays the same on PEMS-BAY, but two V19 are then more alike (correlation 0.46 to
  0.61). On METR-LA the other sensors move the forecasts of the V19 of J5 less than with one hour (in sum by 24 to 32%), but the
  pattern is the same: 29 to 36% of the influence from at most 5 km away, correlation of two trainings 0.78 to 0.84
  ([`maps.json`](stage_j/maps.json)).
- **Attention along time.** On METR-LA the first of the three layers spreads it evenly in all three V19, on PEMS-BAY in none.

**J3. What do the networks rely on?** Rise of the average validation error in mph when one part carries no information, mean and
range of three trainings with one hour of input:

| D2STGNN | METR-LA | PEMS-BAY |
|---|---|---|
| Gate constant | 2.21 (2.00 to 2.34) | 1.00 (0.86 to 1.07) |
| Same vector for all sensors | 1.92 (1.84 to 1.99) | 0.81 (0.77 to 0.90) |
| First subtraction takes away a constant | 1.90 (1.45 to 2.24) | 2.85 (2.11 to 3.76) |
| Second subtraction takes away a constant | 0.83 (0.79 to 0.85) | 1.10 (1.07 to 1.15) |
| Even weights in both road graphs | 1.67 (1.59 to 1.72) | 0.70 (0.68 to 0.72) |
| Road graphs without the weights they get from the window | 0.60 (0.55 to 0.68) | 0.23 (0.23 to 0.24) |
| Even weights in the learned graph | 0.00 (-0.00 to 0.00) | 0.00 (0.00) |
| Even weights in all three graphs | 1.67 (1.59 to 1.72) | 0.70 (0.68 to 0.72) |
| Same vector for all times of day | 0.82 (0.78 to 0.86) | 0.81 (0.76 to 0.88) |
| Same vector for all weekdays | 0.22 (0.21 to 0.23) | 0.17 (0.15 to 0.20) |
| Recurrent unit without memory | 0.10 (0.09 to 0.10) | 0.06 (0.06) |
| Even attention along time | 0.01 (0.01 to 0.02) | 0.00 (0.00 to 0.01) |

| V19 | METR-LA | PEMS-BAY |
|---|---|---|
| Same vectors for all sensors | 1.79 (1.64 to 1.88) | 0.56 (0.54 to 0.58) |
| Even attention across sensors | 1.14 (0.89 to 1.44) | 0.16 (0.13 to 0.18) |
| Even attention along time | 0.16 (0.07 to 0.32) | 0.40 (0.35 to 0.48) |
| Same vector for all times of day | 0.62 (0.58 to 0.65) | 0.66 (0.60 to 0.70) |
| Same vector for all weekdays | 0.22 (0.21 to 0.23) | 0.07 (0.07 to 0.08) |

- **What the learned graph of D2STGNN has learned brings nothing.** With even weights in its place the error changes by 0.0007 mph
  at most, in all six networks. The stored weights say why: the graph is almost even by itself, as if each sensor drew equally on
  204 of 207 sensors, or 321 of 325. So it passes on the mean state of the whole network. Switching this branch off altogether was
  not tested.
- **On METR-LA V19 relies on the other sensors, on PEMS-BAY more on how the last hour went at the sensor itself.** Attention
  across sensors is worth 1.14 and 0.16 mph, attention along time 0.16 and 0.40.
- As before, this shows what a finished network relies on, not what a part is worth in a new training.

**J4. Does the influence follow the traffic?** Mean fall of the forecast 30 minutes ahead when a sensor at most 5 km away is 10
mph slower, by the state of that sensor (240 windows, range over three trainings):

| Network | Slowed sensor | Downstream (mph) | Upstream (mph) | Angle (degrees) |
|---|---|---|---|---|
| METR-LA, V19 | free | 0.051 to 0.056 | 0.044 to 0.055 | 44 to 52 |
| METR-LA, V19 | congested | 0.609 to 0.684 | 0.169 to 0.240 | 69 to 74 |
| METR-LA, D2STGNN | free | 0.078 to 0.104 | -0.052 to 0.032 | 67 to 119 |
| METR-LA, D2STGNN | congested | 0.740 to 1.030 | 0.200 to 0.299 | 68 to 77 |
| PEMS-BAY, V19 | free | 0.004 to 0.007 | 0.005 to 0.014 | 27 to 40 |
| PEMS-BAY, V19 | congested | 0.015 to 0.059 | 0.016 to 0.050 | 43 to 55 |
| PEMS-BAY, D2STGNN | free | 0.024 to 0.028 | -0.002 to 0.020 | 52 to 94 |
| PEMS-BAY, D2STGNN | congested | 0.426 to 0.471 | 0.096 to 0.120 | 76 to 77 |

- **By the rule set before, V19 follows the traffic on both datasets and D2STGNN on neither.** The rule compares angles, not
  sizes. On PEMS-BAY V19 passes it with effects of at most 0.06 mph, and in congestion both sides still count about alike. D2STGNN
  fails it because, in free traffic, a slower sensor upstream slightly raises the forecast in two of its three trainings, so the
  angle is already above 90 degrees.
- **In size, both networks react far more to a congested sensor on METR-LA, on PEMS-BAY only D2STGNN does.** On METR-LA a slowdown
  downstream lowers the forecast by 0.61 to 1.03 mph if that sensor is congested, and by 0.05 to 0.10 mph if it is free. On
  PEMS-BAY it is 0.43 to 0.47 against 0.02 to 0.03 in D2STGNN, while V19 hardly reacts in either state (0.02 to 0.06 against 0.00
  to 0.01).

**J5. Does history help on METR-LA?** Average error, mean of three trainings, V20 in pairs of equal seeds:

|  | V19, validation | D2STGNN, validation | V20, validation | V19, test | D2STGNN, test | V20, test |
|---|---|---|---|---|---|---|
| One hour of input | 2.736 | 2.667 | 2.658 | 2.925 | 2.875 | 2.850 |
| History: older readings as input of V19, correction for both | 2.792 | 2.658 | 2.673 | 2.970 | 2.863 | 2.855 |
| Corrections with history only | 2.731 | 2.658 | 2.653 | 2.917 | 2.863 | 2.842 |
| Control: corrections without history | 2.737 | 2.668 | 2.659 | 2.926 | 2.877 | 2.851 |

- **The mark is missed.** With history V20 is 0.015 mph worse on validation instead of 0.015 better, so it stays with one hour of
  input. The difference is **0.015 (0.001 to 0.028)** on validation and 0.005 (-0.016 to 0.027) on the test period, there not
  resolved.
- **V19 gets worse with the older readings there,** by 0.052 mph on validation (resolved) and 0.047 on the test period (not
  resolved), both before the correction. It does not fit its training period better, either. These runs do not tell why. The older
  readings have the gaps of METR-LA, too, and the first week of the training period drops out.
- **The correction alone helps a little.** It lowers the error of V20 by 0.005 on validation and 0.008 on the test period, both
  resolved.

**J6. What does the correction alone bring?** The same for PEMS-BAY:

|  | V19, validation | D2STGNN, validation | V20, validation | V19, test | D2STGNN, test | V20, test |
|---|---|---|---|---|---|---|
| One hour of input | 1.537 | 1.510 | 1.489 | 1.542 | 1.512 | 1.493 |
| History: older readings as input of V19, correction for both | 1.487 | 1.482 | 1.450 | 1.469 | 1.480 | 1.440 |
| Corrections with history only | 1.512 | 1.482 | 1.468 | 1.512 | 1.480 | 1.466 |
| Control: corrections without history | 1.536 | 1.506 | 1.488 | 1.542 | 1.509 | 1.492 |

- **About half of what history brings.** V20 gains 0.027 mph on the test period from corrections alone, 0.053 when V19 also reads
  the older readings. A correction takes seconds to fit and needs no new training.
- **The gain comes from the history, not from the correction itself,** except in the D2STGNN with older readings. Without the four
  sources of history a correction saves 0.0015 mph on validation and 0.0013 on the test period (mean over all 21 networks). Almost
  all of it comes from the three D2STGNN with older readings, where the control brings 0.010 of the 0.017 mph of the full
  correction. For the other 18 networks it is 0.0001.

**The expectations and what came out:**

| Expectation | Chance | Outcome |
|---|---|---|
| The extra saving in average MAE is above zero and resolved in all four settings | 85% | yes |
| METR-LA, one hour: one of each against two D2STGNN is not resolved in average MAE | 60% | yes: 0.009 (-0.001 to 0.018) |
| METR-LA, one hour: the same at 60 minutes is resolved, in favour of one of each | 65% | yes: -0.024 (-0.034 to -0.014) |
| METR-LA, one hour: more than half of V20's gain over D2STGNN comes from slowing, congested and recovering traffic together | 75% | no: 25% |
| J2: all three points hold on PEMS-BAY | 80% | no: two of three |
| J3: in D2STGNN, even road graphs raise the average error more than an even learned graph, in all three trainings and on both datasets | 60% | yes |
| J4: the direction follows the traffic, in both networks on METR-LA | 60% | no: only in V19 |
| J5: the mark is reached | 35% | no |
| J6: the pairs of equal seeds from corrections only are less than 0.010 worse on validation than today's V20 with history, in average MAE | 60% | no: 0.018 worse |
| J6: the control lowers the average MAE on validation by less than 0.003, mean over all 21 networks of both datasets | 80% | yes: 0.0015 |

- **Files:** the errors, the intervals, the sums of errors by day, the maps of PEMS-BAY and the scripts are in
  [stage_j](stage_j/README.md).
- **Runs and cost:** three trainings and all forecasts and measurements in 0.7 hours of an RTX 5090, USD 0.32 as billed. PyTorch
  2.11.0, package 0.3.1, commit 651fd63.

### Changes to the plan, with reasons

1. **A2:** four models were checked in four ways, the other twelve only in bf16, the precision of
   their training. It saved time.
2. **A3:** the average gradient with dropout on was added before its result was known, because the
   planned test runs without dropout.
3. **After the fault was found:** compiler switches and PyTorch versions were tested, to tell users
   what is safe.
4. **Stage B was started twice.** Three runs at once on the A100 took three to six times as long per
   epoch as one alone. They were stopped after 10, 10 and 3 epochs and are not used. Stage B began
   again from zero on an RTX 5090 with a fast processor.
5. **C3 was repeated twice** (C3b, C3c), because the first two forms of the test did not answer the question.
6. **Four extra seeds went to B1 and B2,** because no change of stage C needed them.
7. **A second look at the METR-LA test forecasts** scored them with the rules of other papers
   ([report, section 5](README.md#5-published-numbers-that-cannot-be-compared-with-ours)). Nothing was chosen with it.
8. **Stage E was added after stage D.** It was the first candidate on the list "Not in this round".
9. **While D2STGNN trained,** its newest state was scored on validation after every epoch, for a live display.
   Nothing was chosen with it.
10. **Stage F was added after stage E,** because the average helped on METR-LA.
11. **Stage G was added after stage F,** to see how much of the gain was luck.
12. **Pairs of the same network were compared after stage G had been scored,** on validation and on the test set. Three
    D2STGNN alone had come close to the average of all models. Nothing was chosen with it. The same was done after stage H.
13. **Stages H and I were added after stage G.** Their goals were written into this file before their first result.
14. **Stage I began on the machine of stage H** and was stopped after about 10 minutes, because it doubled the time per epoch there.
    It then ran on a second machine.
15. **Cape Town was looked at day by day after the test period had been scored,** to see why it is harder than validation. The
    intervals and the errors without 13 to 16 June come from there. The errors in Maputo without the fastest site were also added
    when the results were known. Nothing was chosen with them.
16. **The test with 24 hours in and out in Cape Town** was planned before the first result, without a goal, but was left out of
    the plan on this page.
17. **Stage J was added after stage I,** to see how sure the gain of V20 is, in which traffic it arises, and what its two networks
    rely on. Its rules and expectations were written into this file before its first run.
18. **Added to stage J when its results were known:** V19 against D2STGNN by traffic state and by forecast step, the errors by the
    last reading alone, on how many days and at how many sensors V20 is better and the extra saving is above zero, what older
    readings and the correction bring to a single network, how even the learned graph of D2STGNN is, and a check that the station
    numbers of PEMS-BAY belong to the right columns of its table: sensors at most 1 km apart by road move together (correlation
    0.56 after subtracting the mean of the network, at most 0.07 for 200 shuffled orders,
    [`order_check.txt`](stage_j/order_check.txt)). Nothing was chosen with them.
19. **The measure of J4 was changed three minutes after the plan had been published,** before the first run. The first one,
    (downstream - upstream) / (|downstream| + |upstream|), is always 1 as soon as a slower sensor upstream raises the forecast. Both
    measures give the same four answers.
20. **The intervals of stage J are the wider ones of two,** from single days and from blocks of three days. This was changed when
    the results were known: the plan had meant to print those from single days and to use the blocks only for the answer. But with
    history on PEMS-BAY neighbouring days resemble each other, and single days make the interval too narrow. No answer depends on
    it.
21. **The worked example of stage J is not shown here,** because it consists of readings.
