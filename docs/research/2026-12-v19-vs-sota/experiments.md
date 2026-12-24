# Experiments after the December 2026 research

What was trained, how it was judged, and what came out. The plan was written before the first run. The reasons
are in the [report](README.md).

**Status, 24 December 2026: all stages are done.** What came out, in short ([all results](#results)):

1. **What went wrong?** `--compile`. PyTorch 2.11.0 compiled a wrong training pass for V19.
2. **How good is V19 without the fault?** Average test error 2.925 instead of 2.979 on METR-LA, 1.542 instead
   of 1.583 on PEMS-BAY, and 1.469 instead of 1.525 on PEMS-BAY with lags.
3. **Can its network get better?** Not with the changes tested here. None of them passed.
4. **Does a second network beside it help?** Yes, on both datasets, and three seeds confirm it. D2STGNN about reaches its
   published errors here. Averaged with a single V19 it brings the test error from 2.925 to 2.850 on METR-LA, from
   1.542 to 1.493 on PEMS-BAY, and from 1.469 to 1.440 on PEMS-BAY with history. With one hour of input, though, two
   D2STGNN do at least as well: 2.841 and 1.492.
5. **Cost:** 29 full trainings, six short ones and all checks took about 11.6 hours of rented GPU time and
   USD 5.27, as billed. The limit was 6.00.

## Questions, in order

1. What went wrong when V19 was trained?
2. How good is V19 when it is trained properly?
3. Can its network or recipe get better, above all at 15 minutes?
4. Added after stage D: is an average with another kind of network better than V19 alone?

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
stages B to G.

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
  validation against 2.688 for the ten V19 alone, 0.040 better.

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
networks belong together when days of history are used.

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
    D2STGNN alone had come close to the average of all models. Nothing was chosen with it.

