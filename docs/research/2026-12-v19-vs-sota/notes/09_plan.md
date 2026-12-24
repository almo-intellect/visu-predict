# 09. The plan: what to improve in V19, and which experiments to pay for

> **Superseded.** The experiments that will really be run are in [experiments.md](../experiments.md). This note keeps the reasoning behind them.
>
> Working note of 22 December 2026, kept as written apart from file paths and remarks about the computer and the budget.
> Later corrections are listed in [the report](../README.md#8-corrections-to-the-notes). "FACTS.md" is the fact sheet that the passes started from; its numbers are in [docs/results.md](../../../results.md).
> The scripts named in the note are not in the repository.

Agent: "planner". Written on 23 December 2026, after reading files 01 to 08 of this folder.

**How to read the numbers**

- All errors are mean absolute errors in miles per hour (mph). They are test errors unless a line says "validation". Lower is better.
- "15 / 30 / 60" are minutes ahead, each step taken alone. "Average" pools all 12 steps.
- "Gain" is the drop in error. A positive gain is good.
- "Head" is a small correction network behind a finished, frozen V19. "Lag runs" are V19 with the day and week lags.
- "SD" is the standard deviation between seeds.
- "12-step" means that a model reads only the last hour.
- "Healthy" means that about half of the training readings lie above the forecast, as they should.
- Costs are US dollars for one rented RTX 3090. **Nobody has timed V19 on that card.** Section 7.2 shows the assumption.
- **No rental is approved.** The project owner decides about each one.

---

## 1. Short answer

1. **V19 loses most at 15 minutes, on both data sets.** Against the best values that other teams have confirmed, the gap at 15 / 30 / 60 minutes is 0.143 / 0.105 / 0.039 on METR-LA and 0.099 / 0.082 / 0.047 on PEMS-BAY (12-step models).
2. **The gap has three causes, plus noise.**
   - *A training fault* costs about 0.03 at 15 and 30 minutes and 0.02 at 60, on both data sets.
   - *The network* costs 0.10 / 0.06 / 0.00 on METR-LA and 0.06 / 0.05 / 0.03 on PEMS-BAY.
   - *Missing history* costs nothing on METR-LA. On PEMS-BAY it costs 0.03 / 0.06 / 0.10, and today's lags already bring that back.
   - *Noise* is about ± 0.01 to 0.02 on each three-seed mean.
3. **Start with what is free.** The head lowers the average from 2.979 to about 2.951 (METR-LA) and from 1.583 to about 1.553 (PEMS-BAY). The PEMS-BAY lag runs go from 1.525 to about 1.489. No training is needed.
4. **Then pay for four things.** This is the order of value. Section 7 gives the order of work.
   1. A short GPU test (USD 0.10), and new V19 runs without `torch.compile`.
   2. PEMS-BAY: a head fitted on training days that V19 has not seen.
   3. METR-LA: one D2STGNN run, averaged with V19. Stop there if it does not help.
   4. METR-LA: a scaler computed without the zeros.
5. **Do not pay for changes inside the V19 network now.** Each one promises 0.01 or less. Three seeds cannot show that.
6. **Cost:** about USD 5 if the two large gates stay closed, about USD 8.5 if they open, and at most USD 11.5 if the card is as slow as the slowest published log.
7. **What to expect.** One model: about 2.935 on METR-LA and about 1.48 on PEMS-BAY with history. That is the level of a good STAEformer and of STEP. At 15 minutes on METR-LA only a second kind of network can close the rest of the gap.

---

## 2. Where V19 loses, and why

### 2.1 Models with the same input (last hour)

| | METR-LA 15 / 30 / 60 | PEMS-BAY 15 / 30 / 60 |
|---|---|---|
| V19, mean of three seeds | 2.698 / 3.008 / 3.382 | 1.352 / 1.648 / 1.902 |
| Best value confirmed by another team | 2.555 / 2.903 / 3.343 | 1.253 / 1.566 / 1.855 |
| **Gap** | **0.143 / 0.105 / 0.039** | **0.099 / 0.082 / 0.047** |
| Training fault (what the head gives back) | 0.032 / 0.031 / 0.019 | 0.037 / 0.031 / 0.020 |
| Rest of the recipe (V19 + head against STAEformer trained elsewhere) | 0.014 / 0.014 / 0.020 | 0.005 / 0.002 / 0.001 |
| Network and its own recipe (STAEformer against the leader) | 0.097 / 0.060 / 0.000 | 0.057 / 0.049 / 0.026 |

- **Leaders at 15 and 30 minutes:** D2STGNN, re-run by another team ([arXiv 2308.15464](https://arxiv.org/abs/2308.15464), Table 1).
- **Leader at 60 minutes on METR-LA:** STAEformer, four seeds ([City-Scale-AI](https://github.com/iab131/City-Scale-AI)).
- **Leader at 60 minutes on PEMS-BAY:** TESTAM with 1.85 ± 0.01, re-run by [SAGT](https://arxiv.org/abs/2610.25140), and STAEformer with 1.855 in its authors' own log ([Torch-MTS](https://github.com/XDZhelheim/Torch-MTS)). I use 1.855.
- **FACTS.md shows larger gaps** (0.18 / 0.11 / 0.08 and 0.12 / 0.12 / 0.13). It used MegaCRN's METR-LA row, which is scored by another rule, and PEMS-BAY models with days of history (file 01).
- "STAEformer elsewhere": 2.652 / 2.963 / 3.343 (City-Scale-AI) and 1.310 / 1.615 / 1.881 ([SHR](https://arxiv.org/abs/2610.21414), Table 7).
- V19 + head: file 08, section 4.1.
- **Not all of the last row is architecture.** In D2STGNN's own ablation its training trick, near steps first, is worth 0.06 / 0.06 / 0.03 on METR-LA ([arXiv 2206.09112](https://arxiv.org/abs/2206.09112), Table 5, row "w/o cl").
- **Noise.** The standard error of V19's three-seed mean is 0.018 / 0.012 / 0.009 on METR-LA and 0.023 / 0.016 / 0.010 on PEMS-BAY.

### 2.2 PEMS-BAY against the best confirmed model with long history

| | 15 / 30 / 60 |
|---|---|
| V19 without lags | 1.352 / 1.648 / 1.902 |
| STEP, public log, epoch 98 (one week of input, one seed) | 1.262 / 1.548 / 1.781, average 1.484 |
| **Gap** | **0.090 / 0.100 / 0.121** |
| Training fault | 0.037 / 0.031 / 0.020 |
| Missing history (what the lags give, after the head) | 0.027 / 0.058 / 0.100 |
| **Left for V19 with lags and head** | **0.026 / 0.011 / 0.001** |

- kNN-MTS prints lower values (1.23 / 1.52 / 1.74). They look valid, but nobody has repeated them, and the public files do not allow it (file 07, claim L8).
- On METR-LA long history helps nobody in a convincing way (file 03). It stays out of the plan there.

---

## 3. What I read and what I measured

**Read:** files 01 to 08, the facts sheet, the package code of version 0.2.0, and the price list.

**Published values that this plan leans on. I opened each source again myself.**

| Source | What I read there |
|---|---|
| [arXiv 2308.15464](https://arxiv.org/abs/2308.15464), Table 1 | D2STGNN re-run: 2.555 / 2.903 / 3.350 and 1.253 / 1.566 / 1.881 |
| [arXiv 2310.06119](https://arxiv.org/abs/2310.06119), Table V and section VI-A 3 | D2STGNN averages 2.88 and 1.52. 152.33 and 374.32 s per epoch on an NVIDIA 3090, batch 64, halved if memory runs out |
| [arXiv 2206.09112](https://arxiv.org/abs/2206.09112), Table 5 | D2STGNN's ablation |
| [arXiv 2307.01482](https://arxiv.org/abs/2307.01482), Table II | weaker D2STGNN re-run: 2.74 / 3.08 / 3.47 |
| [arXiv 2610.25140](https://arxiv.org/abs/2610.25140), Tables IV and V | STAEformer 2.99 ± 0.05 and 1.57 ± 0.02 with another recipe |
| [arXiv 2610.21414](https://arxiv.org/abs/2610.21414), Tables 1 and 7 | STAEformer 3.021 ± 0.020 and 1.552 ± 0.008 |
| [Torch-MTS](https://github.com/XDZhelheim/Torch-MTS), `logs/STAEformer/` | the authors' own logs: averages 2.934 and 1.534, about 99 and 277 s per epoch |
| [City-Scale-AI](https://github.com/iab131/City-Scale-AI), `REPORT.md`, `RESEARCH_LOG.md`, `results/disr/` | nine healthy STAEformer runs, best epochs 21 to 24 in the second series |
| [SpeedCast-LA](https://github.com/MorningMartin111/SpeedCast-LA), `reports/models/staeformer-formal-run.json` and `-history.csv`, `reports/final/test_metrics.csv` | one healthy STAEformer run: validation 2.737, test 2.931, about 143 s per epoch |
| [STEP](https://github.com/GestaltCogTeam/STEP/tree/github/training_logs), `STEP_PEMS-BAY.log` | epoch 98 |

Other published numbers come from files 01 to 08.

**Not fully verified, but used here:**

- City-Scale-AI is a student project without review. Its raw training logs are not public.
- D2STGNN's average of 2.91 comes from file 01 (arXiv 2308.12899, Table 5). I did not open that paper.
- PyTorch 2.11.0 for our stored runs is an inference of file 05.
- The speed of V19 on an RTX 3090 is my assumption (section 7.2).

### 3.1 New: seed noise, and whether paired seeds help

SD between seeds on **validation**, because that is where we choose:

| | Raw | After the head |
|---|---|---|
| METR-LA V19 | 0.018 | 0.007 |
| PEMS-BAY V19 | 0.039 | 0.010 |
| PEMS-BAY lag runs | 0.010 | 0.005 |
| City-Scale-AI, healthy METR-LA runs, raw (5 and 4 seeds) | 0.004 and 0.009 | |

On test the SD after the head is 0.014 / 0.005 / 0.010 (file 08). I plan with **0.010**. With three seeds each SD is itself uncertain by a factor of about two or more.

**Paired seeds** (same seed in both arms), from the stored histories:

- *Final level: no help so far.* The difference "lags minus base" at the same seed has an SD of 0.030 (METR-LA) and 0.042 (PEMS-BAY). Unrelated runs would give 0.037 and 0.040.
- *The likely reason.* In version 0.2.0 the seed is set after the model is built (file 02). So "pairs" started from different weights. The lag runs also use fewer windows, so their batch order differs.
- *A hint that it can help.* The base, graph and weather runs with seed 42 share the batch order. Their swings from epoch to epoch go together: correlation 0.56 (METR-LA) and 0.60 (PEMS-BAY), mean of three pairs each. For all other pairs it is about 0.
- **Decision:** set the seed first and use the same seeds in all arms, but plan as if pairing gives nothing. P4 will show how much it really gives.

### 3.2 New: how many seeds a decision needs

| To find a true difference of | Seeds per arm, compared after the head (SD 0.010) |
|---|---|
| 0.030 | 3 |
| 0.024 | 4 |
| 0.020 | 5 |
| 0.015 | 8 |

(t-test, 80% power, two-sided 5%.) Without the head three seeds find only 0.05 to 0.12.

A simple rule is enough for our purpose: *adopt a change if its mean is at least 0.010 better.*

| Seeds per arm | Adopts a useless change | Misses a true gain of 0.02 |
|---|---|---|
| 3 | 11% | 11% |
| 4 | 8% | 8% |

Changes that act on a finished model (heads, last epochs, averages) are compared on the same forecasts. They need no extra seeds.

### 3.3 New: V19 probably needs only half the epochs

- **METR-LA.** Averaged over the seven stored runs without weather, validation is best right after the first rate drop (epoch 21: 2.813) and does not improve again (epoch 46: 2.821). Keeping the best of epochs 21 to 24 loses 0.0035 on average. The outside runs agree: best epoch 23 (authors), 21 (SpeedCast-LA), 22 / 24 / 23 / 21 (City-Scale-AI).
- **PEMS-BAY.** Validation is flat from epoch 11 (1.581) to 31 (1.576). Keeping the best of epochs 11 to 16 loses 0.005 on average.
- **The second drop calms the model.** In the authors' PEMS-BAY log it gives another 0.007 at once.
- **Short schedule for all new runs:** METR-LA drops after epochs 20 and 22, stop at 24. PEMS-BAY drops after 10 and 14, stop at 16. No run has tested it as a whole.

### 3.4 New: an outside timing without `torch.compile`

SpeedCast-LA trained the same network (1,258,932 weights) with bf16, batch 16, zero-padded attention heads like ours and **no** compile. It took about 143 s per METR-LA epoch, validation included, on an RTX 4060 **laptop** card. So plain V19 is affordable on any large card.

### 3.5 New: V19 forecasts lower than a healthy outside run

| METR-LA test, forecast minus reading | 15 / 30 / 60 | Average |
|---|---|---|
| V19 seeds 42 / 43 / 44 | 0.16 / 0.33 / 0.56 (mean) | 0.41 / 0.39 / 0.20 |
| SpeedCast-LA, nearly the same targets | 0.48 / 0.56 / 0.67 | 0.55 |

V19 is about 0.2 mph lower. SpeedCast-LA used bf16 and PyTorch 2.11.0, probably the version of our runs. It did not use compile, and its scaler ignores the zeros. On PEMS-BAY there are no zeros, and the fault exists there as well. **So compile is the main suspect.** This is not proof.

### 3.6 New: does a head work on another model? (PEMS-BAY, validation only)

I fitted the head with history on one half of validation and scored the other half, both ways round. Gain over the clean head (fitted on the model's own training windows):

| Head fitted on | Lag runs | 12-step runs |
|---|---|---|
| the model's **own** forecasts of unseen windows | 0.009 (6 of 6 better) | 0.024 (6 of 6) |
| **another seed's** forecasts of unseen windows | 0.004 (10 of 12 better) | 0.012 (10 of 12) |

- This supports the idea of file 08 (a head for unseen days), but the gain is smaller than file 08 suggests.
- **A head from the healthy seed 42 does not repair a faulty seed** (0.010 worse in one half). Move heads only between models that were trained in the same way.
- This is a diagnosis. It uses validation labels and is not a result.

### 3.7 A head adds nothing to a healthy METR-LA model

City-Scale-AI trained correction networks behind a frozen, healthy STAEformer. The average went from 2.933 to between 2.931 and 2.936 (`results/disr/disr_results.csv`). PEMS-BAY seed 42 shows the same. **So the gains of the head and of better training must never be added.**

---

## 4. Where the notes disagree, and what I decide

| Question | The two sides | Decision and reason |
|---|---|---|
| Is the training fault bad luck or a GPU fault? | File 05: ordinary. File 08: systematic | Treat `torch.compile` as guilty until P2 clears it. 11 of 12 runs are off in the same direction. Two runs stay off after more than 10,000 steps at the lowest rate. Three outside sources without compile reach 2.931 to 2.934 |
| Head or extra training steps? | Files 03 and 06: head. File 05: steps | Head for the stored runs, it is better on 11 of 12. For new runs the quiet last epochs are part of the schedule |
| D2STGNN first or the GPU test first? | Files 01 and 04: D2STGNN. File 08: test | The test first. It costs 10 cents and changes how every later run is trained |
| History as differences or as speeds? | File 06: differences, twice the gain. File 08: no difference after a long fit | File 08. Differences in the head (short fit). Speeds in V19, as today |
| Better history channels now, or first the head on unseen days? | Files 03 and 06 against file 08 | The head first. It costs one short run and tests the same information |
| Stop or drop "bad" seeds? | Files 02 and 06: yes. File 08: no | No. After the head the "bad" PEMS-BAY seed 43 is the best of the three |
| New scaler for METR-LA? | File 02: yes. File 08: little left | Test it once. The control runs are needed anyway, and all eight runs join the average |
| Is V19 a normal STAEformer, or held back? | File 02 leaves it open | Held back, until P4 shows otherwise |

---

## 5. Ranked improvements

**Rule:** expected gain x chance, divided by rental cost. The gain is the average error **beyond the free head**, except in rank 1. "Chance" is my judgement that at least half of the gain is real. It leans on file 08.

| Rank | Improvement | Ids merged | METR-LA gain x chance | PEMS-BAY gain x chance | Cost, USD | Thousandths of a mph per USD |
|---|---|---|---|---|---|---|
| 1 | Correction head, frozen on validation | E-C1, H-C4, A-C1 (frozen), R-C3 | 0.028 x 95% (average of three seeds: 0.017) | 0.030 x 95%, lag runs 0.036 | 0 | free |
| 2 | Average the METR-LA runs we already have | new in file 08 | 0.020 x 70%, average only | 0 | 0 | free |
| 3 | Healthy training: no compile, quiet last epochs, seed set first | R-C2, R-C1, I-C4, L-C3 part 2, "no compile" of I-C2 | 0.017 x 50% | 0.015 x 35% | 1.0 | 14 |
| 4 | Head fitted on days V19 has not seen | new in file 08 | 0 | 0.008 x 50% | 0.16 | 25 |
| 5 | D2STGNN averaged with V19 | L-C1, A-C6 | 0.035 x 55%, average only | 0.005 x 10% | 1.24 | 16 |
| 6 | Last epochs on recent weeks only | new in file 08 | 0 | 0.005 x 25% | 0.05 | 25 |
| 7 | Scaler without the zeros | I-C1, L-C3 part 1 | 0.010 x 35% | 0 | 0.48 | 7 |
| 8 | Clean history channels | E-C3, H-C1 | 0 | 0.008 x 30% | 0.58 | 4 |
| 9 | One model taught by the best average | R-C4 | 0.010 x 20% | 0.007 x 15% | 0.80 | 4 |

- **Why rank 3 comes before 4 and 5.** Both need a healthy V19 to build on. These runs are also the control group for everything else. The cost is that of P2, P3 and P5.
- **Why the scaler test runs before D2STGNN in section 7.** Its runs are the partners that D2STGNN is averaged with.
- **Every paid run is used twice.** It answers its question, and it joins the final average.
- *Rank 1* was measured by four agents with their own code. Its inputs were first chosen on test data, so it must be frozen on validation (P0) before it is reported.
- *Rank 2:* on test, five stored runs average to 2.903 against 2.936 for three seeds. The choice must be repeated on validation. The weights of the graph and weather runs are not in the pack.
- *Rank 5:* five outside re-runs on METR-LA. Two are good (2.555 at 15 minutes, and an average of 2.91). Three have averages of 3.00, 3.01 and 3.05, worse than V19. Even a weak partner gave V19 0.020 on METR-LA (file 08).

---

## 6. Rejected or postponed

| Idea | Why not now |
|---|---|
| Pre-trained history encoder, STEP or STD-MAE style (H-C3) | STEP's encoder explains nothing of V19's error (two tests). City-Scale-AI tried it on a STAEformer: 3.48 to 3.52 at 60 minutes instead of 3.34. One official PEMS-BAY seed costs more than this whole budget |
| Stop bad runs at epoch 10 (E-C7), continue only the best seed (I-C3) | After the head there are no bad seeds. Selection also flatters the result |
| Lookup in the training set (L-C2) | 0.001 beyond the head with history |
| Offset per sensor (R-C3) | The head is better on 11 of 12 runs. Keep it as a health check |
| Direct path from the last readings (E-C2), head trained inside V19 (A-C1 joint) | The head already takes this gain. Seed 42 shows that the network can learn it |
| Decoupled blocks (A-C2), target-time decoder (A-C4) | At most 0.015 expected, 5 to 7% chance. Wait for D2STGNN's result |
| Graph branch (A-C3) | A road graph already failed in V19 once. Most expensive option |
| One-day branch of LHMformer (H-C2) | Its PEMS-BAY result was not repeated. 0.01 or less expected on METR-LA |
| Curriculum in V19 (R-C5), near-range copy (R-C6) | Two of three ablations show 0.01, the size of their noise |
| Missing-reading flags (E-C5, A-C5) | Ceiling 0.030. Flags changed nothing in the head |
| Calendar channels (I-C2) | Two outside projects reach 2.93 without them. Only a fallback in P4 |
| Weight decay groups and GELU (E-C6) | No sign that dead units cost accuracy |
| Weight averaging (E-C4) | Comes free as a by-product of every run. No money of its own |
| Gradient clipping, mixup, Huber or quantile loss, more weight on 60 minutes | Tested by others without a gain (file 05) |
| Weather, road-graph bias | Tested here, no gain |

---

## 7. The first campaign

### 7.1 Rules for all experiments

1. **Same protocol as today.** 12 steps in, 12 out. Same windows, same mask, pooled masked error.
2. **Training runs do not touch the test set.** Today's code scores it at the end of every run. That must be switched off first (section 10).
3. **Choose on validation only**, after the head. The head is fitted on training windows. Raw validation errors are written down too.
4. **Leave out the last 23 windows** of a block before fitting anything on it. Neighbouring blocks share labels.
5. **Blend weights** are fitted on one half of validation and scored on the other, both ways round.
6. **Report every run that was started**, also the bad ones.
7. **Write down** the PyTorch version, the card and the code version of every run.
8. **No `torch.compile`** in this campaign, whatever P2 says.
9. **The rules below are fixed now.** A change needs a written reason before the result is known.

**V19 settings for all new runs, unless a line says otherwise:** Adam 0.001, batch 16, dropout 0.1, masked absolute error, bf16, no clipping, seed set before the model is built. METR-LA: weight decay 3e-4, drops after epochs 20 and 22, 24 epochs. PEMS-BAY: weight decay 1e-4, drops after 10 and 14, 16 epochs. The best validation epoch is kept, as today. A moving average of the weights (0.999) is stored as a free extra.

### 7.2 Time and money

| | Plan | Slow case |
|---|---|---|
| METR-LA, one V19 epoch | 75 s | 99 s |
| PEMS-BAY, one V19 epoch | 190 s | 277 s |
| METR-LA, one D2STGNN epoch | 230 s | 300 s |
| Price per hour, with storage and traffic | USD 0.22 | USD 0.22 |
| Extra for idle time and restarts | 10% | 10% |

- The plan values are **assumptions**. I assume an RTX 3090 is about twice as fast as the laptop card of section 3.4, and that PEMS-BAY takes 2.5 times as long as METR-LA.
- The slow case is the STAEformer authors' log: fp32, plain attention, RTX 5000 Ada.
- D2STGNN: 152 s are published for batch 64 on a 3090. Our batch is 32, so I add half.
- **Which card.** The RTX 3090 has the lowest price per hour (from 0.17, lower quartile 0.20). It is also the only card with a published D2STGNN time. The A100 costs about twice as much per epoch.
- **If waiting time matters**, time an RTX 5090 for ten minutes. The price list gives it 4.5 times the speed score of a 3090 (198 against 44) for 2.5 times the price.

### 7.3 Overview

| Id | What | Runs | GPU hours (slow) | USD (slow) |
|---|---|---|---|---|
| **Stage 0, no rental** | | | | |
| P0 | Freeze the head. Average the stored METR-LA runs | 0 | 0 | 0 |
| **Stage 1, calibration** | | | | |
| P1 | Set-up, replay, timing | 0 | 0.9 (1.0) | 0.22 (0.24) |
| P2 | Does the compiled training pass compute the right thing? | 0 | 0.4 (0.5) | 0.10 (0.12) |
| P3 | Reproduce V19 seed 42 on both data sets | 2 | 1.3 (1.9) | 0.33 (0.46) |
| **Stage 2, screening** | | | | |
| P4 | METR-LA: old scaler against new, 4 seeds each | 7 | 3.5 (4.6) | 0.85 (1.12) |
| P5 | PEMS-BAY lag runs without compile | 3 | 2.4 (3.5) | 0.58 (0.84) |
| P6 | PEMS-BAY: head on unseen days, 1 run, then 2 more | 3 | 2.0 (2.9) | 0.48 (0.71) |
| P7 | PEMS-BAY: last epochs on recent weeks | 3 short | 0.2 (0.2) | 0.04 (0.06) |
| P8 | PEMS-BAY: clean history channels. **Only if P6 fails** | 3 | 2.4 (3.5) | 0.58 (0.84) |
| **Stage 3, second network** | | | | |
| P9a | D2STGNN on METR-LA, one seed | 1 | 5.1 (6.7) | 1.24 (1.61) |
| P9b | Two more seeds. **Only if P9a passes** | 2 | 10.2 (13.3) | 2.47 (3.23) |
| **Stage 4, final** | | | | |
| P10 | The chosen setup with three new seeds, both data sets, then one test | 9 | 6.4 (9.2) | 1.55 (2.21) |
| **Total, everything** | | **33** | **34.9 (47.3)** | **8.44 (11.45)** |
| **Without P6's extra runs, P8 and P9b** | | **26** | **20.9 (28.5)** | **5.06 (6.91)** |

**Suggested limits for the approvals:** calibration USD 1.0, screening 3.5, second network 4.8 (of which 1.6 for the first seed), final 2.5. Together 11.8.

**Waiting time:** about 20 hours with two cards at a time, if everything runs. P9 can start on its own card as soon as P1 is done and the port is checked.

### 7.4 Stage 0: no rental

**P0a. Freeze the head.**

- *Setup.* 26 inputs per sensor and window: the 12 forecasts minus the last valid reading, the 11 older readings minus the last valid reading, and three distances to the sensor's usual speeds. Differences are divided by 5 mph (METR-LA) or 3 mph (PEMS-BAY), the three distances by 10. Two hidden layers of 96 (GELU). The last layer starts at zero, and its output is added to the forecast. About 13,000 weights.
- *Fit.* Every 24th (METR-LA) or 40th (PEMS-BAY) training window, 120,000 random rows, masked absolute error, AdamW 0.002 with a one-cycle rate, weight decay 0.01, batch 2,048, 6 passes, three networks averaged.
- *With history.* 104 more inputs: yesterday, last week, the 14-day profile of the same day type and the training average, all by clock time, all as differences, with flags. 60,000 rows, 10 passes. The day of the target itself is always left out.
- *Choose on validation.* History enters only if it lowers the three-seed mean by 0.005 or more. From `work/challenge-ideas/c6_recent.log`: METR-LA 0.000, so no history. PEMS-BAY lag runs 0.007, so with history, all windows. PEMS-BAY without lags 0.026 with the last 19 training days, so an extra row named "14 days of history".
- *Rule.* Freeze it and save it. Do not score the test set yet. That happens once, in P10.

**P0b. Average the stored METR-LA runs.**

- Get the weights of the graph and weather runs from the owner's storage. Make their validation forecasts.
- *Rule.* Equal weights for all five runs if this is at least 0.005 better on validation than the three seeds, both with the head.

### 7.5 Stage 1: calibration on the rented machine

**P1. Set-up, replay, timing.**

- PyTorch 2.15.0 or later. Run the package tests. Copy the two CSV files, the road graphs and the 12 checkpoints.
- *Replay.* The stored seed-42 checkpoints must give the recorded validation errors: 2.776 (METR-LA) and 1.530 (PEMS-BAY).
- *Timing.* 300 training steps on each data set. Then two processes at once.
- *Rules.* Replay off by more than 0.002: stop and find out why. An epoch longer than 99 s or 277 s: take another machine. Two processes at once give 25% more in total: use that.

**P2. Is the compiled training pass right?** (idea of file 08)

- *Part 1.* PEMS-BAY lag seed 42, the 862 training windows 2,004, 2,044, ... **Dropout on.** Mean loss of five passes, plain and compiled, bf16. Once with PyTorch 2.11.0, once with the campaign's version. An ordinary pass gives 1.382. The old run recorded 1.363.
- *Part 2.* From that checkpoint and from METR-LA seed 44: 300 steps at 1e-5, once plain, once compiled. Measure the share of readings above the forecast on 512 fixed training windows. It starts at 58 to 61% and should end at 49 to 51%.
- *Rule.* Compiled loss more than 0.005 below the plain loss, or compiled steps leave the share above 54% while plain steps bring it to 52% or less: compile is at fault. Then remove `--compile` from the documented commands and mark the old runs. If both parts pass, compile is cleared for later use.

**P3. Reproduce V19 seed 42.**

- One run per data set with the settings of 7.1 (12 steps, no lags, V19's own scaler).
- The stored run cannot be repeated exactly, because its start weights were never recorded. So the test is a range.

| Best validation error of | Stored seeds 42 / 43 / 44 | Pass if at most | Healthy outside runs |
|---|---|---|---|
| METR-LA, epochs 21 to 22 | 2.776 / 2.771 / 2.830 | 2.830 | 2.72 to 2.75 |
| PEMS-BAY, epochs 11 to 12 | 1.541 / 1.611 / 1.601 | 1.611 | about 1.545 |

- *Rule.* Pass: go on, and use both runs as control runs. Fail: one more seed. Fail again: stop and look for the fault on the CPU.

### 7.6 Stage 2: screening on validation

**P4. METR-LA: which scaler?**

- *Change.* Mean and SD from observed training readings only: 58.58 and 12.82 mph instead of 54.41 and 19.50. Nothing else changes.
- *Runs.* Old scaler: seeds 42 (from P3), 43, 44, 45. New scaler: 42, 43, 44, 45.
- *Rule.* Take the new scaler if its mean validation error after the head is at least 0.010 lower. Otherwise keep the old one. In both cases all eight runs join the average.
- *Fallback.* If both means stay above 2.755 (raw), run one seed with the official three input channels before going on.
- *Also measured here:* does the head still help healthy runs? Keep it for METR-LA only if it gains 0.005 or more on the mean.
- *If the new runs are still off* (more than 53% of the training readings above the forecast), compile was not the only cause. Keep the head and say so in the report.

**P5. PEMS-BAY: lag runs without compile.**

- V19 with `--history-lags 288 2016`, seeds 42, 43, 44. A copy of the full state is kept after epoch 14.
- No adoption decision. These are the controls for P6, P7 and P8.
- Reference, validation after the head with history: 1.494 / 1.504 / 1.502 for the stored lag runs (every 6th or 12th window).

**P6. PEMS-BAY: a head for days V19 has not seen.**

- *Change.* Train the P5 model without the last 19 days of the training period (and without 23 windows before them). Let it forecast those days. Fit the head with history there (every 4th window, 10 passes).
- *Compare on validation, seed by seed:*
  - H0: P5 model + head fitted on its own training windows.
  - H1: the shortened model + its own head.
  - H2: P5 model + the head of the shortened model. Allowed only if both models are balanced (49 to 51%).
- *Rule.* Seed 42 first. If H1 or H2 is at least 0.005 better than H0, run seeds 43 and 44. Adopt if the three-seed mean is at least 0.005 better and all three seeds agree.

**P7. PEMS-BAY: finish on recent weeks.**

- *Change.* From each P5 state after epoch 14: three passes at 1e-5 over the last 42 training days, instead of two epochs over all windows.
- *Why it is cheap to decide.* Both branches share 14 epochs. At this rate validation moves by only 0.001 to 0.002 from epoch to epoch.
- *Rule.* Adopt if the mean is at least 0.004 better and all three seeds improve.

**P8. PEMS-BAY: clean history channels. Only if P6 gains less than 0.005.**

- *Change.* Replace the two row-based lags by yesterday, last week and the 14-day profile, by clock time, each with a missing flag. Same training windows as P5.
- *Rule.* Seeds 42, 43, 44. Adopt if the mean after the head is at least 0.010 better.

### 7.7 Stage 3: a second network for METR-LA

**P9. D2STGNN, averaged with V19.**

- *Port.* From BasicTS (Apache-2.0), with the authors' settings: 5 layers, width 32, sensor and time codes of 10, dropout 0.1, k_t 3, k_s 2, chunks of 3 steps, both road graphs. It must have about 0.39 million weights. With copied weights it must give the same output as the original code.
- *Recipe.* Adam 0.002, weight decay 1e-5, batch 32, clipping at 5, fp32. The rate halves after epochs 1, 30, 38, 46, 54, 62 and 70. One more forecast step every 6 epochs. 80 epochs. Our own windows, mask and scoring.
- *Early look after epoch 36,* when steps 1 to 6 are trained: stop if validation at 15 minutes is not better than the mean of the P4 control runs. This saves about USD 0.70. The limit is mild on purpose, because the rate still falls five times after that.
- *Rule for P9b.* Blend: w x D2STGNN + (1 - w) x average of the P4 runs. Try w = 0, 0.25, 0.5 and 0.75, one value for all horizons. Go on with seeds 43 and 44 only if the blend is at least 0.020 better on validation than the V19 average alone.
- *Why 0.020.* A weak partner already gave that much here.
- *Why one weight.* City-Scale-AI found that weights fitted per horizon on validation did worse on the METR-LA test than equal weights.

### 7.8 Stage 4: final runs and one look at the test set

**P10.**

- *Runs.* METR-LA with the chosen scaler. PEMS-BAY 12-step. PEMS-BAY with history (P5, P6 or P8, and P7 if adopted). Seeds 52, 53 and 54, which no choice has seen. That keeps lucky screening seeds out of the reported mean.
- *Before the test set is opened, write down:* the final setups, the members and weights of both averages, and this list of rows.

| Row to report | What it is |
|---|---|
| METR-LA, one model | mean ± SD of three new seeds |
| METR-LA, average | V19 runs, stored variants if P0b passed, D2STGNN if P9 passed |
| PEMS-BAY, one model, 12 steps | mean ± SD of three new seeds |
| PEMS-BAY, one model with history | mean ± SD, with the days of history named |
| PEMS-BAY, average with history | members named |
| Stored V19 runs with the frozen head | from P0a |

- *Rule.* Score everything once. No second attempt, whatever comes out.

---

## 8. When to stop early

| Sign | What to do |
|---|---|
| P1: replay is off by more than 0.002 | Stop. The data or the environment is wrong |
| P3: two seeds are worse than the worst stored run | Stop. Look for the fault without a GPU |
| P1: an epoch takes longer than the slow case | Change the machine, or drop P8 and P9b |
| P4: both arms are no better than the stored runs after the head (2.763 on validation, thinned windows; P0 gives the value on all windows) | The recipe gap cannot be bought. No more V19 training on METR-LA |
| P6: less than 0.005 | At most P8, then no more history work |
| P9: the early look fails, or the blend gains less than 0.020 | No more seeds, no PEMS-BAY run, no D2STGNN ideas inside V19 |
| USD 9 are spent and P10 has not started | Go to P10 with what is there |
| P4 and P5 are healthy, P6 and P9a fail | Go straight to P10. Total about USD 5 |

---

## 9. What to expect, and what a second campaign would add

| Average error | Today | With the free head | After the first campaign (my estimate) | Best confirmed |
|---|---|---|---|---|
| METR-LA, one model | 2.979 | 2.951 | 2.935 (2.92 to 2.95) | 2.88 to 2.91 D2STGNN, 2.93 STAEformer |
| METR-LA, average of several | 2.937 | 2.920 | 2.89 without, 2.86 to 2.88 with D2STGNN | 2.895 (four seeds, City-Scale-AI) |
| PEMS-BAY, one model, 12 steps | 1.583 | 1.553 | 1.535 (1.53 to 1.55) | 1.53 |
| PEMS-BAY, one model with history | 1.525 | 1.489 | 1.48 (1.47 to 1.49) | 1.484 STEP |
| PEMS-BAY, average with history | 1.502 | 1.474 | 1.46 to 1.47 | none |

**A second campaign (about USD 8 to 9), only for what the first one leaves open**

| What | Cost, USD | Condition |
|---|---|---|
| Seven more seeds for each final single model, ten in total. The standard error falls to about 0.003 | 3.6 | wanted for a publication |
| D2STGNN on PEMS-BAY, one seed | 2 to 3 | P9 worked |
| One V19 taught by the final average (R-C4), both data sets, three seeds | 1.0 | the averages are clearly ahead of the single models |
| D2STGNN's decoupled blocks inside V19 (A-C2), METR-LA, three seeds | 0.45 | P9 reached 2.95 or better alone |
| Target-time decoder (A-C4) or one-day branch (H-C2), METR-LA, three seeds each | 0.45 each | money left |

This is where a lasting gain at 15 minutes inside one model could come from. The first campaign shows whether D2STGNN's lead is real in our own pipeline.

---

## 10. Code changes in the package

Written against version 0.2.0. **Defaults keep today's behaviour**, with one exception: the seed is set earlier, which only makes runs repeatable.

| File | Change, option and default | Test |
|---|---|---|
| `benchmark.py` | Call `seed_everything` before `make_model` | two builds with one seed give equal weights |
| `training.py`, `cli.py` | `--skip-test` (off). No test pass, no test numbers in the log | `results.json` has no test entry, `aggregate` still works |
| `training.py`, `cli.py` | `--save-val-predictions` (off), `--save-train-predictions K` (0) with window starts | shapes, starts and labels match the CSV |
| `training.py` | `--health-windows` (0): share of readings above the forecast per epoch, in `history.json` | known offset on synthetic data |
| `training.py` | `--ema` (0): moving average of the weights, scored on validation, own file | equals the plain weights with decay 0 |
| `training.py` | `--init-from`, `--keep-epoch`, `--train-last-days` (off) for P7 | restored state is identical, only the wanted days are used |
| `training.py` | `--curriculum-epochs` (0) and `--warm-epochs` (0): loss on the first h steps | the number of active steps per epoch |
| `training.py` | Write PyTorch version, CUDA, card and code version into `results.json` | keys exist |
| `data.py`, `cli.py` | `--scaler all / observed` (all) | default unchanged to the last digit. With zeros in the data the new mean ignores them. `evaluate` rebuilds the right scaler |
| `data.py`, `cli.py` | `--holdout-days` (0): keep the last days of training out, 23 windows apart | no shared labels, validation and test windows unchanged |
| `data.py`, `cli.py` | `--history-mode lags / clean` (lags) for P8, by clock time, with flags | the day of the target is never used. Correct across the clock change of 12 March 2017 |
| new `calibration.py`, `cli.py` | `visu-predict calibrate RUN`: fit, save and apply the head. `--history`, `--fit-days`, `--fit-from RUN` | starts as "no change". Removes a planted offset. Masked labels have no effect. Save and load give equal results. No test label is read |
| `analysis.py`, `cli.py` | `aggregate --split val`, `ensemble --split val`, `--weights`, and a two-fold weight search | default result as today. Weights add up to one |
| new `d2stgnn.py`, `--model d2stgnn` | Port from BasicTS with its licence notice. Own recipe per data set. Both road graphs from `adj_*.pkl` | about 0.39 million weights. Same output as the original with copied weights. Learns a tiny data set |
| new `tools/gpu_check.py` | P1 and P2 as one script that prints pass or fail | runs on the CPU in a small form |
| `configs/` | `campaign1.json` for the existing `queue` command, `--max-concurrent 1` | the queue file loads |
| `notebooks/` | A Colab launcher for the new commands, because the project is usually trained there | |
| `docs/` | `architecture.md`: the official code feeds three input channels. `DATA.md`: 521 filled PEMS-BAY cells. `results.md`: MegaCRN's METR-LA row uses another scoring rule, and TESTAM's was not confirmed. README: remove `--compile` if P2 fails | |


---

## 11. On the rented machine

1. Choose an on-demand offer with a fast processor and support for CUDA 13.0 or later. Look at the storage price: in the list it runs from 0.13 to 1.00 per GB and month. 30 GB are enough.
2. Copy only the package, the public data and the checkpoints. No keys, no accounts.
3. Run everything through the `queue` command, one run at a time. It continues interrupted runs.
4. Copy the run folder back after every run.
5. **Delete the machine at the end.** Storage is billed as long as it exists, also when it is stopped ([Vast.ai, pricing](https://docs.vast.ai/documentation/instances/pricing)).

---

## 12. Risks

- **The times are guesses.** P1 corrects them within the first hour.
- **The gains overlap.** Head, polish, offsets, direct path and healthy training repair the same fault. If P4 and P5 give healthy runs, the head may add nothing on METR-LA.
- **D2STGNN is hard to repeat,** and the port is the largest piece of code. If it takes too long, move P9 to the second campaign. The rest does not depend on it.
- **The short schedule is new as a whole.** If the P5 runs are worse than the stored lag runs after the head, train one seed with the old schedule.
- **Validation is used many times:** choices, blend weights, the stopping epoch. Expect a slightly smaller gain on the test set.
- **The test set was already scored many times by several agents** while they looked for causes. So the one look in P10 is clean in its choice, but the ideas themselves were partly found on test data.
- **History counts as input.** A model with a 14-day profile must be listed with 14 days, also if only the head reads it.
- **An average is not a single model.** Report it as "average of K runs" and name the kinds of network.
- **Three seeds give a rough SD.** Do not claim a rank from a difference below 0.02.

---

## 13. What contradicts what

- **SAGT against City-Scale-AI, SpeedCast-LA and the authors' log.** STAEformer on METR-LA: 2.99 against 2.93. SAGT changed the recipe and clipped the gradients. P4 shows on which side our own code lands.
- **D2STGNN's re-runs** disagree by 0.17 in the average (2.88 to 3.05).
- **File 08 against my transfer test.** File 08 expects 0.01 to 0.04 from a head on unseen days. For the lag runs I find 0.009 with the model's own forecasts and 0.004 with another seed's. I plan with 0.008.
- **Chance of the clean retrain.** File 08 says 20%, I say 50% on METR-LA. File 08 asks for more than one seed SD beyond the head. I count half of the expected gain, and I add the outside runs of sections 3.4 and 3.5.

## 14. What I could not check

- **Anything on a GPU.** Speed, the compile question, and every expected gain from training.
- **The published number behind each cost.** Only D2STGNN on a 3090 and STAEformer on two other cards are published.
- **The graph and weather runs** on validation. Their weights are not in the pack.
- **D2STGNN's validation curve.** I found no public log. The early look in P9 is therefore my own rule.
- **The short schedule** as a whole.
- **The PyTorch version of the stored runs.** It was not recorded. File 05 inferred 2.11.0.


## 15. Questions for the project owner

1. Which result matters most: one model, or the average of several?
2. May the PEMS-BAY headline use up to 14 days of history?
3. Where are the weights of the METR-LA graph and weather runs?
4. Is a third-party port (D2STGNN, Apache-2.0) welcome in the package?
5. Which rental limits are approved, and in which steps (section 7.3)?

## 16. Files

Folder: `planner/`.

| File | Content |
|---|---|
| `p1_histories.py`, `p1_histories.json` | seed noise, pairing, swings between epochs (3.1) |
| `p3_power.py`, `p3_power.txt` | how many seeds a decision needs (3.2) |
| `p6_schedule.txt` | short schedule on the stored histories (3.3) |
| `p2_bias.py`, `p2_bias.txt` | forecast minus reading for all stored runs (3.5) |
| `p4_transfer.py`, `p4b_transfer.py`, `p4_summary.txt` | head on unseen windows and on other models (3.6) |
| `p5_cost.py`, `p5_cost.txt` | hours, costs, ranking and the split of the gap (2, 5, 7) |
| `tabs.py`, `web/` | papers and logs that I opened again |
