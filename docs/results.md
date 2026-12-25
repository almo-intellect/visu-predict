# Results

All numbers below use the **test split of the standard protocol**:

- 12 input steps forecast the next 12 steps, at 5-minute resolution.
- Windows are split 70/10/20 in time, following DCRNN.
- Zero readings (sensor faults) are excluded from every metric.
- Errors are in mph. Only [In another city](#in-another-city-cape-town-and-maputo) differs: hourly steps in Cape Town, surveys of
  about an hour in Maputo, errors in km/h.

"15 / 30 / 60 min" are horizons 3, 6 and 12; "average" covers all 12 steps.

> **V19 was trained again in December 2026.** The runs of version 0.2.0 had a training fault: they used
> `--compile`, and PyTorch 2.11 compiled a wrong training pass. The network is the same, only its training
> is repaired. The old numbers are [further down](#v19-as-published-in-version-020), the full story is in the
> [experiments of December 2026](research/2026-12-v19-vs-sota/experiments.md).

Rows with ± are the mean and the sample standard deviation over training seeds. V19 was trained with seeds 42 to 46 on METR-LA and
42 to 44 on PEMS-BAY, the [second model](architecture.md#a-second-model-d2stgnn), D2STGNN, with 42 to 44 on both. An "average of
models" scores the mean of their forecasts. All setups were chosen on validation and scored on the test split once. Added
afterwards, and nothing was chosen with them: the comparison in [Which models to average](#which-models-to-average) and, for
METR-LA, the two rows with history. Every run, with its options and metrics, is in
[`results/experiments_2026_12.json`](../results/experiments_2026_12.json). See [Reproducing](#reproducing) to train them again.

## METR-LA (207 sensors)

Test MAE:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| **V19** (5 seeds) | 2.641 ± 0.006 | 2.953 ± 0.008 | 3.330 ± 0.012 | **2.925 ± 0.008** |
| V19, average of the 5 models | 2.605 | 2.909 | 3.275 | 2.882 |
| V19, input scaled without the zeros (`--scaler observed`, 5 seeds) | 2.636 ± 0.008 | 2.949 ± 0.010 | 3.332 ± 0.018 | 2.922 ± 0.012 |
| Average of all 10 models above | 2.599 | 2.901 | 3.267 | 2.874 |
| **D2STGNN**, trained here (3 seeds) | 2.557 ± 0.001 | 2.907 ± 0.004 | 3.347 ± 0.002 | **2.875 ± 0.003** |
| D2STGNN, average of the 3 models | 2.520 | 2.864 | 3.284 | 2.829 |
| **V20**: V19 + D2STGNN (3 pairs) | 2.555 ± 0.003 | 2.884 ± 0.003 | 3.277 ± 0.003 | **2.850 ± 0.003** |
| V19 + D2STGNN, average of all 13 models | 2.518 | 2.854 | 3.260 | 2.820 |
| V19 + day/week lags (3 seeds) | 2.683 ± 0.013 | 3.006 ± 0.017 | 3.392 ± 0.016 | 2.972 ± 0.015 |
| V20, corrected with history (3 pairs) | 2.551 ± 0.004 | 2.881 ± 0.004 | 3.260 ± 0.002 | 2.842 ± 0.004 |
| V18 (previous VISU model) | 3.639 | 3.788 | 4.115 | 3.822 |
| Historical average (training data) | 4.187 | 4.187 | 4.187 | 4.187 |
| Persistence (repeat the last reading) | 4.017 | 5.094 | 6.795 | 5.140 |

**V20** averages the forecasts of two different networks, one V19 and one D2STGNN with the same seed, half each ([one model,
one command](architecture.md#v20-two-networks-in-one-model)). "13 models" is all ten V19 and the three D2STGNN, which together
have the weight 0.8, chosen on validation. The two rows with history come from [stage
J](research/2026-12-v19-vs-sota/experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside):
yesterday and last week as input make V19 worse here, the correction with the last 14 days helps V20 a little. On average, two
D2STGNN do at least as well as such a pair here, see [Which models to average](#which-models-to-average).

RMSE / MAPE:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| **V19** | 5.09 / 6.83% | 5.98 / 8.12% | 7.00 / 9.73% | 5.96 / 8.05% |
| V19, average of the 5 models | 4.98 / 6.73% | 5.84 / 8.01% | 6.83 / 9.59% | 5.82 / 7.93% |
| V19, input scaled without the zeros | 5.06 / 6.81% | 5.97 / 8.11% | 7.01 / 9.72% | 5.95 / 8.03% |
| Average of all 10 models above | 4.96 / 6.71% | 5.82 / 7.98% | 6.81 / 9.56% | 5.80 / 7.91% |
| **D2STGNN**, trained here | 4.91 / 6.51% | 5.93 / 7.91% | 7.04 / 9.58% | 5.89 / 7.78% |
| D2STGNN, average of the 3 models | 4.79 / 6.41% | 5.77 / 7.79% | 6.82 / 9.42% | 5.73 / 7.67% |
| **V20**: V19 + D2STGNN | 4.85 / 6.56% | 5.79 / 7.90% | 6.81 / 9.51% | 5.75 / 7.79% |
| V19 + D2STGNN, average of all 13 models | 4.77 / 6.42% | 5.72 / 7.79% | 6.75 / 9.40% | 5.68 / 7.67% |
| V18 | 6.84 / 10.18% | 7.22 / 10.73% | 7.95 / 11.96% | 7.30 / 10.86% |
| Persistence | 8.69 / 9.39% | 11.13 / 12.21% | 14.21 / 16.71% | 11.27 / 12.34% |

## PEMS-BAY (325 sensors)

Test MAE:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| **V19** (3 seeds) | 1.304 ± 0.006 | 1.604 ± 0.010 | 1.873 ± 0.015 | **1.542 ± 0.010** |
| V19, average of the 3 models | 1.290 | 1.581 | 1.836 | 1.519 |
| **V19 + history** (3 seeds) | 1.267 ± 0.002 | 1.533 ± 0.002 | 1.751 ± 0.006 | **1.469 ± 0.002** |
| V19 + history, average of the 3 models | 1.257 | 1.518 | 1.728 | 1.454 |
| V19 + day/week lags only (3 seeds) | 1.272 ± 0.002 | 1.539 ± 0.003 | 1.761 ± 0.006 | 1.475 ± 0.003 |
| **D2STGNN**, trained here (3 seeds) | 1.256 ± 0.005 | 1.570 ± 0.004 | 1.856 ± 0.004 | **1.512 ± 0.003** |
| D2STGNN, average of the 3 models | 1.236 | 1.542 | 1.814 | 1.484 |
| D2STGNN + history (3 seeds) | 1.241 ± 0.004 | 1.541 ± 0.003 | 1.797 ± 0.005 | 1.480 ± 0.002 |
| D2STGNN + history, average of the 3 models | 1.223 | 1.515 | 1.764 | 1.455 |
| **V20**: V19 + D2STGNN (3 pairs) | 1.253 ± 0.001 | 1.551 ± 0.001 | 1.819 ± 0.004 | **1.493 ± 0.002** |
| V19 + D2STGNN, average of all 6 models | 1.236 | 1.533 | 1.797 | 1.476 |
| **V20 with history** (3 pairs) | 1.227 ± 0.002 | 1.499 ± 0.002 | 1.728 ± 0.002 | **1.440 ± 0.002** |
| V19 + D2STGNN, both with history, average of all 6 models | 1.217 | 1.489 | 1.718 | 1.430 |
| D2STGNN + history, also as input (3 seeds) | 1.231 ± 0.002 | 1.528 ± 0.008 | 1.779 ± 0.010 | 1.467 ± 0.006 |
| D2STGNN + history, also as input, average of the 3 models | 1.212 | 1.499 | 1.743 | 1.440 |
| V19 + D2STGNN, both with history also as input, average of 2 models (3 pairs) | 1.225 ± 0.001 | 1.497 ± 0.002 | 1.726 ± 0.003 | 1.437 ± 0.002 |
| **V19 + D2STGNN, both with history also as input**, average of all 6 models | 1.211 | 1.485 | 1.717 | **1.426** |
| V18 (previous VISU model) | 2.154 | 2.244 | 2.395 | 2.252 |
| Historical average (training data) | 2.632 | 2.631 | 2.629 | 2.631 |
| Persistence (repeat the last reading) | 1.594 | 2.175 | 3.044 | 2.173 |

"V19 + history" reads the same time yesterday and last week (`--history-lags 288 2016`), and its forecasts
are then [corrected](architecture.md#correction-after-training) with the last 14 days. "D2STGNN + history" is
trained on one hour of input and only gets that correction. "Also as input" means that D2STGNN was trained with the same lags as
V19. "V20 with history" is one "V19 + history" and one "D2STGNN + history". All of them must be compared with models that also read
days of history. The averages work as on METR-LA. In those of all 6
models the three D2STGNN together have the weight 0.7, and 0.6 with history only in the correction, chosen on validation.

D2STGNN with history as input was meant to replace the pair of two models. It gets better, but by less than the marks that were set
before ([stage H](research/2026-12-v19-vs-sota/experiments.md#stage-h-24-december-2026-d2stgnn-with-days-of-history-as-input)).

RMSE / MAPE:

| Model | 15 min | 30 min | 60 min | Average |
|---|---|---|---|---|
| **V19** | 2.77 / 2.74% | 3.66 / 3.60% | 4.31 / 4.39% | 3.55 / 3.45% |
| V19, average of the 3 models | 2.74 / 2.71% | 3.60 / 3.55% | 4.23 / 4.31% | 3.49 / 3.40% |
| **V19 + history** | 2.73 / 2.69% | 3.58 / 3.50% | 4.16 / 4.18% | 3.46 / 3.34% |
| V19 + history, average of the 3 models | 2.71 / 2.67% | 3.53 / 3.47% | 4.09 / 4.13% | 3.41 / 3.30% |
| V19 + day/week lags only | 2.75 / 2.69% | 3.60 / 3.49% | 4.19 / 4.18% | 3.48 / 3.33% |
| **D2STGNN**, trained here | 2.65 / 2.64% | 3.61 / 3.60% | 4.33 / 4.44% | 3.52 / 3.45% |
| D2STGNN, average of the 3 models | 2.59 / 2.60% | 3.52 / 3.53% | 4.22 / 4.35% | 3.43 / 3.39% |
| D2STGNN + history | 2.64 / 2.60% | 3.59 / 3.50% | 4.25 / 4.29% | 3.48 / 3.36% |
| D2STGNN + history, average of the 3 models | 2.58 / 2.56% | 3.49 / 3.44% | 4.15 / 4.22% | 3.40 / 3.30% |
| **V19 + D2STGNN**, average of 2 models | 2.62 / 2.63% | 3.51 / 3.51% | 4.20 / 4.32% | 3.43 / 3.37% |
| V19 + D2STGNN, average of all 6 models | 2.58 / 2.59% | 3.47 / 3.49% | 4.16 / 4.29% | 3.39 / 3.35% |
| **V19 + D2STGNN, both with history**, average of 2 models | 2.59 / 2.58% | 3.45 / 3.42% | 4.06 / 4.14% | 3.35 / 3.27% |
| V19 + D2STGNN, both with history, average of all 6 models | 2.56 / 2.56% | 3.41 / 3.39% | 4.03 / 4.11% | 3.32 / 3.25% |
| D2STGNN + history, also as input | 2.63 / 2.57% | 3.59 / 3.47% | 4.25 / 4.21% | 3.48 / 3.31% |
| D2STGNN + history, also as input, average of the 3 models | 2.57 / 2.52% | 3.48 / 3.40% | 4.13 / 4.13% | 3.38 / 3.25% |
| V19 + D2STGNN, both with history also as input, average of 2 models | 2.59 / 2.57% | 3.45 / 3.41% | 4.07 / 4.10% | 3.35 / 3.25% |
| V19 + D2STGNN, both with history also as input, average of all 6 models | 2.55 / 2.53% | 3.41 / 3.38% | 4.04 / 4.08% | 3.32 / 3.22% |
| V18 | 4.34 / 4.97% | 4.55 / 5.20% | 4.89 / 5.60% | 4.57 / 5.22% |
| Persistence | 3.39 / 3.24% | 4.96 / 4.65% | 6.99 / 6.83% | 5.13 / 4.67% |

## Which models to average

Average test error of two models, half each (mean over all pairs of the seeds 42 to 44):

| | Two V19 | V19 + D2STGNN | Two D2STGNN |
|---|---|---|---|
| METR-LA | 2.898 | 2.850 | **2.841** |
| PEMS-BAY | 1.525 | 1.493 | 1.492 |
| PEMS-BAY with history | 1.458 | **1.440** | 1.462 |
| PEMS-BAY with history, also as input of D2STGNN | 1.458 | **1.437** | 1.447 |

- **With history on PEMS-BAY, take one of each.** The two networks are about equally good there. The lead comes from the older
  readings of V19: with the correction alone, two D2STGNN are as good. On METR-LA two D2STGNN are better with history, too: 2.831
  against 2.855, and against 2.842 with the correction alone.
- **With one hour of input, V19 adds little to D2STGNN.** Two D2STGNN are as good as the mix on PEMS-BAY and 0.009 mph
  better on METR-LA, which is within the uncertainty ([see below](#how-sure-is-the-gain)). There they are ahead at 15 minutes, and the
  mix at 60 (3.277 against 3.300).
- **Why.** Mixing always gains most: 0.050 mph over its members on METR-LA, against 0.033 with two D2STGNN and 0.027 with
  two V19. But with one hour of input D2STGNN alone is so much better than V19 that a second one is worth as much.
- **Limits.** This comparison was made after the test split had been scored, and nothing was chosen with it. Validation
  shows the same: 2.713 / 2.658 / 2.639, 1.518 / 1.488 / 1.489, 1.476 / 1.450 / 1.464 and
  1.476 / 1.450 / 1.455.

### How sure is the gain?

Differences in average test error, in mph, with 95% intervals that cover both the choice of the test days and the training seeds
(the wider one of two, from single days and from blocks of three days). Bold: the interval excludes zero. "One of each" and "two
D2STGNN" are means over all pairs of the seeds, as in the table above.

| | V20 against V19 | V20 against D2STGNN | One of each against two D2STGNN |
|---|---|---|---|
| METR-LA | **-0.075 (-0.093 to -0.057)** | **-0.025 (-0.035 to -0.014)** | 0.009 (-0.001 to 0.018) |
| PEMS-BAY | **-0.049 (-0.068 to -0.030)** | **-0.019 (-0.032 to -0.006)** | 0.002 (-0.010 to 0.013) |
| PEMS-BAY with history | **-0.030 (-0.038 to -0.022)** | **-0.040 (-0.050 to -0.030)** | **-0.022 (-0.030 to -0.014)** |
| PEMS-BAY with history, also as input of D2STGNN | **-0.032 (-0.043 to -0.022)** | **-0.030 (-0.041 to -0.018)** | **-0.009 (-0.018 to -0.0004)** |

- **V20 is better than each of its networks in all four settings,** on average over the hour. With one hour of input
  the mean of the three pairs is better than both networks on every single test day (24 on METR-LA, 37 on PEMS-BAY), a single pair on
  21 to 24 and on 35 of them. Its gain over D2STGNN is not certain at 15 minutes with one
  hour of input (0.002 on both datasets), nor on the validation period of METR-LA (0.010, -0.005 to 0.024).
- **Where the gain arises.** D2STGNN is ahead of V19 where traffic slows down. V19 adds most where traffic stays free or stays
  congested. For sensors that are free when the forecast is made and for congested ones, V20 is better than both networks.
- **Less than history as input, but without a new training:** the correction with the last 14 days alone brings V20 from 1.493
  to 1.466 on PEMS-BAY, about half of the way to 1.440.

The rules were published before the runs, and the forecasts of all networks were made again for this section. Added when the
results were known: the choice of the wider interval, the counts of days, the comparison of V19 with D2STGNN by traffic, and the
errors by the last reading alone
([stage J](research/2026-12-v19-vs-sota/experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside)).

## In another city: Cape Town and Maputo

Does a start from a Californian model help in a city with little data? Average error over the next 12 hours in Cape Town, in
**km/h**: hourly speeds of 113 road sensors, test period in June 2022, three seeds.

| Readings from the city | Mean of the same hour and weekday | V19 from random weights | V19 started from PEMS-BAY |
|---|---|---|---|
| 1 week | 4.465 | 4.446 ± 0.179 | **3.764 ± 0.008** |
| 2 weeks | 4.336 | 3.789 ± 0.050 | **3.629 ± 0.034** |
| 4 weeks | 3.635 | 3.314 ± 0.045 | **3.210 ± 0.046** |
| About 9 weeks | 3.618 | **3.194 ± 0.034** | 3.247 ± 0.111 |

- **The fewer readings a city has, the more the start is worth:** 15% with one week, 4% with two, 3% with four, nothing with
  nine. Validation shows the same: 13%, 8%, 2% and 1%.
- **The city still has to give some data.** A V19 without sensor vectors that was trained only on METR-LA has an error of 6.652,
  about that of repeating the last reading. The models in the table also used nine days of validation to decide when to stop.
- **Maputo.** Its data are traffic surveys of about an hour at 16 sites. After 15 minutes, exponential smoothing has an error of
  1.55 km/h and the best V19 2.01. V19 needs readings over days.

The goals were set before: two were missed, one was reached on validation, but not on the test period
([stage I](research/2026-12-v19-vs-sota/experiments.md#stage-i-24-december-2026-from-california-to-cape-town-and-maputo)).
The readings of both cities are not public. All errors are in
[`results/transfer_2026_12.json`](../results/transfer_2026_12.json).

## Why V18 was replaced

At 15 minutes, V18 is worse than repeating the last reading on PEMS-BAY and only 9% better on METR-LA. It
packed all sensors of a timestep into one token, so it had no notion of individual sensors and could
not follow current conditions sensor by sensor (see
[architecture.md](architecture.md#why-v18-was-replaced)). V19 cuts the average error by 23%
on METR-LA and 32% on PEMS-BAY with about half the parameters (1.26 M against 2.44 M on
METR-LA).

## Comparison with published models

Test MAE at 15 / 30 / 60 minutes, as reported in each paper under the same protocol. This is a selection: the
[leaderboard](leaderboard.md) has all published models in order of their error.

| Model | Venue | Input | METR-LA | PEMS-BAY |
|---|---|---|---|---|
| DCRNN | ICLR 2018 | 12 steps | 2.77 / 3.15 / 3.60 | 1.38 / 1.74 / 2.07 |
| Graph WaveNet | IJCAI 2019 | 12 steps | 2.69 / 3.07 / 3.53 | 1.30 / 1.63 / 1.95 |
| STID | CIKM 2022 | 12 steps | 2.82 / 3.19 / 3.55 ¹ | 1.30 / 1.62 / 1.89 |
| D2STGNN | VLDB 2022 | 12 steps | 2.56 / 2.90 / 3.35 | 1.24 / 1.55 / 1.85 |
| AutoSTS | CIKM 2022 | 12 steps | 2.57 / 2.89 / 3.28 | 1.28 / 1.57 / 1.83 |
| MegaCRN | AAAI 2023 | 12 steps | 2.52 / 2.93 / 3.38 ² | 1.28 / 1.60 / 1.88 |
| STAEformer | CIKM 2023 | 12 steps | 2.65 / 2.97 / 3.34 | 1.31 / 1.62 / 1.88 |
| TESTAM | ICLR 2024 | 12 steps | 2.54 / 2.96 / 3.36 ³ | 1.29 / 1.59 / 1.85 |
| HimNet | KDD 2024 | 12 steps | 2.60 / 2.95 / 3.37 | 1.27 / 1.57 / 1.84 |
| MLCAFormer | PLOS One 2025 | 12 steps | 2.62 / 2.93 / 3.30 | 1.28 / 1.59 / 1.86 |
| ST-MambaSync | Information Fusion 2025 | 12 steps | 2.63 / 2.91 / 3.31 | 1.30 / 1.63 / 1.87 |
| AutoSTF | KDD 2025 | 12 steps | 2.65 / 2.99 / 3.35 | 1.27 / 1.56 / 1.81 |
| **V19 (mean over seeds)** | this repo | 12 steps | **2.64 / 2.95 / 3.33** | **1.30 / 1.60 / 1.87** |
| V19, average of 5 and 3 models | this repo | 12 steps | 2.61 / 2.91 / 3.27 | 1.29 / 1.58 / 1.84 |
| **D2STGNN, trained here (mean over seeds)** | this repo | 12 steps | **2.56 / 2.91 / 3.35** | **1.26 / 1.57 / 1.86** |
| **V20**, average of 2 networks | this repo | 12 steps | **2.55 / 2.88 / 3.28** | **1.25 / 1.55 / 1.82** |
| V19 + D2STGNN, average of 13 and 6 models | this repo | 12 steps | 2.52 / 2.85 / 3.26 | 1.24 / 1.53 / 1.80 |
| Traffic Transformer | Transactions in GIS 2020 | 12 steps + same hour 1 and 7 days before | 2.43 / 2.79 / 3.28 | 1.22 / 1.59 / 1.77 |
| ST-SSDL | NeurIPS 2025 | 12 steps + weekly anchor | 2.60 / 2.96 / 3.37 | 1.26 / 1.57 / 1.86 |
| STEP | KDD 2022 | 1 week | 2.61 / 2.96 / 3.37 | 1.26 / 1.55 / 1.79 |
| STD-MAE | IJCAI 2024 | 3 days | 2.62 / 2.99 / 3.40 | 1.23 / 1.53 / 1.77 |
| LHMformer | CIKM 2025 | 1 day | 2.62 / 2.95 / 3.31 | 1.28 / 1.57 / 1.80 |
| kNN-MTS | TNNLS 2024 | 1 week + training data | | 1.23 / 1.52 / 1.74 |
| LMHR | IEEE TAI 2025 | 1 week | | 1.25 / 1.53 / 1.75 |
| **V19 + history (mean over seeds)** | this repo | 12 steps + lags, 14 days | | **1.27 / 1.53 / 1.75** |
| V19 + history, average of 3 models | this repo | 12 steps + lags, 14 days | | 1.26 / 1.52 / 1.73 |
| **V20 with history**, average of 2 networks | this repo | 12 steps + lags, 14 days | | **1.23 / 1.50 / 1.73** |
| V19 + D2STGNN, both with history, average of 6 models | this repo | 12 steps + lags, 14 days | | 1.22 / 1.49 / 1.72 |

¹ STAEformer's re-run; STID reports no METR-LA results itself.
² Its code counts batches without a valid reading as perfect. V19 scored that way has 2.53 / 2.85 /
3.20. With the usual rule, other authors' re-runs of MegaCRN get 2.62 / 3.01 / 3.48.
³ A three-seed re-run gets 2.69 at 15 minutes.

- **METR-LA.** A single V19 model is 0.01 to 0.02 mph ahead of STAEformer, which has the same network
  design, at every horizon. At 60 minutes only AutoSTS, MLCAFormer and ST-MambaSync are ahead among the models with one
  hour of input. At 15 minutes V19 is still behind, by 0.08 mph against D2STGNN.
- **METR-LA, V20.** Among the single models with one hour of input and a comparable scoring rule, none has a lower
  error at 30 and 60 minutes (AutoSTS: 2.89 and 3.28), and only TESTAM has one at 15 (2.54). Traffic Transformer, which
  also reads the same hour one day and one week before, is ahead at 15 and 30 minutes and level at 60.
- **D2STGNN repeats its paper here** on METR-LA: 2.557 / 2.907 / 3.347 against 2.56 / 2.90 / 3.35. On PEMS-BAY it ends
  0.01 to 0.02 mph above it: 1.256 / 1.570 / 1.856 against 1.24 / 1.55 / 1.85. A re-run by another team has 1.253 /
  1.566 / 1.881 there.
- **PEMS-BAY with one hour of input.** V19 is ahead of STAEformer and in the middle of the field.
  D2STGNN leads by 0.06 / 0.05 / 0.02 mph.
- **PEMS-BAY with history.** V19 is level with LMHR at 30 and 60 minutes, and with STD-MAE at 30. Only kNN-MTS
  reports lower values there. At 15 minutes STD-MAE and kNN-MTS lead by 0.04 mph and Traffic
  Transformer by 0.05.
- **PEMS-BAY, V20.** With one hour of input it is within about 0.01 mph of the best at every
  horizon (D2STGNN 1.24 and 1.55, AutoSTF 1.81). With history it is lower than every single model with a comparable
  scoring rule at 30 and 60 minutes (best: kNN-MTS, 1.52 and 1.74), and 0.01 above the best at 15 (Traffic
  Transformer, 1.22).
- **Averages of models** combine two to thirteen models, while the papers report one. They do not count for
  the ranking.
- **Differences are small.** Since 2023 the leading models sit within about 0.05 mph of
  each other. Other authors' re-runs of one model move it by as much (see MegaCRN and TESTAM above).
- **Unreviewed claims.** TITAN, T-Graphormer and GAMMA-Net report much lower errors in
  preprints that are not peer-reviewed, have no code, or define horizons differently.

### Ranking (December 2026)

Position of V19 by test MAE among reviewed models whose scoring rule is comparable. In brackets: the
position of the version 0.2.0 results.

| | Models | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| METR-LA, one hour of input | 18 | 8th (14th) | 5th (11th) | 4th (10th) |
| PEMS-BAY, one hour of input | 26 | 12th (25th) | 9th (23rd) | 11th (17th) |
| PEMS-BAY, any input, V19 + history | 35 | 9th (32nd) | 2nd (11th) | 2nd (6th) |

- **How it is counted.** Errors as printed in each model's own paper, rounded to two decimals. Equal
  values share a position. The models are those with a position on the [leaderboard](leaderboard.md), plus V19. All 232
  collected results with their sources are in [leaderboard.json](research/2026-12-v19-vs-sota/data/leaderboard.json).
- **Ranks are fragile.** One or two hundredths of a mph separate many neighbours, and most papers do not
  say how many runs are behind a value.

## Ablations

**Changes to V19 tested in December 2026.** They were compared on validation, so the test split stayed
unseen. Differences are in average MAE against V19:

| Change | Seeds | METR-LA | Verdict |
|---|---|---|---|
| Input scaled without the zeros (`--scaler observed`) | 5 | 0.008 better | no clear gain, 0.003 on test |
| Near steps first (`--curriculum-batches 2000`) | 2 | 0.007 worse | no gain |
| Decoupled blocks (`--decoupled`) | 2 | 0.060 worse | overfits |
| One-day branch (`--day-branch`) | 2 | 0.190 worse | takes over the forecast; added to a finished V19 it gains 0.006 |

**Day and week lags** (`--history-lags 288 2016`) add the readings from the same time yesterday and last
week to each input step. On PEMS-BAY they lower the test error by 0.067 mph on average and by 0.112 at 60
minutes, about ten times the spread between seeds. The correction with 14 days of history adds another
0.006.

**Extra inputs of version 0.2.0.** These runs had the training fault and were not trained again. After the
[correction](architecture.md#correction-after-training), which removes most of it, their average test
errors are:

| Variant | METR-LA | PEMS-BAY | Verdict |
|---|---|---|---|
| V19, seed 42 | 2.938 | 1.550 | reference |
| + road-graph hop-distance prior (`--graph-bias`), seed 42 | 2.942 | 1.542 | no gain, no harm |
| + weather (`--weather`, rebuilt ERA5 data), seed 42 | 3.041 | 1.557 | worse, see [Weather](#weather) |
| V19, three seeds | 2.948 | 1.550 | reference |
| + day/week history lags, three seeds | 2.995 | 1.485 | gain on PEMS-BAY only |

The road graph looked harmful on PEMS-BAY before (1.631). That was the fault, not the graph.

## Weather

Weather inputs do not help on either benchmark, even after the weather data was rebuilt
correctly (see [DATA.md](../DATA.md#weather)). After the correction the error is 0.5% higher on PEMS-BAY
and 3.5% higher on METR-LA. These benchmarks cannot show a weather effect:

- **The test periods are almost dry.** Rain falls in 2.7% of PEMS-BAY test hours (against
  21.6% in training) and in 0.0% of METR-LA's (against 5.9%).
- **Temperatures drift out of range.** With a chronological split, test temperatures sit
  0.8 to 1.4 standard deviations outside the training range, so weather inputs force the
  model to extrapolate.
- **Even rainy windows favour the base model.** On the 398 rainy PEMS-BAY test windows the
  base model is still better (1.37 against 1.42 mph, runs of version 0.2.0).

To measure what weather is worth, use a dataset whose test period contains adverse weather
(a rainy season, or a winter test split), or score weather-event windows separately.

## How much of this is luck?

Much of what looked like luck was the training fault. Without it the seeds lie closer together:

| Standard deviation of the average MAE over seeds | Version 0.2.0 | Now |
|---|---|---|
| METR-LA | 0.023 | 0.008 |
| PEMS-BAY | 0.027 | 0.010 |
| PEMS-BAY with lags | 0.010 | 0.002 (with the history correction) |
| D2STGNN on METR-LA / PEMS-BAY / PEMS-BAY with history | | 0.003 / 0.003 / 0.002 |

- **One run is still not enough.** The five METR-LA seeds range from 2.914 to 2.933.
- **Compare means.** Compare configurations by their means over at least three seeds
  (`visu-predict aggregate`). Treat a difference as real only when it clearly exceeds the
  pooled seed standard deviation.
- **Check the health of a run.** `--health-windows 512` reports how many training readings lie above the
  forecast. A share far from 50% means that something is wrong with the training.

## V19 as published in version 0.2.0

These runs were trained with the fault, and 13 of the 16 models forecast too low in free-flowing
traffic. The numbers are true for the published models. Test MAE, three seeds each:

| Model | 15 min | 30 min | 60 min | Average | Average with the correction |
|---|---|---|---|---|---|
| METR-LA, V19 | 2.698 ± 0.032 | 3.008 ± 0.020 | 3.382 ± 0.015 | 2.979 ± 0.023 | 2.948 ± 0.012 |
| METR-LA, average of the 3 models | 2.662 | 2.966 | 3.330 | 2.937 | 2.910 |
| METR-LA, V19 + day/week lags | 2.732 ± 0.038 | 3.066 ± 0.047 | 3.463 ± 0.052 | 3.035 ± 0.045 | 2.995 ± 0.037 |
| PEMS-BAY, V19 | 1.352 ± 0.039 | 1.648 ± 0.027 | 1.902 ± 0.018 | 1.583 ± 0.027 | 1.550 ± 0.005 |
| PEMS-BAY, average of the 3 models | 1.324 | 1.610 | 1.850 | 1.545 | 1.519 |
| PEMS-BAY, V19 + day/week lags | 1.326 ± 0.011 | 1.584 ± 0.011 | 1.803 ± 0.011 | 1.525 ± 0.010 | 1.485 ± 0.009 |
| PEMS-BAY, lags, average of the 3 models | 1.310 | 1.560 | 1.771 | 1.502 | 1.465 |

The last column repairs the finished models with `visu-predict calibrate`, without training them again.
For the lag runs on PEMS-BAY it also reads 14 days of history. The run list is
[`configs/paper_runs.json`](../configs/paper_runs.json); the metrics are in the other files of
[`results/`](../results).

## Reproducing

```bash
visu-predict download --dest data
visu-predict baselines --dataset METR-LA                # persistence 5.140, historical average 4.187
visu-predict queue --queue configs/v19_runs.json --max-concurrent 1      # 16 runs, no --compile
visu-predict aggregate runs/                            # means over seeds

# V19 + history: fit the correction on training data, then score it
visu-predict calibrate runs/PEMS-BAY_v19_lags_s* --score test
visu-predict aggregate runs/ --corrected

# averages of models
visu-predict ensemble runs/METR-LA_v19_s*

# V20 in one command (the published numbers come from single trainings, as below)
visu-predict train --dataset METR-LA --model v20 --precision bf16
visu-predict train --dataset PEMS-BAY --model v20 --history-lags 288 2016 --precision bf16

# V20 step by step, V19 + D2STGNN: seed 42 here, the others with --seed 43 and --seed 44
visu-predict train --dataset METR-LA --model d2stgnn --precision fp32 --save-predictions --run-name METR-LA_d2stgnn_s42
visu-predict ensemble runs/METR-LA_d2stgnn_s42 runs/METR-LA_v19_s42

# the same with history on PEMS-BAY: D2STGNN gets the 14 days from the correction
visu-predict train --dataset PEMS-BAY --model d2stgnn --precision fp32 --save-predictions --run-name PEMS-BAY_d2stgnn_s42
visu-predict calibrate runs/PEMS-BAY_d2stgnn_s42 --history on --score test
visu-predict ensemble runs/PEMS-BAY_d2stgnn_s42 runs/PEMS-BAY_v19_lags_s42 --corrected
visu-predict ensemble runs/PEMS-BAY_v19_lags_s* --corrected

# the same on METR-LA, seed 42: first with the correction alone, then with a V19 that also reads older days
visu-predict calibrate runs/METR-LA_v19_s42 runs/METR-LA_d2stgnn_s42 --history on --score test
visu-predict ensemble runs/METR-LA_v19_s42 runs/METR-LA_d2stgnn_s42 --corrected
visu-predict queue --queue configs/experiments_2026_12/stage_j.json --max-concurrent 1      # three V19 with older readings
visu-predict calibrate runs/METR-LA_v19_lags_s42 --history on --score test
visu-predict ensemble runs/METR-LA_v19_lags_s42 runs/METR-LA_d2stgnn_s42 --corrected

# D2STGNN with history also as input: seed 42 here, the others with --seed 43 and --seed 44
visu-predict train --dataset PEMS-BAY --model d2stgnn --history-lags 288 2016 --precision fp32 --save-predictions \
  --run-name PEMS-BAY_d2stgnn_lags_s42
visu-predict calibrate runs/PEMS-BAY_d2stgnn_lags_s42 --score test
visu-predict ensemble runs/PEMS-BAY_d2stgnn_lags_s42 runs/PEMS-BAY_v19_lags_s42 --corrected

# all six: the three D2STGNN together have the weight 0.7
visu-predict ensemble runs/PEMS-BAY_d2stgnn_lags_s* runs/PEMS-BAY_v19_lags_s* --corrected --weights 7 7 7 3 3 3
```

- **Recipe.** 24 epochs on METR-LA with the learning rate falling after epochs 20 and 22, 16 epochs on
  PEMS-BAY with drops after epochs 10 and 14, `--precision bf16`. This is shorter than the default recipe
  of the package, which stops early after 30 to 70 epochs.
- **How the published runs differ.** They were trained with `--no-test` and scored later with
  `visu-predict evaluate`, so that nothing could be chosen on the test split. The training is the same.
- **Time.** Three runs at once took 25 to 35 minutes on an RTX 5090, with NVIDIA's sharing service. Expect
  about 25 minutes for one run alone on an A100. D2STGNN took 37 minutes (METR-LA) and 78 minutes (PEMS-BAY) alone on an
  RTX 5090. Two trainings on each dataset took 166 minutes when all four ran at once.
- **Precision.** Test metrics are always computed in full precision.
- **Version 0.2.0.** `configs/paper_runs.json` with the current package trains without the fault and
  scores differently. Only version 0.2.0 with PyTorch 2.11 repeats it.
- **Re-scoring.** `visu-predict evaluate runs/<run>` re-scores any finished run from its `best.pt`.
