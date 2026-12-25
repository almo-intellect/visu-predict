# Inside the networks: which sensors and which parts the forecasts rely on

Measured on 24 December 2026 with the finished METR-LA trainings of V19 (attention across all sensors, no road graph) and
D2STGNN (information passed along the roads), seeds 42 to 44. Nothing was trained for it, and nothing was chosen with the
results. An interactive version in Portuguese is at [visu.almo.co.mz/estudos/predict](https://visu.almo.co.mz/estudos/predict).

## What was measured

1. **Influence.** All twelve readings of one sensor were lowered by 10 mph, and it was recorded how far the forecast for every
   sensor fell. Repeated for each of the 207 sensors, this gives a map of 207 × 207 values per horizon. The maps are means over 60
   windows, drawn at random from the working days of the test period between 6:00 and 20:00 and equal for all networks.
2. **Parts of V19 without information.** One part of the finished network at a time was replaced by something that says nothing:
   learned vectors by their mean, attention by even weights, a head by zero. The validation error was then computed again on every
   fourth window (857).
3. **Learned vectors, attention weights and gates.** The vectors that V19 has learned for sensors, times of day and weekdays were
   compared by the cosine of the angle between them. The attention weights of V19 are means over 40 test windows, the gates of
   D2STGNN means over the sensors.

## Results

Forecasts 30 minutes ahead, range over three trainings:

| | V19 | D2STGNN |
|---|---|---|
| Fall of the forecast when the sensor's own readings are 10 mph lower (mph) | 2.5 to 2.9 | 3.4 to 3.9 |
| Influence of the other sensors that comes from at most 5 km away (9% of the pairs) | 29 to 36% | 41 to 45% |
| from 5 to 10 km (23% of the pairs) | 22 to 24% | 27 to 29% |
| from farther away (68% of the pairs) | 41 to 48% | 27 to 30% |
| Mean fall for one sensor at most 5 km downstream (mph) | 0.16 to 0.19 | 0.22 to 0.27 |
| Mean fall for one sensor at most 5 km upstream (mph) | 0.07 to 0.08 | 0.03 to 0.07 |
| Correlation of the maps of two trainings of the same network | 0.76 to 0.82 | 0.69 to 0.74 |
| Correlation with a training of the other network | 0.53 to 0.65 | 0.53 to 0.65 |

Rise of V19's validation error (average over the hour, mph) when one part carries no information:

| Part | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Learned vectors of the sensors | 1.64 | 1.84 | 1.88 |
| Attention across sensors | 0.89 | 1.44 | 1.09 |
| Learned vectors of the time of day | 0.65 | 0.58 | 0.62 |
| Learned vectors of the weekday | 0.23 | 0.21 | 0.23 |
| Attention along time | 0.32 | 0.07 | 0.08 |

- **V19 found the neighbourhood by itself.** For about 90% of the sensors, the most similar learned vector belongs to a sensor at most
  5 km away by road. By chance it would be 9%.
- **Both networks react more to a slowdown downstream than upstream,** although only D2STGNN is told the direction of the links.
- **Two trainings of one network use the other sensors in a more similar way than V19 and D2STGNN do.** Over the 15 pairs of
  trainings, less similar maps go with a larger gain from averaging (correlation -0.90 on test, -0.94 on validation). This comes from
  the difference between the three kinds of pairs: among the nine pairs of V19 and D2STGNN there is no consistent relation.

## Limits

- METR-LA only. PEMS-BAY, the parts of D2STGNN and the influence by traffic state followed in
  [stage J](../experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside).
- One kind of change: a single sensor that is slower for a whole hour while all others stay as they are.
- Missing readings are stored as zero and were lowered as well.
- The second test shows what a finished network relies on, not what a part is worth in a new training. Here it was made for V19 only.

## Files

| File | Content |
|---|---|
| [`summary.json`](summary.json) | all numbers of this page, by seed, also for 15 and 60 minutes |
| [`summary.py`](summary.py) | computes them from the files below; needs only NumPy and takes seconds |
| [`maps.npz`](maps.npz) | the six influence maps, distances by road, similarity of the learned vectors |
| [`logs/`](logs) | what the measuring script printed |
| [`measure.py`](measure.py) | the measuring script; needs a graphics card, the [trainings](https://huggingface.co/almointellect/visu-predict) and METR-LA ([DATA.md](../../../../DATA.md)) |
| [`vectors.py`](vectors.py) | similarity of the learned vectors; needs only the trainings |
| [`../data/pairs_of_two.json`](../data/pairs_of_two.json) | errors of the averages of two networks for every pair of seeds 42 to 44, on both datasets |

The folder holds no readings. The distances by road come from the list released with
[DCRNN](https://github.com/liyaguang/DCRNN) (MIT licence).
