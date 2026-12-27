# Stage J: data and scripts

How sure is the gain of V20, in which traffic does it arise, and what do its two networks rely on? The [plan with its
rules](../experiments.md#stage-j-v20-by-day-by-traffic-state-and-from-the-inside) was published before the first run, the
[results](../experiments.md#stage-j-25-december-2026-v20-by-day-by-traffic-state-and-from-the-inside) are on the same page. This
folder holds the numbers behind them.

## Files

| File | Content |
|---|---|
| [`intervals.json`](intervals.json) | errors of every network and pair, all differences with their intervals, errors by traffic state and part of the day, days and sensors at which V20 is better. "added" marks what was not in the plan. Added as well, but not marked: "V19 - D2STGNN" under "states", and on how many days and at how many sensors V20 is better |
| `sums_DATASET_PERIOD.npz` | sums of the errors by day, forecast step and traffic state, by sensor and by part of the day. `intervals.json` is computed from them |
| `again_DATASET_PERIOD.json` | MAE of every network and pair, and how far it is from the recorded one |
| [`maps.json`](maps.json) | the influence maps in numbers: shares by distance, downstream and upstream, likeness of two trainings, influence by traffic state |
| [`maps_PEMS-BAY.npz`](maps_PEMS-BAY.npz) | the six maps of the networks with one hour of input, and the distances by road. Same form as [the ones for METR-LA](../inside/maps.npz) |
| `parts_DATASET.json` | rise of the validation error when one part, or one head of V19, carries no information |
| `vectors_DATASET.json` | what the learned vectors of V19 know about distance and weekdays, and how far its attention along time is from even weights |
| [`order_check.txt`](order_check.txt) | do the columns of the tables belong to the station numbers of the road files? Made by `order_check.py` |

**Names.** `a` is V19 and `g` is D2STGNN with one hour of input, `al` and `gl` read the older readings, too. The number is the
seed. `+h` stands for the correction with 14 days of history, `+c` for the control without history, and `a42 & g42` for the
average of two networks. The states of traffic are defined in the plan.

**The learned graph of D2STGNN** was looked at in the stored weights: its rows are softmax(ReLU(A Bᵀ)), where A and B are the two
halves of `sensor_embeddings` in `best.pt`. "As if each sensor drew equally on 204 sensors" is the exponential of the entropy of a
row, averaged over the sensors and the three trainings.

The folder holds no readings. The distances by road come from the list released with [DCRNN](https://github.com/liyaguang/DCRNN) (MIT licence).

## Run it again

The intervals need only NumPy and half a minute:

```bash
python intervals.py . intervals_again.json
python intervals.py test                     # made-up errors with a known answer: do the intervals cover it in 95% of the cases?
```

`intervals.json` holds the same numbers, rounded to five decimals. So compare values, not files.

Everything else needs a graphics card, the data and the trainings. `hf` comes with `pip install huggingface_hub`:

```bash
export J_ROOT=/workspace
visu-predict download --dest $J_ROOT/data
hf download almointellect/visu-predict --revision v0.3.1 --local-dir $J_ROOT/v19
for f in distances_la_2012.csv distances_bay_2017.csv; do
  curl -L https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/$f -o $J_ROOT/data/$f
done
queues=../../../../configs/experiments_2026_12                      # two sets of trainings that are not on the Hugging Face page:
visu-predict queue --queue $queues/stage_h.json --data $J_ROOT/data --out $J_ROOT/v19 --max-concurrent 1      # for PEMS-BAY
visu-predict queue --queue $queues/stage_j.json --data $J_ROOT/data --out $J_ROOT/v19 --max-concurrent 1      # for METR-LA
python again.py PEMS-BAY val && python again.py PEMS-BAY test       # forecasts and their errors, corrections
python intervals.py reduce $J_ROOT/out/stage_j PEMS-BAY             # the small files with the sums
python inside_j.py maps PEMS-BAY a g al                             # and gl with the trainings of stage H; also: parts, vectors
python maps_j.py $J_ROOT/out/stage_j maps_again.json
```

The two sets are D2STGNN with older readings on PEMS-BAY ([stage_h.json](../../../../configs/experiments_2026_12/stage_h.json))
and V19 with older readings on METR-LA ([stage_j.json](../../../../configs/experiments_2026_12/stage_j.json)). `again.py` and
`inside_j.py maps` expect them in the same folder, as `PEMS-BAY_d2stgnn_lags_s42` and `METR-LA_v19_lags_s42`. The vectors, and the
parts, need neither. All forecasts and measurements together took 37 minutes on an RTX 5090, most of them beside three trainings.
