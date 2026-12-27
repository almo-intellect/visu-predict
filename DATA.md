# Data

The repository contains no datasets. This page covers how to get the benchmark data,
the file formats, how to add weather, and how to use your own sensor network.

## Benchmark datasets

```bash
visu-predict download --dest data              # both datasets, about 160 MB
visu-predict download --datasets METR-LA       # just one
```

| Dataset | Sensors | Period | Steps (5 min) | Train / val / test windows |
|---|---|---|---|---|
| METR-LA (Los Angeles highways) | 207 | 2012-03-01 to 2012-06-27 | 34,272 | 23,974 / 3,425 / 6,850 |
| PEMS-BAY (San Francisco Bay Area) | 325 | 2017-01-01 to 2017-06-30 | 52,116 | 36,465 / 5,209 / 10,419 |

The command fetches `METR-LA.csv`, `PEMS-BAY.csv`, `adj_METR-LA.pkl` and
`adj_PEMS-BAY.pkl` from the maintainer's public Google Drive folder and checks their sizes:

> <https://drive.google.com/drive/folders/1eNGQpeHlxa7SWnpzIjeHFif4Ae15gjgs>

If the download fails (Google sometimes rate-limits large files), download the four files
from that folder in a browser and put them in `data/`.

They are the [DCRNN](https://github.com/liyaguang/DCRNN) releases of both datasets
(`metr-la.h5`, `pems-bay.h5`, `adj_mx.pkl`, `adj_mx_bay.pkl`) converted to CSV. If you
convert the original files yourself, keep the sensor order of the `.h5` columns.

- **METR-LA:** the CSV columns are the sensor ids, in the same order as the adjacency file.
- **PEMS-BAY:** the CSV columns are positions (`0` to `324`) rather than ids. Their order
  also matches the adjacency file (checked by correlating neighbouring sensors), which holds the station numbers.

The trained model for PEMS-BAY knows its sensors by these positions, too. To forecast from your own PeMS readings, rename their columns:

```python
from visu_predict.data import load_adjacency

stations = load_adjacency("data/adj_PEMS-BAY.pkl")[1]           # the station numbers, in the order 0 to 324
readings = readings[stations].set_axis(model.sensors, axis=1)
```

## File formats

For a dataset called `NAME`, the commands look in the data folder (`--data`, default `./data`) for:

| File | Required | Content |
|---|---|---|
| `NAME.csv` | yes | First column: timestamps. Then one column per sensor. One row per time step, at a regular interval (5 minutes for the benchmarks; any interval works). |
| `adj_NAME.pkl` or `adj_NAME.npy` | for `--model v20`, `--model d2stgnn` and `--graph-bias` | N × N adjacency matrix, sensors in the same order as the CSV columns. Pickles can hold the bare array or the DCRNN list `[sensor_ids, {sensor_id: index}, matrix]`. |
| `weather_NAME_era5_local.csv` | for `--weather` | Hourly weather in the same local time as the traffic, from `visu-predict weather`. |

Readings equal to `0`, and empty cells, mean "missing" (sensor faults). They stay in the data, are never
used as targets, and are left out of every metric, as in the published protocol.

### Making the table of readings

```
time,S1,S2,S3
2026-01-05 08:00,52.1,0,47.3
2026-01-05 08:05,51.8,38.0,46.9
```

Every time step needs its row, also when nothing was measured, because the training counts rows and not minutes. From an export with one
reading per line (columns `time`, `sensor`, `speed`), this makes the table:

```python
import pandas as pd

log = pd.read_csv("export.csv", parse_dates=["time"], dtype={"sensor": str})
table = log[log["speed"] > 0].pivot_table(index="time", columns="sensor", values="speed")
table.resample("5min").mean().fillna(0).round(2).to_csv("data/MYCITY.csv")          # 0 = no reading
```

Use local time without a time zone. `resample` puts readings from other moments, such as every minute, into steps of five minutes, and adds
the rows that are missing.

### Making the road graph

V20 needs to know which sensors are close to each other along the roads. Write down the driving distance from every sensor to the next
ones downstream, in `roads.csv`, with one row per direction of travel:

```
from,to,metres
S1,S2,850
S2,S3,1200
S3,S2,1450
```

This turns it into `adj_MYCITY.npy`. It adds up the distances along the way, so sensors that are not next to each other are covered, too:

```python
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

REACH = 5000                    # metres: sensors farther apart than this have nothing to do with each other

sensors = list(pd.read_csv("data/MYCITY.csv", index_col=0, nrows=0).columns)
roads = pd.read_csv("roads.csv", dtype={"from": str, "to": str}).groupby(["from", "to"], as_index=False)["metres"].min()
others = sorted({*roads["from"], *roads["to"]} - set(sensors))          # points without readings only carry the distance on
print("in roads.csv, but not in MYCITY.csv:", others or "none")

place = {name: i for i, name in enumerate([*sensors, *others])}
links = coo_matrix((roads["metres"], (roads["from"].map(place), roads["to"].map(place))), shape=(len(place), len(place)))
metres = dijkstra(links.tocsr())[:len(sensors), :len(sensors)]          # from every sensor to every other one
adj = 0.1 ** ((metres / REACH) ** 2)                # 1 at the same place, 0.1 at the end of the reach
adj[metres > REACH] = 0
np.save("data/adj_MYCITY.npy", adj.astype(np.float32))
print("neighbours per sensor:", (adj > 0).sum() / len(sensors) - 1)
```

Choose `REACH` so that a sensor has about seven neighbours, as in METR-LA and PEMS-BAY (7.3 in both, and the weights fall with the distance
along the same kind of curve). Between sensors in a city this may be one kilometre, on a motorway five or more. Without such a
table, V19 alone does without the graph (`visu-predict train --dataset MYCITY`).

## Weather

```bash
visu-predict weather --data data                 # METR-LA and PEMS-BAY
```

This writes `weather_<dataset>_era5_local.csv`: hourly ERA5 reanalysis from the
[Open-Meteo archive API](https://open-meteo.com/en/docs/historical-weather-api). It
holds 12 variables (temperature, precipitation, humidity, dew point, wind, gusts, cloud
cover, pressure and rain / fog / cloud flags) for one point at the centre of each
network, in local time, covering 100% of the traffic period. No API key is needed.
Open-Meteo's free tier is for non-commercial use; read its
[terms](https://open-meteo.com/en/terms) before commercial use.

These files replace the `clean_weather_data_*.csv` exports used up to V18, which had
three defects:

- **Wrong time zone.** They were stamped in UTC while traffic is local time, so the daily
  temperature peak landed at about 22:00.
- **Incomplete.** PEMS-BAY weather ended a month before the traffic data, leaving about
  85% of the test period without weather.
- **Invented values.** Hourly readings were forward-filled for up to 72 hours, and METR-LA
  precipitation never dropped below 0.01 and had no rain labels.

If only an old export is present, the pipeline still reads it (converting from UTC) and warns.

Weather does not improve the benchmark scores, even with correct data. See
[docs/results.md](docs/results.md#weather) for why.

## Your own sensor network

1. Write [`data/MYCITY.csv`](#making-the-table-of-readings), and for V20 also the [road graph](#making-the-road-graph).
2. Check the data and get reference scores:
   ```bash
   visu-predict baselines --dataset MYCITY
   ```
3. Train V20, or V19 alone if there is no road graph, and forecast:
   ```bash
   visu-predict train --dataset MYCITY --model v20 --run-name mycity
   visu-predict forecast runs/mycity --readings latest.csv              # same format as MYCITY.csv
   # V19 alone:
   visu-predict train --dataset MYCITY --run-name mycity_v19
   visu-predict combine runs/mycity_v19 --out mycity.pt                 # a file that `forecast` can read
   visu-predict forecast mycity.pt --readings latest.csv
   ```
4. Optional extras. Weather and public holidays work with V19 alone and only for scoring: V20 refuses them, and `forecast` has no input for them.
   - **Weather:** give the network's location and the time zone of its timestamps.
     ```bash
     visu-predict weather --datasets MYCITY --lat -25.97 --lon 32.57 --tz Africa/Maputo
     visu-predict train --dataset MYCITY --weather
     ```
   - **Public holidays:** add `--holidays --holiday-country MZ` (any country code known to
     the [`holidays`](https://pypi.org/project/holidays/) package; install it with
     `pip install "visu-predict[holidays]"`).
   - **History lags:** `--history-lags 288 2016` adds the readings from the same time
     yesterday and last week. The numbers are steps, so scale them to your data interval.

The split is chronological: the first 70% of windows train, the next 10% validate and the
last 20% test. With a few weeks of data the test period is short, so read the scores with that in mind.

For networks with too little history to train from scratch, start from a model trained on
a large network and re-initialise only its sensor-specific embeddings with
`STTransformer.adapt_to_graph` (see [docs/architecture.md](docs/architecture.md#transfer-to-another-network)).
