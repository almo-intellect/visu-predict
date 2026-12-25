"""Do the columns of the PEMS-BAY table and the sensors of the road file belong together? Speeds of neighbours by road should move together; training period only."""
import os
import sys

import numpy as np
import pandas as pd

from visu_predict.data import find_adjacency_file, load_adjacency, load_traffic_frame

dataset, D = sys.argv[1], os.environ.get("J_ROOT", "/workspace") + "/data"
v = load_traffic_frame(D, dataset).to_numpy(float); v = v[:int(.7 * len(v))]; ids = [str(i) for i in load_adjacency(find_adjacency_file(D, dataset))[1]]; N = v.shape[1]
d = pd.read_csv(f"{D}/{ {'METR-LA': 'distances_la_2012.csv', 'PEMS-BAY': 'distances_bay_2017.csv'}[dataset] }", header=None, names=["a", "b", "c"], dtype=str); at = {s: i for i, s in enumerate(ids)}
d = d[d.a.isin(at) & d.b.isin(at)]; road = np.full((N, N), np.inf); road[d.a.map(at), d.b.map(at)] = d.c.astype(float) / 1000; near = np.minimum(road, road.T); np.fill_diagonal(near, np.inf)
v[v == 0] = np.nan; x = v - np.nanmean(v, 1, keepdims=True); x = np.where(np.isnan(x), np.nan, x); z = np.nan_to_num((x - np.nanmean(x, 0)) / np.nanstd(x, 0)); c = z.T @ z / len(z); np.fill_diagonal(c, np.nan)      # what a sensor does beyond the mean of the whole network
def score(near): return [float(np.nanmean(c[(near > lo) & (near <= hi)])) for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 10))], float(np.nanmean(c[~np.isfinite(near)]))
print(dataset, "correlation of speeds (network mean removed) by road distance 0-1, 1-2, 2-5, 5-10 km:", np.round(score(near)[0], 3), "| no entry:", round(score(near)[1], 3))
rng = np.random.default_rng(0); wrong = [score(near[np.ix_(p, p)])[0][0] for p in (rng.permutation(N) for _ in range(200))]
print("   the same with 200 shuffled orders, 0-1 km: highest", round(max(wrong), 3)); first = np.nanargmax(np.where(np.isnan(c), -9, c), 1)
print("   the most similar sensor by speed lies within 5 km for", round(float(np.mean([near[i, first[i]] <= 5 for i in range(N)])), 3), "of the sensors; by chance", round(float((near <= 5).sum() / N / (N - 1)), 3))
