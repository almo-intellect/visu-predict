"""From the maps and logs in this folder to the numbers in summary.json.   python summary.py        (needs only numpy, takes seconds)

maps.npz    V19_s42 ... D2STGNN_s44  influence maps, (15 / 30 / 60 minutes, forecast for sensor i, slowed sensor j): how far the forecast for i falls,
                                     in mph, when all 12 readings of j are 10 mph lower. Mean of 60 windows, rounded to 0.0001
            road_km                  distance by road from i to j, from the list released with DCRNN, inf where the list has no entry
            order, similar           the sensors in their order along the roads, and for each the five with the most similar learned vectors
            clock, week              cosine similarity of the learned vectors of 48 half hours and of 7 weekdays (0 = Monday), mean of three trainings
logs/       what measure.py printed
../data/pairs_of_two.json            errors of the averages of two networks, for every pair of trainings"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS, HORIZONS, NETWORKS = (42, 43, 44), ("15", "30", "60"), ("V19", "D2STGNN")
data = np.load(HERE / "maps.npz")
maps = {(n, s): data[f"{n}_s{s}"].astype(float) for n in NETWORKS for s in SEEDS}
road = data["road_km"].astype(float)
N = len(road)
itself, near = np.eye(N, dtype=bool), np.minimum(road, road.T)                  # near: the shorter of the two directions
others = ~itself
zones = {"up to 5 km": (near <= 5) & others, "5 to 10 km": (near > 5) & (near <= 10), "farther": ~(near <= 10) & others}
# the slowed sensor j lies downstream of i if the drive from i to j is at most 5 km long and the way back at least 5 km longer
sides = {"downstream": (road <= 5) & (road.T > road + 5) & others, "upstream": (road.T <= 5) & (road > road.T + 5) & others}
strict = {"downstream": (road <= 5) & (road.T > 10) & others, "upstream": (road.T <= 5) & (road > 10) & others}
out = {"pairs of sensors": {"all": int(others.sum()), **{k: int(z.sum()) for k, z in {**zones, **sides}.items()}, "each side, way back over 10 km": int(strict["upstream"].sum())}}

# ---- which sensors move a forecast
for n in NETWORKS:
    for h, name in enumerate(HORIZONS):
        block = {}
        for s in SEEDS:
            m = maps[n, s][h]
            size = np.abs(m)
            total = size[others].sum()
            block[s] = {"own": m[itself].mean(), "others, sum": total / N, **{k: size[z].sum() / total for k, z in zones.items()}, **{k: m[z].mean() for k, z in sides.items()},
                        **{f"{k}, way back over 10 km": m[z].mean() for k, z in strict.items()}, "share of rises, farther": np.where(m < 0, -m, 0)[zones["farther"]].sum() / size[zones["farther"]].sum()}
        out[f"{n}, {name} minutes"] = {k: [round(float(block[s][k]), 4) for s in SEEDS] for k in block[42]}

# ---- by distance along the road, 30 minutes ahead
edges = range(11)
profile = {}
for side, a, b in (("downstream", road, road.T), ("upstream", road.T, road)):
    masks = [(a > low) & (a <= low + 1) & (b > a + 5) & others for low in edges[:-1]]
    for n in NETWORKS:
        profile[f"{n}, {side}"] = [[round(float(maps[n, s][1][m].mean()), 4) for m in masks] for s in SEEDS]
out["mean fall by distance, classes of 1 km from 0 to 10 km, 30 minutes"] = profile

# ---- how alike two trainings are: correlation of their maps, and what the average of the two saves
trainings = [(n, s) for n in NETWORKS for s in SEEDS]
kinds = {"two V19": [(0, 1), (0, 2), (1, 2)], "two D2STGNN": [(3, 4), (3, 5), (4, 5)], "V19 and D2STGNN": [(i, j) for i in range(3) for j in range(3, 6)]}
for zone, mask in (("all other sensors", others), ("farther than 10 km", zones["farther"])):
    for h, name in enumerate(HORIZONS):
        c = np.corrcoef([maps[t][h][mask] for t in trainings])
        out[f"correlation of two maps, {zone}, {name} minutes"] = {k: [round(float(c[p]), 4) for p in pairs] for k, pairs in kinds.items()}
ten = {t: np.argsort(-np.where(itself, -1, np.abs(maps[t][1])), axis=1)[:, :10] for t in trainings}
out["shared among the ten strongest other sensors, 30 minutes"] = {k: [round(float(np.mean([len(set(ten[trainings[a]][i]) & set(ten[trainings[b]][i])) / 10 for i in range(N)])), 4) for a, b in pairs] for k, pairs in kinds.items()}
far = {t: np.where(zones["farther"], np.abs(maps[t][1]), 0).sum(0) for t in trainings}
out["share of the ten strongest sensors in the influence from farther than 10 km, 30 minutes"] = {n: [round(float(np.sort(far[n, s])[-10:].sum() / far[n, s].sum()), 4) for s in SEEDS] for n in NETWORKS}

alike = np.mean([np.corrcoef([maps[t][h][others] for t in trainings]) for h in range(3)], axis=0)
errors = json.loads((HERE.parent / "data" / "pairs_of_two.json").read_text(encoding="utf-8"))
in_file = {"two V19": "two V19", "two D2STGNN": "two D2STGNN", "V19 and D2STGNN": "V19 and D2STGNN, all nine"}
flat = [p for pairs in kinds.values() for p in pairs]
fifteen = {"pairs": [" and ".join(f"{trainings[i][0]} {trainings[i][1]}" for i in p) for p in flat], "likeness, mean of three horizons": [round(float(alike[p]), 4) for p in flat]}
for part, words in (("val", "validation"), ("test", "test")):
    e = errors[f"{part}: METR-LA"]
    single = [*e["one V19"]["each"], *e["one D2STGNN"]["each"]]
    saved = [(single[a] + single[b]) / 2 - x for (a, b), x in zip(flat, [x for k in kinds for x in e[in_file[k]]["each"]])]
    likeness = [alike[p] for p in flat]
    fifteen[f"saved, {words}, mph"] = [round(x, 4) for x in saved]
    fifteen[f"correlation of likeness and saving, {words}"] = {"all 15": round(float(np.corrcoef(likeness, saved)[0, 1]), 2), "the nine of V19 and D2STGNN": round(float(np.corrcoef(likeness[6:], saved[6:])[0, 1]), 2)}
out["the 15 pairs of trainings"] = fifteen

# ---- parts of V19 without information: rise of the validation error, mph
parts = {}
for s in SEEDS:
    log = (HERE / "logs" / f"parts_{s}.log").read_text(encoding="utf-8")
    rises = {k: float(v) for k, v in re.findall(r"^  ([a-z ]+): \+([\d.]+)$", log, flags=re.M)}
    one_off = [x for row in re.findall(r"^    [TS]\d (\[.*\])$", log.split("one head looking")[0], flags=re.M) for x in json.loads(row)]
    parts[s] = {**rises, "one head switched off: heads with a rise below 0.01": sum(x < 0.0095 for x in one_off), "one head switched off: largest rise": max(one_off), "heads": len(one_off)}
out["parts of V19 without information, rise of the validation error"] = parts

(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print("summary.json written,", len(out), "entries")
