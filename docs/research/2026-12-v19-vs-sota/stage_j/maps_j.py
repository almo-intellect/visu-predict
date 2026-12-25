"""From the influence maps of inside_j.py to numbers, and the rules of J2 and J4 as written into the plan.   python maps_j.py FOLDER OUT.json"""
import json
import os
import sys

import numpy as np

SEEDS, HORIZONS = (42, 43, 44), ("15", "30", "60")
KINDS = {"V19": "a", "D2STGNN": "g", "V19 with older readings": "al", "D2STGNN with older readings": "gl"}


def zones(road):
    """Pairs (forecast sensor i, slowed sensor j) by distance along the road, the shorter of the two directions, and by side."""
    others, near, back = ~np.eye(len(road), dtype=bool), np.minimum(road, road.T), road.T
    distance = {"up to 5 km": (near <= 5) & others, "5 to 10 km": (near > 5) & (near <= 10), "farther": ~(near <= 10) & others}
    side = {"downstream": (road <= 5) & (back > road + 5) & others, "upstream": (back <= 5) & (road > back + 5) & others}     # j downstream of i: the drive from i to j is short, the way back at least 5 km longer
    return others, distance, side


def one_map(m, others, distance, side):
    size, n = np.abs(m), len(m)
    total, far = size[others].sum(), distance["farther"]
    column = np.where(far, size, 0).sum(0)
    return {"own": float(m[~others].mean()), "others, sum": float(total / n), **{f"share {k}": float(size[z].sum() / total) for k, z in distance.items()}, **{k: float(m[z].mean()) for k, z in side.items()},
            "rises, farther": float(np.where(m < 0, -m, 0)[far].sum() / size[far].sum()), "ten strongest sensors, farther": float(np.sort(column)[-10:].sum() / column.sum())}


def report(folder, dataset, road):
    others, distance, side = zones(road)
    maps = {k: [np.load(f"{folder}/influence_{dataset}_{c}{s}.npy").astype(float) for s in SEEDS] for k, c in KINDS.items() if os.path.exists(f"{folder}/influence_{dataset}_{c}42.npy")}
    out = {"sensors": len(road), "pairs": {"all": int(others.sum()), **{k: int(z.sum()) for k, z in {**distance, **side}.items()}, "with a distance": int((np.isfinite(np.minimum(road, road.T)) & others).sum())}}
    for k, three in maps.items():
        for h, words in enumerate(HORIZONS):
            each = [one_map(m[h], others, distance, side) for m in three]
            out[f"{k}, {words} minutes"] = {x: [e[x] for e in each] for x in each[0]}
    # likeness of two trainings: correlation of their maps, and the ten strongest other sensors that they share
    for first, second in (("V19", "D2STGNN"), ("V19 with older readings", "D2STGNN"), ("V19 with older readings", "D2STGNN with older readings")):
        if first not in maps or second not in maps:
            continue
        both = [*maps[first], *maps[second]]
        groups = {f"two {first}": [(0, 1), (0, 2), (1, 2)], f"two {second}": [(3, 4), (3, 5), (4, 5)], "one of each": [(i, j) for i in range(3) for j in range(3, 6)]}
        for zone, mask in (("all", others), ("farther", distance["farther"])):
            for h, words in enumerate(HORIZONS):
                c = np.corrcoef([m[h][mask] for m in both])
                out[f"correlation, {first} and {second}, {zone}, {words} minutes"] = {g: [float(c[p]) for p in pairs] for g, pairs in groups.items()}
        top = [np.argsort(-np.where(others, np.abs(m[1]), -1), 1)[:, :10] for m in both]
        out[f"shared among the ten strongest, {first} and {second}, 30 minutes"] = {g: [float(np.mean([len(set(top[a][i]) & set(top[b][i])) / 10 for i in range(len(road))])) for a, b in pairs] for g, pairs in groups.items()}
    if {"V19", "D2STGNN"} <= set(maps):
        c, a, g = out["correlation, V19 and D2STGNN, all, 30 minutes"], out["V19, 30 minutes"], out["D2STGNN, 30 minutes"]
        out["J2"] = {"1: copies more alike than the two networks": min(*c["two V19"], *c["two D2STGNN"]) > max(c["one of each"]), "2: larger share within 5 km in every D2STGNN": min(g["share up to 5 km"]) > max(a["share up to 5 km"]),
                     "3: downstream moves the forecast more than upstream in all six": all(d > u for x in (a, g) for d, u in zip(x["downstream"], x["upstream"], strict=True))}
    # by traffic state of the slowed sensor (first axis of `total`: 0 free, 1 congested) and of the forecast one (second axis)
    for k in ("V19", "D2STGNN"):
        if not os.path.exists(f"{folder}/states_{dataset}_{KINDS[k]}42.npz"):
            continue
        rows = {}
        for s in SEEDS:
            z = np.load(f"{folder}/states_{dataset}_{KINDS[k]}{s}.npz")
            total, number = z["total"].astype(float), z["number"].astype(float)
            for h, words in enumerate(HORIZONS):
                for slowed, a in (("free", [0]), ("congested", [1]), ("any", [0, 1])):
                    for target, b in (("any", [0, 1]), ("free", [0]), ("congested", [1])):
                        t, c = total[a][:, b][:, :, h].sum((0, 1)), number[a][:, b].sum((0, 1))
                        cell = {x: float(t[mask].sum() / c[mask].sum()) if c[mask].sum() else None for x, mask in {**side, "own": ~others}.items()}
                        cell["cases downstream"], cell["cases upstream"] = float(c[side["downstream"]].sum()), float(c[side["upstream"]].sum())
                        rows.setdefault(f"slowed {slowed}, forecast {target}, {words} minutes", []).append(cell)
        out[f"by state, {k}"] = rows
        # the direction as an angle: 45 degrees if both sides count alike, 90 if only downstream counts, more if a slower sensor upstream even raises the forecast
        direction = {x: [float(np.degrees(np.arctan2(r["downstream"], r["upstream"]))) for r in rows[f"slowed {x}, forecast any, 30 minutes"]] for x in ("free", "congested")}
        out[f"J4, {k}"] = {"direction, 30 minutes": direction, "larger when congested in all three": all(c > f for c, f in zip(direction["congested"], direction["free"], strict=True))}
    return out


if __name__ == "__main__":
    folder, result = sys.argv[1], {}
    for dataset in ("METR-LA", "PEMS-BAY"):
        if os.path.exists(f"{folder}/roads_{dataset}.npz"):
            result[dataset] = report(folder, dataset, np.load(f"{folder}/roads_{dataset}.npz")["road_km"].astype(float))
            print(dataset, {k: v for k, v in result[dataset].items() if k.startswith(("J2", "J4"))})
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
