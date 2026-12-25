"""J1, J5 and J6: every network and every pair forecasts a split again. The errors are summed by day, step, traffic state and part of the day.

    python again.py DATASET SPLIT           DATASET: METR-LA or PEMS-BAY, SPLIT: val or test

Run val first: it fits the missing corrections and, on METR-LA, writes down whether the mark of J5 is reached. test refuses without that.
Writes OUT/cells_DATASET_SPLIT.npz (sums) and OUT/again_DATASET_SPLIT.json (errors, comparison with the recorded ones)."""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch

from j_common import DEVICE, OUT, QUICK, SEEDS, bundles, correction, limits, load, networks, recorded, save_json
from visu_predict.calibration import _History
from visu_predict.training import predict

dataset, split = sys.argv[1:3]
if split == "test" and not os.path.exists(f"{OUT}/again_{dataset}_val.json"):
    sys.exit("score validation first")
torch.backends.cuda.matmul.allow_tf32 = True            # as in the final passes of training and in `calibrate`
both = bundles(dataset)
data = both[()]
windows = {lags: getattr(both[lags], "val" if QUICK else split) for lags in both}      # the rehearsal never reads the test period
if QUICK:
    windows = {lags: w.at(w.starts[::40]) for lags, w in windows.items()}
starts, N = windows[()].starts, data.num_nodes
readings = data.val.t["y"]
steps = starts[:, None] + torch.arange(12, 24, device=DEVICE)
y = readings[steps]                                                     # (W, 12, N), 0 = missing

# ---------------------------------------------------------------- where every forecast belongs
stamps = data.timestamps[steps.cpu().numpy().ravel()]
days, day = np.unique(stamps.normalize().to_numpy(), return_inverse=True)
hour = stamps.hour + stamps.minute / 60
rush = (stamps.dayofweek < 5) & (((hour >= 6) & (hour < 9)) | ((hour >= 15) & (hour < 19)))
W = len(starts)
day, rush = (torch.as_tensor(np.asarray(v).reshape(W, 12, 1), dtype=torch.long, device=DEVICE) for v in (day, rush))
limit = limits(data)
hour_before = readings[starts[:, None] + torch.arange(12, device=DEVICE)]                                          # (W, 12, N)
newest = ((hour_before > 0) * torch.arange(1, 13, device=DEVICE)[:, None]).amax(1)                                 # (W, N), 0 = no reading
last = hour_before.gather(1, (newest - 1).clamp_min(0)[:, None])                                                   # (W, 1, N)
free_now, free_then = (last >= limit), (y >= limit)
STATES = ("free", "slowing", "congested", "recovering", "unknown")
state = torch.where(free_now, torch.where(free_then, 0, 1), torch.where(free_then, 3, 2))
state = torch.where((newest > 0)[:, None], state, 4)
step = torch.arange(12, device=DEVICE)[None, :, None]
cell = ((day * 12 + step) * len(STATES) + state) * 2 + rush                                                         # (W, 12, N)
CELLS = len(days) * 12 * len(STATES) * 2
sensor = torch.arange(N, device=DEVICE) * 4 + torch.tensor([3, 3, 0, 3, 3, 1, 3, 3, 3, 3, 3, 2], device=DEVICE)[None, :, None]    # by sensor: 15, 30, 60 min, others
valid = (y > 0).flatten().nonzero()[:, 0]
cell, sensor = cell.expand(W, 12, N).flatten()[valid], sensor.expand(W, 12, N).flatten()[valid]
truth = y.flatten()[valid]


def by_cell(v):
    return torch.bincount(cell, weights=v.double(), minlength=CELLS).cpu().numpy()


def by_sensor(v):
    return torch.bincount(sensor, weights=v.double(), minlength=4 * N).cpu().numpy()


# ---------------------------------------------------------------- forecasts: "+h" with the history correction, "+c" with the control
errors, how, kept = {}, {}, {}
KEEP = ("al42", "g42", "al42+h", "g42+h") if (dataset, split) == ("PEMS-BAY", "test") else ()                       # for the worked example
for key, (folder, lags) in networks(dataset).items():
    bundle, w = both[lags], windows[lags]
    model, scaler = load(folder, bundle)
    plain, _ = predict(model, w, scaler, DEVICE)
    found = {key: plain}
    for mark, history in (("+h", True), ("+c", False)):
        c, how[key + mark] = correction(folder, bundle, model, scaler, history)
        found[key + mark] = c.apply(bundle, w.starts, plain)
    for name, forecast in found.items():
        forecast = forecast.to(DEVICE)
        errors[name] = forecast.flatten()[valid] - truth
        if name in KEEP:
            kept[name] = forecast.cpu()
    del model
print("forecasts made:", len(errors), f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

GROUPS = ("a", "g", "al+h", "g+h", "a+h", "a+c", "g+c", *(("gl+h",) if dataset == "PEMS-BAY" else ()))
BETWEEN = (("a", "g"), ("al+h", "g+h"), ("a+h", "g+h"), ("a+c", "g+c"), *((("al+h", "gl+h"),) if dataset == "PEMS-BAY" else ()))


def member(group, seed):
    base, _, mark = group.partition("+")
    return f"{base}{seed}" + (f"+{mark}" if mark else "")


pairs = [(member(g, i), member(g, j)) for g in GROUPS for i, j in itertools.combinations(SEEDS, 2)]
pairs += [(member(g, i), member(h, j)) for g, h in BETWEEN for i in SEEDS for j in SEEDS]

singles = list(errors)
repeat = (last.expand(W, 12, N).flatten()[valid] - truth)               # the last reading repeated; without meaning where the state is unknown
sums = {"abs": [], "sq": [], "sensor_abs": [], "opposite": [], "gap2": []}
for e in [*(errors[k] for k in singles), repeat]:
    sums["abs"].append(by_cell(e.abs())); sums["sq"].append(by_cell(e.double() ** 2)); sums["sensor_abs"].append(by_sensor(e.abs()))
for i, j in pairs:
    e = (errors[i] + errors[j]) / 2
    sums["abs"].append(by_cell(e.abs())); sums["sq"].append(by_cell(e.double() ** 2)); sums["sensor_abs"].append(by_sensor(e.abs()))
    sums["opposite"].append(by_cell((errors[i] * errors[j] < 0).float())); sums["gap2"].append(by_cell((errors[i].double() - errors[j].double()) ** 2))
names = [*singles, "last reading", *(f"{i} & {j}" for i, j in pairs)]
count, sensor_count = by_cell(torch.ones_like(truth)), by_sensor(torch.ones_like(truth))
np.savez_compressed(f"{OUT}/cells_{dataset}_{split}.npz", names=np.array(names), pairs=np.array([f"{i} & {j}" for i, j in pairs]), days=days.astype("datetime64[D]").astype(str), states=np.array(STATES),
                    count=count, sensor_count=sensor_count, sensors=np.array(data.sensor_ids), shape=np.array([len(days), 12, len(STATES), 2]), **{k: np.stack(v) for k, v in sums.items()})

# ---------------------------------------------------------------- errors, and the comparison with the recorded ones
grid = (len(days), 12, -1)
known, table = np.arange(CELLS) // 2 % len(STATES) < 4, {}               # cells where the last hour has a reading
for name, a in zip(names, sums["abs"], strict=True):
    a, n = (v * known if name == "last reading" else v for v in (a, count))                                         # without one, the last reading "forecasts" 0 mph
    a, n = a.reshape(grid).sum((0, 2)), n.reshape(grid).sum((0, 2))
    table[name] = {"h3": float(a[2] / n[2]), "h6": float(a[5] / n[5]), "h12": float(a[11] / n[11]), "all": float(a.sum() / n.sum())}
gaps = {}
for key, (folder, _) in networks(dataset).items():
    for name, corrected in ((key, False), (key + "+h", True)):
        old = recorded(folder, split, corrected) if not corrected or how[name] == "stored" else None
        if old:
            gaps[name] = max(abs(table[name][h] - old[h]) for h in old)
worst = max(gaps.values())
report = {"dataset": dataset, "split": split, "windows": W, "days": len(days), "MAE": table, "corrections": how, "difference to the recorded errors": gaps, "largest difference": worst}
mean = lambda pattern: float(np.mean([table[p]["all"] for p in pattern]))                                          # noqa: E731
if split == "val":
    equal = {n: mean([f"{member(g, s)} & {member(h, s)}" for s in SEEDS]) for n, (g, h) in {"one hour": ("a", "g"), "history": ("al+h", "g+h"), "corrections only": ("a+h", "g+h")}.items()}
    report["pairs of equal seeds"] = equal
    if dataset == "METR-LA":
        gain = equal["one hour"] - equal["history"]
        report["mark of J5"] = {"gain on validation": gain, "needed": 0.015, "reached": bool(gain >= 0.015)}
        print(f"J5: V20 with history {equal['history']:.4f}, with one hour {equal['one hour']:.4f}, corrections only {equal['corrections only']:.4f} on validation. "
              f"Gain {gain:+.4f}, mark 0.015: {'REACHED' if gain >= 0.015 else 'missed'}")
# a short summary for the dashboard: means over the seeds by traffic state and by day; the intervals come from intervals.py
where = {n: i for i, n in enumerate(names)}
whole, summary = count.reshape(len(days), 12, len(STATES), 2), {}
for label, (g, h) in {"one hour": ("a", "g"), "history": ("al+h", "g+h")}.items():
    kinds = {"V19": [member(g, s) for s in SEEDS], "D2STGNN": [member(h, s) for s in SEEDS], "V20": [f"{member(g, s)} & {member(h, s)}" for s in SEEDS]}
    e = {k: np.mean([sums["abs"][where[n]] for n in ns], 0).reshape(whole.shape) for k, ns in kinds.items()}
    summary[label] = {"MAE": {k: {x: float(np.mean([table[n][x] for n in ns])) for x in ("h3", "h6", "h12", "all")} for k, ns in kinds.items()},
                      "states": {s: {"share": float(whole[:, :, i].sum() / whole.sum()), **{k: float(v[:, :, i].sum() / max(whole[:, :, i].sum(), 1)) for k, v in e.items()}} for i, s in enumerate(STATES)},
                      "days": {k: [round(float(x), 4) for x in v.sum((1, 2, 3)) / np.maximum(whole.sum((1, 2, 3)), 1)] for k, v in e.items()}}
summary["first day"], report["summary"] = str(days[0])[:10], summary
save_json(f"again_{dataset}_{split}", report)
print({k: round(v["all"], 4) for k, v in table.items() if "&" not in k})

# ---------------------------------------------------------------- one worked example, chosen by rule: PEMS-BAY with history, seed 42
if KEEP:
    ea, eg = (kept[k].to(DEVICE) - y for k in ("al42+h", "g42+h"))
    size = ((ea + eg) / 2).abs().mean(1)                                # (W, N), mean over the twelve steps
    fits = (hour_before > 0).all(1) & (y > 0).all(1) & free_now[:, 0] & ~free_then[:, 5]                             # full readings, free now, congested in 30 minutes
    c, _ = correction("PEMS-BAY_d2stgnn_s42", data, *load("PEMS-BAY_d2stgnn_s42", data), True)
    past, order = _History(data), torch.where(fits, (size - size[fits].median()).abs(), torch.inf).flatten().argsort()
    average, end = (c.tensors["average_sum"], c.tensors["average_count"]), _History.row(past, pd.Timestamp(c.settings["average_end"]).tz_localize(None))
    for pick in order[:200].tolist():                                   # the one closest to the median whose four sources are known at all steps
        w, n = divmod(pick, N)
        sources = torch.stack([s[0, :, n] for s in past.sources(past.rows[steps[w:w + 1]], average, end)])
        if bool((sources > 0).all()):
            break
    example = {"rule": "test period, all readings there, free traffic at the forecast time, congested 30 minutes later; of these cases the one whose error (pair, mean over the twelve steps) is closest to their median and whose four sources are known at all steps",
               "cases": int(fits.sum()), "median error": float(size[fits].median()), "error": float(size[w, n]), "sensor": data.sensor_ids[n], "time of the last reading": str(data.timestamps[int(starts[w]) + 11]),
               "last hour": hour_before[w, :, n].tolist(), "readings": y[w, :, n].tolist(), "limit": float(limit[n]), **{k: v[w, :, n].tolist() for k, v in kept.items()},
               **{k: v.tolist() for k, v in zip(("yesterday", "last week", "last 14 days", "training period"), sources, strict=True)}}
    save_json("example", example)
    print("example:", example["sensor"], example["time of the last reading"], round(example["error"], 3), "median", round(example["median error"], 3))
print(f"{dataset} {split}: largest difference to the recorded errors {worst:.5f} mph over {len(gaps)} networks", "OK" if worst < 0.0005 or QUICK else "TOO LARGE")
sys.exit(0 if worst < 0.0005 or QUICK else 3)
