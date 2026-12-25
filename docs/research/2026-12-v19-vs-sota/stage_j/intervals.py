"""From the sums of again.py to differences with intervals, by the rules written into the plan of stage J before the runs.

    python intervals.py FOLDER OUT.json [DATASET]       reads FOLDER/sums_DATASET_SPLIT.npz, or cells_... where that is missing
    python intervals.py reduce FOLDER [DATASET]         makes the small sums_... files from the large cells_... files of again.py
    python intervals.py test                            made-up errors with a known answer

Variance of a difference = variance over days (whole days drawn again, networks fixed) + variance over trainings (pairs of equal seeds: three differences;
kinds of pairs that share networks: leaving out one of the six networks at a time). 95% interval: Student's t, degrees of freedom after Satterthwaite.
Days are drawn one by one and in blocks of three. The wider interval is given, so `resolved` means that both exclude zero, as the plan asks. (The plan had meant
to print the one with single days. That was changed when the results were known, because neighbouring days can resemble each other; no answer depends on it.)"""
import functools
import json
import math
import os
import sys

import numpy as np

SEEDS, DRAWS = (42, 43, 44), 10_000
STEPS = {"average": range(12), "15 min": (2,), "30 min": (5,), "60 min": (11,)}
TWO, NINE = [(42, 43), (42, 44), (43, 44)], [(i, j) for i in SEEDS for j in SEEDS]


@functools.lru_cache(None)
def t_quantile(df, p=0.975):
    """Quantile of Student's t for any degrees of freedom > 0, by integrating its density."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def below(t, n=4000):                                                               # Simpson, from 0 to t, with t = tan(u) for the long tails
        u = np.linspace(0, math.atan(t), n + 1)
        f = c * (1 + np.tan(u) ** 2 / df) ** (-(df + 1) / 2) / np.cos(u) ** 2
        return 0.5 + (u[1] / 3) * float(f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())
    low, high = 0.0, 1e4
    for _ in range(64):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < p else (low, middle)
    return (low + high) / 2


def name(group, seed):
    base, _, mark = group.partition("+")
    return f"{base}{seed}" + (f"+{mark}" if mark else "")


def reduce(path):
    """What the analysis needs from a cells file: absolute errors by day, step and state; squared ones by day and step (without | with an unknown state);
    absolute errors by part of the day and by sensor; and how often the two errors of a pair have opposite signs."""
    z = np.load(path)
    shape = tuple(z["shape"].tolist())                                                                # days, 12 steps, states, other | rush hours
    a, sq, count = z["abs"].reshape(-1, *shape), z["sq"].reshape(-1, *shape).sum(-1), z["count"].reshape(shape)
    small = lambda v: v.astype(np.float32)                                                            # noqa: E731
    return {**{k: z[k] for k in ("names", "pairs", "days", "states", "sensors")}, "abs": small(a.sum(-1)), "sq": small(np.stack([sq[..., :4].sum(-1), sq[..., 4]], -1)), "count": count.sum(-1).astype(np.int64),
            "part_abs": a.sum((1, 2, 3)), "part_count": count.sum((0, 1, 2)), "opposite": z["opposite"].sum(1), "sensor_abs": small(z["sensor_abs"].reshape(len(a), -1, 4).sum(-1)), "sensor_count": z["sensor_count"].reshape(-1, 4).sum(-1)}


class Split:
    """One period of one dataset: errors by network or pair, day, step and state."""

    def __init__(self, path):
        z = dict(np.load(path)) if os.path.basename(path).startswith("sums_") else reduce(path)
        self.days, self.states = z["days"].tolist(), z["states"].tolist()
        self.names = {n: i for i, n in enumerate(z["names"].tolist())}
        self.pairs = {n: i for i, n in enumerate(z["pairs"].tolist())}
        self.abs, self.sq, self.count = (z[k].astype(float) for k in ("abs", "sq", "count"))
        self.part_abs, self.part_count, self.opposite, self.sensor_abs, self.sensor_count = (z[k].astype(float) for k in ("part_abs", "part_count", "opposite", "sensor_abs", "sensor_count"))
        rng, d = np.random.default_rng(0), len(self.days)
        self.weights = rng.multinomial(d, np.full(d, 1 / d), size=DRAWS).astype(float)               # how often each day is drawn
        blocks = np.arange(d) // 3
        self.block_weights = rng.multinomial(blocks[-1] + 1, np.full(blocks[-1] + 1, 1 / (blocks[-1] + 1)), size=DRAWS)[:, blocks].astype(float)

    def error(self, n, metric="MAE", steps=range(12), states=None, weights=None):
        """The error of a network or pair over all days (weights None) or for every draw of days."""
        steps, states = list(steps), list(range(len(self.states))) if states is None else list(states)
        if metric == "MAE":
            part = self.abs[self.names[n]][:, steps][:, :, states].sum((1, 2))
        else:                                                                                         # squared errors: all states, or all but the unknown one
            assert states in ([0, 1, 2, 3], [0, 1, 2, 3, 4])
            part = self.sq[self.names[n]][:, steps][:, :, :len(states) - 3].sum((1, 2))
        count = self.count[:, steps][:, :, states].sum((1, 2))
        value = part.sum() / count.sum() if weights is None else weights @ part / (weights @ count)
        return value if metric == "MAE" else np.sqrt(value)


def interval(value, days, networks, number_of_days):
    """Value, both standard errors, degrees of freedom and the 95% interval."""
    vd, vn = days ** 2, networks ** 2
    df = (vd + vn) ** 2 / (vn ** 2 / 2 + vd ** 2 / (number_of_days - 1)) if vd + vn > 0 else 1.0
    half = max(t_quantile(df) * math.sqrt(vd + vn), t_quantile(2) * networks)               # never narrower than the interval from the trainings alone
    return {"value": value, "se networks": networks, "df": df, "low": value - half, "high": value + half, "resolved": bool(abs(value) > half)}


def finish(x, value, draws, blocks, networks):
    """The wider of the two intervals, from single days and from blocks of three days; `resolved` thus means that both exclude zero."""
    days, three = float(np.nanstd(draws, ddof=1)), float(np.nanstd(blocks, ddof=1))
    one, other = interval(value, days, networks, len(x.days)), interval(value, three, networks, math.ceil(len(x.days) / 3))
    wide, drawn = (other, "blocks of three") if other["high"] > one["high"] else (one, "single days")
    return {**wide, "drawn": drawn, "resolved with single days": one["resolved"], "resolved with blocks": other["resolved"], "se days": days, "se days, blocks of three": three, "low, single days": one["low"], "high, single days": one["high"]}


def by_seed(x, first, second, **how):
    """Mean over the seeds of (first - second); both are functions of the seed that give a name."""
    each = [x.error(first(s), **how) - x.error(second(s), **how) for s in SEEDS]
    draws, blocks = (np.mean([x.error(first(s), weights=w, **how) - x.error(second(s), weights=w, **how) for s in SEEDS], 0) for w in (x.weights, x.block_weights))
    return {**finish(x, float(np.mean(each)), draws, blocks, float(np.std(each, ddof=1) / math.sqrt(3))), "by seed": [float(e) for e in each]}


def kinds(x, a, g, other, what, **how):
    """One of each (nine pairs) against two copies of `other` (a or g): 'error' of the averages, or what averaging 'saves'."""
    def table(weights=None):
        one = {k: {s: x.error(name(k, s), weights=weights, **how) for s in SEEDS} for k in (a, g)}
        mixed = {p: x.error(f"{name(a, p[0])} & {name(g, p[1])}", weights=weights, **how) for p in NINE}
        copies = {p: x.error(f"{name(other, p[0])} & {name(other, p[1])}", weights=weights, **how) for p in TWO}
        if what == "saves":
            mixed = {p: (one[a][p[0]] + one[g][p[1]]) / 2 - v for p, v in mixed.items()}
            copies = {p: (one[other][p[0]] + one[other][p[1]]) / 2 - v for p, v in copies.items()}
        return mixed, copies
    mean = lambda d, keep=lambda p: True: sum(v for p, v in d.items() if keep(p)) / sum(1 for p in d if keep(p))                     # noqa: E731
    mixed, copies = table()
    value, variance = mean(mixed) - mean(copies), 0.0
    for k, group in enumerate((a, g)):                                                                                             # leave one network out
        left = [mean(mixed, lambda p, s=s, k=k: p[k] != s) - (mean(copies, lambda p, s=s: s not in p) if group == other else mean(copies)) for s in SEEDS]
        variance += 2 / 3 * sum((v - sum(left) / 3) ** 2 for v in left)
    draws, blocks = (mean(m) - mean(c) for m, c in (table(x.weights), table(x.block_weights)))
    return finish(x, float(value), draws, blocks, math.sqrt(variance))


SETTINGS = {"METR-LA": {"one hour": ("a", "g"), "history": ("al+h", "g+h"), "corrections only": ("a+h", "g+h"), "control": ("a+c", "g+c")},
            "PEMS-BAY": {"one hour": ("a", "g"), "history": ("al+h", "g+h"), "older readings for both": ("al+h", "gl+h"), "corrections only": ("a+h", "g+h"), "control": ("a+c", "g+c")}}


def report(folder, only=None):
    out = {}
    for dataset, settings in SETTINGS.items():
        if only and dataset != only:
            continue
        for split in ("val", "test"):
            path = f"{folder}/sums_{dataset}_{split}.npz"
            if not os.path.exists(path):
                path = path.replace("sums_", "cells_")
            if not os.path.exists(path):
                continue
            x = Split(path)
            here = out[f"{dataset}, {split}"] = {"days": len(x.days), "MAE": {n: {h: float(x.error(n, steps=k, states=range(4) if n == "last reading" else None)) for h, k in STEPS.items()} for n in x.names}}
            here["RMSE"] = {n: {h: float(x.error(n, "RMSE", k, range(4) if n == "last reading" else None)) for h, k in STEPS.items()} for n in x.names}
            for label, (a, g) in settings.items():
                pair = lambda s, a=a, g=g: f"{name(a, s)} & {name(g, s)}"                                                             # noqa: E731
                rows = {}
                for metric in ("MAE", "RMSE"):
                    for h, k in STEPS.items():
                        how = {"metric": metric, "steps": k}
                        rows[f"V20 - V19, {metric}, {h}"] = by_seed(x, pair, lambda s, a=a: name(a, s), **how)
                        rows[f"V20 - D2STGNN, {metric}, {h}"] = by_seed(x, pair, lambda s, g=g: name(g, s), **how)
                        rows[f"one of each - two D2STGNN, {metric}, {h}"] = kinds(x, a, g, g, "error", **how)
                        rows[f"one of each - two V19, {metric}, {h}"] = kinds(x, a, g, a, "error", **how)
                        rows[f"extra saving over two D2STGNN, {metric}, {h}"] = kinds(x, a, g, g, "saves", **how)
                        if label != "one hour":
                            rows[f"with {label} - one hour, {metric}, {h}"] = by_seed(x, pair, lambda s: f"a{s} & g{s}", **how)
                # traffic states and parts of the day
                states = {}
                gain = {m: sum(float((x.abs[x.names[name(m, s)]] - x.abs[x.names[pair(s)]]).sum()) for s in SEEDS) for m in (a, g)}
                for i, state in enumerate(x.states):
                    on = int((x.count[:, :, i].sum(1) > 0).sum())                       # days on which the state occurs
                    if on == 0:
                        continue
                    ours = {m: sum(float((x.abs[x.names[name(m, s)]] - x.abs[x.names[pair(s)]])[:, :, i].sum()) for s in SEEDS) for m in (a, g)}
                    states[state] = {"days": on, "share of the readings": float(x.count[:, :, i].sum() / x.count.sum()), "last reading": None if state == "unknown" else float(x.error("last reading", states=[i])),
                                     "V19": float(np.mean([x.error(name(a, s), states=[i]) for s in SEEDS])), "D2STGNN": float(np.mean([x.error(name(g, s), states=[i]) for s in SEEDS])),
                                     "V20": float(np.mean([x.error(pair(s), states=[i]) for s in SEEDS])), "share of the gain over V19": ours[a] / gain[a], "share of the gain over D2STGNN": ours[g] / gain[g],
                                     **({"V20 - V19": by_seed(x, pair, lambda s, a=a: name(a, s), states=[i]), "V20 - D2STGNN": by_seed(x, pair, lambda s, g=g: name(g, s), states=[i])} if on >= 10 else {})}
                # added when the results were known: V19 against D2STGNN by state, and all three by the state at the last reading alone, which does not depend on what is to be forecast
                for state, q in states.items():
                    if q["days"] >= 10:
                        q["V19 - D2STGNN"] = by_seed(x, lambda s, a=a: name(a, s), lambda s, g=g: name(g, s), states=[x.states.index(state)])
                now = {}
                for state, i in (("free", [0, 1]), ("congested", [2, 3])):
                    now[state] = {"share of the readings": float(x.count[:, :, i].sum() / x.count.sum()), "V19": float(np.mean([x.error(name(a, s), states=i) for s in SEEDS])), "D2STGNN": float(np.mean([x.error(name(g, s), states=i) for s in SEEDS])),
                                  "V20": float(np.mean([x.error(pair(s), states=i) for s in SEEDS])), "V20 - V19": by_seed(x, pair, lambda s, a=a: name(a, s), states=i), "V20 - D2STGNN": by_seed(x, pair, lambda s, g=g: name(g, s), states=i),
                                  **{f"V19 - D2STGNN{t}": by_seed(x, lambda s, a=a: name(a, s), lambda s, g=g: name(g, s), states=i, steps=k) for t, k in (("", range(12)), (", 15 min", (2,)), (", 60 min", (11,)))}}
                # what one of each saves beyond two D2STGNN, day by day and sensor by sensor (means over the pairs)
                mixed, copies = [(name(a, i), name(g, j)) for i, j in NINE], [(name(g, i), name(g, j)) for i, j in TWO]
                saved = lambda f, ps: np.mean([(f(i) + f(j)) / 2 - f(f"{i} & {j}") for i, j in ps], 0)                                  # noqa: E731
                extra = {w: saved(f, mixed) - saved(f, copies) for w, f in (("days", lambda n: x.abs[x.names[n]].sum((1, 2))), ("sensors", lambda n: x.sensor_abs[x.names[n]]))}
                rows_added = {f"V19 - D2STGNN, MAE, {h}": by_seed(x, lambda s, a=a: name(a, s), lambda s, g=g: name(g, s), steps=k) for h, k in STEPS.items()}
                parts = {}
                for i, part in enumerate(("other hours", "rush hours")):
                    c = x.part_count[i]
                    e = lambda n, i=i, c=c: float(x.part_abs[x.names[n], i] / c)                                                     # noqa: E731
                    parts[part] = {"share of the readings": float(c / x.part_count.sum()), "V19": float(np.mean([e(name(a, s)) for s in SEEDS])), "D2STGNN": float(np.mean([e(name(g, s)) for s in SEEDS])), "V20": float(np.mean([e(pair(s)) for s in SEEDS]))}
                # by day and by sensor: means over the seeds
                day = {k: np.mean([x.abs[x.names[f(s)]].sum((1, 2)) for s in SEEDS], 0) / x.count.sum((1, 2)) for k, f in {"V20": pair, "V19": lambda s, a=a: name(a, s), "D2STGNN": lambda s, g=g: name(g, s)}.items()}
                at = {k: np.mean([x.sensor_abs[x.names[f(s)]] for s in SEEDS], 0) / np.maximum(x.sensor_count, 1) for k, f in {"V20": pair, "V19": lambda s, a=a: name(a, s), "D2STGNN": lambda s, g=g: name(g, s)}.items()}
                sign = {k: float(np.mean([x.opposite[x.pairs[p]] for p in ps]) / x.count.sum()) for k, ps in
                        {"two V19": [f"{name(a, i)} & {name(a, j)}" for i, j in TWO], "two D2STGNN": [f"{name(g, i)} & {name(g, j)}" for i, j in TWO], "one of each": [f"{name(a, i)} & {name(g, j)}" for i, j in NINE]}.items()}
                here[label] = {"differences": rows, "states": states, "added: state at the last reading": now, "added: V19 against D2STGNN": rows_added, "added: extra saving over two D2STGNN above zero": {w: [int((v > 0).sum()), len(v)] for w, v in extra.items()}, "parts of the day": parts, "errors with opposite signs, share": sign,
                               "days on which V20 is better": {k: int((day["V20"] < day[k]).sum()) for k in ("V19", "D2STGNN")}, "sensors at which V20 is better": {k: int((at["V20"] < at[k]).sum()) for k in ("V19", "D2STGNN")}, "sensors": len(at["V20"])}
            # added when the results were known: what older readings and the correction bring to single networks and to V20
            more = {"V19: older readings": ("al", "a"), "V19: correction": ("a+h", "a"), "V19: correction on top of older readings": ("al+h", "al"), "V19: both": ("al+h", "a"), "D2STGNN: correction": ("g+h", "g"),
                    **({"D2STGNN: older readings": ("gl", "g"), "D2STGNN: correction on top of older readings": ("gl+h", "gl"), "D2STGNN: older readings on top of the correction": ("gl+h", "g+h"), "D2STGNN: correction instead of older readings": ("g+h", "gl"), "D2STGNN: both": ("gl+h", "g")} if dataset == "PEMS-BAY" else {})}
            here["added: single networks"] = {f"{words}, MAE, {h}": by_seed(x, lambda s, n=new: name(n, s), lambda s, o=old: name(o, s), steps=k) for words, (new, old) in more.items() for h, k in STEPS.items()}
            here["added: V20 with corrections only - with history, MAE, average"] = by_seed(x, lambda s: f"a{s}+h & g{s}+h", lambda s: f"al{s}+h & g{s}+h")
    return out


def self_test():
    """Made-up errors with a known answer: the intervals have to cover the true difference in about 95% of the cases."""
    assert abs(t_quantile(2) - 4.30265) < 1e-3 and abs(t_quantile(23) - 2.06866) < 1e-3 and abs(t_quantile(3.7) - 2.8677) < 2e-3, (t_quantile(2), t_quantile(23), t_quantile(3.7))
    rng, inside, extra_inside, runs = np.random.default_rng(1), 0, 0, 200
    global DRAWS
    old, DRAWS = DRAWS, 400
    for _ in range(runs):
        days, shape = 30, (30, 12, 5)
        count = np.full(shape, 100.0)
        level = {**{f"a{s}": 3.0 + rng.normal(0, .01) for s in SEEDS}, **{f"g{s}": 2.95 + rng.normal(0, .01) for s in SEEDS}}
        noise = {k: rng.normal(0, .05, days) for k in ("a", "g", "ag", "aa", "gg")}                              # what a day does to one kind of forecast
        e = {n: v + noise[n[0]] for n, v in level.items()}
        for i in SEEDS:
            for j in SEEDS:
                e[f"a{i} & g{j}"] = (level[f"a{i}"] + level[f"g{j}"]) / 2 - .05 + noise["ag"]
        for k in "ag":
            for i, j in TWO:
                e[f"{k}{i} & {k}{j}"] = (level[f"{k}{i}"] + level[f"{k}{j}"]) / 2 - .03 + noise[k * 2]
        x = Split.__new__(Split)
        x.days, x.states, x.names = list(range(days)), list("abcde"), {n: q for q, n in enumerate(e)}
        x.abs, x.count = np.stack([v[:, None, None] * count for v in e.values()]), count
        w = np.random.default_rng(_)
        x.weights = w.multinomial(days, np.full(days, 1 / days), size=DRAWS).astype(float)
        x.block_weights = w.multinomial(10, np.full(10, .1), size=DRAWS)[:, np.arange(days) // 3].astype(float)
        r = by_seed(x, lambda s: f"a{s} & g{s}", lambda s: f"g{s}")
        inside += r["low"] <= -.025 <= r["high"]                                                              # truth: (3.0 + 2.95) / 2 - 0.05 - 2.95
        r = kinds(x, "a", "g", "g", "saves")
        extra_inside += r["low"] <= .02 <= r["high"]                                                          # truth: 0.05 - 0.03
    DRAWS = old
    print(f"covered: {inside / runs:.3f} and {extra_inside / runs:.3f} of {runs} (0.95 expected)")
    assert min(inside, extra_inside) / runs > .89


if __name__ == "__main__":
    if sys.argv[1] == "test":
        self_test()
    elif sys.argv[1] == "reduce":
        for dataset in sys.argv[3:4] or SETTINGS:
            for split in ("val", "test"):
                np.savez_compressed(f"{sys.argv[2]}/sums_{dataset}_{split}.npz", **reduce(f"{sys.argv[2]}/cells_{dataset}_{split}.npz"))
    else:
        result = report(sys.argv[1], *sys.argv[3:4])
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print("written:", sys.argv[2], {k: [x for x in list(v)[3:] if not x.startswith("added")] for k, v in result.items()})
