"""
Correction after training: a small network that repairs the forecasts of a finished model.

A model trained on absolute error should have half of the readings above its forecast
and half below, at every speed (:func:`visu_predict.metrics.bias_profile`). Where it
does not, a network of about 13,000 weights, the same for all sensors, repairs that in
seconds and without new training. With ``history`` it also learns what the last hour
cannot show. It is fitted on training windows, or on days kept out of training, and
starts as "no change"::

    correction = fit_correction(data, starts, forecasts)    # (windows, steps, sensors), original scale
    corrected = correction.apply(data, data.val.starts, val_forecasts)
    correction.save("correction.pt")

It looks at one sensor of one window at a time. ``last`` is the last valid reading (the
first forecast step if there is none) and ``c`` the typical change of a reading over the
forecast horizon in the training period: 5.0 mph on METR-LA, 3.1 on PEMS-BAY. Inputs:

* (forecasts - last) / c and (older readings - last) / c, with gaps filled by ``last``;
* (last - free) / 10, (last forecast step - free) / 10 and (last - median) / 10, where
  ``free`` and ``median`` are the 85th percentile and the median of the sensor's
  training readings;
* with ``history``, for each of four sources: (source - forecast) / c, the same for the
  changes since the forecast time, and whether the source knows the first and last step.

The sources are the same clock time yesterday and last week (mean over 3 steps either
side), the mean of the last 14 days of the same kind (weekday or weekend), and the
average of the training period for this weekday and clock time without the target's own
day. So nothing after the forecast time is used, apart from that average.
"""

import argparse
import json
import os
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .analysis import score
from .benchmark import MODEL_DEFAULTS, _training_args, load_data, make_model
from .data import STDataBundle
from .metrics import bias_profile, masked_mae_loss
from .training import describe_environment, predict, save_predictions

ROWS_AND_PASSES = {False: (120_000, 6), True: (60_000, 10)}     # defaults of the fit without and with history
WIDTH, BATCH, LEARNING_RATE, WEIGHT_DECAY = 96, 2048, 2e-3, 1e-2
CHUNK = 128             # windows handled at a time, which bounds the memory

Starts = Sequence[int] | np.ndarray | torch.Tensor
Forecasts = np.ndarray | torch.Tensor


# =============================================================================
# History
# =============================================================================

def _valid(x: torch.Tensor) -> torch.Tensor:
    """Zero means missing, as in the metrics, and so does NaN."""
    return x.abs() > 1e-6


def _smooth(x: torch.Tensor, reach: int) -> torch.Tensor:
    """Mean of the valid readings up to ``reach`` rows away, for every row and sensor (0 = none)."""
    def mean(z: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool1d(z.T[None], 2 * reach + 1, stride=1, padding=reach)[0].T

    return torch.nan_to_num(mean(x) / mean((x > 0).float())).contiguous()


class _History:
    """What other days say about a clock time.

    Works on a full clock grid, where a day is always ``steps_per_day`` rows. A lag in rows
    of the file is wrong where the file lacks rows (PEMS-BAY: one hour on 12 March 2017).
    """

    def __init__(self, data: STDataBundle) -> None:
        values = data.val.t["y"]
        self.day = data.steps_per_day
        times = data.timestamps.tz_localize(None)       # the local clock, also where the file names its time zone
        self.midnight, self.slot = times[0].normalize(), pd.Timedelta("1D") / self.day
        self.rows = torch.tensor(self.row(times).to_numpy(), device=values.device)                  # file -> grid
        grid = values.new_zeros(int(self.rows[-1]) + 1, values.shape[1])
        grid[self.rows] = torch.where(_valid(values), values, 0.0)
        clock = torch.arange(len(grid), device=values.device)
        weekday = (self.midnight.dayofweek + clock // self.day) % 7
        self.weekend, self.week_slot = weekday >= 5, weekday * self.day + clock % self.day
        self.near, self.wide = _smooth(grid, 1), _smooth(grid, 3)

    def row(self, time: pd.Timestamp | pd.DatetimeIndex) -> int | pd.Index:
        """Grid row of a timestamp, or of every timestamp of an index."""
        return (time - self.midnight) // self.slot

    def training_average(self, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sums and counts of the readings before grid row ``end`` by weekday, clock time and sensor."""
        x, slots = self.near[:end], self.week_slot[:end]
        empty = x.new_zeros(7 * self.day, x.shape[1])
        return empty.index_add(0, slots, x), empty.index_add(0, slots, (x > 0).float())

    def sources(self, times: torch.Tensor, average: tuple[torch.Tensor, torch.Tensor],
                average_end: int) -> Iterator[torch.Tensor]:
        """The four sources for the grid rows ``times`` (B, K), each (B, K, N) with 0 = unknown.
        ``average`` is the :meth:`training_average` up to ``average_end``."""
        def before(series: torch.Tensor, days: int) -> torch.Tensor:
            rows = times - days * self.day
            return series[rows.clamp_min(0)] * (rows >= 0)[..., None]

        yield before(self.wide, 1)
        yield before(self.wide, 7)

        total = count = torch.zeros((), device=times.device)
        for days in range(1, 15):
            same_kind = self.weekend[(times - days * self.day).clamp_min(0)] == self.weekend[times]
            x = before(self.near, days) * same_kind[..., None]
            total, count = total + x, count + (x > 0)
        yield total / count.clamp_min(1)

        own = self.near[times] * (times < average_end)[..., None]
        total, count = (part[self.week_slot[times]] for part in average)
        total, count = total - own, count - (own > 0).float()
        yield torch.where(count > 0, total / count.clamp_min(1), 0.0)


# =============================================================================
# Correction
# =============================================================================

def _network(inputs: int, outputs: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                        nn.Linear(WIDTH, outputs))
    nn.init.zeros_(net[-1].weight)          # starts as "no change"
    nn.init.zeros_(net[-1].bias)
    return net


def _check(data: STDataBundle, starts: Starts, forecasts: Forecasts) -> tuple[torch.Tensor, torch.Tensor]:
    starts, forecasts = torch.as_tensor(starts, dtype=torch.long, device=data.val.device), torch.as_tensor(forecasts)
    expected = (len(starts), data.val.out_steps, data.num_nodes)
    if tuple(forecasts.shape) != expected:
        raise ValueError(f"forecasts have the shape {tuple(forecasts.shape)}, expected {expected}")
    return starts, forecasts


@dataclass
class Correction:
    """A fitted correction (see :func:`fit_correction`): all that :meth:`apply` needs besides the readings."""
    settings: dict[str, Any]
    tensors: dict[str, torch.Tensor]        # levels of the sensors, scaling of the inputs, training average
    networks: nn.ModuleList = field(default_factory=nn.ModuleList)

    @torch.no_grad()
    def apply(self, data: STDataBundle, starts: Starts, forecasts: Forecasts) -> torch.Tensor:
        """``forecasts`` (windows, steps, sensors; original scale) for the windows ``starts``, corrected, on the CPU."""
        starts, forecasts = _check(data, starts, forecasts)
        if len(self.tensors["free"]) != data.num_nodes:
            raise ValueError(f"this correction is for {len(self.tensors['free'])} sensors, not {data.num_nodes}")
        self.tensors = {k: v.to(starts.device) for k, v in self.tensors.items()}
        self.networks.to(starts.device)
        history = _History(data) if self.settings["history"] else None
        corrected = []
        for s, p in zip(starts.split(CHUNK), forecasts.split(CHUNK), strict=True):
            p = p.to(starts.device).float()
            x = self._scaled(self._inputs(data, history, s, p))
            change = torch.stack([net(x) for net in self.networks]).mean(0) * self.settings["scale"]
            corrected.append((p + change.transpose(1, 2)).cpu())
        return torch.cat(corrected)

    def state(self) -> dict[str, Any]:
        """All of it as numbers, text and tensors, for a file."""
        return {"settings": self.settings, "tensors": self.tensors, "networks": self.networks.state_dict()}

    @classmethod
    def from_state(cls, state: dict[str, Any], device: str = "cpu") -> "Correction":
        settings, tensors = state["settings"], state["tensors"]
        networks = nn.ModuleList(_network(len(tensors["mean"]), settings["out_steps"]) for _ in settings["seeds"])
        networks.load_state_dict(state["networks"])
        return cls(settings, tensors, networks.to(device))

    def save(self, path: str) -> None:
        torch.save(self.state(), path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "Correction":
        return cls.from_state(torch.load(path, map_location=device, weights_only=True), device)

    def _inputs(self, data: STDataBundle, history: _History | None, starts: torch.Tensor,
                forecast: torch.Tensor) -> torch.Tensor:
        """Inputs of all sensors in the windows ``starts`` (B,) with their ``forecast`` (B, out, N): (B, N, inputs)."""
        c, free, median = self.settings["scale"], self.tensors["free"], self.tensors["median"]
        in_steps, out_steps = data.val.in_steps, data.val.out_steps
        rows = starts[:, None] + torch.arange(in_steps + out_steps, device=starts.device)
        x = data.val.t["y"][rows[:, :in_steps]]                                             # (B, in, N)
        valid = _valid(x)
        newest = (valid * torch.arange(1, in_steps + 1, device=x.device)[:, None]).amax(1, keepdim=True)    # 0 = none
        last = torch.where(newest > 0, x.gather(1, (newest - 1).clamp_min(0)), forecast[:, :1])
        change = forecast - last
        parts = [change / c, (torch.where(valid, x, last)[:, :-1] - last) / c,
                 (last - free) / 10, (forecast[:, -1:] - free) / 10, (last - median) / 10]
        if history is not None:
            times = history.rows[rows[:, in_steps - 1:]]                                    # forecast time, targets
            average = self.tensors["average_sum"], self.tensors["average_count"]
            average_end = history.row(pd.Timestamp(self.settings["average_end"]).tz_localize(None))
            for source in history.sources(times, average, average_end):
                now, then = source[:, :1], source[:, 1:]
                known = then > 0
                parts += [torch.where(known, then - forecast, 0.0) / c,
                          torch.where(known & (now > 0), then - now - change, 0.0) / c,
                          known[:, [0, -1]].float()]
        return torch.cat(parts, dim=1).transpose(1, 2)

    def _scaled(self, inputs: torch.Tensor) -> torch.Tensor:
        # the limit is for rows unlike the fitted ones, e.g. a source that was hardly ever missing there
        return ((inputs - self.tensors["mean"]) / self.tensors["std"]).clamp(-10, 10)


# =============================================================================
# Fitting
# =============================================================================

def fitting_windows(data: STDataBundle, period: str = "train", count: int = 4096) -> np.ndarray:
    """``count`` random windows (0 = all) of the ``train`` or ``holdout`` period, in time order.

    The last ``in_steps + out_steps - 1`` windows are left out, because they share readings
    with the period that follows. Random, because evenly spaced windows can fall on the same
    few clock times of every day.
    """
    starts = data.splits[period][:-(data.val.in_steps + data.val.out_steps - 1)]
    if 0 < count < len(starts):
        starts = np.sort(np.random.default_rng(0).choice(starts, count, replace=False))
    return starts


def fit_correction(data: STDataBundle, starts: Starts, forecasts: Forecasts, history: bool = False,
                   rows: int | None = None, passes: int | None = None, seeds: Sequence[int] = (0, 1, 2)) -> Correction:
    """Fit a correction on a model's ``forecasts`` for the windows ``starts`` (see :func:`fitting_windows`).

    ``rows`` pairs of window and sensor are drawn at random from those with a valid label
    (default 120,000, with history 60,000). Each seed gives one network, which makes ``passes``
    over them (default 6, with history 10). The correction is the average of the networks.
    Everything else it knows comes from the readings before the holdout or, without one, the
    validation windows. Validation labels are never used.
    """
    starts, forecasts = _check(data, starts, forecasts)
    in_steps, out_steps, readings = data.val.in_steps, data.val.out_steps, data.val.t["y"]
    if int(starts.max()) + in_steps + out_steps > int(data.splits["val"][0]):
        raise ValueError("these windows share readings with the validation windows; choose them with fitting_windows()")
    if history and out_steps + 3 > data.steps_per_day:
        raise ValueError("with history, the forecast horizon must be shorter than a day")
    default_rows, default_passes = ROWS_AND_PASSES[history]
    rows, passes = default_rows if rows is None else rows, default_passes if passes is None else passes

    past = _History(data) if history else None
    settings, tensors = _training_statistics(data, past)
    settings = {"history": history, **settings, "out_steps": out_steps, "passes": passes, "seeds": list(seeds)}
    correction = Correction(settings, tensors)

    parts = []
    drawn = _draw_rows(data, starts, rows, seeds[0])
    for s, p, pick in zip(starts.split(CHUNK), forecasts.split(CHUNK), drawn.split(CHUNK), strict=True):
        p = p.to(starts.device).float()
        label = readings[s[:, None] + torch.arange(in_steps, in_steps + out_steps, device=s.device)]
        inputs = correction._inputs(data, past, s, p)
        parts.append([inputs[pick], p.transpose(1, 2)[pick], label.transpose(1, 2)[pick]])
    x, forecast, label = (torch.cat(part) for part in zip(*parts, strict=True))
    settings["rows"] = len(x)
    std = x.std(0)
    tensors |= {"mean": x.mean(0), "std": torch.where(std > 1e-3, std, 1.0)}
    x = correction._scaled(x)
    correction.networks.extend(_fit_network(x, forecast, label, settings["scale"], passes, seed) for seed in seeds)
    return correction


def _training_statistics(data: STDataBundle,
                         history: _History | None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Scale ``c``, levels of the sensors and, with history, the training average."""
    end, ahead = int(data.splits.get("holdout", data.splits["val"])[0]), data.val.out_steps
    x = data.val.t["y"][:end]
    valid = _valid(x)
    scale = float((x[ahead:] - x[:-ahead])[valid[ahead:] & valid[:-ahead]].abs().mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # a sensor without any reading gets the mean level
        levels = np.nanpercentile(torch.where(valid, x, torch.nan).cpu().numpy(), (85, 50), axis=0)
        levels = np.where(np.isnan(levels), np.nanmean(levels, axis=1, keepdims=True), levels)
    free, median = torch.as_tensor(levels, dtype=torch.float32, device=x.device)
    settings, tensors = {"scale": scale if scale > 0 else 1.0}, {"free": free, "median": median}
    if history is not None:
        average_end = int(history.rows[end - 1])                # without the last row: smoothing reads one row ahead
        settings["average_end"] = str(history.midnight + average_end * history.slot)
        tensors["average_sum"], tensors["average_count"] = history.training_average(average_end)
    return settings, tensors


def _draw_rows(data: STDataBundle, starts: torch.Tensor, rows: int, seed: int) -> torch.Tensor:
    """Mask (windows, sensors) of ``rows`` random pairs that have a valid label."""
    valid = _valid(data.val.t["y"])
    targets = torch.arange(data.val.in_steps, data.val.in_steps + data.val.out_steps, device=starts.device)
    labelled = torch.cat([valid[s[:, None] + targets].any(1) for s in starts.split(CHUNK)])
    candidates = labelled.flatten().nonzero()[:, 0]
    if not len(candidates):
        raise ValueError("the windows to fit on have no valid label")
    order = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))[:rows]
    drawn = torch.zeros_like(labelled)
    drawn.view(-1)[candidates[order.to(starts.device)]] = True
    return drawn


def _fit_network(x: torch.Tensor, forecast: torch.Tensor, label: torch.Tensor, scale: float, passes: int,
                 seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    net = _network(x.shape[1], label.shape[1]).to(x.device)
    size = min(BATCH, len(x))
    batches = len(x) // size
    optimiser = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, LEARNING_RATE, total_steps=passes * batches + 1,
                                                   pct_start=0.1)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(passes):
        for i in torch.randperm(len(x), generator=generator)[:batches * size].to(x.device).split(size):
            loss = masked_mae_loss(forecast[i] + scale * net(x[i]), label[i])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
    return net


# =============================================================================
# Command
# =============================================================================

def _load_run(run: str, a: argparse.Namespace) -> tuple[nn.Module, STDataBundle]:
    """The best weights of a finished run, and its data with the options it was trained with."""
    path, options = os.path.join(run, "best.pt"), _training_args(run)
    if not options or not os.path.exists(path):
        raise SystemExit(f"{run} is not a finished run of one network: best.pt or the training options in results.json are "
                         "missing (a V20 holds two such runs, v19 and d2stgnn; join them again after a new correction)")
    ns = argparse.Namespace(**{**MODEL_DEFAULTS, **options, "data_dir": a.data_dir, "device": a.device})
    data = load_data(ns)
    if ns.weather and not data.exo_dim:
        raise SystemExit(f"{run} was trained with --weather but no weather file was found in {a.data_dir}")
    model = make_model(ns, data)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return model.to(a.device), data


def _bias(labels: torch.Tensor, before: torch.Tensor, after: torch.Tensor) -> dict[str, Any]:
    """Bias profile before and after, on at most 1,000 of the windows (sorting them all takes longer than the fit)."""
    some = slice(None, None, -(-len(labels) // 1000))
    return {"windows": len(labels[some]), "before": bias_profile(before[some], labels[some]),
            "after": bias_profile(after[some], labels[some])}


def _fit_run(a: argparse.Namespace, model: nn.Module, data: STDataBundle) -> tuple[Correction, dict[str, Any]]:
    """Fit a correction on the model's own forecasts; also returns the bias on the windows it was fitted on."""
    if a.fit_on == "holdout" and data.holdout is None:
        raise SystemExit("--fit-on holdout needs a run trained with --holdout-days")
    starts = fitting_windows(data, a.fit_on, a.fit_windows)
    before, labels = predict(model, data.val.at(starts), data.scaler, a.device)
    history = bool(data.info["history_lags"]) if a.history == "auto" else a.history == "on"
    correction = fit_correction(data, starts, before, history, a.rows, a.passes)
    correction.settings |= {"fit_on": a.fit_on, "fit_windows": len(starts),
                            "fit_from": os.path.basename(os.path.normpath(a.fit_from)) if a.fit_from else None}
    return correction, _bias(labels, before, correction.apply(data, starts, before))


def _stored_correction(run: str, device: str) -> tuple[Correction, dict[str, Any]]:
    """The correction of a run and its report, as an earlier ``calibrate`` wrote them."""
    weights, report = os.path.join(run, "correction.pt"), os.path.join(run, "correction.json")
    if not (os.path.exists(weights) and os.path.exists(report)):
        raise SystemExit(f"{run} has no correction to score; fit one first, without --frozen")
    with open(report, encoding="utf-8") as f:
        return Correction.load(weights, device), json.load(f)


def run_calibrate(a: argparse.Namespace) -> dict[str, dict]:
    """Fit a correction for every run in ``a.runs`` and score it (``visu-predict calibrate``).

    Writes ``correction.pt`` and ``correction.json`` into the run folder. ``val`` in the JSON file
    are the metrics with the correction, laid out as in ``results.json``; ``before`` has those
    without it. The test split is read only with ``--score test``.

    ``--frozen`` scores the stored correction instead of fitting one: what is chosen on validation
    can then be scored on test unchanged. ``settings`` and ``environment`` stay those of the fit.
    """
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True        # as in the final passes of training
    shared = _fit_run(a, *_load_run(a.fit_from, a)) if a.fit_from and not a.frozen else None
    reports = {}
    for run in a.runs:
        model, data = _load_run(run, a)
        if a.frozen:
            correction, report = _stored_correction(run, a.device)
        else:
            correction, fit_bias = shared or _fit_run(a, model, data)
            report = {"before": {}, "bias": {"fit": fit_bias}, "settings": correction.settings,
                      "environment": describe_environment(a.device)}
        for split in ("val", "test"):
            path = os.path.join(run, f"{split}_predictions_corrected.npz")
            if os.path.exists(path) and not a.frozen:
                os.remove(path)                             # belongs to the correction that is replaced
            if split == "test" and a.score != "test":
                continue
            windows = getattr(data, split)
            before, labels = predict(model, windows, data.scaler, a.device)
            after = correction.apply(data, windows.starts, before)
            metrics = score(after.numpy(), labels.numpy())
            if a.frozen and split == "val":
                now, recorded = metrics["all"]["mae"], report["val"]["all"]["mae"]
                if abs(now - recorded) > 0.002:             # stop before the test split is read
                    raise SystemExit(f"{run}: the stored correction gives a validation MAE of {now:.4f}, not "
                                     f"{recorded:.4f} as recorded; the model, the data or the correction has changed")
            if split == "val":
                report["bias"]["val"] = _bias(labels, before, after)
            report["before"][split] = score(before.numpy(), labels.numpy())
            report[split] = metrics
            if split == "test" or a.save_predictions:
                save_predictions(path, after, labels, split)
        if not a.frozen:
            correction.save(os.path.join(run, "correction.pt"))
        with open(os.path.join(run, "correction.json"), "w") as f:
            json.dump(report, f, indent=1)
        print(format_report(os.path.basename(os.path.normpath(run)), report), flush=True)
        reports[run] = report
    return reports


def format_report(name: str, report: dict[str, Any]) -> str:
    """The errors before and after a correction as a compact table."""
    s = report["settings"]
    period = "training" if s["fit_on"] == "train" else "held-out"
    lines = [f"\n{name}: correction {'with' if s['history'] else 'without'} history, fitted on {s['rows']:,} rows of "
             f"{s['fit_windows']:,} {period} windows" + (f" of {s['fit_from']}" if s["fit_from"] else "")]
    for split, before in report["before"].items():
        steps = ["average" if key == "all" else f"{int(key[1:]) * 5} min" for key in before]
        for label, cells in ((f"{split} MAE", steps), ("before", [f"{m['mae']:.3f}" for m in before.values()]),
                             ("after", [f"{m['mae']:.3f}" for m in report[split].values()])):
            lines.append(f"{label:>9} | " + " ".join(f"{cell:>7}" for cell in cells))
    shares = [f"{b['before']['share_above']:.1f}% -> {b['after']['share_above']:.1f}% ({name})"
              for name, b in report["bias"].items()]
    lines.append(f"readings above the forecast (50% is right): {', '.join(shares)}")
    return "\n".join(lines)
