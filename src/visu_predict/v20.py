"""
V20: a V19 and a D2STGNN that work as one model.

The two networks err in different ways, so the mean of their forecasts is better than either of them
(docs/results.md). V20 is that mean, and one file holds all it needs: weights, scaling, corrections, road
graph and the names of the sensors. With history, V19 also reads the same clock time yesterday and last
week, and both forecasts are corrected with the last 14 days (:mod:`visu_predict.calibration`)::

    visu-predict forecast METR-LA --readings latest.csv                           # the trained model from Hugging Face
    visu-predict train --model v20 --dataset PEMS-BAY --history-lags 288 2016     # both networks -> runs/<run>/v20.pt
    visu-predict evaluate runs/<run>                                              # scored like any other run
    visu-predict forecast runs/<run> --readings latest.csv                        # the next hour of every sensor

    model = V20.from_pretrained("METR-LA")                                        # or V20.load("runs/<run>")
    table = model.forecast(readings)                                              # from pandas to pandas

``visu-predict combine`` makes such a file from runs that have been trained already.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import __version__
from .benchmark import (
    MODEL_DEFAULTS,
    _training_args,
    chosen_split,
    default_run_name,
    make_model,
    remove_files,
    report_scores,
    run_train,
)
from .calibration import Correction, run_calibrate
from .d2stgnn import D2STGNN
from .data import STDataBundle, WindowBatcher, ZScoreScaler, calendar_indices, load_st_benchmark, read_readings
from .hub import MODELS, trained_model
from .metrics import format_horizon_table, horizon_metrics
from .model import build_model
from .training import (
    RunLogger,
    _atomic_save,
    count_parameters,
    describe_environment,
    load_checkpoint,
    predict,
    save_predictions,
)

FILE, FORMAT = "v20.pt", "visu-predict V20, format 1"
PARTS = ("v19", "d2stgnn")              # folders of the two trainings inside a V20 run
HISTORY_DAYS = 14                       # how far back a correction with history looks
# V19's schedule in the published runs (configs/v19_runs.json): milestones and epochs. Other data: its recipe, with early stopping
V19_SCHEDULE = {"METR-LA": ([20, 22], 24), "PEMS-BAY": ([10, 14], 16)}
# the options of `train` that make sense for two networks at once; the others belong to one of them
SHARED_OPTIONS = {"command", "func", "model", "dataset", "data_dir", "out_dir", "run_name", "device", "seed", "in_steps", "out_steps",
                  "history_lags", "scaler", "epochs", "health_windows", "precision", "resume", "save_predictions", "no_test", "log_every",
                  "max_train_batches", "max_eval_batches"}


@dataclass
class Member:
    """One of the networks, with what turns its output into a forecast on the original scale."""
    name: str
    network: nn.Module
    scaler: ZScoreScaler
    scaler_readings: str = "all"            # the training readings behind the scaler, as in load_st_benchmark
    lags: tuple[int, ...] = ()
    correction: Correction | None = None
    weight: float = 1.0

    def forecast(self, data: STDataBundle, windows: WindowBatcher, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Forecasts and labels (windows, steps, sensors) of ``windows``, on the CPU."""
        forecasts, labels = predict(self.network, windows, self.scaler, device)
        if self.correction is not None:
            forecasts = self.correction.apply(data, windows.starts, forecasts)
        return forecasts, labels


class V20:
    """The weighted mean of several networks, normally one V19 and one D2STGNN, half each.

    Get one with :meth:`from_pretrained`, :meth:`load` or :meth:`from_runs`. ``sensors`` are the names of the sensors in the order the
    networks know them, ``adj`` the road graph, ``about`` notes on where the model comes from.
    """

    def __init__(self, members: Sequence[Member], sensors: Sequence[str], steps_per_day: int, in_steps: int = 12,
                 out_steps: int = 12, adj: np.ndarray | None = None, about: dict[str, Any] | None = None,
                 device: str = "cpu") -> None:
        total = sum(m.weight for m in members)
        if not members or min(m.weight for m in members) < 0 or total <= 0:
            raise ValueError("V20 needs at least one network, no weight below 0 and not all of them 0")
        self.members = [replace(m, weight=m.weight / total) for m in members]       # copies: they may belong to another V20
        for m in self.members:
            m.network.to(device).eval()
        self.sensors, self.steps_per_day = list(sensors), steps_per_day
        self.in_steps, self.out_steps = in_steps, out_steps
        self.adj, self.about, self.device = adj, about or {}, device

    # ---- making, saving and loading ---------------------------------------------------------------------------------

    @classmethod
    def from_runs(cls, runs: Sequence[str], data_dir: str = "data", weights: Sequence[float] | None = None,
                  device: str = "cpu") -> "V20":
        """Join finished runs of one dataset. ``data_dir`` holds its files, for the names of the sensors and the roads.

        Corrections with history (`visu-predict calibrate --history on`) are taken along. One without history is
        left out: it only repairs the forecasts of a faulty training.
        """
        weights = [1.0] * len(runs) if weights is None else [float(w) for w in weights]
        if len(weights) != len(runs):
            raise ValueError(f"{len(runs)} runs need {len(runs)} weights, not {weights}")
        options = [_options(run) for run in runs]
        shared = {(o["dataset"], o["in_steps"], o["out_steps"]) for o in options}
        if len(shared) != 1:
            raise ValueError(f"these runs differ in dataset or steps and cannot be joined: {sorted(shared)}")
        dataset, in_steps, out_steps = shared.pop()
        data = load_st_benchmark(data_dir, dataset, in_steps=in_steps, out_steps=out_steps)
        members = []
        for run, o, weight in zip(runs, options, weights, strict=True):
            network, scaler, _ = load_checkpoint(os.path.join(run, "best.pt"), adj=data.adj, device=device)
            if network.config["num_nodes"] != data.num_nodes:
                raise ValueError(f"{run} knows {network.config['num_nodes']} sensors, {dataset}.csv has {data.num_nodes}")
            path = os.path.join(run, "correction.pt")
            correction = Correction.load(path, device) if os.path.exists(path) else None
            if correction is not None and not correction.settings["history"]:
                correction = None
            members.append(Member(os.path.basename(os.path.normpath(run)), network, scaler, o["scaler"],
                                  tuple(o["history_lags"]), correction, weight))
        roads = any(isinstance(m.network, D2STGNN) or m.network.config.get("graph_bias") for m in members)
        return cls(members, data.sensor_ids, data.steps_per_day, in_steps, out_steps, data.adj if roads else None,
                   {"dataset": dataset, "package": __version__, "no_test": any(o.get("no_test") for o in options)}, device)

    def save(self, path: str) -> None:
        """Write everything into one file. It holds only numbers and text, so it can be opened without running code."""
        members = [{"name": m.name, "model_class": type(m.network).__name__, "model_config": m.network.config,
                    "weights": m.network.state_dict(), "scaler": m.scaler.state_dict(), "scaler_readings": m.scaler_readings,
                    "lags": list(m.lags), "correction": m.correction and m.correction.state(), "weight": m.weight}
                   for m in self.members]
        _atomic_save({"format": FORMAT, "about": self.about, "sensors": self.sensors, "steps_per_day": self.steps_per_day,
                      "in_steps": self.in_steps, "out_steps": self.out_steps,
                      "adj": None if self.adj is None else torch.as_tensor(self.adj), "members": members}, path)

    @classmethod
    def from_pretrained(cls, name: str = "METR-LA", device: str = "cpu") -> "V20":
        """The best trained model for a benchmark network, ``"METR-LA"`` (Los Angeles) or ``"PEMS-BAY"`` (San Francisco Bay Area),
        from Hugging Face. It is downloaded once."""
        if name.upper() not in MODELS:
            raise ValueError(f"there is no trained model for {name!r}, only for {' and '.join(MODELS)}. For another road network, train one: "
                             "`visu-predict train --model v20 --dataset NAME`")
        return cls.load(trained_model(name), device)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "V20":
        """Read a V20 file, or the one in the folder of a V20 run."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found")
        saved = _read(path)
        if saved is None:
            raise ValueError(f"{path} is not a V20 model, or the file is damaged or incomplete; make one with "
                             "`visu-predict train --model v20` or `visu-predict combine`")
        adj = None if saved["adj"] is None else saved["adj"].numpy()
        members = []
        for m in saved["members"]:
            network = build_model(m["model_class"], m["model_config"], adj=adj)
            network.load_state_dict(m["weights"])
            members.append(Member(m["name"], network, ZScoreScaler.from_state_dict(m["scaler"]), m["scaler_readings"],
                                  tuple(m["lags"]), m["correction"] and Correction.from_state(m["correction"], device),
                                  m["weight"]))
        return cls(members, saved["sensors"], saved["steps_per_day"], saved["in_steps"], saved["out_steps"], adj,
                   saved["about"], device)

    def describe(self) -> str:
        """One line per network."""
        reads = str(pd.Timedelta(days=1) / self.steps_per_day * self.history_steps).removeprefix("0 days ")
        lines = [f"V20 for {self.about.get('dataset', 'unknown data')}: {len(self.sensors)} sensors, reads the last {reads}, "
                 f"forecasts {self.out_steps} steps"]
        for m in self.members:
            history = [f"lags {' '.join(map(str, m.lags))}"] if m.lags else []
            history += ["correction with 14 days"] if m.correction is not None else []
            lines.append(f"  {m.weight:.2f} x {type(m.network).__name__} ({m.name}): {count_parameters(m.network):,} parameters"
                         + "".join(f", {h}" for h in history))
        return "\n".join(lines)

    # ---- forecasting --------------------------------------------------------------------------------------------------

    @property
    def history_steps(self) -> int:
        """How many time steps of readings a forecast needs, the newest included."""
        needed = [self.in_steps]
        for m in self.members:
            needed += m.lags
            if m.correction is not None and m.correction.settings["history"]:       # it smooths over 3 steps
                needed.append(HISTORY_DAYS * self.steps_per_day + 2)
        return max(needed)

    def forecast(self, readings: pd.DataFrame, at: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """The next ``out_steps`` steps of every sensor.

        ``readings`` has one row per time step (local time, as in the training data) and one column per sensor;
        0 and NaN mean "missing", and so does a row that is not there. It must reach back :attr:`history_steps`
        steps. ``at`` forecasts from an earlier time, on the clock of the readings: later rows are then ignored.
        """
        table = self._table(readings, at)
        total = torch.zeros(self.out_steps, len(self.sensors))
        for m in self.members:
            data = self._window(table, m)
            total += m.weight * m.forecast(data, data.val, self.device)[0][0]
        # as 64-bit numbers: a 32-bit one would still print as 62.599998 after round(1)
        return pd.DataFrame(total.double().numpy(), index=table.index[-self.out_steps:], columns=self.sensors)

    def _table(self, readings: pd.DataFrame, at: str | pd.Timestamp | None) -> pd.DataFrame:
        """The readings that a forecast uses, without gaps in time, followed by the steps to forecast (0 = missing)."""
        step = pd.Timedelta(days=1) / self.steps_per_day
        readings = readings.rename(columns=str)
        missing = [s for s in self.sensors if s not in readings.columns]
        if missing:
            raise ValueError(f"{len(missing)} of the {len(self.sensors)} sensors have no column, for example {missing[0]!r}")
        if readings.empty:
            raise ValueError("the table of readings is empty")
        stamps = pd.DatetimeIndex(readings.index)
        at = stamps.max() if at is None else pd.Timestamp(at)
        if at.tzinfo is not None:               # the same moment on the clock of the readings
            if stamps.tz is None:
                raise ValueError(f"the forecast time {at} has a time zone, the readings have none: give it in their local time")
            at = at.tz_convert(stamps.tz).tz_localize(None)
        stamps = stamps.tz_localize(None)
        times, now = stamps.floor(step), at.floor(step)
        if (stamps[times == now] > at).any():   # a clock off the grid: the reading of this step comes only after `at`
            now -= step
        first = now - (self.history_steps - 1) * step
        if times.min() > first or now > times.max():
            raise ValueError(f"a forecast from {now} needs the readings from {first} on; these go from {times.min()} to {times.max()}")
        used = readings[self.sensors].set_axis(times)[(times >= first) & (times <= now)]
        if used.index.has_duplicates:
            raise ValueError(f"two rows for the step {used.index[used.index.duplicated()][0]}")
        grid = pd.date_range(first, periods=self.history_steps + self.out_steps, freq=step, name="timestamp")
        return used.astype(np.float32).reindex(grid).fillna(0.0)

    def _window(self, table: pd.DataFrame, member: Member) -> STDataBundle:
        """``table`` as a dataset with one window, for one of the networks."""
        values = torch.from_numpy(table.to_numpy(np.float32, copy=True))
        tod, dow, _ = calendar_indices(table.index, self.steps_per_day)
        tensors = {"x": member.scaler.transform(values)[..., None], "tod": torch.from_numpy(tod), "dow": torch.from_numpy(dow), "y": values}
        window = WindowBatcher({k: v.to(self.device) for k, v in tensors.items()}, np.array([self.history_steps - self.in_steps]),
                               self.in_steps, self.out_steps, batch_size=1, history_lags=member.lags)
        return STDataBundle(train=window, val=window, test=window, scaler=member.scaler, num_nodes=len(self.sensors),
                            steps_per_day=self.steps_per_day, num_day_types=7, adj=None, exo_dim=0, timestamps=table.index)

    def predict(self, data_dir: str = "data", split: str = "test", dataset: str | None = None,
                batch_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        """Forecasts and labels (windows, steps, sensors) of the ``val`` or ``test`` split under the standard protocol."""
        total = labels = None
        for m in self.members:
            data = load_st_benchmark(data_dir, dataset or self.about["dataset"], in_steps=self.in_steps, out_steps=self.out_steps,
                                     device=self.device, eval_batch_size=batch_size, history_lags=m.lags, scaler=m.scaler_readings)
            if data.sensor_ids != self.sensors or abs(data.scaler.mean - m.scaler.mean) > 1e-3:
                raise ValueError(f"{data.info['dataset']}.csv is not the data that {m.name} was trained on")
            forecasts, labels = m.forecast(data, getattr(data, split), self.device)
            total = m.weight * forecasts if total is None else total + m.weight * forecasts
        return total, labels


def _read(path: str) -> dict[str, Any] | None:
    """The content of a V20 file (or of the one in the folder ``path``), None if it is something else."""
    path = os.path.join(path, FILE) if os.path.isdir(path) else path
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                       # not there, or a checkpoint that holds more than numbers and text
        return None
    return saved if isinstance(saved, dict) and saved.get("format") == FORMAT else None


def is_v20(path: str) -> bool:
    """Whether ``path`` is a V20 file or the folder of a V20 run."""
    return os.path.exists(os.path.join(path, FILE)) if os.path.isdir(path) else _read(path) is not None


def _options(run: str) -> dict[str, Any]:
    """The training options of a finished run, if V20 can use it."""
    if not os.path.exists(os.path.join(run, "best.pt")) or not _training_args(run):
        raise ValueError(f"{run} is not a finished run of one network: best.pt or the options in results.json are missing "
                         "(a V20 holds two such runs, v19 and d2stgnn)")
    options = {**MODEL_DEFAULTS, **_training_args(run)}
    for option in ("weather", "holidays", "day_branch"):        # inputs that `forecast` does not have
        if options[option]:
            raise ValueError(f"{run} was trained with --{option.replace('_', '-')}, which a V20 cannot use")
    if options["model"] not in ("st_transformer", "d2stgnn"):
        raise ValueError(f"{run} is neither a V19 nor a D2STGNN")
    return options


# =============================================================================
# Commands
# =============================================================================

def run_train_v20(a: argparse.Namespace) -> dict[str, Any]:
    """Train a V19 and a D2STGNN, correct both with history if ``--history-lags`` is given, join and score them
    (``visu-predict train --model v20``). With ``--resume``, finished parts are kept."""
    from .cli import build_parser

    defaults = vars(build_parser().parse_args(["train", "--dataset", a.dataset]))
    refused = [k for k, v in vars(a).items() if k not in SHARED_OPTIONS and k in defaults and v != defaults[k]]
    if refused:
        option = f"--{refused[0].replace('_', '-')}"
        raise SystemExit(f"a V20 cannot use {option}" if refused[0].startswith(("weather", "holiday", "day_branch")) else
                         f"{option} belongs to one of the two networks. Train them one by one with it, then join them with "
                         "`visu-predict combine`")
    # what D2STGNN or the correction cannot do must show now, not after V19 has been trained
    data = load_st_benchmark(a.data_dir, a.dataset, in_steps=a.in_steps, out_steps=a.out_steps)
    if a.history_lags and a.out_steps + 3 > data.steps_per_day:
        raise SystemExit("with --history-lags, a V20 can only forecast less than a day: choose fewer --out-steps")
    try:
        make_model(argparse.Namespace(**{**vars(a), "model": "d2stgnn"}), data)
    except ValueError as e:
        raise SystemExit(f"D2STGNN, one of the two networks, cannot use these options: {e}") from e

    t0, name = time.time(), a.run_name or default_run_name(a)
    run_dir = os.path.join(a.out_dir, name)
    log = RunLogger(run_dir)
    log(f"=== {name}: V20, a V19 and a D2STGNN ===")

    milestones, epochs = V19_SCHEDULE.get(a.dataset, (None, None))
    options = {"v19": {"model": "st_transformer", "milestones": milestones, "epochs": epochs if a.epochs is None else a.epochs},
               "d2stgnn": {"model": "d2stgnn", "precision": "fp32", "history_lags": []}}
    runs = [os.path.join(run_dir, part) for part in PARTS]
    for part, run in zip(PARTS, runs, strict=True):
        if not a.resume:                                # nothing from an earlier run in this folder may pass for a part of this one
            remove_files(run, "results.json", "last.pt", "correction.pt", "correction.json")
        wanted = {**vars(a), "out_dir": run_dir, "run_name": part, "no_test": True, "save_predictions": False, **options[part]}
        done = _training_args(run)                      # the options of a finished training
        for option in ("dataset", "seed", "scaler", "in_steps", "out_steps", "history_lags"):
            if done and done.get(option) != wanted[option]:
                raise SystemExit(f"{run} was trained with another --{option.replace('_', '-')}: choose another --run-name, or "
                                 "leave out --resume to train both networks again")
        if done and all(done.get(k) == wanted[k] for k in ("epochs", "max_train_batches")):
            log(f"{part}: trained before")
            continue
        log(f"{part}: training, log in {run}")          # --resume goes on from last.pt, also after a trial with fewer --epochs
        run_train(argparse.Namespace(**wanted))
    if a.history_lags:
        log("corrections with history")
        run_calibrate(argparse.Namespace(runs=runs, data_dir=a.data_dir, device=a.device, history="on", fit_on="train", fit_from=None,
                                         fit_windows=4096, rows=None, passes=None, frozen=False, score="val", save_predictions=False))
    model = V20.from_runs(runs, a.data_dir, device=a.device)
    model.about["no_test"] = a.no_test
    model.save(os.path.join(run_dir, FILE))
    log(model.describe())

    results: dict[str, Any] = {}
    for split in ("val",) if a.no_test else ("val", "test"):
        forecasts, labels = model.predict(a.data_dir, split)
        metrics = horizon_metrics(forecasts, labels)
        log(format_horizon_table(metrics, title=f"{'TEST' if split == 'test' else 'VALIDATION'}, V20"))
        results |= {split: {k: v for k, v in metrics.items() if k != "per_step"}, f"{split}_per_step": metrics["per_step"]}
        if a.save_predictions:
            save_predictions(os.path.join(run_dir, f"{split}_predictions.npz"), forecasts, labels, split)
    results |= {"model_class": "V20", "params": sum(count_parameters(m.network) for m in model.members), "train_config": {"seed": a.seed},
                "environment": describe_environment(a.device), "run_name": name, "args": {k: v for k, v in vars(a).items() if k != "func"},
                "wall_time_min": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    log(f"done in {results['wall_time_min']} min -> {os.path.join(run_dir, FILE)}")
    return results


def run_evaluate_v20(a: argparse.Namespace) -> dict[str, Any]:
    """Score a V20 on the test or validation split (``visu-predict evaluate``)."""
    results_path = os.path.join(a.run, "results.json")          # only a folder has one
    if a.record and not os.path.exists(results_path):
        raise SystemExit("--record needs the folder of a finished run: the metrics go into its results.json")
    if a.precision == "bf16":
        raise SystemExit("a V20 is scored in full precision; leave out --precision")
    model = V20.load(a.run, a.device)
    split = chosen_split(a, model.about.get("no_test", False))
    forecasts, labels = model.predict(a.data_dir, split, a.dataset, a.batch_size)
    return report_scores(a, a.dataset or model.about["dataset"], f"{os.path.basename(os.path.normpath(a.run))} (V20)", split,
                         horizon_metrics(forecasts, labels), forecasts, labels, results_path)


def run_combine(a: argparse.Namespace) -> V20:
    """Join runs that have been trained already (``visu-predict combine``)."""
    try:
        model = V20.from_runs(a.runs, a.data_dir, a.weights, a.device)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    with_history = [m for m in model.members if m.correction is not None or m.lags]
    for m in model.members:
        if with_history and m.correction is None:
            print(f"note: {m.name} has no correction with history. `visu-predict calibrate <run> --history on` fits one", file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    model.save(a.out)
    print(f"{model.describe()}\n-> {a.out}")
    return model


def run_forecast(a: argparse.Namespace) -> pd.DataFrame:
    """Forecast from a CSV of readings (``visu-predict forecast``)."""
    try:
        table = V20.load(trained_model(a.model), a.device).forecast(read_readings(a.readings), a.at)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    elif hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # as in a file: Windows would write another encoding into a pipe
    try:
        table.to_csv(a.out or sys.stdout, float_format="%.2f", lineterminator="\n")
        sys.stdout.flush()
    except BrokenPipeError:                             # the reader has seen enough, as in `| head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    if a.out:
        print(f"{len(table.columns)} sensors, {table.index[0]} to {table.index[-1]} -> {a.out}")
    return table
