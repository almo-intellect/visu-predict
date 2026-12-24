"""
Does the compiled training pass compute the same thing as the plain model?

In version 0.2.0 it did not. With dropout on, ``torch.compile`` of PyTorch 2.11 trained something else
than the model that is evaluated, and 13 of 16 runs ended in biased weights. This tool found it
(docs/research/2026-12-v19-vs-sota/experiments.md, stage A). Use it before long training with
``--compile`` on a PyTorch version that nobody has checked. It takes finished runs and puts plain and
compiled passes side by side, set up as in :func:`visu_predict.training.fit`:

* ``replay``: ``best.pt`` scored on validation again. If it misses the recorded error, the data or
  the environment are wrong and the other parts mean nothing.
* ``loss``: training loss of the final weights with dropout on, the same batches in every mode,
  next to the loss the old run recorded. If the compiled pass is balanced (half of the readings
  above the forecast) where the plain one is not, the fault is found. A last pass without dropout
  shows whether the plain training pass itself can be trusted.
* ``grads``: gradient of every weight tensor with dropout off, against plain fp32.
* ``steps``: 300 more training steps at a low rate. Ordinary training removes the bias; does
  compiled training?
* ``speed``: milliseconds per training step and the epoch time that follows.

    python tools/check_training_pass.py runs/METR-LA_st_base_s44 --data data --out check.json
    python tools/check_training_pass.py runs/*_st_* --data data --out loss.json --parts loss

A part or mode that fails is noted in the JSON file with its traceback, and the next one runs. The
test split is never read. ``--torch-defaults`` compiles with PyTorch's own settings, as version 0.2.0
did, and not as :func:`visu_predict.training.compile_model` does now. If plain and compiled differ,
repeat the part with one of these environment variables set to 0:
``TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION`` (the fault of 0.2.0) or
``TORCHINDUCTOR_MIX_ORDER_REDUCTION`` (pytorch#193061, wrong gradients in chains of LayerNorm).
"""

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from itertools import pairwise
from typing import Any

import torch
import torch.nn as nn
from torch._dynamo.utils import counters

from visu_predict.analysis import EXECUTION_ARGS
from visu_predict.benchmark import MODEL_DEFAULTS, load_data, make_model
from visu_predict.data import STDataBundle, WindowBatcher
from visu_predict.metrics import bias_profile, masked_mae_loss, masked_metrics
from visu_predict.model import build_model
from visu_predict.training import (
    STTrainConfig,
    _autocast,
    _forward,
    build_optimizer,
    compile_model,
    describe_environment,
    predict,
    seed_everything,
)

MODES = ("plain-bf16", "compiled-bf16", "plain-tf32", "compiled-tf32", "plain-fp32", "compiled-fp32")
REFERENCE = "plain-fp32"
STEP_MODES = ("plain-bf16", "compiled-bf16")
SPEED_MODES = ("plain-bf16", "compiled-bf16", "plain-tf32", "compiled-tf32")
SEED = 0

# Limits. Those of replay, loss and balance are the rules of docs/research/2026-12-v19-vs-sota/experiments.md.
REPLAY_LIMIT = 0.002                # mph
LOSS_LIMIT = 0.003                  # mph
SHARE_LIMIT = 1.0                   # percentage points between two modes
DROPOUT_LIMIT = 2.0                 # percentage points between dropout on and off (0.5 at most on a CPU)
BALANCED = (49.0, 51.5)             # % of the readings above their forecast
GRAD_LIMIT = {"fp32": 0.01, "tf32": 0.05, "bf16": 0.15}     # relative difference from plain fp32
GRAD_FLOOR = 0.02                   # instead, if the plain pass of that precision ran: twice its difference, at least this

RECORD_WINDOWS = 8192               # this many evenly spaced windows stand for an epoch within about 0.002 mph
PROFILE_BATCHES = 128               # behind the misses per speed band: sorting all readings outlasts the pass itself
GRAD_BATCHES = 8
STEPS, MARKS, STEP_RATE = 300, (0, 50, 100, 200, 300), 1e-5
ADAM_BATCHES = 5                    # at rate 0, to fill Adam's averages before the first real step
FIXED_WINDOWS = 512                 # training and validation windows that are watched during the steps
SPEED_WARMUP, SPEED_STEPS = 20, 300


class SkipRun(Exception):
    """The run cannot be checked here, for a reason that is no failure of the tool."""


@contextmanager
def attempt(record: dict[str, Any], what: str) -> Iterator[None]:
    """Note a failure in ``record`` and go on: the GPU is paid by the hour."""
    try:
        yield
    except (Exception, SystemExit) as e:        # the package raises SystemExit, e.g. for missing extras
        record.setdefault("errors", {})[what] = traceback.format_exc()
        print(f"  {what} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Runs and modes
# =============================================================================

def read_json(folder: str, name: str, default: Any) -> Any:
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_bundle(options: str) -> STDataBundle:
    """Data for the options of a run (JSON text). Runs that differ only by seed share one copy."""
    data = load_data(argparse.Namespace(**json.loads(options)))
    data.test = None        # sealed: nothing here may read the test split
    return data


def evenly_spaced(starts: torch.Tensor, count: int) -> torch.Tensor:
    index = torch.linspace(0, len(starts) - 1, min(count, len(starts)), dtype=torch.float64)
    return starts[index.round().long().to(starts.device)]


def endless(batcher: WindowBatcher) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from batcher


class Run:
    """A finished run: its data, its weights, and the training pass of ``fit`` in any mode."""

    def __init__(self, path: str, a: argparse.Namespace) -> None:
        self.path, self.device, self.backend = path, a.device, a.backend
        self.torch_defaults = getattr(a, "torch_defaults", False)
        self.results = read_json(path, "results.json", {})
        options = {**MODEL_DEFAULTS, **(self.results.get("args") or {})}
        if "dataset" not in options:
            raise SkipRun(f"{path} has no results.json with the options of a run")
        if options["weather"]:
            name = options["weather_file"] or f"weather_{options['dataset']}_era5_local.csv"
            if not os.path.exists(os.path.join(a.data, name)):
                raise SkipRun(f"it was trained with weather, and {name} is not in {a.data}")
        options = {k: v for k, v in options.items() if k not in EXECUTION_ARGS}
        options |= {"data_dir": a.data, "device": a.device, "seed": SEED}
        self.args = argparse.Namespace(**options)
        self.data = load_bundle(json.dumps(options, sort_keys=True))

        self.weights = "last.pt" if os.path.exists(os.path.join(path, "last.pt")) else "best.pt"
        self.epoch = self.checkpoint(self.weights)["epoch"] + 1
        history = read_json(path, "history.json", [])
        record = history[self.epoch - 1] if self.epoch <= len(history) else {}
        self.recorded = record.get("train_loss")
        # at a higher rate the weights moved during the epoch, so its mean loss is not that of the saved ones
        self.settled = record.get("lr", math.inf) < 1.01 * STEP_RATE

    def checkpoint(self, name: str) -> dict[str, Any]:
        return torch.load(os.path.join(self.path, name), map_location="cpu", weights_only=False)

    def build(self, weights: str) -> nn.Module:
        ck = self.checkpoint(weights)
        if ck.get("model_class") and ck.get("model_config") is not None:
            model = build_model(ck["model_class"], ck["model_config"], adj=self.data.adj)
        else:  # runs made before model configs were stored
            model = make_model(self.args, self.data)
        model.load_state_dict(ck["model"])
        return model.to(self.device)

    @contextmanager
    def mode(self, name: str, weights: str | None = None,
             dropout: bool = True) -> Iterator[tuple[nn.Module, nn.Module, str]]:
        """Yields ``(model, forward, precision)``: a fresh model in training mode and the callable that
        runs it, plain or compiled. Every mode starts from the same seed."""
        kind, precision = name.split("-")
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision != "fp32"
        model = self.build(weights or self.weights).train()
        for module in model.modules():
            if isinstance(module, nn.Dropout) and not dropout:
                module.p = 0.0
        seed_everything(SEED)
        if kind == "plain":
            yield model, model, precision
            return
        # Without the reset, code compiled for an earlier model is used again, and from the ninth variant
        # of one class on torch.compile runs plain code. That would pass as "no difference".
        torch.compiler.reset()
        graphs = counters["stats"]["unique_graphs"]
        build = torch.compile if self.torch_defaults else compile_model
        yield model, build(model, backend=self.backend), precision
        if counters["stats"]["unique_graphs"] == graphs:
            raise RuntimeError("torch.compile built no graph: this mode ran as plain code")

    def batches(self, windows: int) -> WindowBatcher:
        """Evenly spaced training windows, shuffled into full batches as in training. Every call gives the same."""
        starts, size = evenly_spaced(self.data.train.starts, windows), self.data.train.batch_size
        order = torch.randperm(len(starts), generator=torch.Generator().manual_seed(SEED))
        return self.data.train.at(starts[order[:len(starts) // size * size].to(starts.device)])

    def loss(self, forward: Callable, batch: dict[str, torch.Tensor],
             precision: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Forecast (mph) and training loss of one batch, computed as in ``fit``."""
        with _autocast(self.device, precision):
            out = _forward(forward, batch)
        pred = self.data.scaler.inverse_transform(out.float())
        return pred, masked_mae_loss(pred, batch["y"])

    def train_step(self, forward: Callable, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor],
                   precision: str) -> torch.Tensor:
        loss = self.loss(forward, batch, precision)[1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return loss.detach()


# =============================================================================
# replay
# =============================================================================

def check_replay(run: Run, a: argparse.Namespace, out: dict[str, Any]) -> str:
    with run.mode(REFERENCE, weights="best.pt") as (model, _, precision):
        now = masked_metrics(*predict(model, run.data.val, run.data.scaler, run.device, precision))["mae"]
    # best_val_mae carries the rounding of the training precision; newer runs also keep the full-precision error
    recorded = run.results["val"]["all"]["mae"] if "val" in run.results else run.results["best_val_mae"]
    out |= {"val_mae": now, "recorded": recorded, "difference": now - recorded}
    text = f"validation MAE {now:.4f}, recorded {recorded:.4f} ({now - recorded:+.4f})"
    if abs(now - recorded) <= REPLAY_LIMIT:
        return f"OK: {text}"
    return f"STOP: {text}. The data or the environment are wrong"


# =============================================================================
# loss
# =============================================================================

def training_pass(run: Run, name: str, windows: int,
                  dropout: bool) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Statistics of one pass without optimiser steps, and for every batch its loss and the share of
    readings above the forecast (%)."""
    losses, above, valid, kept = [], [], [], []
    # gradients stay on as in training: without them torch.compile builds a different graph
    with run.mode(name) as (model, forward, precision), torch.set_grad_enabled(dropout):
        model.train(dropout)
        for batch in run.batches(windows):
            (pred, loss), y = run.loss(forward, batch, precision), batch["y"]
            mask = y.abs() > 1e-6       # zeros are missing readings
            losses.append(loss.detach())
            above.append(((y > pred) & mask).sum())
            valid.append(mask.sum())
            if len(kept) < PROFILE_BATCHES:
                kept.append((pred.detach(), y))
    losses, above, valid = (torch.stack(v).double().cpu() for v in (losses, above, valid))
    bands = bias_profile(torch.cat([p for p, _ in kept]), torch.cat([y for _, y in kept]))["bands"]
    row = {
        "loss": losses.mean().item(), "standard_error": losses.std().item() / math.sqrt(len(losses)),
        "minus_recorded": None if run.recorded is None else losses.mean().item() - run.recorded,
        "share_above": 100 * (above.sum() / valid.sum()).item(),
        "largest_miss_above_40_mph": max((b["median_miss"] for b in bands if b["median_forecast"] > 40),
                                         key=abs, default=None),
        "bands": bands, "batches": len(losses),
    }
    return row, losses, 100 * above / valid.clamp_min(1)


def compare(a: torch.Tensor, b: torch.Tensor, limit: float) -> dict[str, Any]:
    """Mean of ``a - b`` over the same batches. It counts if it exceeds ``limit`` and three standard
    errors, because plain and compiled code draw different dropout masks."""
    gap = a - b
    mean, error = gap.mean().item(), gap.std().item() / math.sqrt(len(gap))
    return {"difference": mean, "standard_error": error, "counts": not abs(mean) <= max(limit, 3 * error)}


def check_loss(run: Run, a: argparse.Namespace, out: dict[str, Any]) -> str:
    out |= {"recorded": run.recorded, "modes": {}, "dropout_off": None}
    rows, series = out["modes"], {}
    for name in a.modes:
        with attempt(out, name):
            rows[name], *series[name] = training_pass(run, name, a.windows, dropout=True)
            print_loss(name, rows[name])
    with attempt(out, "dropout off"):
        out["dropout_off"] = training_pass(run, REFERENCE, a.windows, dropout=False)[0]
        print_loss("dropout off", out["dropout_off"])
    for name in rows:
        kind, precision = name.split("-")
        other = f"plain-{precision}" if kind == "compiled" else REFERENCE
        if other in rows and other != name:
            loss, share = map(compare, series[name], series[other], (LOSS_LIMIT, SHARE_LIMIT))
            rows[name]["against"] = {"mode": other, "loss": loss, "share": share}
            print(f"  {name} minus {other}: loss {loss['difference']:+.4f} (s.e. {loss['standard_error']:.4f}), "
                  f"share {share['difference']:+.2f} points (s.e. {share['standard_error']:.2f})")
    size, used = run.data.train.batch_size, max((row["batches"] for row in rows.values()), default=0)
    doubt = None
    if not run.settled:
        doubt = "the weights still moved in that epoch"
    elif used * size < min(RECORD_WINDOWS, len(run.data.train) * size):
        doubt = "these are too few windows to stand for that epoch"
    return judge_loss(rows, out["dropout_off"], run.recorded, doubt)


def print_loss(label: str, row: dict[str, Any]) -> None:
    record, miss = (f"{v:+.4f}" if v is not None else "unknown"
                    for v in (row["minus_recorded"], row["largest_miss_above_40_mph"]))
    print(f"  {label:13s} loss {row['loss']:.4f} (s.e. {row['standard_error']:.4f}), minus recorded {record}, "
          f"{row['share_above']:.1f}% above the forecast, largest miss above 40 mph {miss}", flush=True)


def is_balanced(row: dict[str, Any]) -> bool:
    return BALANCED[0] <= row["share_above"] <= BALANCED[1]


def judge_loss(rows: dict[str, dict[str, Any]], dropout_off: dict[str, Any] | None, recorded: float | None,
               doubt: str | None) -> str:
    """``doubt`` tells why the recorded loss need not fit, if there is a reason."""
    if not any("against" in row for row in rows.values()):
        return "UNCLEAR: no two modes to compare"
    faults = []
    for name, row in rows.items():
        other = row.get("against", {}).get("mode")
        if other and (row["against"]["loss"]["counts"] or row["against"]["share"]["counts"]):
            text = (f"{name} is not {other}: loss {row['loss']:.4f} against {rows[other]['loss']:.4f}, "
                    f"{row['share_above']:.1f}% against {rows[other]['share_above']:.1f}% above the forecast")
            if is_balanced(row) and not is_balanced(rows[other]):
                text += f". Only {name} is balanced: the fault is found"
            faults.append(text)
    if REFERENCE in rows and dropout_off:
        # catches a training pass that is wrong in every mode: the forecast pass is known to be right
        on, off = rows[REFERENCE]["share_above"], dropout_off["share_above"]
        if not abs(on - off) <= DROPOUT_LIMIT:
            faults.append(f"{REFERENCE} has {on:.1f}% above the forecast with dropout and {off:.1f}% without: "
                          "the plain training pass is wrong too")
    if faults:
        return "FAULT: " + "; ".join(faults)
    shares = sorted({f"{row['share_above']:.1f}" for row in rows.values()}, key=float)
    text = f"{', '.join(rows)} agree, {' to '.join(shares[:1] + shares[1:][-1:])}% above the forecast"
    if not any(is_balanced(row) for row in rows.values()):
        text += " (the bias is in the weights)"
    if recorded is None:
        return f"OK: {text}; no recorded loss"
    gap = max((row["minus_recorded"] for row in rows.values()), key=abs)
    text += f"; {gap:+.4f} from the recorded loss {recorded:.4f}"
    if abs(gap) <= LOSS_LIMIT:
        return f"OK: {text}"
    if doubt:
        return f"OK: {text}, which need not fit: {doubt}"
    return f"UNCLEAR: {text}, which no mode explains"


# =============================================================================
# grads
# =============================================================================

def gradients(run: Run, name: str, slopes: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Gradient of every weight tensor for each of the fixed batches, dropout off.

    The first call fills ``slopes`` with the slope of its loss, and later calls use the same. With slopes of
    their own, readings next to the forecast change sides with the rounding: in bf16 that alone moved single
    tensors of a sound model by 40%. The backward pass of the model is the same either way.
    """
    with run.mode(name, dropout=False) as (model, forward, precision):
        grads: dict[str, list[torch.Tensor]] = {n: [] for n, _ in model.named_parameters()}
        for i, batch in enumerate(run.batches(GRAD_BATCHES * run.data.train.batch_size)):
            pred, loss = run.loss(forward, batch, precision)
            if i == len(slopes):
                slopes += torch.autograd.grad(loss, pred, retain_graph=True)
            model.zero_grad(set_to_none=True)
            pred.backward(slopes[i])
            for n, p in model.named_parameters():
                grads[n].append(torch.zeros_like(p) if p.grad is None else p.grad.clone())
    return {n: torch.stack(g).double() for n, g in grads.items()}


def compare_gradients(grads: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Relative difference and cosine per tensor over all batches, and tensors that look broken in any batch."""
    tensors, broken = {}, {}
    for n, g in grads.items():
        r, rows = reference[n], g.flatten(1)
        length = r.norm().clamp_min(1e-30)
        tensors[n] = {"difference": ((g - r).norm() / length).item(),
                      "cosine": ((g * r).sum() / (g.norm().clamp_min(1e-30) * length)).item()}
        signs = {"zero": (rows == 0).all(1), "not finite": ~rows.isfinite().all(1),
                 "unchanged from the batch before": (rows[1:] == rows[:-1]).all(1) & (rows[1:] != 0).any(1)}
        if found := [sign for sign, hit in signs.items() if hit.any()]:
            broken[n] = found
    worst = sorted(tensors, key=lambda n: -math.inf if math.isnan(d := tensors[n]["difference"]) else -d)
    return {"worst": worst[:10], "broken": broken, "tensors": tensors}


def check_grads(run: Run, a: argparse.Namespace, out: dict[str, Any]) -> str:
    slopes: list[torch.Tensor] = []
    reference = gradients(run, REFERENCE, slopes)       # if this fails, there is nothing to compare with
    rows = out["modes"] = {REFERENCE: compare_gradients(reference, reference)}
    for name in a.modes:
        if name != REFERENCE:
            with attempt(out, name):
                rows[name] = compare_gradients(gradients(run, name, slopes), reference)
                print(f"  {name}, the ten tensors furthest from {REFERENCE}:")
                for n in rows[name]["worst"]:
                    print(f"    {n:40s} difference {rows[name]['tensors'][n]['difference']:9.3%}, "
                          f"cosine {rows[name]['tensors'][n]['cosine']:.5f}", flush=True)
    return judge_grads(rows)


def judge_grads(rows: dict[str, dict[str, Any]]) -> str:
    faults, largest = [], []
    for name, row in rows.items():
        if name == REFERENCE:
            continue
        kind, precision = name.split("-")
        plain = rows.get(f"plain-{precision}")
        limits = dict.fromkeys(row["tensors"], GRAD_LIMIT[precision])
        if precision != "fp32" and plain:       # its difference is rounding; random rounding gave up to 1.75 times as much
            limits = {n: max(GRAD_FLOOR, 2 * t["difference"]) for n, t in plain["tensors"].items()}
        off = [n for n, t in row["tensors"].items() if kind == "compiled" and not t["difference"] <= limits[n]]
        broken = [f"{n} {' and '.join(signs)}" for n, signs in row["broken"].items()
                  if signs != rows[REFERENCE]["broken"].get(n)]
        worst = f"{row['worst'][0]} by {row['tensors'][row['worst'][0]]['difference']:.2%}"
        largest.append(f"{name} {worst}")
        if off:
            faults.append(f"{name}: {len(off)} of {len(row['tensors'])} tensors differ from {REFERENCE}, worst {worst}")
        if broken:
            faults.append(f"{name}: {', '.join(broken[:5])}")
    if not largest:
        return "UNCLEAR: no two modes to compare"
    return "FAULT: " + "; ".join(faults) if faults else "OK: largest differences: " + ", ".join(largest)


# =============================================================================
# steps
# =============================================================================

def watch(run: Run, model: nn.Module, forward: Callable, precision: str,
          train: WindowBatcher, val: WindowBatcher) -> dict[str, float]:
    """Share of readings above the forecast on fixed training windows and error on fixed validation windows."""
    scaler, device = run.data.scaler, run.device
    # ``fit`` validates with its own, possibly compiled, model between epochs; that switch belongs to the test
    own = masked_metrics(*predict(forward, val, scaler, device, precision))["mae"]
    # the verdict rests on the plain model without autocast: only the weights are judged
    result = {"share_above": bias_profile(*predict(model, train, scaler, device))["share_above"],
              "val_mae": masked_metrics(*predict(model, val, scaler, device))["mae"], "val_mae_own_pass": own}
    model.train()
    return result


def check_steps(run: Run, a: argparse.Namespace, out: dict[str, Any]) -> str:
    recipe = run.results.get("train_config") or {}
    cfg = STTrainConfig(lr=STEP_RATE, optimizer=recipe.get("optimizer", "adam"),
                        weight_decay=recipe.get("weight_decay", STTrainConfig.weight_decay))
    fixed = [b.at(evenly_spaced(b.starts, FIXED_WINDOWS), run.data.val.batch_size)
             for b in (run.data.train, run.data.val)]
    rows = out["modes"] = {}
    for name in STEP_MODES:
        with attempt(out, name), run.mode(name) as (model, forward, precision):
            optimizer = build_optimizer(model, cfg)
            batches = endless(run.batches((ADAM_BATCHES + STEPS) * run.data.train.batch_size))
            path, losses = [], []
            for step in range(1 - ADAM_BATCHES, STEPS + 1):
                optimizer.param_groups[0]["lr"] = STEP_RATE if step > 0 else 0.0
                losses.append(run.train_step(forward, optimizer, next(batches), precision))
                if step in MARKS:
                    path.append({"step": step, "train_loss": torch.stack(losses).mean().item(),
                                 **watch(run, model, forward, precision, *fixed)})
                    print(f"  {name:13s} step {step:3d}: {path[-1]['share_above']:.1f}% above the forecast, "
                          f"validation MAE {path[-1]['val_mae']:.4f} ({path[-1]['val_mae_own_pass']:.4f} in {name})",
                          flush=True)
                    losses = []
            rows[name] = path
    return judge_steps(rows)


def judge_steps(rows: dict[str, list[dict[str, Any]]]) -> str:
    """Within 2 points of 50% is balanced, more than 4 points away is biased. Both modes start from the same
    weights and see the same batches, so they must also end close together."""
    if len(rows) < len(STEP_MODES):
        return "UNCLEAR: no two modes to compare"
    plain, compiled = (rows[name][-1]["share_above"] for name in STEP_MODES)
    text = (f"{rows[STEP_MODES[0]][0]['share_above']:.1f}% above the forecast at the start, "
            f"{plain:.1f}% after plain and {compiled:.1f}% after compiled steps")
    if abs(plain - 50) <= 2 and abs(compiled - 50) <= 2:
        return f"OK: {text}"
    if abs(compiled - plain) > 4 or (abs(plain - 50) <= 2 and abs(compiled - 50) > 4):
        return f"FAULT: {text}"
    return f"UNCLEAR: {text}"


# =============================================================================
# speed
# =============================================================================

def check_speed(run: Run, a: argparse.Namespace, out: dict[str, Any]) -> str:
    def clock() -> float:
        if run.device.startswith("cuda"):
            torch.cuda.synchronize(run.device)
        return time.perf_counter()

    rows = out["modes"] = {}
    for name in SPEED_MODES:
        with attempt(out, name), run.mode(name) as (model, forward, precision):
            optimizer = build_optimizer(model, STTrainConfig(lr=STEP_RATE))
            batches = endless(run.batches((SPEED_WARMUP + SPEED_STEPS) * run.data.train.batch_size))
            times = [clock()]
            for count in (SPEED_WARMUP, SPEED_STEPS):
                for _ in range(count):
                    run.train_step(forward, optimizer, next(batches), precision)
                times.append(clock())
            predict(model, run.data.val, run.data.scaler, run.device, precision)
            times.append(clock())
            warmup, steps, validation = (end - start for start, end in pairwise(times))
            step = steps / SPEED_STEPS
            rows[name] = {"ms_per_step": 1000 * step, "epoch_s": step * len(run.data.train) + validation,
                          "validation_s": validation, "warmup_s": warmup}
    return ", ".join(f"{name} {row['ms_per_step']:.1f} ms per step ({row['epoch_s']:.0f} s per epoch)"
                     for name, row in rows.items())


PARTS = {"replay": check_replay, "loss": check_loss, "grads": check_grads, "steps": check_steps, "speed": check_speed}


# =============================================================================
# Command line
# =============================================================================

def names_from(allowed: tuple[str, ...]) -> Callable[[str], list[str]]:
    def parse(text: str) -> list[str]:
        names = text.split(",")
        if unknown := [n for n in names if n not in allowed]:
            raise argparse.ArgumentTypeError(f"unknown: {', '.join(unknown)}; choose from {', '.join(allowed)}")
        return names
    return parse


def check_run(path: str, a: argparse.Namespace, entry: dict[str, Any], save: Callable[[], None]) -> None:
    """Run the chosen parts on one run and fill its ``entry`` of the report."""
    run = None
    with attempt(entry, "opening the run"):
        try:
            run = Run(path, a)
        except SkipRun as e:
            entry["skipped"] = str(e)
            print(f"  skipped: {e}", flush=True)
    if run is None:
        return
    entry |= {"weights": run.weights, "epoch": run.epoch}
    print(f"  weights: {run.weights} of epoch {run.epoch}"
          + (" (no last.pt with the final weights here)" if run.weights == "best.pt" else ""), flush=True)
    for part in a.parts:
        print(f"{part}:", flush=True)
        out, t0 = {"verdict": ""}, time.time()
        entry["parts"][part] = out
        with attempt(out, part):
            out["verdict"] = PARTS[part](run, a, out)
        if "errors" in out:
            rest = f" The rest: {out['verdict']}" if out["verdict"] else ""
            out["verdict"] = f"FAILED: {', '.join(out['errors'])} (see the JSON file).{rest}"
        out["seconds"] = round(time.time() - t0, 1)
        print(f"  {out['verdict']}", flush=True)
        save()


def environment_line(env: dict[str, Any]) -> str:
    return ", ".join([f"torch {env['torch']}", f"CUDA {env['cuda']}", env["gpu"] or "no GPU",
                      *(f"{k}={v}" for k, v in env["compiler_switches"].items())])


def summary(report: dict[str, Any]) -> str:
    width = max(len(entry["run"]) for entry in report["runs"])
    lines = [f"\n=== {environment_line(report['environment'])} ===", f"{'run':{width}s}  part    verdict"]
    for entry in report["runs"]:
        verdicts = {part: out["verdict"] for part, out in entry["parts"].items()}
        if not verdicts:
            verdicts = {"-": f"SKIPPED: {entry['skipped']}" if "skipped" in entry
                        else "FAILED: the run could not be opened (see the JSON file)"}
        lines += [f"{entry['run']:{width}s}  {part:6s}  {verdict}" for part, verdict in verdicts.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare the plain and the compiled training pass on finished runs.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="RUN_DIR", help="folders of finished runs")
    p.add_argument("--data", required=True, metavar="DIR", help="folder with the input files")
    p.add_argument("--out", required=True, metavar="FILE", help="JSON report, written again after every part")
    p.add_argument("--parts", type=names_from(tuple(PARTS)), default=",".join(PARTS), help="what to check")
    p.add_argument("--modes", type=names_from(MODES), default="plain-bf16,compiled-bf16,plain-fp32,compiled-fp32",
                   help=f"modes of the loss and grads parts, from {', '.join(MODES)}")
    p.add_argument("--windows", type=int, default=8192, help="evenly spaced training windows of the loss part")
    p.add_argument("--device", default="cuda", help="cuda or cpu")
    p.add_argument("--backend", default="inductor", help="torch.compile backend")
    p.add_argument("--torch-defaults", action="store_true", help="compile with PyTorch's own settings, as version 0.2.0 did")
    a = p.parse_args(argv)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("no CUDA device found; pass --device cpu")

    switches = {k: v for k, v in os.environ.items()
                if k.startswith(("TORCHINDUCTOR", "TORCHDYNAMO", "TORCH_COMPILE")) and not k.endswith("_DIR")}
    report: dict[str, Any] = {
        "environment": {**describe_environment(a.device), "compiler_switches": switches},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": vars(a), "runs": [],
    }

    print(environment_line(report["environment"]), flush=True)

    def save() -> None:
        with open(a.out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for path in a.runs:
        entry: dict[str, Any] = {"run": os.path.basename(os.path.normpath(path)), "path": path, "parts": {}}
        report["runs"].append(entry)
        print(f"\n=== {entry['run']} ===", flush=True)
        check_run(path, a, entry, save)
        save()
    print(f"{summary(report)}\n-> {a.out}")
    return int(any("errors" in x for entry in report["runs"] for x in (entry, *entry["parts"].values())))


if __name__ == "__main__":
    sys.exit(main())
