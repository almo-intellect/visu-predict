"""
Training / evaluation loop for the benchmark protocol (node-level models).

Recipe follows the strong baselines of the METR-LA / PEMS-BAY literature:
masked MAE computed on the original scale, Adam with step decay, early
stopping on validation MAE, evaluation per horizon on the untouched test set.

Resilience for Colab: ``last.pt`` (full state, for ``resume=True``) and
``best.pt`` are written to ``run_dir`` every epoch; ``train_log.txt`` is
flushed per epoch, so a run directory on Google Drive can be monitored live.
``best.pt`` is self-contained (model class, model config and scaler), so
:func:`load_checkpoint` can rebuild the trained model on its own.
"""

import json
import math
import os
import platform
import random
import subprocess
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import __version__
from .data import STDataBundle, ZScoreScaler
from .metrics import (
    bias_profile,
    format_horizon_table,
    horizon_metrics,
    masked_huber_loss,
    masked_mae_loss,
    masked_metrics,
)
from .model import build_model


@dataclass
class STTrainConfig:
    max_epochs: int = 200
    patience: int = 30
    lr: float = 1e-3
    weight_decay: float = 3e-4
    optimizer: str = "adam"                 # 'adam' | 'adamw'
    scheduler: str = "multistep"            # 'multistep' | 'cosine' | 'none'
    milestones: Sequence[int] = (20, 30)
    lr_decay: float = 0.1
    warmup_epochs: int = 0
    min_lr: float = 1e-6
    clip_grad: float = 0.0
    loss: str = "masked_mae"                # 'masked_mae' | 'masked_huber'
    null_val: float = 0.0
    precision: str = "fp32"                 # 'fp32' | 'tf32' | 'bf16' | 'fp16'
    seed: int = 42
    max_train_batches: int | None = None  # for smoke tests
    max_eval_batches: int | None = None
    log_every: int = 0                      # batches; 0 = epoch summaries only
    compile: bool = False
    resume: bool = False
    save_predictions: bool = False
    evaluate_test: bool = True              # False while choosing between variants: the test split stays unseen
    horizons: Sequence[int] = (3, 6, 12)
    curriculum_batches: int = 0             # K: the loss starts with step 1 and adds one step every K batches (0 = off)
    curriculum_after: int = 0               # E: only after E epochs on all steps; the learning rate then starts again at lr
    health_windows: int = 0                 # K: forecast bias on K training windows after every epoch (0 = off)


# =============================================================================
# Utilities
# =============================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunLogger:
    """Print + append to ``<run_dir>/train_log.txt`` with an explicit flush."""

    def __init__(self, run_dir: str) -> None:
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "train_log.txt")

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
            f.flush()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _source_commit() -> str | None:
    """Commit of this code: ``VISU_COMMIT`` if set, else asked from git (``-dirty`` =
    tracked files were changed after it), else None."""
    if os.environ.get("VISU_COMMIT"):
        return os.environ["VISU_COMMIT"]
    folder, name = os.path.split(os.path.abspath(__file__))

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", folder, *args], stderr=subprocess.DEVNULL, text=True, timeout=30)

    try:
        git("ls-files", "--error-unmatch", name)    # fails for an installed copy inside some other repository
        return git("describe", "--always", "--dirty", "--abbrev=40", "--exclude=*").strip()
    except (OSError, subprocess.SubprocessError):
        return None


def describe_environment(device: str) -> dict[str, str | None]:
    """Versions, GPU and source commit behind a run."""
    on_gpu = device.startswith("cuda") and torch.cuda.is_available()
    return {"package": __version__, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if on_gpu else None,
            "python": platform.python_version(), "commit": _source_commit()}


def _atomic_save(obj, path: str) -> None:
    """Write to a temp file, then rename: an interrupted save (e.g. Colab
    disconnect) can never leave a truncated checkpoint behind."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _autocast(device: str, precision: str):
    if device.startswith("cuda") and precision in ("bf16", "fp16"):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device == "cpu" and precision == "bf16":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


def build_optimizer(model: nn.Module, cfg: STTrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-8)


def build_scheduler(opt: torch.optim.Optimizer, cfg: STTrainConfig):
    if cfg.scheduler == "multistep":
        base = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=list(cfg.milestones), gamma=cfg.lr_decay)
    elif cfg.scheduler == "cosine":
        total = max(1, cfg.max_epochs - cfg.warmup_epochs)
        base = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=cfg.min_lr)
    else:
        return None
    if cfg.warmup_epochs > 0:
        warm = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, total_iters=cfg.warmup_epochs)
        return torch.optim.lr_scheduler.SequentialLR(
            opt, [warm, base], milestones=[cfg.warmup_epochs])
    return base


def compile_model(model: nn.Module, backend: str = "inductor") -> nn.Module:
    """``torch.compile`` for V19, where it gives the right training pass.

    With dropout, some PyTorch versions compile a training pass that computes something else than the
    model that is evaluated, and training ends in biased weights (docs/architecture.md, "Training with
    --compile"). 2.11 does it when it reorders the loops of merged kernels, which is switched off here.
    That does not help 2.12 and 2.13. Clean: 2.9.1, 2.10, 2.14.1, 2.15 and 2.16. Check other versions
    with tools/check_training_pass.py.
    """
    from torch._inductor import config

    version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    if (2, 12) <= version < (2, 14) and backend == "inductor":
        raise RuntimeError(f"PyTorch {torch.__version__} compiles a wrong training pass for this model. "
                           "Leave out --compile, or use another PyTorch version, for example 2.16.")
    if hasattr(config, "loop_ordering_after_fusion"):
        config.loop_ordering_after_fusion = False
    return torch.compile(model, backend=backend)


def _forward(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    day = {"day": batch["day"]} if "day" in batch else {}       # the V18 adapter has no such argument
    return model(batch["x"], batch["tod"], batch["dow"], batch.get("exo"), **day)


@torch.no_grad()
def predict(model: nn.Module, batcher, scaler, device: str, precision: str = "fp32",
            max_batches: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (predictions, labels) on the original scale, on CPU."""
    model.eval()
    preds: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for i, batch in enumerate(batcher):
        if max_batches is not None and i >= max_batches:
            break
        with _autocast(device, precision):
            out = _forward(model, batch)
        preds.append(scaler.inverse_transform(out.float()).cpu())
        labels.append(batch["y"].float().cpu())
    return torch.cat(preds), torch.cat(labels)


def evaluate(model: nn.Module, data: STDataBundle, device: str = "cpu", precision: str = "fp32",
             horizons: Sequence[int] = (3, 6, 12), null_val: float = 0.0,
             max_batches: int | None = None, split: str = "test") -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Metrics per horizon on the test split (or ``split="val"``), plus the
    predictions and labels (original scale)."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', not {split!r}")
    model = model.to(device)
    preds, labels = predict(model, getattr(data, split), data.scaler, device, precision, max_batches)
    return horizon_metrics(preds, labels, horizons, null_val), preds, labels


def save_predictions(path: str, preds: torch.Tensor, labels: torch.Tensor, split: str = "test") -> None:
    """Save predictions and labels as fp16 (about 25 MB for the METR-LA test split) with the name of their split."""
    np.savez_compressed(path, pred=preds.numpy().astype(np.float16),
                        label=labels.numpy().astype(np.float16), split=split)


def load_checkpoint(path: str, adj: np.ndarray | None = None, device: str = "cpu",
                    model_class: str | None = None,
                    model_config: dict[str, Any] | None = None) -> tuple[nn.Module, ZScoreScaler, dict]:
    """Rebuild a trained model from ``best.pt`` / ``last.pt``.

    Checkpoints written by this version carry the model class and config.
    For older ones pass ``model_class`` / ``model_config`` explicitly (the
    CLI reads them from the run's ``results.json``). ``adj`` is needed only
    for D2STGNN and for models trained with ``graph_bias``.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    model_class = model_class or ck.get("model_class")
    model_config = model_config or ck.get("model_config")
    if not model_class or model_config is None:
        raise ValueError(f"{path} does not record its model configuration; pass model_class/model_config")
    model = build_model(model_class, model_config, adj=adj)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    scaler = ZScoreScaler.from_state_dict(ck["scaler"]) if "scaler" in ck else None
    return model, scaler, ck


# =============================================================================
# Training
# =============================================================================

def fit(
    model: nn.Module,
    data: STDataBundle,
    cfg: STTrainConfig,
    run_dir: str,
    device: str = "cuda",
    extra_info: dict | None = None,
) -> dict:
    """Train with early stopping, then score the best weights on validation and test
    (on validation only with ``cfg.evaluate_test=False``)."""
    log = RunLogger(run_dir)
    seed_everything(cfg.seed)
    environment = describe_environment(device)
    log(f"environment: {json.dumps(environment)}")      # for every session: a resumed run may have moved

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()        # one process may train several networks, as for a V20
        allow_tf32 = cfg.precision in ("tf32", "bf16", "fp16")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    model = model.to(device)
    fwd_model = compile_model(model) if cfg.compile else model
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    loss_fn = masked_huber_loss if cfg.loss == "masked_huber" else masked_mae_loss
    use_scaler = device.startswith("cuda") and cfg.precision == "fp16"
    grad_scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    n_params = count_parameters(model)
    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    model_meta = {"model_class": type(model).__name__, "model_config": getattr(model, "config", None)}
    # what a checkpoint needs to be evaluated on its own, also while there is no results.json yet
    about = {"scaler": data.scaler.state_dict(), "data": data.info, "no_test": not cfg.evaluate_test, **model_meta}

    start_epoch, best_val, bad_epochs, batches_done = 0, math.inf, 0, 0
    history: list[dict] = []
    if cfg.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched is not None and ck.get("scheduler") is not None:
            sched.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_val, bad_epochs, history = ck["best_val"], ck["bad_epochs"], ck["history"]
        batches_done = ck.get("batches_done", start_epoch * len(data.train))
        # the shuffling generator lives on the CPU; map_location may have
        # moved its saved state to the GPU
        data.train.generator.set_state(ck["batch_rng"].cpu())
        log(f"Resumed from {last_path} at epoch {start_epoch + 1} (best val MAE {best_val:.4f})")
    else:
        log(f"Parameters: {n_params:,} | device {device} | precision {cfg.precision}")
        log(f"Train/val/test windows: {data.train.num_samples}/{data.val.num_samples}/"
            f"{data.test.num_samples} | batch {data.train.batch_size}")

    scaler = data.scaler
    # final passes and the health check in full precision (tf32 matmuls at most), whatever
    # the training precision, so reported metrics carry no bf16 rounding noise
    eval_precision = "tf32" if cfg.precision in ("bf16", "fp16") else cfg.precision
    probe = None
    if cfg.health_windows > 0:
        starts = data.train.starts.cpu().numpy()        # evenly spaced ones, so clock times are mixed
        starts = starts[np.linspace(0, len(starts) - 1, min(cfg.health_windows, len(starts))).astype(int)]
        probe = data.train.at(starts, data.val.batch_size)

    def health() -> dict[str, Any]:
        # the plain model: a fault of the compiled pass must not hide in its own forecasts
        return bias_profile(*predict(model, probe, scaler, device, eval_precision), cfg.null_val)

    batches_before = cfg.curriculum_after * min(len(data.train), cfg.max_train_batches or len(data.train))

    for epoch in range(start_epoch, cfg.max_epochs):
        if cfg.curriculum_batches > 0 and epoch == cfg.curriculum_after > 0:
            for group in opt.param_groups:      # the scheduler goes on from here, as it works on the present rate
                group["lr"] = cfg.lr
        model.train()
        t0 = time.time()
        loss_sum = torch.zeros((), device=device)
        seen = loss_steps = 0
        for i, batch in enumerate(data.train):
            if cfg.max_train_batches is not None and i >= cfg.max_train_batches:
                break
            with _autocast(device, cfg.precision):
                out = _forward(fwd_model, batch)
            pred, target = scaler.inverse_transform(out.float()), batch["y"]
            if cfg.curriculum_batches > 0:
                loss_steps = target.shape[1]
                if epoch >= cfg.curriculum_after:
                    loss_steps = min(loss_steps, 1 + (batches_done - batches_before) // cfg.curriculum_batches)
                pred, target = pred[:, :loss_steps], target[:, :loss_steps]
            loss = loss_fn(pred, target, cfg.null_val)
            opt.zero_grad(set_to_none=True)
            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                if cfg.clip_grad > 0:
                    grad_scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                grad_scaler.step(opt)
                grad_scaler.update()
            else:
                loss.backward()
                if cfg.clip_grad > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                opt.step()
            bsz = batch["y"].shape[0]
            loss_sum += loss.detach() * bsz
            seen += bsz
            batches_done += 1
            if cfg.log_every and (i + 1) % cfg.log_every == 0:
                log(f"  epoch {epoch + 1} batch {i + 1}/{len(data.train)} "
                    f"loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
        train_loss = float(loss_sum.item()) / max(1, seen)
        train_time = time.time() - t0

        vp, vl = predict(fwd_model, data.val, scaler, device, cfg.precision, cfg.max_eval_batches)
        vm = masked_metrics(vp, vl, cfg.null_val)
        lr_now = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()

        improved = vm["mae"] < best_val - 1e-5
        if improved:
            best_val, bad_epochs = vm["mae"], 0
            _atomic_save({"model": model.state_dict(), "epoch": epoch, "val_mae": best_val, **about}, best_path)
        else:
            bad_epochs += 1

        extra, notes = {}, ""
        if cfg.curriculum_batches > 0:
            extra["loss_steps"] = loss_steps
            notes += f"loss_steps {loss_steps} | "
        if probe is not None:
            extra["train_above"] = health()["share_above"]
            notes += f"train_above {extra['train_above']:.1f}% | "
        rec = {"epoch": epoch + 1, "train_loss": train_loss, "val_mae": vm["mae"],
               "val_rmse": vm["rmse"], "val_mape": vm["mape"], "lr": lr_now, **extra,
               "epoch_time_s": round(time.time() - t0, 1), "train_time_s": round(train_time, 1)}
        history.append(rec)
        log(f"Epoch {epoch + 1:3d} | train {train_loss:.4f} | val MAE {vm['mae']:.4f} "
            f"RMSE {vm['rmse']:.4f} MAPE {vm['mape']:.2f}% | lr {lr_now:.1e} | {notes}"
            f"{rec['epoch_time_s']:.0f}s{' *' if improved else ''}")

        _atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "scheduler": sched.state_dict() if sched is not None else None,
                      "epoch": epoch, "best_val": best_val, "bad_epochs": bad_epochs,
                      "history": history, "batches_done": batches_done,
                      "batch_rng": data.train.generator.get_state(), **about},
                     last_path)
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

        if bad_epochs >= cfg.patience:
            log(f"Early stopping at epoch {epoch + 1} (no val improvement for {cfg.patience} epochs)")
            break

    # ---- Score the best weights ----------------------------------------
    if os.path.exists(best_path):
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        best_epoch = ck["epoch"] + 1
    else:
        best_epoch = len(history)
    scores: dict[str, dict] = {}
    for split in ("val", "test") if cfg.evaluate_test else ("val",):
        scores[split], preds, labels = evaluate(model, data, device, eval_precision, cfg.horizons,
                                                cfg.null_val, cfg.max_eval_batches, split)
        name = "TEST" if split == "test" else "VALIDATION"
        log(format_horizon_table(scores[split], title=f"{name} (best epoch {best_epoch})"))
        if cfg.save_predictions:
            save_predictions(os.path.join(run_dir, f"{split}_predictions.npz"), preds, labels, split)

    peak_mem = (torch.cuda.max_memory_allocated() / 2**30
                if device.startswith("cuda") and torch.cuda.is_available() else None)
    results: dict[str, Any] = {}
    for split, metrics in scores.items():
        results[split] = {k: v for k, v in metrics.items() if k != "per_step"}
        results[f"{split}_per_step"] = metrics["per_step"]
    results |= {
        "best_epoch": best_epoch, "best_val_mae": best_val,
        "epochs_run": len(history), "params": n_params,
        "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])) if history else None,
        "peak_gpu_mem_gb": peak_mem,
        "train_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "data": data.info, "environment": environment,
        **model_meta,
    }
    if probe is not None:
        bias = results["bias"] = {"windows": probe.num_samples, **health()}
        log(f"Health check on {bias['windows']} training windows: {bias['share_above']:.1f}% of the readings above "
            f"the forecast (healthy: 49 to 51.5), largest median miss of a speed band above 40 mph "
            f"{bias['max_abs_miss_above_40']:.3f} (healthy: at most 0.15), of any band {bias['max_abs_miss']:.3f}")
    if extra_info:
        results.update(extra_info)
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    return results


# =============================================================================
# Naive baselines (sanity checks for the protocol)
# =============================================================================

def naive_baselines(data: STDataBundle, horizons: Sequence[int] = (3, 6, 12),
                    null_val: float = 0.0) -> dict[str, dict]:
    """Persistence (last observed value) and historical average by
    (day type, time-of-day slot) estimated on the training period."""
    scaler = data.scaler
    res = {}

    # Persistence
    preds, labels = [], []
    for batch in data.test:
        last = scaler.inverse_transform(batch["x"][:, -1, :, 0])            # (B, N)
        preds.append(last[:, None, :].expand_as(batch["y"]).cpu())
        labels.append(batch["y"].cpu())
    res["persistence"] = horizon_metrics(torch.cat(preds), torch.cat(labels), horizons, null_val)

    # Historical average over (day type, slot), zeros excluded
    y_all = data.train.t["y"].cpu().numpy()
    tod = data.train.t["tod"].cpu().numpy()
    dow = data.train.t["dow"].cpu().numpy()
    train_end = int(data.splits["train"][-1]) + data.train.in_steps
    n_types = int(dow.max()) + 1
    vals = y_all[:train_end]
    valid = vals != null_val
    key = dow[:train_end] * data.steps_per_day + tod[:train_end]
    sums = np.zeros((n_types * data.steps_per_day, y_all.shape[1]))
    cnts = np.zeros_like(sums)
    np.add.at(sums, key, np.where(valid, vals, 0.0))
    np.add.at(cnts, key, valid.astype(np.float64))
    overall = vals[valid].mean()
    table = np.where(cnts > 0, sums / np.maximum(cnts, 1), overall)
    starts = data.splits["test"]
    in_s, out_s = data.test.in_steps, data.test.out_steps
    yi = starts[:, None] + np.arange(in_s, in_s + out_s)[None, :]
    ha_pred = table[dow[yi] * data.steps_per_day + tod[yi]]                   # (S, out, N)
    res["historical_average"] = horizon_metrics(ha_pred, y_all[yi], horizons, null_val)
    return res
