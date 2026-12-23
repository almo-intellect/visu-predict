"""
Seed statistics and prediction ensembles for finished runs.

* :func:`aggregate` groups runs whose training options differ only by seed
  and reports mean +/- sample standard deviation per metric and horizon.
  Seed spread on these benchmarks (0.02-0.03 mph MAE) exceeds many published
  model-to-model gaps, so single runs should not be compared. Use
  ``split="val"`` while choosing between variants.
* :func:`ensemble` averages the saved test (or validation) predictions of
  several runs (``--save-predictions``), equally or with given weights, and
  scores the average under the same masked protocol. Each member is re-scored
  first, so the fp16 storage error of the prediction files is reported alongside.

With ``corrected=True`` both use what ``visu-predict calibrate`` wrote:
``correction.json`` and ``*_predictions_corrected.npz``.
"""

import json
import os
import re
from collections.abc import Sequence

import numpy as np

from .benchmark import MODEL_DEFAULTS

HORIZON_KEYS = ("h3", "h6", "h12", "all")
METRICS = ("mae", "rmse", "mape")
# options that change how a run executes, not what it learns. --compile is not among them: it is
# suspected of having spoilt the training of the 0.2.0 runs
EXECUTION_ARGS = {
    "command", "seed", "run_name", "resume", "output_dir", "out_dir", "input_dir", "data_dir", "device",
    "save_predictions", "log_every", "precision", "max_train_batches", "max_eval_batches",
    "no_test", "health_windows",
}
# options that follow the recipe of the dataset when they are left out (None): here 0 and [] are settings too
RECIPE_ARGS = {"epochs", "patience", "lr", "weight_decay", "milestones", "warmup_epochs"}
# settings that tell one way of fitting a correction from another
CORRECTION_ARGS = ("history", "fit_on", "fit_windows", "rows", "passes")


def find_runs(paths: Sequence[str], split: str = "test", corrected: bool = False) -> list[str]:
    """Expand ``paths`` into run directories (folders holding a results.json with metrics of ``split``,
    or a correction.json with them if ``corrected``)."""
    runs: list[str] = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "results.json")):
            runs.append(p)
        elif os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                sub = os.path.join(p, name)
                if os.path.isfile(os.path.join(sub, "results.json")):
                    runs.append(sub)
    return [r for r in runs if split in _load(r, corrected)]


def _load(run_dir: str, corrected: bool = False) -> dict:
    """The run's results.json; if ``corrected``, with the metrics and settings of its correction.json instead."""
    with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as f:
        result = json.load(f)
    if corrected:
        result = {k: v for k, v in result.items() if k not in ("val", "test")}
        path = os.path.join(run_dir, "correction.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                result |= json.load(f)
    return result


def _config_key(result: dict, fallback: str) -> str:
    args = result.get("args")
    if not args:
        return fallback
    # an option that is switched off counts as absent, and a missing one as left at its
    # default, so runs made before an option existed still group with later runs
    args = {**MODEL_DEFAULTS, **args}
    used = {k: v for k, v in sorted(args.items()) if k not in EXECUTION_ARGS and v is not None
            and (k in RECIPE_ARGS or v not in (False, 0, "", []))}
    if "settings" in result:
        fit = result["settings"]
        used["correction"] = {k: fit[k] for k in CORRECTION_ARGS} | {"other_run": bool(fit["fit_from"])}
    return json.dumps(used, default=str)


def _common_prefix(names: list[str]) -> str:
    """Longest common leading run of characters (run names, not paths)."""
    first, last = min(names), max(names)
    n = 0
    while n < len(first) and first[n] == last[n]:
        n += 1
    return first[:n]


def _group_label(names: list[str]) -> str:
    prefix = _common_prefix(names) if len(names) > 1 else names[0]
    return re.sub(r"(_s\d*)?_*$", "", prefix) or names[0]


def aggregate(run_dirs: Sequence[str], split: str = "test", corrected: bool = False) -> list[dict]:
    """Group runs by configuration and compute mean / sample std per metric of ``split``."""
    groups: dict[str, list[str]] = {}
    for r in run_dirs:
        groups.setdefault(_config_key(_load(r, corrected), r), []).append(r)
    out = []
    for runs in groups.values():
        results = [_load(r, corrected) for r in runs]
        names = [os.path.basename(os.path.normpath(r)) for r in runs]
        entry = {
            "label": _group_label(names),
            "runs": names,
            "seeds": [res.get("train_config", {}).get("seed") for res in results],
            "params": results[0].get("params"),
            "metrics": {},
        }
        for h in HORIZON_KEYS:
            entry["metrics"][h] = {}
            for m in METRICS:
                vals = np.array([res[split][h][m] for res in results], dtype=np.float64)
                entry["metrics"][h][m] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "values": [round(float(v), 4) for v in vals],
                }
        out.append(entry)
    return sorted(out, key=lambda e: e["label"])


def format_aggregate(groups: list[dict], split: str = "test", corrected: bool = False) -> str:
    lines = []
    title = "Test" if split == "test" else "Validation"
    if corrected:
        title = f"Corrected {title.lower()}"
    for metric, unit in (("mae", ""), ("mape", "%")):
        lines.append(f"\n{title} {metric.upper()} (mean ± sd over runs)")
        lines.append("| Configuration | runs | 15 min | 30 min | 60 min | average |")
        lines.append("|---|---|---|---|---|---|")
        for g in groups:
            cells = " | ".join(f"{g['metrics'][h][metric]['mean']:.3f}{unit} ± {g['metrics'][h][metric]['std']:.3f}"
                               for h in HORIZON_KEYS)
            lines.append(f"| {g['label']} | {len(g['runs'])} | {cells} |")
    return "\n".join(lines)


# =============================================================================
# Ensembles
# =============================================================================

def score(pred: np.ndarray, label: np.ndarray, horizons: Sequence[int] = (3, 6, 12),
          null_val: float = 0.0) -> dict[str, dict[str, float]]:
    """Masked MAE / RMSE / MAPE per horizon and pooled, computed step by step
    (same definition as :func:`visu_predict.metrics.horizon_metrics`, with
    far less memory for large test sets)."""
    sums = []
    for i in range(pred.shape[1]):
        p = pred[:, i].astype(np.float64)
        y = label[:, i].astype(np.float64)
        m = ~np.isnan(y) & (np.abs(y - null_val) > 1e-6)
        e = p[m] - y[m]
        ae = np.abs(e)
        sums.append((ae.sum(), (e ** 2).sum(), (ae / np.abs(y[m])).sum(), int(m.sum())))

    def fmt(a, s, r, n):
        return {"mae": a / n, "rmse": float(np.sqrt(s / n)), "mape": 100.0 * r / n, "count": n}

    out = {f"h{h}": fmt(*sums[h - 1]) for h in horizons if 1 <= h <= pred.shape[1]}
    out["all"] = fmt(*(sum(x[k] for x in sums) for k in range(4)))
    return out


def _command_for(path: str, split: str, corrected: bool) -> str:
    """The command that writes the prediction file ``path`` of a run. It names the split, because the
    default of ``evaluate`` is the test split, and it does not fit a stored correction again."""
    run = os.path.dirname(path)
    if not corrected:
        return f"visu-predict evaluate {run} --split {split} --save-predictions {path}"
    frozen = "--frozen " if os.path.exists(os.path.join(run, "correction.pt")) else ""
    return f"visu-predict calibrate {run} {frozen}{'--score test' if split == 'test' else '--save-predictions'}"


def ensemble(run_dirs: Sequence[str], split: str = "test", corrected: bool = False,
             weights: Sequence[float] | None = None) -> dict:
    """Score the mean of the runs' saved predictions of ``split``. ``weights`` has one number per run (default:
    all equal); only their ratios matter. Choose them on validation."""
    if len(run_dirs) < 2:
        raise ValueError("an ensemble needs at least two runs")
    weights = [1.0] * len(run_dirs) if weights is None else [float(w) for w in weights]
    if len(weights) != len(run_dirs) or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError(f"{len(run_dirs)} runs need {len(run_dirs)} weights, none below 0 and not all 0, not {weights}")
    label0, acc, members = None, None, {}
    for r, weight in zip(run_dirs, weights, strict=True):
        path = os.path.join(r, f"{split}_predictions{'_corrected' if corrected else ''}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found - create it with `{_command_for(path, split, corrected)}`")
        d = np.load(path)
        stored = str(d["split"]) if "split" in d else "test"        # version 0.2.0 wrote no name and knew only this one
        if stored != split:
            raise ValueError(f"{path} holds {stored} predictions - replace it: `{_command_for(path, split, corrected)}`")
        p, y = d["pred"].astype(np.float32), d["label"].astype(np.float32)
        if label0 is None:
            label0 = y
        elif y.shape != label0.shape or not np.array_equal(y, label0, equal_nan=True):
            raise ValueError(f"{r}: {split} labels differ from {run_dirs[0]} - not the same {split} set")
        acc = weight * p if acc is None else acc + weight * p
        name = os.path.basename(os.path.normpath(r))
        members[name] = {"recomputed": score(p, y)}
        res = _load(r, corrected) if os.path.exists(os.path.join(r, "results.json")) else {}
        if split in res:
            members[name]["recorded"] = {k: {m: res[split][k][m] for m in METRICS} for k in HORIZON_KEYS}
        del p, y
    ens = score(acc / sum(weights), label0)
    deviation = max((abs(v["recomputed"][k][m] - v["recorded"][k][m])
                     for v in members.values() if "recorded" in v
                     for k in HORIZON_KEYS for m in ("mae", "mape")), default=None)
    mean_members = {k: {m: float(np.mean([v["recomputed"][k][m] for v in members.values()]))
                        for m in METRICS} for k in HORIZON_KEYS}
    return {"runs": [os.path.basename(os.path.normpath(r)) for r in run_dirs],
            "weights": [w / sum(weights) for w in weights], "ensemble": ens,
            "mean_of_members": mean_members, "members": members, "storage_deviation": deviation,
            **({"corrected": True} if corrected else {})}


def format_ensemble(result: dict) -> str:
    equal = len(set(result["weights"])) == 1
    rows = [(name if equal else f"{name} (weight {weight:.3g})", result["members"][name]["recomputed"])
            for name, weight in zip(result["runs"], result["weights"], strict=True)]
    rows += [("mean of runs", result["mean_of_members"]), ("ENSEMBLE", result["ensemble"])]
    lines = ["| | 15 min MAE / MAPE | 30 min MAE / MAPE | 60 min MAE / MAPE | average MAE / MAPE |",
             "|---|---|---|---|---|"]
    for name, r in rows:
        cells = " | ".join(f"{r[k]['mae']:.3f} / {r[k]['mape']:.2f}%" for k in HORIZON_KEYS)
        lines.append(f"| {name} | {cells} |")
    if result["storage_deviation"] is not None:
        source = "correction.json" if result.get("corrected") else "results.json"
        lines.append(f"\nRe-scored members match their {source} within {result['storage_deviation']:.4f} "
                     "(fp16 storage of the prediction files).")
    return "\n".join(lines)
