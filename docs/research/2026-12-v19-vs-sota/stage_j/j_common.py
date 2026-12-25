"""Shared by the scripts of stage J (experiments.md of the repository). Runs on the rented machine."""
import json
import os

import numpy as np
import torch

from visu_predict.calibration import Correction, fit_correction, fitting_windows
from visu_predict.data import find_adjacency_file, load_adjacency, load_st_benchmark
from visu_predict.training import load_checkpoint, predict

ROOT = os.environ.get("J_ROOT", "/workspace")
RUNS, DATA, OUT = f"{ROOT}/v19", f"{ROOT}/data", f"{ROOT}/out/stage_j"
QUICK = bool(os.environ.get("J_QUICK"))         # a rehearsal with few windows; writes to OUT/quick
if QUICK:
    OUT += "/quick"
DEVICE, LAGS, SEEDS = "cuda", (288, 2016), (42, 43, 44)
os.makedirs(OUT, exist_ok=True)


def networks(dataset, history=True):
    """{key: (folder, lags)}: a V19, al V19 with older readings as input, g D2STGNN, gl D2STGNN with them (PEMS-BAY only)."""
    out = {}
    for s in SEEDS:
        out[f"a{s}"] = (f"{dataset}_v19_s{s}", ())
        out[f"g{s}"] = (f"{dataset}_d2stgnn_s{s}", ())
        if history:
            out[f"al{s}"] = (f"{dataset}_v19_lags_s{s}", LAGS)
            if dataset == "PEMS-BAY":
                out[f"gl{s}"] = (f"{dataset}_d2stgnn_lags_s{s}", LAGS)
    return out


def bundles(dataset, batch=64):
    """The data without and with the older readings as further input. Validation and test windows are the same."""
    both = {lags: load_st_benchmark(DATA, dataset, device=DEVICE, eval_batch_size=batch, history_lags=lags) for lags in ((), LAGS)}
    for split in ("val", "test"):
        assert torch.equal(getattr(both[()], split).starts, getattr(both[LAGS], split).starts), split
    # station numbers from the road file: the PEMS-BAY table calls its columns 0 to 324, and the list of distances knows only station numbers
    ids = [str(i) for i in load_adjacency(find_adjacency_file(DATA, dataset))[1]]
    assert len(ids) == both[()].num_nodes and ids != [str(i) for i in range(len(ids))], "no station numbers in the road file"
    assert dataset != "METR-LA" or ids == both[()].sensor_ids, "the road file has another order than the table"
    for data in both.values():
        data.sensor_ids = ids
    return both


def load(folder, data):
    model, scaler, _ = load_checkpoint(f"{RUNS}/{folder}/best.pt", adj=data.adj, device=DEVICE)
    assert abs(scaler.mean - data.scaler.mean) < 1e-3 and abs(scaler.std - data.scaler.std) < 1e-3, folder
    return model, scaler


def limits(data):
    """Speed below which a sensor counts as congested: 75% of the 85th percentile of its training readings (N,)."""
    train = data.val.t["y"][:int(data.splits["val"][0])].cpu().numpy()
    return torch.as_tensor(0.75 * np.nanpercentile(np.where(train > 0, train, np.nan), 85, axis=0), dtype=torch.float32, device=DEVICE)


def correction(folder, data, model, scaler, history):
    """The stored correction with 14 days of history, or a new one fitted as `visu-predict calibrate` does. ``history=False`` is the
    control: the same fit without the four sources of history. Fitted on training windows only."""
    stored = f"{RUNS}/{folder}/correction.pt"
    if history and os.path.exists(stored):
        c = Correction.load(stored, DEVICE)
        if c.settings["history"]:
            return c, "stored"
    path = f"{OUT}/corrections/{folder}_{'history' if history else 'control'}.pt"
    if os.path.exists(path):
        return Correction.load(path, DEVICE), "fitted here"
    starts = fitting_windows(data, "train", 4096)
    before, _ = predict(model, data.val.at(starts), scaler, DEVICE)
    c = fit_correction(data, starts, before, history, rows=60_000, passes=10)
    assert len(c.tensors["mean"]) == (130 if history else 26), len(c.tensors["mean"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c.save(path)
    return c, "fitted here"


def recorded(folder, split, corrected=False):
    """The recorded MAE of a network, {h3, h6, h12, all}, or None."""
    try:
        with open(f"{RUNS}/{folder}/{'correction' if corrected else 'results'}.json", encoding="utf-8") as f:
            found = json.load(f).get(split)
        return found and {k: found[k]["mae"] for k in ("h3", "h6", "h12", "all")}
    except FileNotFoundError:
        return None


def save_json(name, content):
    with open(f"{OUT}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=1)
