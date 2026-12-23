"""D2STGNN: the network of its authors, and its place in the pipeline."""

import json
import os
import shutil

import numpy as np
import pytest
import torch
from conftest import SMALL_MODEL

from visu_predict import D2STGNN, build_model
from visu_predict.cli import main
from visu_predict.d2stgnn import DiffusionBlock, road_shares

ROADS = np.eye(5) + np.diag([0.9, 0.5, 0.7, 0.3], 1)        # 0 -> 1 -> 2 -> 3 -> 4, and 4 -> 1
ROADS[4, 1] = 0.4


def _example():
    x, steps = torch.sin(torch.arange(120.0, dtype=torch.float64)).view(2, 12, 5, 1), torch.arange(24).view(2, 12)
    return x, steps * 11, steps % 7


def test_the_forecast_is_that_of_the_authors_code():
    """Same weights, same forecast. The numbers come from https://github.com/zezhishao/D2STGNN (commit 82c2d38)."""
    model = D2STGNN(5, ROADS).double().eval()
    with torch.no_grad():
        for i, (name, p) in enumerate(model.named_parameters()):
            if p.ndim > 1 or "bias" in name:         # the scales of the normalisation layers stay at 1
                p.copy_(torch.sin(0.37 * torch.arange(p.numel(), dtype=torch.float64) + i).view_as(p) / p.shape[-1] ** 0.5)
        out = model(*_example())
    recorded = [        # steps 1, 6 and 11 of both windows, five sensors each
        -0.20460141, -0.20299763, -0.20301592, -0.20398014, -0.20421775, -0.96281885, -0.96855541, -0.96931723, -0.96482949, -0.96556538,
        -0.68723026, -0.68845579, -0.68894741, -0.68758160, -0.68759122, -0.20440419, -0.20379958, -0.20327972, -0.20417166, -0.20342967,
        -0.96397365, -0.96784648, -0.96602553, -0.96391459, -0.96561496, -0.68751373, -0.68787903, -0.68856322, -0.68737913, -0.68800572]
    assert out[:, ::5].flatten().numpy() == pytest.approx(np.array(recorded), abs=1e-6)


def test_sizes_with_the_settings_of_the_authors():
    def count(**options):
        return sum(p.numel() for p in D2STGNN(adj=np.eye(options["num_nodes"]), **options).parameters())

    assert count(num_nodes=207) == 391_290                                      # METR-LA
    assert count(num_nodes=325, sensor_dim=12, calendar_dim=12) == 398_484      # PEMS-BAY


def test_road_shares_look_upstream_and_downstream():
    upstream, downstream = road_shares(ROADS)
    assert upstream[1, 0] == pytest.approx(0.9 / 1.9)       # sensor 1 gets 0.9 of the 1.9 that leave sensor 0
    assert downstream[4, 1] == pytest.approx(0.4 / 2.3)     # sensor 4 sends 0.4 of the 2.3 that reach sensor 1
    assert upstream[0, 1] == downstream[1, 0] == 0          # there is no road back
    alone = road_shares(np.zeros((2, 2)))
    assert not alone.isnan().any() and not alone.any()


def test_a_graph_times_the_sum_equals_three_copies_of_the_graph():
    """The shortcut in the graph convolution, against the way the paper writes it: one graph over all sensors at 3 steps."""
    block = DiffusionBlock(4, 2, 8, 4, 0.0).double()
    x, graphs = torch.rand(2, 6, 5, 4, dtype=torch.float64), torch.rand(2, 2, 5, 5, dtype=torch.float64)
    found = block.convolve(x, graphs)
    assert found.shape == (2, 4, 5, 4)
    for t in range(4):
        mixed = block.mix(torch.cat([x[:, t + k] for k in range(3)], dim=-1)).relu().view(2, 5, 3, 4)
        wide = torch.cat([mixed[:, :, k] for k in range(3)], dim=1)                             # (2, 3 * 5, 4)
        spread = [g.repeat(1, 1, 3) @ wide for g in graphs.unbind(1)]
        assert torch.allclose(found[:, t], block.update(torch.cat([mixed.mean(2), *spread], dim=-1)))


def test_training_reaches_every_weight_that_the_forecast_uses():
    model = D2STGNN(5, ROADS)
    x, tod, dow = _example()
    model(x.float(), tod, dow).square().mean().backward()
    untouched = {name for name, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0}
    # what the last layer leaves over is not read by anything
    assert untouched == {f"layers.4.without_inherent.{part}" for part in ("proj.weight", "proj.bias", "norm.weight", "norm.bias")}


def test_a_stored_configuration_rebuilds_the_network():
    model = D2STGNN(5, ROADS, out_steps=6, input_dim=2, num_layers=2, dim=8, num_heads=2).eval()
    x, tod, dow = _example()
    x = torch.cat([x, x.cos()], dim=-1).float()
    again = build_model("D2STGNN", model.config, adj=ROADS).eval()
    again.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert model(x, tod, dow).shape == (2, 6, 5) and torch.equal(model(x, tod, dow), again(x, tod, dow))


def test_impossible_settings_are_refused():
    with pytest.raises(ValueError, match="adjacency"):
        D2STGNN(5)
    with pytest.raises(ValueError, match="more than 10 input steps, not 10"):
        D2STGNN(5, ROADS, in_steps=10)
    with pytest.raises(ValueError, match="pieces of 3 steps"):
        D2STGNN(5, ROADS, out_steps=8)
    with pytest.raises(ValueError, match="no input for weather"):
        D2STGNN(5, ROADS)(*_example(), exo=torch.zeros(2, 12, 3))


# =============================================================================
# In the pipeline
# =============================================================================

def _train(root, out, name, *extra):
    assert main(["train", "--dataset", "SYN", "--data", root, "--out", out, "--device", "cpu", "--run-name", name,
                 "--max-train-batches", "3", "--save-predictions", *extra]) == 0
    return os.path.join(out, name)


def _read(*path):
    with open(os.path.join(*map(str, path))) as f:
        return json.load(f)


@pytest.mark.slow
def test_the_whole_path(syn, tmp_path):
    root, _ = syn
    out, measured = str(tmp_path / "runs"), str(tmp_path / "measured.json")
    run = _train(root, out, "graph_s42", "--model", "d2stgnn", "--epochs", "2", "--health-windows", "16", "--holdout-days", "2")
    recorded = _read(run, "results.json")
    # the settings of the authors, recorded with the run
    batches = recorded["data"]["train_windows"] // 32
    settings = {"batch_size": 32, "lr_decay": 0.5, "clip_grad": 5.0, "curriculum_batches": 6 * batches, "curriculum_after": 0}
    assert recorded["args"] | settings == recorded["args"]
    assert recorded["model_class"] == "D2STGNN" and [h["loss_steps"] for h in _read(run, "history.json")] == [1, 1]
    config = recorded["train_config"]
    assert (config["lr"], config["weight_decay"], config["milestones"]) == (2e-3, 1e-5, [1, 30, 38, 46, 54, 62, 70])
    assert [h["lr"] for h in _read(run, "history.json")] == [2e-3, 1e-3]

    for split in ("val", "test"):
        assert main(["evaluate", run, "--data", root, "--device", "cpu", "--split", split, "--json", measured]) == 0
        assert _read(measured)["all"]["mae"] == pytest.approx(recorded[split]["all"]["mae"], abs=1e-5)
    for source in ("train", "holdout"):
        assert main(["calibrate", run, "--data", root, "--device", "cpu", "--passes", "1", "--fit-on", source]) == 0
        assert _read(run, "correction.json")["before"]["val"]["all"]["mae"] == pytest.approx(
            recorded["val"]["all"]["mae"], abs=1e-5)

    # averaged with V19, three to one
    other = _train(root, out, "v19_s42", "--epochs", "1", "--batch-size", "8", *SMALL_MODEL)
    assert main(["ensemble", run, other, "--weights", "3", "1", "--json", measured]) == 0
    result = _read(measured)
    assert result["weights"] == [0.75, 0.25] and result["runs"] == ["graph_s42", "v19_s42"]
    a, b = (np.load(os.path.join(r, "test_predictions.npz")) for r in (run, other))
    mixed, label = 0.75 * a["pred"].astype(float) + 0.25 * b["pred"], a["label"].astype(float)
    assert result["ensemble"]["all"]["mae"] == pytest.approx(np.abs(mixed - label)[label != 0].mean(), abs=1e-4)


@pytest.mark.slow
def test_pems_bay_has_its_own_settings(make_dataset, tmp_path):
    root, _ = make_dataset("PEMS-BAY")
    run = _train(root, str(tmp_path / "runs"), "bay", "--dataset", "PEMS-BAY", "--model", "d2stgnn", "--epochs", "1")
    recorded = _read(run, "results.json")
    assert recorded["model_config"]["sensor_dim"] == recorded["model_config"]["calendar_dim"] == 12
    assert recorded["args"]["curriculum_after"] == 30
    assert recorded["args"]["curriculum_batches"] == 3 * (recorded["data"]["train_windows"] // 32)
    assert _read(run, "history.json")[0]["loss_steps"] == 12


def test_v19_keeps_its_own_settings(syn, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("visu_predict.benchmark.fit", lambda model, data, cfg, *a, **k: seen.update(
        model=type(model).__name__, batch=data.train.batch_size, cfg=cfg, args=k["extra_info"]["args"]) or {})
    _train(syn[0], str(tmp_path), "v19", *SMALL_MODEL)
    cfg = seen["cfg"]
    assert (seen["model"], seen["batch"]) == ("STTransformer", 16)
    assert (cfg.lr, cfg.lr_decay, cfg.clip_grad, cfg.curriculum_batches, cfg.max_epochs) == (1e-3, 0.1, 0.0, 0, 200)
    # as version 0.2.0 recorded them, so that `aggregate` still groups old and new runs
    settings = {"batch_size": 16, "lr_decay": 0.1, "clip_grad": 0.0, "curriculum_batches": 0, "curriculum_after": 0}
    assert seen["args"] | settings == seen["args"]


def test_what_it_cannot_use_is_refused_before_training(syn, tmp_path):
    root, _ = syn
    for option in ("--compile", "--weather", "--graph-bias", "--decoupled", "--day-branch", "--norm-first"):
        with pytest.raises(SystemExit, match=option):
            _train(root, str(tmp_path / "runs"), "refused", "--model", "d2stgnn", option)
    assert not (tmp_path / "runs").exists()
    shutil.copy(os.path.join(root, "SYN.csv"), tmp_path)    # without its adj_SYN.pkl
    with pytest.raises(SystemExit, match=r"adj_SYN\.pkl"):
        _train(str(tmp_path), str(tmp_path / "runs"), "refused", "--model", "d2stgnn")


@pytest.mark.parametrize("weights", [["1"], ["1", "1", "1"], ["2", "-1"], ["0", "0"]])
def test_weights_that_do_not_fit_are_refused(tmp_path, weights):
    with pytest.raises(ValueError, match="2 runs need 2 weights"):
        main(["ensemble", str(tmp_path / "a"), str(tmp_path / "b"), "--weights", *weights])
