import json
import os
import shutil

import numpy as np
import pytest
import torch
from conftest import SMALL_MODEL

from visu_predict import __version__
from visu_predict.analysis import EXECUTION_ARGS, RECIPE_ARGS, _config_key, aggregate, find_runs
from visu_predict.benchmark import fill_recipe
from visu_predict.cli import build_parser, main
from visu_predict.training import save_predictions


def _train(root, out, seed, *extra):
    args = ["train", "--dataset", "SYN", "--data", root, "--out", out, "--device", "cpu",
            "--seed", str(seed), "--run-name", f"syn_s{seed}", "--batch-size", "8", "--epochs", "2",
            "--max-train-batches", "3", "--save-predictions", *SMALL_MODEL, *extra]
    assert main(args) == 0
    return os.path.join(out, f"syn_s{seed}")


def _read(*path):
    with open(os.path.join(*map(str, path))) as f:
        return json.load(f)


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out
    assert main([]) == 1
    assert "train" in capsys.readouterr().out


def test_baselines_command(syn, tmp_path):
    root, _ = syn
    assert main(["baselines", "--dataset", "SYN", "--data", root, "--out", str(tmp_path), "--device", "cpu"]) == 0
    with open(tmp_path / "SYN_baselines" / "results.json") as f:
        res = json.load(f)
    assert set(res) == {"persistence", "historical_average"}


def test_baselines_do_not_open_a_test_split_that_must_stay_unseen(syn, tmp_path):
    with pytest.raises(SystemExit, match="scored on the test split"):
        _train(syn[0], str(tmp_path), 42, "--model", "baselines", "--no-test")
    assert not os.listdir(tmp_path)


def test_a_seed_fixes_the_start_weights(syn, tmp_path, monkeypatch):
    root, _ = syn
    starts = []

    def no_training(model, *args, **kwargs):
        starts.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone())
        return {}

    monkeypatch.setattr("visu_predict.benchmark.fit", no_training)
    for seed in (1, 1, 2):
        _train(root, str(tmp_path), seed)
    assert torch.equal(starts[0], starts[1])
    assert not torch.equal(starts[0], starts[2])


@pytest.mark.slow
def test_train_evaluate_aggregate_ensemble(syn, tmp_path, capsys):
    root, _ = syn
    out = str(tmp_path / "runs")
    r42 = _train(root, out, 42)
    r43 = _train(root, out, 43)
    with open(os.path.join(r42, "results.json")) as f:
        recorded = json.load(f)
    assert recorded["args"]["dataset"] == "SYN" and "func" not in recorded["args"]

    # evaluate reproduces the recorded test metrics from best.pt alone
    metrics_file = str(tmp_path / "eval.json")
    assert main(["evaluate", r42, "--data", root, "--device", "cpu", "--json", metrics_file,
                 "--save-predictions", str(tmp_path / "preds.npz")]) == 0
    with open(metrics_file) as f:
        evaluated = json.load(f)
    assert evaluated["all"]["mae"] == pytest.approx(recorded["test"]["all"]["mae"], abs=1e-5)
    assert os.path.exists(tmp_path / "preds.npz")

    # the two seeds form one configuration
    capsys.readouterr()
    stats_file = str(tmp_path / "stats.json")
    assert main(["aggregate", out, "--json", stats_file]) == 0
    with open(stats_file) as f:
        groups = json.load(f)
    assert len(groups) == 1 and groups[0]["label"] == "syn" and len(groups[0]["runs"]) == 2
    assert "± " in capsys.readouterr().out

    ens_file = str(tmp_path / "ens.json")
    assert main(["ensemble", r42, r43, "--json", ens_file]) == 0
    with open(ens_file) as f:
        ens = json.load(f)
    assert ens["storage_deviation"] < 0.01          # fp16 prediction files re-score faithfully
    members = [m["recomputed"]["all"]["mae"] for m in ens["members"].values()]
    assert ens["ensemble"]["all"]["mae"] <= max(members) + 1e-9

    # the message about missing validation predictions leads to just these, although `evaluate` defaults to test
    os.remove(os.path.join(r42, "val_predictions.npz"))
    with pytest.raises(FileNotFoundError) as missing:
        main(["ensemble", r42, r43, "--split", "val"])
    command = str(missing.value).split("`")[1].replace(r42, "<run>").split()
    assert command[:2] == ["visu-predict", "evaluate"]
    assert main([word.replace("<run>", r42) for word in command[1:]] + ["--data", root, "--device", "cpu"]) == 0
    assert main(["ensemble", r42, r43, "--split", "val", "--json", ens_file]) == 0
    member = _read(ens_file)["members"]["syn_s42"]
    assert member["recomputed"]["all"]["mae"] == pytest.approx(recorded["val"]["all"]["mae"], abs=0.01)


def test_an_ensemble_refuses_the_predictions_of_another_split(tmp_path):
    pred, label = 50 + torch.rand(4, 12, 3), 50 + torch.rand(4, 12, 3)
    runs = [str(tmp_path / name) for name in "ab"]
    for run in runs:
        os.makedirs(run)
        save_predictions(os.path.join(run, "test_predictions.npz"), pred, label, "test")
        shutil.copy(os.path.join(run, "test_predictions.npz"), os.path.join(run, "val_predictions.npz"))
    assert main(["ensemble", *runs]) == 0
    with pytest.raises(ValueError, match="holds test predictions"):
        main(["ensemble", *runs, "--split", "val"])
    for run in runs:            # version 0.2.0 knew only the test split and did not write its name
        for split in ("test", "val"):
            np.savez(os.path.join(run, f"{split}_predictions.npz"), pred=pred.numpy(), label=label.numpy())
    assert main(["ensemble", *runs]) == 0
    with pytest.raises(ValueError, match="holds test predictions"):
        main(["ensemble", *runs, "--split", "val"])


@pytest.mark.slow
def test_evaluate_rebuilds_runs_without_a_stored_config(syn, tmp_path):
    """Checkpoints trained before configs were stored are rebuilt from results.json,
    also when that file lacks the options added since."""
    root, _ = syn
    run = _train(root, str(tmp_path), 7, "--graph-bias")
    ck = torch.load(os.path.join(run, "best.pt"), weights_only=False)
    del ck["model_class"], ck["model_config"], ck["data"], ck["no_test"]
    torch.save(ck, os.path.join(run, "best.pt"))
    with open(os.path.join(run, "results.json")) as f:
        recorded = json.load(f)
    for option in ("scaler", "holdout_days", "curriculum_batches", "health_windows", "decoupled", "day_branch",
                   "no_test"):
        del recorded["args"][option]
    with open(os.path.join(run, "results.json"), "w") as f:
        json.dump(recorded, f)
    assert main(["evaluate", run, "--data", root, "--device", "cpu", "--json", str(tmp_path / "m.json")]) == 0
    with open(tmp_path / "m.json") as f:
        assert json.load(f)["all"]["mae"] == pytest.approx(recorded["test"]["all"]["mae"], abs=1e-5)


@pytest.mark.slow
def test_evaluate_takes_the_data_options_from_the_run(syn, tmp_path, capsys):
    root, _ = syn
    run = _train(root, str(tmp_path), 42, "--no-test", "--scaler", "observed", "--holdout-days", "2",
                 "--curriculum-batches", "2", "--health-windows", "16")
    with open(os.path.join(run, "results.json")) as f:
        recorded = json.load(f)
    assert recorded["data"]["scaler_readings"] == "observed" and recorded["data"]["holdout_windows"] == 2 * 288
    assert recorded["train_config"]["curriculum_batches"] == 2 and recorded["bias"]["windows"] == 16
    assert recorded["environment"]["package"] == __version__

    # without a results.json beside them, as while a run is training, best.pt and last.pt are enough too
    copy, best, last = tmp_path / "copy", recorded["val"]["all"]["mae"], _read(run, "history.json")[-1]["val_mae"]
    os.makedirs(copy)
    for name in ("best.pt", "last.pt"):
        shutil.copy(os.path.join(run, name), copy)
    capsys.readouterr()
    for source, error in ((run, best), (str(copy), best), (str(copy / "last.pt"), last)):
        assert main(["evaluate", source, "--data", root, "--device", "cpu", "--split", "val",
                     "--json", str(tmp_path / "m.json")]) == 0
        assert _read(tmp_path, "m.json")["all"]["mae"] == pytest.approx(error, abs=1e-5)
    assert "training scaler mean" not in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.parametrize("option", ["decoupled", "day_branch"])
def test_network_options_train_and_evaluate(syn, tmp_path, option):
    root, _ = syn
    run = _train(root, str(tmp_path), 42, "--" + option.replace("_", "-"), "--no-test", "--precision", "bf16",
                 "--health-windows", "16", "--epochs", "1")
    with open(os.path.join(run, "results.json")) as f:
        recorded = json.load(f)
    assert recorded["args"][option] and recorded["model_config"][option] and recorded["bias"]["windows"] == 16
    os.remove(os.path.join(run, "results.json"))            # best.pt alone knows which input the network needs
    metrics_file = str(tmp_path / "val.json")
    assert main(["evaluate", run, "--data", root, "--device", "cpu", "--split", "val", "--json", metrics_file]) == 0
    with open(metrics_file) as f:
        assert json.load(f)["all"]["mae"] == pytest.approx(recorded["val"]["all"]["mae"], abs=1e-5)


@pytest.mark.slow
def test_variants_can_be_compared_on_validation_only(syn, tmp_path, capsys):
    root, _ = syn
    out = str(tmp_path / "runs")
    run = _train(root, out, 42, "--no-test")
    with open(os.path.join(run, "results.json")) as f:
        recorded = json.load(f)
    assert "test" not in recorded and not os.path.exists(os.path.join(run, "test_predictions.npz"))

    capsys.readouterr()
    assert main(["aggregate", out]) == 1                    # there are no test metrics to report
    assert main(["aggregate", out, "--split", "val"]) == 0
    assert "Validation MAE" in capsys.readouterr().out
    metrics_file = str(tmp_path / "metrics.json")
    evaluate = ["--data", root, "--device", "cpu", "--json", metrics_file]
    assert main(["evaluate", run, *evaluate, "--split", "val"]) == 0
    assert _read(metrics_file)["all"]["mae"] == pytest.approx(recorded["val"]["all"]["mae"], abs=1e-5)

    # the test split is opened only by name, also for a run that is still training and has no results.json
    unfinished = tmp_path / "unfinished"
    os.makedirs(unfinished)
    shutil.copy(os.path.join(run, "best.pt"), unfinished)
    for source in (run, str(unfinished)):
        with pytest.raises(SystemExit, match="trained with --no-test"):
            main(["evaluate", source, *evaluate])
    for source in (str(unfinished), os.path.join(run, "best.pt")):
        with pytest.raises(SystemExit, match="folder of a finished run"):
            main(["evaluate", source, *evaluate, "--split", "test", "--record"])

    # in the end --record adds the test metrics for `aggregate`, and nothing else changes
    assert main(["evaluate", run, *evaluate, "--split", "test"]) == 0
    assert _read(run, "results.json") == recorded
    assert main(["evaluate", run, *evaluate, "--split", "test", "--record"]) == 0
    now = _read(run, "results.json")
    assert now["test"] == _read(metrics_file) and len(now["test_per_step"]) == 12
    assert {k: v for k, v in now.items() if k not in ("test", "test_per_step")} == recorded
    assert main(["aggregate", out]) == 0
    now["test"]["all"]["mae"] = 99.0
    with open(os.path.join(run, "results.json"), "w") as f:
        json.dump(now, f)
    assert main(["evaluate", run, *evaluate, "--split", "test", "--record"]) == 0
    assert _read(run, "results.json") == now                # a recorded result is never replaced


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("options", [[], ["--decoupled"], ["--day-branch"], ["--model", "d2stgnn"]],
                         ids=["v19", "decoupled", "day_branch", "d2stgnn"])
def test_the_whole_path_on_a_gpu(syn, tmp_path, options):
    """The only test that leaves the CPU. Run it on a new GPU before long training there."""
    root, _ = syn
    run = _train(root, str(tmp_path), 42, "--device", "cuda", "--precision", "bf16", "--no-test", "--epochs", "1",
                 "--health-windows", "16", *options)
    recorded, metrics_file = _read(run, "results.json"), str(tmp_path / "val.json")
    assert recorded["environment"]["gpu"] and recorded["peak_gpu_mem_gb"] > 0 and recorded["bias"]["windows"] == 16
    error = recorded["val"]["all"]["mae"]
    for device in ("cuda", "cpu"):                          # the CPU gives the same forecasts
        assert main(["evaluate", run, "--data", root, "--device", device, "--split", "val",
                     "--json", metrics_file]) == 0
        assert _read(metrics_file)["all"]["mae"] == pytest.approx(error, abs=2e-3)
    for history in ("off", "on"):
        assert main(["calibrate", run, "--data", root, "--device", "cuda", "--history", history, "--passes", "1"]) == 0
        assert _read(run, "correction.json")["before"]["val"]["all"]["mae"] == pytest.approx(error, abs=2e-3)


def test_runs_made_before_an_option_existed_group_with_runs_that_leave_it_off(tmp_path):
    metrics = {h: {"mae": 1.0, "rmse": 2.0, "mape": 3.0} for h in ("h3", "h6", "h12", "all")}
    for name, args in {"base_s42": {"dropout": 0.1},
                       "base_s43": {"dropout": 0.1, "new_option": 0.0, "scaler": "all", "command": "train"},
                       "variant": {"dropout": 0.1, "new_option": 0.5},
                       "observed": {"dropout": 0.1, "scaler": "observed"}}.items():
        os.makedirs(tmp_path / name)
        with open(tmp_path / name / "results.json", "w") as f:
            json.dump({"args": args, "test": metrics}, f)
    groups = aggregate(find_runs([str(tmp_path)]))
    assert sorted(len(g["runs"]) for g in groups) == [1, 1, 2]


def test_another_way_of_training_makes_another_group():
    def options(text):
        a = build_parser().parse_args(["train", "--dataset", "METR-LA", *text.split()])
        fill_recipe(a)
        return vars(a)

    def group(text):
        return _config_key({"args": options(text)}, "")

    assert group("--seed 43 --precision bf16 --no-test --health-windows 8 --resume") == group("")
    # 0 switches most options off, which is their default; for those that follow the recipe it is a setting
    for text in ("--weight-decay 0", "--milestones", "--patience 0", "--warmup-epochs 0", "--epochs 0", "--lr 0",
                 "--dropout 0", "--compile", "--model d2stgnn"):
        assert group(text) != group(""), text
    unset = {name for name, value in options("").items() if value is None}
    assert unset - EXECUTION_ARGS - RECIPE_ARGS == {"optimizer", "scheduler", "weather_file", "holiday_country"}   # names


def test_weather_command_needs_a_location_for_custom_datasets(syn):
    root, _ = syn
    with pytest.raises(ValueError, match="--lat, --lon and --tz"):
        main(["weather", "--data", root, "--datasets", "SYN"])
    assert main(["weather", "--data", root, "--datasets", "SYN", "METR-LA", "--lat", "1", "--lon", "2"]) == 2
