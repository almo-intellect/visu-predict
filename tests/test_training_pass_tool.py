"""tools/check_training_pass.py on a small run made by the CLI, with a sound compiler and with broken ones,
and the run lists of the December 2026 experiments."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from conftest import SMALL_MODEL
from torch._dynamo.backends.registry import register_backend

from visu_predict.cli import main as cli
from visu_predict.job_queue import load_queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_training_pass as tool  # noqa: E402

PLAN = ROOT / "docs" / "research" / "2026-12-v19-vs-sota" / "experiments.md"
FP32 = ["--modes", "plain-fp32,compiled-fp32"]
SPOIL = {}          # "output": what the broken compiler does to the output of the model


@register_backend(name="broken")
def _broken_compiler(gm, example_inputs):
    return lambda *args: tuple(SPOIL["output"](out) for out in gm(*args))


def train(data, out, *options):
    """A small model trained by the CLI; returns its run folder."""
    assert cli(["train", "--dataset", "SYN", "--data", data, "--out", str(out), "--run-name", "small",
                "--device", "cpu", "--batch-size", "8", "--epochs", "2", "--max-train-batches", "40", "--no-test",
                *SMALL_MODEL, *options]) == 0
    return out / "small"


@pytest.fixture(scope="module")
def trained(syn, tmp_path_factory):
    """(data folder, run folder)"""
    return syn[0], train(syn[0], tmp_path_factory.mktemp("runs"))


@pytest.fixture
def check(trained, tmp_path, monkeypatch):
    """Runs the tool with short parts and returns its exit code and the report of every run."""
    for name, value in (("STEPS", 10), ("MARKS", (0, 5, 10)), ("FIXED_WINDOWS", 64), ("SPEED_WARMUP", 1),
                        ("SPEED_STEPS", 3)):
        monkeypatch.setattr(tool, name, value)

    def run(*args, runs=(trained[1],), data=trained[0], backend="aot_eager"):
        out = tmp_path / "report.json"
        code = tool.main([*map(str, runs), "--data", data, "--out", str(out), "--device", "cpu",
                          "--windows", "256", "--backend", backend, *args])
        return code, json.loads(out.read_text(encoding="utf-8"))
    return run


@pytest.mark.slow
def test_a_sound_compiler_passes(check, capsys):
    code, report = check("--parts", "replay,loss,grads")
    entry, parts = report["runs"][0], report["runs"][0]["parts"]
    assert code == 0 and entry["weights"] == "last.pt" and entry["epoch"] == 2
    assert report["environment"]["torch"] == torch.__version__ and report["environment"]["gpu"] is None
    assert list(parts) == ["replay", "loss", "grads"]
    assert all(out["verdict"].startswith("OK") for out in parts.values()), parts
    assert capsys.readouterr().out.count(f"small  loss    {parts['loss']['verdict']}") == 1      # the summary

    loss = parts["loss"]["modes"]
    assert list(loss) == ["plain-bf16", "compiled-bf16", "plain-fp32", "compiled-fp32"]
    assert loss["compiled-fp32"]["against"]["mode"] == "plain-fp32" and loss["compiled-fp32"]["batches"] == 32
    assert len(loss["plain-fp32"]["bands"]) == 20
    assert parts["loss"]["dropout_off"]["loss"] < loss["plain-fp32"]["loss"]        # dropout was on in the other passes
    grads = parts["grads"]["modes"]["compiled-fp32"]
    assert len(grads["worst"]) == 10 and grads["tensors"][grads["worst"][0]]["difference"] < 1e-3


@pytest.mark.slow
def test_the_loss_part_measures_what_fit_records(make_dataset, check, tmp_path):
    """After an epoch at rate 0 without dropout, the recorded training loss belongs exactly to the saved weights."""
    data, _ = make_dataset(timesteps=400)           # 264 training windows fill 33 batches of 8, none is left out
    run = train(data, tmp_path, "--lr", "0", "--dropout", "0", "--precision", "bf16", "--epochs", "1")
    _, report = check("--parts", "replay,loss", "--modes", "plain-bf16,plain-fp32", "--windows", "264", runs=[run],
                      data=data)
    replay, loss = (report["runs"][0]["parts"][p] for p in ("replay", "loss"))
    assert replay["difference"] == pytest.approx(0, abs=1e-5)       # against the full-precision error, not best_val_mae
    assert loss["modes"]["plain-bf16"]["loss"] == pytest.approx(loss["recorded"], rel=5e-4)
    assert "need not fit" not in loss["verdict"]            # rate 0 and every window: nothing would excuse a gap


@pytest.mark.slow
def test_steps_and_speed(check):
    code, report = check("--parts", "steps,speed", backend="eager")
    steps, speed = (report["runs"][0]["parts"][p]["modes"] for p in ("steps", "speed"))
    assert code == 0
    assert [p["step"] for p in steps["plain-bf16"]] == [p["step"] for p in steps["compiled-bf16"]] == [0, 5, 10]
    first, last = steps["plain-bf16"][0], steps["plain-bf16"][-1]
    assert first["val_mae"] == pytest.approx(steps["compiled-bf16"][0]["val_mae"])      # the same start: rate 0 so far
    assert first["val_mae"] != last["val_mae"] and first["share_above"] == pytest.approx(last["share_above"], abs=5)
    assert all(p["val_mae_own_pass"] == pytest.approx(p["val_mae"], abs=0.05) for path in steps.values() for p in path)
    assert list(speed) == ["plain-bf16", "compiled-bf16", "plain-tf32", "compiled-tf32"]
    assert all(row["epoch_s"] > row["validation_s"] > 0 for row in speed.values())


@pytest.mark.slow
def test_a_compiled_pass_that_is_balanced_where_the_plain_one_is_not(trained, check, tmp_path, monkeypatch):
    """The suspicion about the stored models: compiled training sees balanced forecasts that the weights do not give."""
    low = shutil.copytree(trained[1], tmp_path / "low")
    ck = torch.load(low / "last.pt", weights_only=False)
    ck["model"]["output_proj.bias"] -= 2 / ck["scaler"]["std"]          # forecasts 2 mph lower
    torch.save(ck, low / "last.pt")
    run = tool.Run(str(low), argparse.Namespace(data=trained[0], device="cpu", backend="broken"))
    with run.mode("plain-fp32") as (_, forward, precision), torch.no_grad():
        miss = torch.cat([(b["y"] - run.loss(forward, b, precision)[0])[b["y"] > 0] for b in run.batches(256)]).median()
    monkeypatch.setitem(SPOIL, "output", lambda out: out + miss / ck["scaler"]["std"])

    code, report = check("--parts", "loss,grads", *FP32, runs=[low], backend="broken")
    loss, grads = (report["runs"][0]["parts"][p] for p in ("loss", "grads"))
    assert code == 0                                                    # a fault found is not a failure of the tool
    assert loss["modes"]["plain-fp32"]["share_above"] > 60
    assert loss["verdict"].startswith("FAULT") and "Only compiled-fp32 is balanced" in loss["verdict"]
    assert grads["verdict"].startswith("OK")


@pytest.mark.slow
def test_compiled_steps_that_lead_to_a_biased_model(check, monkeypatch):
    """Training forecasts lifted by the compiler end in weights that forecast too low, as in the stored models."""
    for name, value in (("STEP_RATE", 1e-3), ("STEPS", 60), ("MARKS", (0, 60))):
        monkeypatch.setattr(tool, name, value)
    monkeypatch.setitem(SPOIL, "output", lambda out: out + 0.15)        # about 1.5 mph
    _, report = check("--parts", "steps", backend="broken")
    steps = report["runs"][0]["parts"]["steps"]
    plain, compiled = (path[-1]["share_above"] for path in steps["modes"].values())
    assert steps["verdict"].startswith("FAULT") and compiled > plain + 4


class TooSteep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return 1.02 * grad


class Stale(TooSteep):
    kept: torch.Tensor | None = None

    @staticmethod
    def backward(ctx, grad):
        Stale.kept = grad.clone() if Stale.kept is None else Stale.kept
        return Stale.kept


@pytest.mark.slow
@pytest.mark.parametrize(("fault", "sign"), [(TooSteep, "tensors differ from plain-fp32"),
                                             (Stale, "output_proj.bias unchanged from the batch before")])
def test_wrong_compiled_gradients_are_found(check, monkeypatch, fault, sign):
    monkeypatch.setitem(SPOIL, "output", fault.apply)
    _, report = check("--parts", "grads", *FP32, backend="broken")
    grads = report["runs"][0]["parts"]["grads"]
    assert grads["verdict"].startswith("FAULT: compiled-fp32") and sign in grads["verdict"]


@pytest.mark.slow
def test_an_old_run_with_every_kind_of_input(make_dataset, check, tmp_path):
    """No stored model config, no last.pt, no trace of newer options: rebuilt from the options in results.json."""
    data, _ = make_dataset()
    hours = pd.date_range("2024-01-01", periods=24 * 8, freq="h")
    pd.DataFrame({"datetime": hours, "temperature": 15.0 + hours.hour}).to_csv(
        Path(data) / "weather_SYN_era5_local.csv", index=False)
    run = train(data, tmp_path, "--history-lags", "288", "--weather", "--graph-bias")
    (run / "last.pt").unlink()
    ck = torch.load(run / "best.pt", weights_only=False)
    torch.save({k: v for k, v in ck.items() if k not in ("model_class", "model_config", "data")}, run / "best.pt")
    results = json.loads((run / "results.json").read_text())
    for option in ("scaler", "holdout_days", "no_test", "weather_file", "holiday_country"):
        results["args"].pop(option, None)
    del results["val"]
    (run / "results.json").write_text(json.dumps(results))

    code, report = check("--parts", "replay,loss", *FP32, runs=[run], data=data, backend="eager")
    entry, history = report["runs"][0], json.loads((run / "history.json").read_text())
    assert code == 0 and entry["weights"] == "best.pt" and entry["epoch"] == results["best_epoch"]
    assert entry["parts"]["replay"]["verdict"].startswith("OK")
    assert entry["parts"]["loss"]["verdict"].startswith("OK")
    assert entry["parts"]["loss"]["recorded"] == history[results["best_epoch"] - 1]["train_loss"]


def test_a_failure_is_recorded_and_the_next_part_runs(trained, check, tmp_path, monkeypatch):
    broken = shutil.copytree(trained[1], tmp_path / "broken")
    (broken / "best.pt").unlink()
    code, report = check("--parts", "replay,loss", *FP32, runs=[broken], backend="no_such_compiler")
    replay, loss = (report["runs"][0]["parts"][p] for p in ("replay", "loss"))
    assert code == 1
    assert replay["verdict"].startswith("FAILED: replay") and "FileNotFoundError" in replay["errors"]["replay"]
    assert list(loss["modes"]) == ["plain-fp32"] and list(loss["errors"]) == ["compiled-fp32"]

    # the package leaves with SystemExit when something is missing; that must not end a rented session
    monkeypatch.setattr(tool.Run, "build", lambda *_: sys.exit("no legacy extras"))
    code, report = check("--parts", "replay,grads")
    assert code == 1
    assert all("no legacy extras" in out["errors"][part] for part, out in report["runs"][0]["parts"].items())


def test_plain_code_does_not_pass_as_compiled(check, monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda model, **_: model)
    code, report = check("--parts", "loss", *FP32)
    assert code == 1 and "ran as plain code" in report["runs"][0]["parts"]["loss"]["errors"]["compiled-fp32"]


def test_runs_that_cannot_be_checked_are_skipped(trained, check, tmp_path, capsys):
    weather = shutil.copytree(trained[1], tmp_path / "weather")
    results = json.loads((weather / "results.json").read_text())
    results["args"]["weather"] = True
    (weather / "results.json").write_text(json.dumps(results))
    (tmp_path / "empty").mkdir()
    code, report = check(runs=[weather, tmp_path / "empty"])
    assert code == 0 and "weather_SYN_era5_local.csv" in report["runs"][0]["skipped"]
    assert "results.json" in report["runs"][1]["skipped"]
    assert capsys.readouterr().out.count("SKIPPED") == 2


def test_seeds_share_their_data_and_the_test_split_is_sealed(trained, tmp_path):
    other = shutil.copytree(trained[1], tmp_path / "other_seed")
    results = json.loads((other / "results.json").read_text())
    results["args"] |= {"seed": 43, "resume": True, "run_name": "other_seed"}
    (other / "results.json").write_text(json.dumps(results))
    a = argparse.Namespace(data=trained[0], device="cpu", backend="eager")
    first, second = tool.Run(str(trained[1]), a), tool.Run(str(other), a)
    assert first.data is second.data and first.data.val is not None and first.data.test is None


@pytest.mark.parametrize(("plain", "compiled", "verdict"), [
    (50.3, 51.0, "OK"), (51.9, 54.5, "FAULT"), (54.2, 92.5, "FAULT"), (50.3, 53.0, "UNCLEAR"), (57.0, 58.0, "UNCLEAR")])
def test_verdict_on_the_steps(plain, compiled, verdict):
    rows = {f"{kind}-bf16": [{"share_above": 58.0}, {"share_above": end}]
            for kind, end in (("plain", plain), ("compiled", compiled))}
    assert tool.judge_steps(rows).startswith(verdict)


def test_verdict_on_the_loss_when_all_modes_agree():
    same = {"mode": "plain-fp32", "loss": {"counts": False}, "share": {"counts": False}}
    row = {"loss": 1.382, "minus_recorded": 0.019, "share_above": 58.0}
    rows = {"plain-fp32": row, "compiled-fp32": {**row, "against": same}}
    assert tool.judge_loss(rows, row, 1.363, None).startswith("UNCLEAR")                # what did the old run compute?
    assert tool.judge_loss(rows, row, 1.363, "too few windows").startswith("OK")
    for entry in rows.values():
        entry["minus_recorded"] = 0.001
    assert tool.judge_loss(rows, row, 1.381, None).startswith("OK")
    # all modes wrong in the same way: only the pass without dropout shows it
    assert tool.judge_loss(rows, {"share_above": 50.0}, 1.381, None).startswith("FAULT: plain-fp32 has 58.0%")


@pytest.mark.parametrize(("rounding", "difference", "verdict"), [
    (0.12, 0.20, "OK"), (0.12, 0.30, "FAULT"), (0.12, float("nan"), "FAULT"),
    (0.014, 0.027, "OK"), (0.014, 0.12, "FAULT"), (0.001, 0.015, "OK"), (None, 0.12, "OK"), (None, 0.20, "FAULT")])
def test_verdict_on_gradients_allows_for_rounding(rounding, difference, verdict):
    """A compiled pass may be up to twice as far from fp32 as the plain pass of its precision. Only
    without that pass (None) does the wide limit for unknown rounding hold."""
    rows = {mode: {"tensors": {"w": {"difference": d, "cosine": 1.0}}, "worst": ["w"], "broken": {}}
            for mode, d in (("plain-fp32", 0.0), ("plain-bf16", rounding), ("compiled-bf16", difference)) if d is not None}
    assert tool.judge_grads(rows).startswith(verdict)


# options named in the plan of the experiments or in the task that created the lists
PLANNED = {"--dataset", "--seed", "--precision", "--milestones", "--epochs", "--health-windows", "--save-predictions",
           "--scaler", "--history-lags", "--holdout-days", "--curriculum-batches", "--decoupled", "--day-branch"}


@pytest.mark.parametrize(("stage", "count"), [("stage_b", 12), ("stage_c", 7), ("stage_d", 4)])
def test_run_lists(stage, count):
    queue = load_queue(str(ROOT / "configs" / "experiments_2026_12" / f"{stage}.json"))
    assert queue is not None and len(dict(queue)) == len(queue) == count
    page = PLAN.read_text(encoding="utf-8")
    for name, args in queue:
        options = {word for word in args.split() if word.startswith("--")}
        assert all(option in PLANNED or f"`{option}`" in page for option in options), name
        assert "--no-test" in options and "--compile" not in options
        assert name.startswith(args.split()[1] + "_") and name.endswith(f"_s{args.split('--seed ')[1].split()[0]}")
