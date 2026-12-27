"""V20, on five weeks of made-up traffic in steps of 30 minutes."""

import io
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from visu_predict import V20, STTrainConfig, STTransformer, benchmark, fit, load_st_benchmark
from visu_predict.cli import main
from visu_predict.hub import trained_model
from visu_predict.job_queue import run_queue
from visu_predict.v20 import Member

STEP, LAGS = pd.Timedelta("30min"), ["48", "336"]          # yesterday and last week


@pytest.fixture(scope="module")
def town(tmp_path_factory):
    """(folder with the run and the data, readings). The run is a V20 with history after one short epoch."""
    root, rng = tmp_path_factory.mktemp("town"), np.random.default_rng(0)
    times = pd.date_range("2024-01-01", periods=5 * 7 * 48, freq=STEP)
    clock = np.asarray(times.hour + times.minute / 60)
    speed = 50 + 8 * np.sin(2 * np.pi * clock / 24) - 6 * (np.asarray(times.dayofweek) < 5) * (np.abs(clock - 8) < 2)
    values = speed[:, None] + np.arange(4) * 3 + rng.normal(0, 1, (len(times), 4))
    values[rng.random(values.shape) < 0.02] = 0
    readings = pd.DataFrame(values.round(2), index=times, columns=["a1", "a2", "b1", "b2"])
    readings.to_csv(root / "TOWN.csv")
    np.save(root / "adj_TOWN.npy", (np.eye(4) + np.eye(4, k=1) * 0.8).astype(np.float32))
    train(root, "town", "--history-lags", *LAGS, "--save-predictions")
    return root, readings


def train(root, name, *extra):
    assert main(["train", "--model", "v20", "--dataset", "TOWN", "--data", str(root), "--out", str(root / "runs"), "--run-name", name,
                 "--device", "cpu", "--precision", "fp32", "--epochs", "1", "--max-train-batches", "2", *extra]) == 0


@pytest.fixture(scope="module")
def model(town):
    return V20.load(str(town[0] / "runs" / "town"))


def read_json(*path):
    with open(os.path.join(*map(str, path)), encoding="utf-8") as f:
        return json.load(f)


def same(a, b, tolerance=1e-3):
    assert list(a.columns) == list(b.columns) and (a.index == b.index).all()
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=tolerance)


# ---- training, joining, scoring --------------------------------------------------------------------------------------------

def test_one_command_trains_both_networks_and_makes_one_file(town, model):
    run = town[0] / "runs" / "town"
    v19, d2stgnn = model.members
    assert (type(v19.network).__name__, v19.lags, v19.weight) == ("STTransformer", (48, 336), 0.5)
    assert (type(d2stgnn.network).__name__, d2stgnn.lags, d2stgnn.weight) == ("D2STGNN", (), 0.5)
    assert all(m.correction.settings["history"] for m in model.members)
    assert model.sensors == ["a1", "a2", "b1", "b2"] and model.history_steps == 14 * 48 + 2
    results = read_json(run, "results.json")
    assert results["args"]["model"] == "v20" and results["test"]["all"]["count"] > 0 and len(results["val_per_step"]) == 12
    for part in ("v19", "d2stgnn"):                 # the single networks are never scored on the test split
        assert "test" not in read_json(run, part, "results.json")


def test_it_is_the_mean_of_the_two_corrected_networks(town, tmp_path):
    root = town[0]
    parts = [str(shutil.copytree(root / "runs" / "town" / part, tmp_path / part)) for part in ("v19", "d2stgnn")]
    assert main(["calibrate", *parts, "--data", str(root), "--device", "cpu", "--frozen", "--score", "test"]) == 0
    mean = np.mean([np.load(os.path.join(p, "test_predictions_corrected.npz"))["pred"].astype(np.float64) for p in parts], axis=0)
    whole = np.load(root / "runs" / "town" / "test_predictions.npz")["pred"].astype(np.float64)
    np.testing.assert_allclose(whole, mean, atol=0.1)           # the files hold 16-bit numbers


def test_evaluate_gives_back_the_recorded_errors(town, tmp_path):
    root, out = town[0], tmp_path / "scores.json"
    assert main(["evaluate", str(root / "runs" / "town"), "--data", str(root), "--device", "cpu", "--json", str(out)]) == 0
    recorded = read_json(root, "runs", "town", "results.json")["test"]
    assert read_json(out)["all"]["mae"] == pytest.approx(recorded["all"]["mae"], abs=1e-5)


def test_combine_makes_the_same_model_from_finished_runs(town, model, tmp_path, capsys):
    root, readings = town
    parts, file = [str(root / "runs" / "town" / part) for part in ("v19", "d2stgnn")], str(tmp_path / "pair.pt")
    assert main(["combine", *parts, "--data", str(root), "--out", file, "--device", "cpu"]) == 0
    assert "note:" not in capsys.readouterr().err
    same(V20.load(file).forecast(readings), model.forecast(readings), 1e-6)
    assert main(["combine", *parts, "--data", str(root), "--out", file, "--device", "cpu", "--weights", "3", "1"]) == 0
    assert [m.weight for m in V20.load(file).members] == [0.75, 0.25]


def test_without_history_there_is_no_correction(town, tmp_path):
    root, readings = town
    train(root, "hour", "--no-test")
    hour = V20.load(str(root / "runs" / "hour"))
    assert all(m.correction is None and not m.lags for m in hour.members) and hour.history_steps == 12
    assert "test" not in read_json(root, "runs", "hour", "results.json")
    assert hour.forecast(readings.iloc[-12:]).shape == (12, 4)
    with pytest.raises(SystemExit, match="choose with --split"):        # the test split may still be unseen
        main(["evaluate", str(root / "runs" / "hour" / "v20.pt"), "--data", str(root), "--device", "cpu"])


def test_one_network_without_roads_can_forecast_too(town, tmp_path):
    readings = town[1]
    readings.to_csv(tmp_path / "PLAIN.csv")                             # no adj_PLAIN next to it
    assert main(["train", "--dataset", "PLAIN", "--data", str(tmp_path), "--out", str(tmp_path / "runs"), "--run-name", "alone", "--device", "cpu",
                 "--precision", "fp32", "--epochs", "1", "--max-train-batches", "2"]) == 0
    file, out = str(tmp_path / "plain.pt"), str(tmp_path / "next.csv")
    assert main(["combine", str(tmp_path / "runs" / "alone"), "--data", str(tmp_path), "--out", file, "--device", "cpu"]) == 0
    assert main(["forecast", file, "--readings", str(tmp_path / "PLAIN.csv"), "--out", out, "--device", "cpu"]) == 0
    assert pd.read_csv(out, index_col=0).shape == (12, 4)


def test_a_network_trained_from_python_becomes_a_file_that_forecasts(town, tmp_path):
    """The last step of moving a model to another city (docs/architecture.md)."""
    root, readings = town
    data = load_st_benchmark(str(root), "TOWN", scaler="observed", batch_size=8)
    network = STTransformer(num_nodes=4, steps_per_day=48, num_temporal_layers=1, num_spatial_layers=1)
    fit(network, data, STTrainConfig(max_epochs=1, max_train_batches=2), run_dir=str(tmp_path / "run"), device="cpu")
    V20([Member("v19", network, data.scaler, "observed")], data.sensor_ids, data.steps_per_day).save(str(tmp_path / "city.pt"))
    batch = next(iter(data.test.at([data.test.starts[-1]])))
    with torch.no_grad():
        made = data.scaler.inverse_transform(network.eval()(batch["x"], batch["tod"], batch["dow"]))[0]
    table = V20.load(str(tmp_path / "city.pt")).forecast(readings, at=readings.index[-13])
    np.testing.assert_allclose(table.to_numpy(), made.numpy(), atol=1e-3)


def test_a_service_gets_a_forecast_from_untidy_readings(town, model):
    """The function on the front page: a silent sensor, a missing first row, an hour that comes twice."""
    readings = town[1].iloc[-model.history_steps - 40:]

    def next_hour(table):
        table = table.where(table > 0).resample("30min").mean().rename(columns=str)
        return model.forecast(table.reindex(columns=model.sensors))

    same(next_hour(readings), model.forecast(readings), 1e-6)
    untidy = pd.concat([readings.iloc[1:-20], readings.iloc[-24:-20], readings.iloc[-20:]]).drop(columns="b1")
    assert next_hour(untidy).shape == (12, 4) and np.isfinite(next_hour(untidy).to_numpy()).all()


def test_a_trained_model_is_found_by_its_name(town, model, tmp_path, monkeypatch, capsys):
    root, readings = town
    published, asked = V20.load(str(root / "runs" / "town")), []
    published.about["no_test"] = True               # like the files on Hugging Face, which were scored after the choice
    published.save(str(tmp_path / "published.pt"))

    def download(repo, file, revision):
        asked.append((repo, file, revision))
        return str(tmp_path / "published.pt")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.chdir(tmp_path)
    same(V20.from_pretrained("PEMS-BAY").forecast(readings), model.forecast(readings), 1e-6)
    (tmp_path / "METR-LA").mkdir()                  # a folder with data only does not hide the model
    assert main(["forecast", "metr-la", "--readings", str(root / "TOWN.csv"), "--out", "next.csv", "--device", "cpu"]) == 0
    same(pd.read_csv("next.csv", index_col=0, parse_dates=True), model.forecast(readings), 0.006)
    assert main(["evaluate", "METR-LA", "--data", str(root), "--dataset", "TOWN", "--device", "cpu"]) == 0
    assert "TOWN test | published.pt (V20)" in capsys.readouterr().out
    assert asked == [("almointellect/visu-predict", f"{name}/v20.pt", "v20") for name in ("PEMS-BAY", "METR-LA", "METR-LA")]
    shutil.copytree(root / "runs" / "town", tmp_path / "METR-LA", dirs_exist_ok=True)       # a run of that name on this computer goes first
    assert trained_model("METR-LA") == "METR-LA" and len(asked) == 3
    with pytest.raises(ValueError, match="no trained model for 'TOWN', only for METR-LA and PEMS-BAY"):
        V20.from_pretrained("TOWN")


def test_a_new_run_in_the_same_folder_starts_from_nothing(town, monkeypatch):
    root = town[0]
    run = shutil.copytree(root / "runs" / "town", root / "runs" / "used")
    asked = []

    def interrupted(a):                                 # the new training of V19 stops at once
        asked.append((a.run_name, a.resume))
        raise KeyboardInterrupt

    monkeypatch.setattr("visu_predict.v20.run_train", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train(root, "used")
    left = {file for file in ("results.json", "last.pt", "correction.pt", "correction.json") if os.path.exists(run / "v19" / file)}
    assert not left and asked == [("v19", False)]
    with pytest.raises(KeyboardInterrupt):              # --resume does not take the unfinished one for finished
        train(root, "used", "--resume")
    assert asked[-1] == ("v19", True)


def test_resume_does_not_pass_off_another_training(town, monkeypatch):
    root = town[0]
    shutil.copytree(root / "runs" / "town", root / "runs" / "other")
    with pytest.raises(SystemExit, match="trained with another --history-lags"):
        train(root, "other", "--resume")
    with pytest.raises(SystemExit, match="trained with another --seed"):
        train(root, "other", "--history-lags", *LAGS, "--seed", "43", "--resume")
    asked = []
    monkeypatch.setattr("visu_predict.v20.run_train", lambda a: asked.append((a.model, a.epochs, a.resume)))
    train(root, "other", "--history-lags", *LAGS, "--resume", "--epochs", "3")         # the first run was a trial
    assert asked == [("st_transformer", 3, True), ("d2stgnn", 3, True)]


def test_resume_keeps_the_finished_parts(town, model, monkeypatch):
    root, readings = town
    again = shutil.copytree(root / "runs" / "town", root / "runs" / "again")
    os.remove(again / "v20.pt")
    monkeypatch.setattr("visu_predict.v20.run_train", lambda a: pytest.fail("trained again"))
    train(root, "again", "--history-lags", *LAGS, "--resume")
    same(V20.load(str(again)).forecast(readings), model.forecast(readings))


@pytest.mark.parametrize("option, reason", [(["--lr", "0.1"], "belongs to one of the two networks"),
                                            (["--heads", "2"], "belongs to one of the two networks"),
                                            (["--weather"], "V20 cannot use --weather")])
def test_options_for_one_network_only_are_refused(town, option, reason):
    with pytest.raises(SystemExit, match=reason):
        train(town[0], "refused", *option)
    assert not os.path.exists(town[0] / "runs" / "refused")


def test_what_the_second_network_cannot_do_shows_before_the_first_is_trained(town, tmp_path, monkeypatch):
    root = town[0]
    monkeypatch.setattr("visu_predict.v20.run_train", lambda a: pytest.fail("trained first"))
    with pytest.raises(SystemExit, match="pieces of 3 steps"):
        train(root, "never", "--out-steps", "8")
    with pytest.raises(SystemExit, match="less than a day"):
        train(root, "never", "--in-steps", "48", "--out-steps", "48", "--history-lags", "96", "336")
    shutil.copy(root / "TOWN.csv", tmp_path)
    with pytest.raises(SystemExit, match=r"adj_TOWN\.pkl"):
        train(tmp_path, "never")
    assert not os.path.exists(root / "runs" / "never") and not os.path.exists(tmp_path / "runs")


def test_runs_that_do_not_fit_together_are_refused(town, tmp_path):
    root, other = town[0], tmp_path / "other"
    part = str(root / "runs" / "town" / "v19")
    shutil.copytree(part, other)
    for option, value, reason in (("out_steps", 6, "differ in dataset or steps"), ("dataset", "ELSEWHERE", "differ in dataset or steps"),
                                  ("weather", True, "trained with --weather, which a V20 cannot use")):
        results = read_json(part, "results.json")
        results["args"][option] = value
        (other / "results.json").write_text(json.dumps(results))
        with pytest.raises(SystemExit, match=reason):
            main(["combine", part, str(other), "--data", str(root), "--device", "cpu"])
    with pytest.raises(SystemExit, match="is not a finished run"):
        main(["combine", part, str(tmp_path), "--data", str(root), "--device", "cpu"])
    with pytest.raises(ValueError, match="2 weights"):
        V20.from_runs([part, part], str(root), weights=[1.0])


def test_a_v20_made_from_another_one_leaves_it_as_it_was(town, model):
    readings = town[1]
    expected = model.forecast(readings)
    both = V20([*model.members, *model.members], model.sensors, model.steps_per_day, adj=model.adj)
    same(both.forecast(readings), expected)
    same(model.forecast(readings), expected, 0)


def test_the_queue_leaves_a_busy_v20_alone_and_resumes_a_stopped_one(town, tmp_path, monkeypatch):
    run = tmp_path / "runs" / "job"
    shutil.copytree(town[0] / "runs" / "town", run)
    os.remove(run / "results.json")                 # stopped before the end: only its two trainings have a last.pt
    os.utime(run / "train_log.txt", (0, 0))         # and only their logs are recent
    for part in ("v19", "d2stgnn"):
        os.utime(run / part / "train_log.txt")
    queue, commands = tmp_path / "queue.json", []
    queue.write_text(json.dumps([{"name": "job", "args": "--model v20 --dataset TOWN"}]))

    class Finished:
        returncode = 0

        def __init__(self, command, **_):
            commands.append(command)
            (run / "results.json").write_text("{}")

        def poll(self):
            return 0

    monkeypatch.setattr("visu_predict.job_queue.subprocess.Popen", Finished)
    for minutes, outcome in ((15, {}), (0, {"job": True})):
        assert run_queue(str(queue), str(town[0]), str(tmp_path / "runs"), common="", poll=0, stagger=0, busy_minutes=minutes) == outcome
    assert len(commands) == 1 and "--resume" in commands[0]


# ---- the file ----------------------------------------------------------------------------------------------------------------

def test_the_file_is_enough_and_opens_without_running_code(town, model, tmp_path, monkeypatch):
    readings = town[1]
    file = shutil.copy(town[0] / "runs" / "town" / "v20.pt", tmp_path / "elsewhere.pt")
    monkeypatch.chdir(tmp_path)
    assert torch.load(file, weights_only=True)["sensors"] == model.sensors
    same(V20.load(str(file)).forecast(readings), model.forecast(readings), 0)
    with pytest.raises(ValueError, match="is not a V20 model"):
        V20.load(str(town[0] / "runs" / "town" / "v19" / "best.pt"))


# ---- forecasts -----------------------------------------------------------------------------------------------------------------

def test_a_live_forecast_equals_the_one_in_the_test_split(town, model):
    root, readings = town
    forecasts, _ = model.predict(str(root), "test")
    starts = load_st_benchmark(str(root), "TOWN").splits["test"]
    for window in (0, 17, 48, 100, len(starts) - 1):
        now = readings.index[starts[window] + 11]
        live = model.forecast(readings.loc[:now])
        assert live.index[0] == now + STEP and len(live) == 12
        np.testing.assert_allclose(live.to_numpy(), forecasts[window].numpy(), atol=1e-3)


def test_a_rounded_forecast_prints_rounded(town, model):
    table = model.forecast(town[1]).round(1)
    assert all(str(float(speed)) == f"{speed:.1f}" for speed in table.to_numpy().ravel())      # 62.6, not 62.599998


def test_only_the_readings_up_to_the_forecast_time_are_used(town, model):
    readings, now = town[1], pd.Timestamp("2024-02-01 08:00")
    changed = readings.copy()
    changed.loc[now + STEP:] = 5.0
    first = now - (model.history_steps - 1) * STEP
    changed.loc[:first - STEP] = 5.0                            # nor older ones than it says
    expected = model.forecast(readings.loc[:now])
    same(model.forecast(changed, at=now), expected, 0)
    same(model.forecast(readings.loc[first:now]), expected, 0)
    changed.loc[now, "a1"] = 20.0
    assert abs(model.forecast(changed, at="2024-02-01 08:00") - expected).to_numpy().max() > 0.01


def test_time_zones_and_rows_that_are_not_used(town, model):
    readings, now = town[1], pd.Timestamp("2024-02-01 08:00")
    expected = model.forecast(readings, at=now)
    zoned = readings.tz_localize("Africa/Maputo")
    same(model.forecast(zoned, at=pd.Timestamp("2024-02-01 06:00", tz="UTC")), expected, 0)     # the same moment
    with pytest.raises(ValueError, match="has a time zone, the readings have none"):
        model.forecast(readings, at="2024-02-01 06:00Z")
    twice = pd.concat([readings.iloc[:1], readings, readings.iloc[-1:]])                        # before and after the rows it needs
    same(model.forecast(twice, at=now), expected, 0)
    late = readings.copy()
    late.index = late.index + pd.Timedelta("20min")     # the reading of 08:00 arrives at 08:20
    changed = late.copy()
    changed.loc[now:] = 5.0
    same(model.forecast(changed, at=now), model.forecast(late, at=now), 0)


def test_the_data_file_may_name_its_time_zone(town, tmp_path):
    root, readings = town
    readings.tz_localize("Africa/Maputo").to_csv(tmp_path / "TOWN.csv")
    shutil.copy(root / "adj_TOWN.npy", tmp_path)
    parts = [str(shutil.copytree(root / "runs" / "town" / part, tmp_path / part)) for part in ("v19", "d2stgnn")]
    assert main(["calibrate", *parts, "--history", "on", "--data", str(tmp_path), "--device", "cpu"]) == 0
    pair = V20.from_runs(parts, str(tmp_path))
    forecasts, _ = pair.predict(str(tmp_path), "test")
    np.testing.assert_allclose(pair.forecast(readings.iloc[:-12]).to_numpy(), forecasts[-1].numpy(), atol=1e-3)


@pytest.mark.parametrize("at", [None, "2024-02-01 08:00"])
def test_an_empty_table_is_refused(town, model, at):
    with pytest.raises(ValueError, match="is empty"):
        model.forecast(town[1].iloc[:0], at=at)


def test_a_missing_reading_may_be_zero_nan_or_no_row(town, model):
    readings = town[1].copy()
    gap = readings.index[-6:-3]
    readings.loc[gap] = 0.0
    expected = model.forecast(readings)
    same(model.forecast(readings.replace(0.0, np.nan)), expected, 0)
    same(model.forecast(readings.drop(gap)), expected, 0)


def test_the_order_of_rows_and_columns_does_not_matter(town, model):
    readings = town[1]
    mixed = readings[["b2", "a1", "b1", "a2"]].assign(new=1.0).sample(frac=1, random_state=0)
    mixed.index = mixed.index + pd.Timedelta("4min")            # clocks of real feeds are not on the grid
    same(model.forecast(mixed), model.forecast(readings), 0)
    same(model.forecast(readings.tz_localize("Africa/Maputo")), model.forecast(readings), 0)


def test_unusable_readings_are_explained(town, model):
    readings = town[1]
    with pytest.raises(ValueError, match="needs the readings from 2024-01-21 23:00:00 on"):
        model.forecast(readings.iloc[-600:])
    with pytest.raises(ValueError, match="needs the readings"):
        model.forecast(readings, at="2024-03-01")
    with pytest.raises(ValueError, match="have no column, for example 'b1'"):
        model.forecast(readings.drop(columns="b1"))
    with pytest.raises(ValueError, match="two rows for the step"):
        model.forecast(pd.concat([readings, readings.iloc[-1:]]))


def test_forecast_command(town, model, tmp_path, capsys):
    root, readings = town
    run, out = str(root / "runs" / "town"), tmp_path / "new" / "next.csv"           # the folder is made
    command = ["forecast", run, "--readings", str(root / "TOWN.csv"), "--device", "cpu"]
    assert main(command) == 0
    printed = pd.read_csv(io.StringIO(capsys.readouterr().out), index_col=0, parse_dates=True)
    same(printed, model.forecast(readings), 0.006)
    assert main([*command, "--at", "2024-01-31 17:30", "--out", str(out)]) == 0
    written = pd.read_csv(out, index_col=0, parse_dates=True)
    assert written.index.name == "timestamp" and written.index[0] == pd.Timestamp("2024-01-31 18:00")
    with pytest.raises(SystemExit, match="needs the readings"):
        main([*command, "--at", "2024-01-05"])
    with pytest.raises(SystemExit, match="is not a V20 model"):
        main(["forecast", str(tmp_path), "--readings", str(root / "TOWN.csv"), "--device", "cpu"])


def test_v19_schedules_are_those_of_the_published_runs():
    from visu_predict.v20 import V19_SCHEDULE

    path = os.path.join(os.path.dirname(__file__), "..", "configs", "v19_runs.json")
    for run in read_json(path):
        words = run["args"].split()
        milestones, epochs = V19_SCHEDULE[words[words.index("--dataset") + 1]]
        at = words.index("--milestones")
        assert [int(w) for w in words[at + 1:at + 3]] == milestones and int(words[words.index("--epochs") + 1]) == epochs
    assert benchmark.RECIPES.keys() == V19_SCHEDULE.keys()
