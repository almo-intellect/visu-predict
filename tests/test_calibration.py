"""The correction after training, on synthetic data: five weeks in 30-minute steps, one hour of which is missing."""

import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import SMALL_MODEL

from visu_predict import Correction, calibration, fit_correction, load_st_benchmark
from visu_predict.analysis import score
from visu_predict.calibration import _History, _training_statistics, fitting_windows
from visu_predict.cli import main
from visu_predict.metrics import bias_profile

DAY, STEP = pd.Timedelta("1D"), pd.Timedelta("30min")
GAP = pd.Timestamp("2024-01-19 02:00")      # a Friday in the training period


@pytest.fixture(scope="module")
def weeks(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("weeks"), np.random.default_rng(0)
    times = pd.date_range("2024-01-01", periods=5 * 7 * 48, freq=STEP)
    clock, weekday = times.hour + times.minute / 60, times.dayofweek
    speed = 50 + 8 * np.sin(2 * np.pi * clock / 24) - 6 * (weekday < 5) * (np.abs(clock - 8) < 2) + 0.2 * weekday
    readings = np.asarray(speed)[:, None] + np.arange(5) * 3 + rng.normal(0, 1, (len(times), 5))
    readings[rng.random(readings.shape) < 0.03] = 0
    readings[600:640, 1] = 0                                    # an outage longer than a window
    frame = pd.DataFrame(readings, index=times, columns=[f"s{i}" for i in range(5)])
    frame.drop(frame.index[(times >= GAP) & (times < GAP + 2 * STEP)]).to_csv(root / "WEEKS.csv")
    return str(root)


@pytest.fixture(scope="module")
def data(weeks):
    return load_st_benchmark(weeks, "WEEKS")


def _labels(data, starts):
    return data.val.t["y"][torch.as_tensor(starts)[:, None] + torch.arange(12, 24)]


def _forecasts(data, starts, offset=0.0, seed=1):
    """Good forecasts apart from ``offset``: the readings (50 where missing) with a little noise."""
    y = _labels(data, starts)
    noise = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed))
    return torch.where(y > 0, y, 50.0) + 0.5 * noise + offset


def _with_readings(data, rows, values=99.0):
    """The same data with other readings in ``rows``."""
    other = copy.copy(data)
    other.val = copy.copy(data.val)
    other.val.t = {**data.val.t, "y": data.val.t["y"].clone()}
    other.val.t["y"][rows] = values
    return other


def _same(a, b):
    return (a.settings == b.settings and a.tensors.keys() == b.tensors.keys()
            and all(torch.equal(a.tensors[k], b.tensors[k]) for k in a.tensors)
            and all(torch.equal(p, q) for p, q in zip(a.networks.parameters(), b.networks.parameters(), strict=True)))


# =============================================================================
# Fitting and applying
# =============================================================================

@pytest.mark.parametrize("history", [False, True])
def test_starts_as_no_change(data, history):
    starts = fitting_windows(data)
    correction = fit_correction(data, starts, _forecasts(data, starts), history=history, passes=0)
    forecasts = _forecasts(data, data.val.starts, offset=-3)
    assert torch.equal(correction.apply(data, data.val.starts, forecasts), forecasts)
    assert correction.settings["rows"] == int((_labels(data, starts) > 0).any(1).sum())     # all, there are few
    weights = sum(p.numel() for p in correction.networks[0].parameters())
    assert (len(correction.tensors["mean"]), weights) == ((130, 23_052) if history else (26, 13_068))


@pytest.mark.parametrize("history", [False, True])
def test_removes_a_planted_offset(data, history):
    starts, val = fitting_windows(data), data.val.starts
    # 60 % of the readings of one sensor are missing: without the mask it would be pulled towards 0
    rows = torch.rand(len(data.timestamps), generator=torch.Generator().manual_seed(0)) < 0.6
    sparse = _with_readings(data, (rows, 3), 0.0)
    correction = fit_correction(sparse, starts, _forecasts(sparse, starts, offset=-3), history=history, passes=40)
    before, labels = _forecasts(sparse, val, offset=-3, seed=2), _labels(sparse, val)
    after = correction.apply(sparse, val, before)
    assert score(before.numpy(), labels.numpy())["all"]["mae"] > 2.9
    assert score(after.numpy(), labels.numpy())["all"]["mae"] < 0.5                 # the noise alone gives 0.4
    assert score(after[..., 3:4].numpy(), labels[..., 3:4].numpy())["all"]["mae"] < 0.5
    assert bias_profile(before, labels)["share_above"] > 99
    assert 45 < bias_profile(after, labels)["share_above"] < 55


def test_is_the_average_of_its_networks(data):
    starts, val = fitting_windows(data), data.val.starts
    fitted, forecasts = _forecasts(data, starts, offset=2), _forecasts(data, val, offset=2)
    after = [fit_correction(data, starts, fitted, passes=2, seeds=seeds).apply(data, val, forecasts)
             for seeds in ((0,), (1,), (2,), (0, 1, 2))]
    assert torch.allclose(after[3], torch.stack(after[:3]).mean(0), atol=1e-4)
    assert not torch.allclose(after[0], after[1], atol=1e-2)


def test_the_change_stays_small_for_unusual_inputs(data):
    starts = fitting_windows(data)
    correction = fit_correction(data, starts, _forecasts(data, starts, offset=2), passes=5)
    forecasts = _forecasts(data, data.val.starts)
    absurd = torch.where(torch.arange(5) == 2, 1e5, forecasts)
    assert (correction.apply(data, data.val.starts, absurd) - absurd).abs().max() < 50


def test_pairs_without_a_label_have_no_influence(data):
    starts = fitting_windows(data)
    forecasts = _forecasts(data, starts)
    empty = (_labels(data, starts) == 0).all(1)
    assert empty.any()
    garbage = torch.where(empty[:, None], 1e4, forecasts)
    a, b = (fit_correction(data, starts, p, history=True, rows=3000, passes=2) for p in (forecasts, garbage))
    assert _same(a, b) and a.settings["rows"] == 3000
    with pytest.raises(ValueError, match="no valid label"):
        fit_correction(_with_readings(data, slice(None), 0.0), starts, forecasts)


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("period", ["train", "holdout"])
def test_validation_readings_have_no_influence_on_the_fit(weeks, history, period):
    data = load_st_benchmark(weeks, "WEEKS", holdout_days=5 if period == "holdout" else 0)
    starts = fitting_windows(data, period)
    first = int(data.splits["val"][0])
    assert starts[-1] + 23 == first - 1                         # right up to the validation windows, but not into them
    forecasts = _forecasts(data, starts)
    changed = _with_readings(data, slice(first, None))
    a, b = (fit_correction(d, starts, forecasts, history=history, passes=2) for d in (data, changed))
    assert _same(a, b)
    with pytest.raises(ValueError, match="share readings with the validation windows"):
        fit_correction(data, [*starts, starts[-1] + 1], _forecasts(data, [*starts, starts[-1] + 1]))


def test_save_and_load_give_the_same_result(data, tmp_path):
    starts = fitting_windows(data)
    correction = fit_correction(data, starts, _forecasts(data, starts, offset=2), history=True, passes=2)
    correction.save(str(tmp_path / "correction.pt"))
    loaded = Correction.load(str(tmp_path / "correction.pt"))
    assert _same(correction, loaded)
    forecasts = _forecasts(data, data.val.starts, offset=2)
    after = correction.apply(data, data.val.starts, forecasts)
    assert torch.equal(loaded.apply(data, data.val.starts, forecasts), after)
    assert not torch.allclose(after, forecasts, atol=0.1)


def test_wrong_shapes_and_other_networks_are_refused(data, syn):
    starts = fitting_windows(data, count=100)
    assert len(starts) == 100 and (np.diff(starts) > 0).all()
    forecasts = _forecasts(data, starts)
    with pytest.raises(ValueError, match=r"shape \(99, 12, 5\), expected \(100, 12, 5\)"):
        fit_correction(data, starts, forecasts[1:])
    other = load_st_benchmark(syn[0], "SYN")
    with pytest.raises(ValueError, match="for 5 sensors, not 6"):
        fit_correction(data, starts, forecasts, passes=0).apply(other, [0], torch.zeros(1, 12, 6))


def test_a_sensor_without_training_readings_stays_finite(data):
    silent = _with_readings(data, (slice(0, int(data.splits["val"][0])), 2), 0.0)
    starts = fitting_windows(silent)
    correction = fit_correction(silent, starts, _forecasts(silent, starts), history=True, passes=2)
    assert correction.apply(silent, silent.val.starts, _forecasts(silent, silent.val.starts)).isfinite().all()


# =============================================================================
# Inputs
# =============================================================================

def _slow_inputs(data, start, sensor, forecast, train_end):
    """The inputs of one window and sensor, written from the definition with clock times instead of row numbers."""
    everything, times = data.val.t["y"].numpy().astype(float), data.timestamps
    y, train = everything[:, sensor], everything[:train_end]
    reading = dict(zip(times, y, strict=True))                  # a missing row counts like a missing reading

    def mean_of(values):
        return np.mean([v for v in values if v > 0]) if any(values) else 0.0

    def around(time, reach):
        found = [reading.get(time + k * STEP, 0) for k in range(-reach, reach + 1)]
        return mean_of(found) if time >= times[0] else 0.0

    def two_weeks(time):
        days = [time - k * DAY for k in range(1, 15)]
        return mean_of([around(d, 1) for d in days if (d.dayofweek >= 5) == (time.dayofweek >= 5)])

    def training_average(time):
        days = [time + k * 7 * DAY for k in range(-5, 6) if k]
        return mean_of([around(d, 1) for d in days if times[0] <= d < times[train_end - 1]])

    both = (train[12:] > 0) & (train[:-12] > 0)
    c = np.abs(train[12:] - train[:-12])[both].mean()
    valid = y[:train_end][y[:train_end] > 0]
    free, median = np.percentile(valid, 85), np.median(valid)
    x = y[start:start + 12]
    last = x[x > 0][-1] if any(x) else forecast[0]
    inputs = [*(forecast - last) / c, *(np.where(x > 0, x, last)[:11] - last) / c,
              (last - free) / 10, (forecast[11] - free) / 10, (last - median) / 10]
    for source in (lambda t: around(t - DAY, 3), lambda t: around(t - 7 * DAY, 3), two_weeks, training_average):
        now, *then = [source(t) for t in times[start + 11:start + 24]]
        inputs += [(s - f) / c if s > 0 else 0 for s, f in zip(then, forecast, strict=True)]
        inputs += [(s - now - f + last) / c if s > 0 and now > 0 else 0 for s, f in zip(then, forecast, strict=True)]
        inputs += [then[0] > 0, then[11] > 0]
    return np.array(inputs, dtype=float)


def test_inputs_match_their_definition(data):
    val, after_gap = data.splits["val"], int(data.timestamps.get_loc(GAP + DAY)) - 15
    starts = np.array([0, 5, 40, 340, 610, 700, after_gap, after_gap + 20, val[0] - 24, val[0], val[60]])
    assert data.timestamps[after_gap + 12] - DAY != data.timestamps[after_gap + 12 - 48]    # a lag in rows is off here
    forecasts = _forecasts(data, starts, offset=1)
    fitted = fitting_windows(data)
    correction = fit_correction(data, fitted, _forecasts(data, fitted), history=True, passes=0)
    inputs = correction._inputs(data, _History(data), torch.as_tensor(starts), forecasts).numpy()
    for i, start in enumerate(starts):
        for sensor in (0, 1):
            slow = _slow_inputs(data, start, sensor, forecasts[i, :, sensor].numpy().astype(float), int(val[0]))
            assert np.allclose(inputs[i, sensor], slow, atol=1e-4), (start, sensor)
    plain = fit_correction(data, fitted, _forecasts(data, fitted), passes=0)
    assert np.array_equal(plain._inputs(data, None, torch.as_tensor(starts), forecasts), inputs[..., :26])


def test_history_reads_neither_the_future_nor_the_day_of_the_target(data):
    def sources(data, start):
        history = _History(data)
        end = history.row(data.timestamps[int(data.splits["val"][0]) - 1])
        times = history.rows[start + 11:start + 24][None]
        return torch.stack(list(history.sources(times, history.training_average(end), end)))[:, 0]

    start = int(data.timestamps.get_loc(pd.Timestamp("2024-01-17 04:00")))      # all 24 rows lie on one day
    before = sources(data, start)
    assert (before > 0).all()
    day = data.timestamps.normalize() == data.timestamps[start].normalize()
    assert day[start:start + 24].all()
    assert torch.allclose(sources(_with_readings(data, torch.tensor(day)), start), before, atol=1e-3)
    future = sources(_with_readings(data, slice(start + 12, None)), start)
    assert torch.equal(future[:3], before[:3])
    assert not torch.allclose(future[3], before[3], atol=1)     # the training average covers the whole period

    # after the training period nothing in the future changes the result, not even that average
    fitted, start = fitting_windows(data), int(data.splits["val"][30])
    correction = fit_correction(data, fitted, _forecasts(data, fitted, offset=-2), history=True, passes=5)
    forecast = _forecasts(data, [start])
    changed = _with_readings(data, slice(start + 12, None))
    assert torch.equal(correction.apply(changed, [start], forecast), correction.apply(data, [start], forecast))


def test_fitting_windows_keep_their_distance(weeks):
    data = load_st_benchmark(weeks, "WEEKS", holdout_days=5)
    for period, follows in (("train", "holdout"), ("holdout", "val")):
        every = fitting_windows(data, period, count=0)
        assert np.array_equal(every, data.splits[period][:-23])
        assert every[-1] + 23 < data.splits[follows][0]         # window s covers the rows s to s + 23
        some = fitting_windows(data, period, count=100)
        assert len(set(some) & set(every)) == 100 and np.array_equal(some, fitting_windows(data, period, count=100))


def test_scale_on_the_real_datasets(real_data_dir):
    for name, scale in (("METR-LA", 5.01), ("PEMS-BAY", 3.05)):
        if os.path.exists(os.path.join(real_data_dir, f"{name}.csv")):
            settings, _ = _training_statistics(load_st_benchmark(real_data_dir, name), None)
            assert settings["scale"] == pytest.approx(scale, abs=0.01)


# =============================================================================
# Command
# =============================================================================

def _train(root, out, name, *extra):
    assert main(["train", "--dataset", "SYN", "--data", root, "--out", str(out), "--device", "cpu", "--run-name", name,
                 "--batch-size", "8", "--epochs", "1", "--max-train-batches", "3", "--no-test", "--save-predictions",
                 *SMALL_MODEL, *extra]) == 0
    return os.path.join(out, name)


def _calibrate(root, *args):
    assert main(["calibrate", *args, "--data", root, "--device", "cpu"]) == 0


def _read(run, name="correction.json"):
    with open(os.path.join(run, name)) as f:
        return json.load(f)


def _arrays(run, name):
    with np.load(os.path.join(run, name)) as f:
        return f["pred"], f["label"]


class _Sealed:
    def __getattr__(self, name):
        raise AssertionError("the test split was read")

    def __iter__(self):
        raise AssertionError("the test split was read")


def _seal_the_test_split(monkeypatch):
    load_data = calibration.load_data

    def sealed(ns):
        data = load_data(ns)
        data.test = _Sealed()
        return data

    monkeypatch.setattr(calibration, "load_data", sealed)


@pytest.mark.slow
def test_calibrate_writes_the_correction_without_reading_the_test_split(syn, tmp_path, monkeypatch, capsys):
    root, _ = syn
    run = _train(root, tmp_path, "syn_s42")
    _seal_the_test_split(monkeypatch)
    capsys.readouterr()
    _calibrate(root, run, "--save-predictions", "--passes", "20", "--fit-windows", "1000")
    assert "val MAE" in capsys.readouterr().out
    report, recorded = _read(run), _read(run, "results.json")
    assert set(report) == {"before", "val", "bias", "settings", "environment"}
    assert report["before"]["val"]["all"]["mae"] == pytest.approx(recorded["val"]["all"]["mae"], abs=1e-5)
    assert report["val"]["all"]["mae"] < 0.8 * report["before"]["val"]["all"]["mae"]    # the model is hardly trained
    settings = report["settings"]
    assert (settings["history"], settings["fit_on"], settings["fit_from"]) == (False, "train", None)
    assert (settings["fit_windows"], settings["rows"], settings["passes"]) == (1000, 6000, 20)

    # correction.pt is enough to repeat it later (the predictions are stored with 16 bits)
    data = load_st_benchmark(root, "SYN")
    (before, labels), (after, same_labels) = (_arrays(run, f"val_predictions{x}.npz") for x in ("", "_corrected"))
    repeated = Correction.load(os.path.join(run, "correction.pt")).apply(data, data.val.starts, before)
    assert np.allclose(repeated, after, atol=0.2) and np.array_equal(labels, same_labels)
    for part, windows in (("fit", 1000), ("val", len(labels))):
        bias = report["bias"][part]
        assert bias["windows"] == windows
        assert abs(bias["after"]["share_above"] - 50) < abs(bias["before"]["share_above"] - 50)

    # predictions of a replaced correction do not stay behind
    _calibrate(root, run, "--passes", "1")
    assert not os.path.exists(os.path.join(run, "val_predictions_corrected.npz"))
    assert not os.path.exists(os.path.join(run, "test_predictions_corrected.npz"))
    with pytest.raises(AssertionError, match="the test split was read"):
        _calibrate(root, run, "--passes", "1", "--score", "test")
    monkeypatch.undo()
    _calibrate(root, run, "--passes", "1", "--score", "test")
    report = _read(run)
    stored, labels = _arrays(run, "test_predictions_corrected.npz")
    assert score(stored, labels)["all"]["mae"] == pytest.approx(report["test"]["all"]["mae"], abs=0.01)
    assert set(report["before"]) == {"val", "test"} and len(stored) == data.test.num_samples


@pytest.mark.slow
def test_a_frozen_correction_is_scored_as_it_is(syn, tmp_path, monkeypatch):
    root, _ = syn
    run = _train(root, tmp_path, "syn_s42")
    with pytest.raises(SystemExit, match="has no correction to score"):
        _calibrate(root, run, "--frozen")
    _calibrate(root, run, "--save-predictions", "--history", "on", "--passes", "3", "--fit-windows", "300")
    fitted, weights = _read(run), (tmp_path / "syn_s42" / "correction.pt").read_bytes()
    assert "test" not in fitted

    # the options of the fit have no effect: another fit would give other weights, settings and errors
    _calibrate(root, run, "--frozen", "--score", "test", "--history", "off", "--passes", "9")
    report = _read(run)
    assert (tmp_path / "syn_s42" / "correction.pt").read_bytes() == weights
    assert all(report[key] == fitted[key] for key in ("settings", "environment"))
    assert report["bias"]["fit"] == fitted["bias"]["fit"]
    assert report["val"]["all"]["mae"] == pytest.approx(fitted["val"]["all"]["mae"], abs=1e-5)
    data = load_st_benchmark(root, "SYN")
    for split in ("val", "test"):                       # the predictions of the same correction stay
        stored, labels = _arrays(run, f"{split}_predictions_corrected.npz")
        assert np.array_equal(labels, _labels(data, getattr(data, split).starts).numpy().astype(np.float16))
        assert score(stored, labels)["all"]["mae"] == pytest.approx(report[split]["all"]["mae"], abs=0.01)

    # another model behind the same correction: stop before the test split is read
    checkpoint = torch.load(tmp_path / "syn_s42" / "best.pt", weights_only=False)
    checkpoint["model"]["output_proj.bias"] += 0.1
    torch.save(checkpoint, tmp_path / "syn_s42" / "best.pt")
    _seal_the_test_split(monkeypatch)
    with pytest.raises(SystemExit, match="the stored correction gives a validation MAE of"):
        _calibrate(root, run, "--frozen", "--score", "test")
    assert _read(run) == report


@pytest.mark.slow
def test_calibrate_on_held_out_days_and_from_another_run(syn, tmp_path):
    root, _ = syn
    plain = _train(root, tmp_path, "plain")
    short = _train(root, tmp_path, "short", "--seed", "1", "--holdout-days", "2", "--history-lags", "288",
                   "--scaler", "observed", "--day-branch")
    _calibrate(root, short, "--fit-on", "holdout")
    report, recorded = _read(short), _read(short, "results.json")               # all options of the run are restored
    assert report["before"]["val"]["all"]["mae"] == pytest.approx(recorded["val"]["all"]["mae"], abs=1e-5)
    settings = report["settings"]
    assert settings["history"] and settings["fit_windows"] == 2 * 288 - 23      # auto: it was trained with lags
    data = load_st_benchmark(root, "SYN", history_lags=(288,), holdout_days=2)
    assert settings["average_end"] == str(data.timestamps[data.splits["holdout"][0] - 1])   # what it was trained on
    with pytest.raises(SystemExit, match="needs a run trained with --holdout-days"):
        _calibrate(root, plain, "--fit-on", "holdout")

    _calibrate(root, plain, "--fit-on", "holdout", "--fit-from", short)
    a, b = (Correction.load(os.path.join(run, "correction.pt")) for run in (plain, short))
    assert a.settings["fit_from"] == "short" and b.settings["fit_from"] is None
    a.settings["fit_from"] = None
    assert _same(a, b)
    assert _read(plain)["before"]["val"] != _read(short)["before"]["val"]
    with pytest.raises(SystemExit, match="is not a finished run"):
        _calibrate(root, str(tmp_path))


@pytest.mark.slow
def test_aggregate_and_ensemble_of_corrected_runs(syn, tmp_path, capsys):
    root, _ = syn
    runs = [_train(root, tmp_path, f"syn_s{seed}", "--seed", str(seed)) for seed in (1, 2)]
    out, file = str(tmp_path), str(tmp_path / "out.json")
    assert main(["aggregate", out, "--split", "val", "--corrected"]) == 1       # nothing is corrected yet
    with pytest.raises(FileNotFoundError, match="syn_s1 --save-predictions`"):
        main(["ensemble", *runs, "--split", "val", "--corrected"])
    _calibrate(root, *runs, "--save-predictions", "--history", "on")
    with pytest.raises(FileNotFoundError, match="syn_s1 --frozen --score test`"):   # do not fit it again for the test
        main(["ensemble", *runs, "--corrected"])
    errors = [_read(run)["val"]["all"]["mae"] for run in runs]
    raw = [_read(run, "results.json")["val"]["all"]["mae"] for run in runs]

    capsys.readouterr()
    for options, title, values in (([], "\nValidation MAE", raw),
                                   (["--corrected"], "\nCorrected validation MAE", errors)):
        assert main(["aggregate", out, "--split", "val", "--json", file, *options]) == 0
        groups = _read(tmp_path, "out.json")
        assert title in capsys.readouterr().out and len(groups) == 1
        assert groups[0]["metrics"]["all"]["mae"]["values"] == pytest.approx(values, abs=1e-4)
        assert main(["ensemble", *runs, "--split", "val", "--json", file, *options]) == 0
        result = _read(tmp_path, "out.json")
        assert result["storage_deviation"] < 0.01 and ("correction.json" in capsys.readouterr().out) == bool(options)
        assert result["mean_of_members"]["all"]["mae"] == pytest.approx(np.mean(values), abs=0.01)
    assert main(["aggregate", out, "--corrected"]) == 1                         # there are no test metrics

    # another way of fitting is another configuration
    _calibrate(root, runs[0])
    assert main(["aggregate", out, "--split", "val", "--corrected", "--json", file]) == 0
    assert [len(g["runs"]) for g in _read(tmp_path, "out.json")] == [1, 1]
