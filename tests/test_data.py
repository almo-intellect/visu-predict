import os
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from visu_predict.data import (
    dcrnn_window_splits,
    load_adjacency,
    load_st_benchmark,
    load_weather_features,
)


@pytest.mark.parametrize(("timesteps", "sizes"), [
    (52116, (36465, 5209, 10419)),     # PEMS-BAY
    (34272, (23974, 3425, 6850)),      # METR-LA
])
def test_splits_match_the_literature(timesteps, sizes):
    sp = dcrnn_window_splits(timesteps, 12, 12)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == sizes


def test_batches_have_the_documented_shapes(syn):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=8)
    batch = next(iter(data.train))
    assert batch["x"].shape == (8, 12, 6, 1)
    assert batch["y"].shape == (8, 12, 6)
    assert batch["tod"].shape == (8, 12) and batch["dow"].shape == (8, 12)
    assert data.adj is not None and data.adj.shape == (6, 6)
    assert data.sensor_ids == [f"s{i}" for i in range(6)]


def test_targets_stay_raw_and_windows_align(syn):
    root, vals = syn
    data = load_st_benchmark(root, "SYN", batch_size=8)
    assert float((data.test.t["y"] == 0).sum()) > 0          # zeros kept (masked later)
    s = int(data.splits["test"][0])
    first = next(iter(data.test))
    assert np.allclose(first["y"][0].numpy(), vals[s + 12:s + 24], atol=1e-4)
    assert np.allclose(data.scaler.inverse_transform(first["x"][0, :, :, 0]).numpy(), vals[s:s + 12], atol=1e-3)
    ts0 = data.timestamps[s]
    assert int(first["tod"][0, 0]) == (ts0.hour * 60 + ts0.minute) // 5


def test_scaler_uses_training_period_only(syn):
    root, vals = syn
    data = load_st_benchmark(root, "SYN")
    fit_end = int(data.splits["train"][-1]) + 12
    assert np.isclose(data.scaler.mean, vals[:fit_end].astype(np.float32).mean(), atol=1e-3)


def test_an_empty_cell_is_a_missing_reading_like_zero(syn, tmp_path):
    frame = pd.read_csv(os.path.join(syn[0], "SYN.csv"), index_col=0)
    frame.where(frame != 0).to_csv(tmp_path / "GAPS.csv")
    zeros, gaps = load_st_benchmark(syn[0], "SYN"), load_st_benchmark(str(tmp_path), "GAPS")
    assert (frame == 0).any(axis=None) and gaps.scaler.state_dict() == zeros.scaler.state_dict()
    assert all(torch.equal(gaps.train.t[name], zeros.train.t[name]) for name in ("x", "y"))


def test_observed_scaler_leaves_the_missing_readings_out(syn):
    root, vals = syn
    default = load_st_benchmark(root, "SYN")
    readings = vals[:int(default.splits["train"][-1]) + 12]
    for name, used in (("all", readings), ("observed", readings[readings != 0])):
        data = load_st_benchmark(root, "SYN", scaler=name)
        assert data.info["scaler_readings"] == name
        assert np.isclose(data.scaler.mean, used.mean(), atol=1e-3)
        assert np.isclose(data.scaler.std, used.std(), atol=1e-3)
        assert (data.scaler.state_dict() == default.scaler.state_dict()) == (name == "all")
        # zeros stay in the inputs and in the targets
        assert int((data.val.t["y"] == 0).sum()) == int((vals == 0).sum())
        assert np.allclose(data.scaler.inverse_transform(data.val.t["x"][..., 0]).numpy(), vals, atol=1e-3)
    with pytest.raises(ValueError, match="scaler must be"):
        load_st_benchmark(root, "SYN", scaler="nonzero")


@pytest.mark.parametrize("lags", [(), (288,)])
def test_holdout_days_share_no_reading_with_the_training_windows(syn, lags):
    root, _ = syn
    base = load_st_benchmark(root, "SYN", batch_size=8, history_lags=lags)
    data = load_st_benchmark(root, "SYN", batch_size=8, history_lags=lags, holdout_days=2)
    windows, train, holdout = base.splits["train"], data.train.starts.numpy(), data.holdout.starts.numpy()
    assert np.array_equal(holdout, windows[-2 * 288:])
    assert np.array_equal(train, windows[:-2 * 288 - 23])
    assert train[-1] + 23 == holdout[0] - 1             # window s covers rows s to s + 23
    assert not data.holdout.shuffle and data.holdout.batch_size == data.val.batch_size == 64
    assert sum(len(b["y"]) for b in data.holdout) == data.info["holdout_windows"] == 2 * 288
    assert data.info["train_windows"] == len(train)
    # nothing else moves, and without the option there is no holdout
    for split in ("val", "test"):
        assert np.array_equal(data.splits[split], base.splits[split])
    assert data.scaler.state_dict() == base.scaler.state_dict()
    assert base.holdout is None and base.info["holdout_windows"] == 0


def test_holdout_must_leave_something_to_train_on(syn):
    root, _ = syn
    with pytest.raises(ValueError, match="holdout_days=5 leaves 0 of 1384 training windows"):
        load_st_benchmark(root, "SYN", holdout_days=5)
    with pytest.raises(ValueError, match=r"leaves 209 of 1384 training windows, fewer than one batch \(210\)"):
        load_st_benchmark(root, "SYN", holdout_days=4, batch_size=210)
    assert len(load_st_benchmark(root, "SYN", holdout_days=4, batch_size=209).train) == 1


def test_batcher_over_chosen_windows(syn):
    root, vals = syn
    data = load_st_benchmark(root, "SYN", batch_size=8, history_lags=(288,))
    starts = [900, 300, 500]
    chosen = data.train.at(starts, batch_size=2)
    batches = list(chosen)
    assert [len(b["y"]) for b in batches] == [2, 1]     # given order, ragged last batch kept
    x, y = (np.concatenate([b[k].numpy() for b in batches]) for k in ("x", "y"))
    x = data.scaler.inverse_transform(x)
    for i, s in enumerate(starts):
        assert np.allclose(x[i, :, :, 0], vals[s:s + 12], atol=1e-3)
        assert np.allclose(x[i, :, :, 1], vals[s + 12 - 288:s + 24 - 288], atol=1e-3)
        assert np.allclose(y[i], vals[s + 12:s + 24], atol=1e-4)
    assert chosen.t is data.train.t and data.train.at(starts).batch_size == 8
    assert data.train.shuffle and data.train.drop_last and data.train.num_samples > len(starts)     # left as it was
    # windows without a full lag history, or past the end, would read the wrong rows
    for bad in ([275, 900], [900, 1977]):
        with pytest.raises(ValueError, match="between 276 and 1976"):
            data.train.at(bad)


def test_history_lags_align_with_target_times(syn):
    root, vals = syn
    base = load_st_benchmark(root, "SYN", batch_size=8)
    hist = load_st_benchmark(root, "SYN", batch_size=8, history_lags=(288, 576))
    hb = next(iter(hist.test))
    s = int(hist.splits["test"][0])
    lag_day = hist.scaler.inverse_transform(hb["x"][0, :, :, 1]).numpy()
    lag_2d = hist.scaler.inverse_transform(hb["x"][0, :, :, 2]).numpy()
    assert hb["x"].shape[-1] == 3 and hist.input_dim == 3
    assert np.allclose(lag_day, vals[s + 12 - 288:s + 24 - 288], atol=1e-3)
    assert np.allclose(lag_2d, vals[s + 12 - 576:s + 24 - 576], atol=1e-3)
    # only early training windows are dropped; val/test are unchanged
    assert hist.test.num_samples == base.test.num_samples
    assert hist.val.num_samples == base.val.num_samples
    assert hist.train.num_samples == base.train.num_samples - (576 - 12)


def test_history_lags_must_not_leak(syn):
    root, _ = syn
    with pytest.raises(ValueError):
        next(iter(load_st_benchmark(root, "SYN", history_lags=(20,)).train))


def _change_readings(root, change):
    """Apply ``change(frame)`` to the synthetic dataset on disk and return its readings."""
    path = os.path.join(root, "SYN.csv")
    frame = pd.read_csv(path, index_col=0)
    change(frame)
    frame.to_csv(path)
    return frame.to_numpy()


def test_day_input_holds_the_24_hours_up_to_the_last_input(make_dataset):
    root, _ = make_dataset()

    def gaps(frame):
        frame.iloc[:20, 1] = 0.0                # a sensor that starts later
        frame.iloc[700:1100, 2] = 0.0           # nothing for more than a day

    vals = _change_readings(root, gaps)
    data = load_st_benchmark(root, "SYN", day_input=True)
    starts = [0, 7, 276, 277, 900, 1088, int(data.splits["test"][-1])]
    day = next(iter(data.train.at(starts)))["day"]
    assert day.shape == (len(starts), 288, 6, 4) and day.dtype == torch.float32

    expected = np.zeros(day.shape)              # one reading at a time
    for w, s in enumerate(starts):
        for i, row in enumerate(range(s + 12 - 288, s + 12)):
            t = data.timestamps[0] + row * pd.Timedelta("5min")
            expected[w, i, :, 1:3] = (t.hour * 60 + t.minute) / 1440, t.dayofweek / 7
            for n in range(6):
                valid = [v for v in vals[max(0, row - 500):max(0, row + 1), n] if v != 0]
                expected[w, i, n, 0] = data.scaler.transform(valid[-1]) if valid else 0.0
                expected[w, i, n, 3] = row < 0 or vals[row, n] == 0
    assert np.allclose(day.numpy(), expected, atol=1e-4)
    assert (day[0, :276, :, 3] == 1).all() and (day[0, :276, :, 0] == 0).all()      # before the series
    assert np.allclose(day[5, -12:, 2, 0], data.scaler.transform(vals[699, 2]), atol=1e-4)      # from before the gap


def test_day_input_never_holds_a_reading_of_the_forecast_period(make_dataset):
    root, _ = make_dataset()
    before = load_st_benchmark(root, "SYN", day_input=True)
    s = int(before.splits["test"][0])

    def other_future(frame):
        frame.iloc[s + 12:] = 99.0              # from the first target of window s on; the scaler never sees it

    _change_readings(root, other_future)
    after = load_st_benchmark(root, "SYN", day_input=True)

    def equal(key, starts, steps=slice(None)):
        a, b = (next(iter(data.val.at(starts)))[key][:, steps] for data in (before, after))
        return torch.equal(a, b)

    assert equal("day", [0, s - 288, s - 12, s]) and equal("x", [s]) and not equal("y", [s])
    # one window later the first changed reading is the last input, so this test can fail
    assert not equal("day", [s + 1]) and equal("day", [s + 1], slice(-1))


def test_day_input_costs_no_window_and_changes_nothing_else(syn):
    root, _ = syn
    base, data = (load_st_benchmark(root, "SYN", batch_size=8, day_input=on) for on in (False, True))
    for split in ("train", "val", "test"):
        assert np.array_equal(data.splits[split], base.splits[split])
        a, b = (next(iter(getattr(d, split))) for d in (base, data))
        assert "day" not in a and set(b) == {*a, "day"}
        assert all(torch.equal(a[key], b[key]) for key in a)
    assert data.splits["train"][0] == 0 and data.info == base.info


def test_missing_dataset_error_explains_how_to_get_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="visu-predict download"):
        load_st_benchmark(str(tmp_path), "METR-LA")


def test_adjacency_formats(tmp_path):
    adj = np.arange(9, dtype=np.float32).reshape(3, 3)
    np.save(tmp_path / "a.npy", adj)
    a, ids = load_adjacency(str(tmp_path / "a.npy"))
    assert np.array_equal(a, adj) and ids == ["0", "1", "2"]
    pd.to_pickle(adj, tmp_path / "b.pkl")
    a, _ = load_adjacency(str(tmp_path / "b.pkl"))
    assert np.array_equal(a, adj)
    pd.to_pickle([["x", "y", "z"], {"x": 0, "y": 1, "z": 2}, adj], tmp_path / "c.pkl")
    a, ids = load_adjacency(str(tmp_path / "c.pkl"))
    assert np.array_equal(a, adj) and ids == ["x", "y", "z"]


def _hourly_weather(start, periods, peak_hour):
    t = pd.date_range(start, periods=periods, freq="h")
    temp = 15 + 8 * np.cos(2 * np.pi * (t.hour - peak_hour) / 24)
    return pd.DataFrame({"datetime": t, "temperature": temp, "hourly_precipitation": 0.0,
                         "weather_condition": "Fair"})


def test_weather_is_converted_to_traffic_time(tmp_path):
    # a file stamped in UTC whose afternoon peak shows up at 22:00 UTC
    path = str(tmp_path / "weather_utc.csv")
    _hourly_weather("2024-01-01", 24 * 20, peak_hour=22).to_csv(path, index=False)
    ts = pd.date_range("2024-01-02", "2024-01-15", freq="5min")
    arr, names = load_weather_features(path, ts, fit_end=len(ts), traffic_tz="US/Pacific", weather_tz="UTC")
    temp = pd.Series(arr[:, names.index("temperature")], index=ts)
    assert int(temp.groupby(temp.index.hour).mean().idxmax()) == 14    # 22:00 UTC = 14:00 PST
    assert names[-1] == "weather_available" and arr[:, -1].min() == 1.0
    assert {"is_rain", "is_fog", "is_cloudy"} <= set(names)


def test_custom_dataset_weather_needs_no_timezone(make_dataset):
    root, _ = make_dataset()
    _hourly_weather("2024-01-01", 24 * 8, peak_hour=15).to_csv(
        os.path.join(root, "weather_SYN_era5_local.csv"), index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)      # no fallback / missing-file warnings
        data = load_st_benchmark(root, "SYN", use_weather=True)
    assert data.exo_dim == len(data.exo_names) and "temperature" in data.exo_names
    assert data.exo_dim > 0 and "exo" in next(iter(data.train))


def test_real_data_matches_the_protocol(real_data_dir):
    for name, nodes, test_windows in (("METR-LA", 207, 6850), ("PEMS-BAY", 325, 10419)):
        if not os.path.exists(os.path.join(real_data_dir, f"{name}.csv")):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # adjacency must load and match the CSV sensor order
            data = load_st_benchmark(real_data_dir, name)
        assert data.num_nodes == nodes and data.test.num_samples == test_windows
        assert data.adj is not None and data.adj.shape == (nodes, nodes)


def test_real_metr_la_scalers(real_data_dir):
    for readings, mean, std in (("all", 54.4055, 19.4949), ("observed", 58.5847, 12.8222)):
        scaler = load_st_benchmark(real_data_dir, "METR-LA", scaler=readings).scaler
        assert (scaler.mean, scaler.std) == pytest.approx((mean, std), abs=1e-3)
