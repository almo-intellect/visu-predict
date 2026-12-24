import json
import os
import re

import numpy as np
import pytest
import torch

from visu_predict import STTrainConfig, STTransformer, __version__, evaluate, fit, load_checkpoint, load_st_benchmark
from visu_predict.metrics import bias_profile, masked_mae_loss
from visu_predict.training import compile_model, describe_environment, naive_baselines, predict, seed_everything

TINY = dict(input_embedding_dim=8, tod_embedding_dim=8, dow_embedding_dim=8, adaptive_embedding_dim=8,
            feed_forward_dim=32, num_heads=2, num_temporal_layers=1, num_spatial_layers=1)


def _cfg(**kwargs):
    base = dict(max_epochs=2, patience=5, max_train_batches=4, save_predictions=True, milestones=(1,))
    return STTrainConfig(**{**base, **kwargs})


def test_fit_writes_results_and_a_self_contained_checkpoint(syn, tmp_path):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=8)
    model = STTransformer(num_nodes=data.num_nodes, **TINY)
    res = fit(model, data, _cfg(), str(tmp_path), device="cpu")

    for name in ("results.json", "history.json", "train_log.txt", "best.pt", "last.pt", "test_predictions.npz"):
        assert os.path.exists(tmp_path / name), name
    assert set(res["test"]) == {"h3", "h6", "h12", "all"}
    assert res["model_class"] == "STTransformer" and res["model_config"]["num_nodes"] == 6
    assert np.isfinite(res["test"]["all"]["mae"])
    with open(tmp_path / "results.json") as f:
        assert json.load(f)["epochs_run"] == 2

    # best.pt alone is enough to rebuild the model and reproduce the test metrics
    rebuilt, scaler, _ = load_checkpoint(str(tmp_path / "best.pt"))
    assert scaler.state_dict() == data.scaler.state_dict()
    metrics, preds, labels = evaluate(rebuilt, data)
    assert np.isclose(metrics["all"]["mae"], res["test"]["all"]["mae"], atol=1e-5)
    saved = np.load(tmp_path / "test_predictions.npz")
    assert saved["pred"].shape == tuple(preds.shape) == tuple(labels.shape)


def test_validation_only_runs_never_read_the_test_split(syn, tmp_path):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=8)

    class Sealed:
        num_samples = data.test.num_samples

        def __iter__(self):
            raise AssertionError("the test split was read")

    data.test = Sealed()
    res = fit(STTransformer(num_nodes=6, **TINY), data, _cfg(evaluate_test=False), str(tmp_path), "cpu")
    assert "test" not in res and set(res["val"]) == {"h3", "h6", "h12", "all"}
    assert len(res["val_per_step"]) == 12
    assert np.isclose(res["val"]["all"]["mae"], res["best_val_mae"], atol=1e-5)      # same weights, same windows
    assert os.path.exists(tmp_path / "val_predictions.npz")
    assert not os.path.exists(tmp_path / "test_predictions.npz")

    rebuilt, _, _ = load_checkpoint(str(tmp_path / "best.pt"))
    metrics, _, _ = evaluate(rebuilt, data, split="val")
    assert np.isclose(metrics["all"]["mae"], res["val"]["all"]["mae"], atol=1e-5)
    with pytest.raises(ValueError, match="split must be"):
        evaluate(rebuilt, data, split="train")


def test_resume_continues_from_last_epoch(syn, tmp_path):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=8)
    fit(STTransformer(num_nodes=6, **TINY), data, _cfg(max_epochs=1, save_predictions=False), str(tmp_path), "cpu")
    res = fit(STTransformer(num_nodes=6, **TINY), data, _cfg(max_epochs=2, resume=True, save_predictions=False),
              str(tmp_path), "cpu")
    assert res["epochs_run"] == 2
    with open(tmp_path / "train_log.txt", encoding="utf-8") as f:
        assert "Resumed from" in f.read()


def test_curriculum_adds_forecast_steps_across_restarts(syn, tmp_path):
    root, _ = syn
    # a learning rate of 0 keeps the weights, so every recorded loss can be computed again
    model = STTransformer(num_nodes=6, dropout=0.0, **TINY)
    options = dict(lr=0.0, max_train_batches=None, save_predictions=False, evaluate_test=False)
    last = tmp_path / "run" / "last.pt"
    for epochs in (1, 2, 3):                                    # three sessions of one epoch
        if epochs == 3:                                         # last.pt as version 0.2.0 wrote it
            state = torch.load(last, weights_only=False)
            del state["batches_done"]
            torch.save(state, last)
        data = load_st_benchmark(root, "SYN", batch_size=400)   # 3 batches per epoch
        fit(model, data, _cfg(max_epochs=epochs, curriculum_batches=2, resume=True, **options),
            str(tmp_path / "run"), "cpu")
    with open(tmp_path / "run" / "history.json") as f:
        history = json.load(f)
    assert [h["loss_steps"] for h in history] == [2, 3, 5]      # in batches 3, 6 and 9

    data, done = load_st_benchmark(root, "SYN", batch_size=400), 0
    for h in history:
        losses = []
        for b in data.train:
            steps = 1 + done // 2
            pred = data.scaler.inverse_transform(model(b["x"], b["tod"], b["dow"]))
            losses.append(masked_mae_loss(pred[:, :steps], b["y"][:, :steps]).item())
            done += 1
        assert np.isclose(h["train_loss"], np.mean(losses), atol=1e-5)
    full = evaluate(model, data, split="val")[0]["all"]["mae"]
    assert np.allclose([h["val_mae"] for h in history], full, atol=1e-5)    # validation always covers all steps

    data = load_st_benchmark(root, "SYN", batch_size=100)       # 13 batches, but only 12 steps
    fit(model, data, _cfg(max_epochs=1, curriculum_batches=1, **options), str(tmp_path / "all_steps"), "cpu")
    with open(tmp_path / "all_steps" / "history.json") as f:
        assert json.load(f)[0]["loss_steps"] == 12


def test_near_steps_first_can_wait_for_some_epochs_on_all_steps(syn, tmp_path):
    root, _ = syn
    model = STTransformer(num_nodes=6, **TINY)
    options = dict(lr=1e-3, lr_decay=0.5, milestones=(1, 2, 4), curriculum_after=2, max_train_batches=None,
                   save_predictions=False, evaluate_test=False, resume=True)
    for epochs in (2, 5):                                       # interrupted just before the second part begins
        data = load_st_benchmark(root, "SYN", batch_size=400)   # 3 batches per epoch
        fit(model, data, _cfg(max_epochs=epochs, curriculum_batches=3, **options), str(tmp_path / "run"), "cpu")
    with open(tmp_path / "run" / "history.json") as f:
        history = json.load(f)
    assert [h["loss_steps"] for h in history] == [12, 12, 1, 2, 3]
    assert np.allclose([h["lr"] for h in history], [1e-3, 5e-4, 1e-3, 1e-3, 5e-4])      # starts again in epoch 3

    fit(model, data, _cfg(max_epochs=3, curriculum_batches=0, **options), str(tmp_path / "off"), "cpu")
    with open(tmp_path / "off" / "history.json") as f:
        assert np.allclose([h["lr"] for h in json.load(f)], [1e-3, 5e-4, 2.5e-4])       # alone it does nothing


def test_health_check_measures_the_bias_on_training_windows(syn, tmp_path):
    root, _ = syn
    # the learning rate jumps after epoch 1, which spoils the weights: the best ones are not the last ones
    options = dict(lr_decay=100.0, save_predictions=False, evaluate_test=False)
    results, histories = [], []
    for windows in (0, 40):
        data = load_st_benchmark(root, "SYN", batch_size=8)
        seed_everything(1)
        run = tmp_path / str(windows)
        results.append(fit(STTransformer(num_nodes=6, **TINY), data, _cfg(health_windows=windows, **options),
                           str(run), "cpu"))
        with open(run / "history.json") as f:
            histories.append(json.load(f))
    (off, on), (off_history, history) = results, histories
    assert "bias" not in off and "train_above" not in off_history[0]
    for key in ("train_loss", "val_mae"):                       # looking does not change the training
        assert [h[key] for h in history] == [h[key] for h in off_history]
    with open(tmp_path / "40" / "train_log.txt", encoding="utf-8") as f:
        assert f"| train_above {history[0]['train_above']:.1f}% |" in f.read()

    # the same numbers from best.pt and evenly spaced training windows
    model, scaler, _ = load_checkpoint(str(tmp_path / "40" / "best.pt"))
    train = data.splits["train"]
    probe = data.train.at(train[np.linspace(0, len(train) - 1, 40).astype(int)], batch_size=64)
    assert on["bias"] == {"windows": 40, **bias_profile(*predict(model, probe, scaler, "cpu"))}
    assert on["best_epoch"] == 1 and on["bias"]["share_above"] == history[0]["train_above"]
    assert len(on["bias"]["bands"]) == 20


def test_the_log_shows_the_miss_that_decides_whether_a_model_is_healthy(syn, tmp_path, monkeypatch):
    """The numbers of the one sound stored model: its slowest band alone would break the limit of 0.15 mph."""
    sound = {"share_above": 50.1, "bands": [], "max_abs_miss": 0.162, "max_abs_miss_above_40": 0.044}
    monkeypatch.setattr("visu_predict.training.bias_profile", lambda *args: sound)
    data = load_st_benchmark(syn[0], "SYN", batch_size=8)
    options = dict(max_epochs=1, max_train_batches=1, health_windows=8, evaluate_test=False, save_predictions=False)
    fit(STTransformer(num_nodes=6, **TINY), data, _cfg(**options), str(tmp_path), "cpu")
    with open(tmp_path / "train_log.txt", encoding="utf-8") as f:
        assert "above 40 mph 0.044 (healthy: at most 0.15), of any band 0.162" in f.read()


def test_compiled_training_leaves_out_the_step_that_spoils_it(monkeypatch):
    from torch._inductor import config

    if not hasattr(config, "loop_ordering_after_fusion"):
        pytest.skip("this PyTorch version has no such step")
    monkeypatch.setattr(config, "loop_ordering_after_fusion", True)     # PyTorch's own setting
    model, x = torch.nn.Linear(2, 2), torch.ones(1, 2)
    assert torch.equal(compile_model(model, backend="eager")(x), model(x))
    assert config.loop_ordering_after_fusion is False


@pytest.mark.parametrize(("version", "refused"), [("2.11.0+cu128", False), ("2.12.1", True), ("2.13.0+cu130", True),
                                                  ("2.14.1", False), ("3.0.0", False)])
def test_versions_that_compile_a_wrong_training_pass_are_refused(monkeypatch, version, refused):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch, "compile", lambda model, backend: "compiled")
    if refused:
        with pytest.raises(RuntimeError, match="Leave out --compile"):
            compile_model(torch.nn.Linear(2, 2))
    else:
        assert compile_model(torch.nn.Linear(2, 2)) == "compiled"


def test_environment_never_stops_a_run(monkeypatch):
    monkeypatch.setenv("VISU_COMMIT", "abc123")
    env = describe_environment("cpu")
    assert set(env) == {"package", "torch", "cuda", "gpu", "python", "commit"}
    assert (env["package"], env["torch"], env["gpu"], env["commit"]) == (__version__, torch.__version__, None, "abc123")

    monkeypatch.delenv("VISU_COMMIT")
    commit = describe_environment("cpu")["commit"]              # None when the tests run outside a git checkout
    assert commit is None or re.fullmatch("[0-9a-f]{40}(-dirty)?", commit)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("subprocess.check_output", no_git)
    assert describe_environment("cpu")["commit"] is None


def test_training_reduces_the_error(syn, tmp_path):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=16)
    cfg = _cfg(max_epochs=4, max_train_batches=None, save_predictions=False, milestones=(20, 30))
    model = STTransformer(num_nodes=6, **TINY)
    untrained = evaluate(model, data, split="val")[0]["all"]["mae"]
    res = fit(model, data, cfg, str(tmp_path), "cpu")
    with open(tmp_path / "history.json") as f:
        val = [h["val_mae"] for h in json.load(f)]
    assert val[-1] < 0.6 * untrained        # holds for any start weights, unlike a comparison with epoch 1
    assert len(res["test_per_step"]) == 12


def test_naive_baselines_are_finite(syn):
    root, _ = syn
    res = naive_baselines(load_st_benchmark(root, "SYN"))
    assert set(res) == {"persistence", "historical_average"}
    assert all(np.isfinite(r["all"]["mae"]) for r in res.values())
