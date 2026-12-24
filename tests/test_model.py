import numpy as np
import pytest
import torch

from visu_predict.data import load_st_benchmark
from visu_predict.model import STTransformer, build_model, hop_distance_matrix
from visu_predict.training import _forward, load_checkpoint

TINY = dict(num_temporal_layers=1, num_spatial_layers=1)
OPTIONS = {"decoupled": "decoupling.", "day_branch": "day_branch."}     # option -> where its weights live


def _count(model):
    return sum(p.numel() for p in model.parameters())


def _batch(syn, **kwargs):
    root, _ = syn
    data = load_st_benchmark(root, "SYN", batch_size=8, **kwargs)
    return data, next(iter(data.train))


def test_output_shape_with_graph_bias_and_exogenous_inputs(syn):
    data, b = _batch(syn)
    model = STTransformer(num_nodes=6, adj=data.adj, graph_bias=True, exo_dim=3, exo_embedding_dim=8, **TINY)
    out = model(b["x"], b["tod"], b["dow"], torch.randn(8, 12, 3))
    assert out.shape == (8, 12, 6)
    gb = model.graph_bias()
    assert gb.shape == (4, 6, 6) and gb.abs().sum() == 0       # starts as plain attention
    out.mean().backward()
    assert model.graph_bias.fwd.weight.grad.abs().sum() > 0


def test_history_lag_channels_are_accepted(syn):
    data, b = _batch(syn, history_lags=(288, 576))
    model = STTransformer(num_nodes=6, input_dim=data.input_dim, **TINY)
    assert model(b["x"], b["tod"], b["dow"]).shape == (8, 12, 6)


def test_default_configuration_matches_the_trained_models():
    """Same sizes as the published V19 runs (results.json "params")."""
    assert STTransformer(num_nodes=207).model_dim == 152                        # STAEformer configuration
    assert _count(STTransformer(num_nodes=207)) == 1_258_932                    # METR-LA
    assert _count(STTransformer(num_nodes=325)) == 1_372_212                    # PEMS-BAY
    assert _count(STTransformer(num_nodes=325, input_dim=3)) == 1_372_260       # PEMS-BAY + history lags


def test_defaults_are_the_network_of_version_0_2_0():
    """Same names in a checkpoint and, for a seed, the same start weights and forecasts."""
    torch.manual_seed(0)
    model = STTransformer(num_nodes=3, **TINY).eval()
    layer = [f"0.{m}.{p}" for m in ("attn.qkv", "attn.proj", "ff.0", "ff.2", "ln1", "ln2") for p in ("weight", "bias")]
    assert list(model.state_dict()) == [
        "adaptive_embedding", "input_proj.weight", "input_proj.bias", "tod_embedding.weight", "dow_embedding.weight",
        *(f"temporal_layers.{name}" for name in layer), *(f"spatial_layers.{name}" for name in layer),
        "output_proj.weight", "output_proj.bias"]
    steps = torch.arange(24).view(2, 12)
    with torch.no_grad():
        out = model(torch.sin(torch.arange(72.0)).view(2, 12, 3, 1), steps * 11, steps % 7)
    recorded = [-0.59771, -0.58954, -0.70940, -1.09557, -1.13381, -1.11439, -0.89050, -1.01462, -1.02159,
                -1.04232, -0.91233, -0.79671, -0.04045, -0.08676, -0.13727, -0.41168, -0.42203, -0.34157]
    assert torch.allclose(out[:, ::4].flatten(), torch.tensor(recorded), atol=1e-4)


@pytest.mark.parametrize(("sensors", "option", "more"), [
    # the prototype in docs/research counts 23,560 more: the weights of a last subtraction that nothing reads
    (207, "decoupled", 876_747), (325, "decoupled", 880_523),
    (207, "day_branch", 461_104), (325, "day_branch", 461_104),
])
def test_network_options_add_the_expected_weights(sensors, option, more):
    v19, new = STTransformer(sensors), STTransformer(sensors, **{option: True})
    assert _count(new) == _count(v19) + more
    names, new_names = set(v19.state_dict()), set(new.state_dict())
    assert all(name.startswith(OPTIONS[option]) for name in new_names - names)
    assert names - new_names == ({"output_proj.weight", "output_proj.bias"} if option == "decoupled" else set())


@pytest.mark.parametrize("options", [("decoupled",), ("day_branch",), ("decoupled", "day_branch")])
def test_network_options_train_every_weight(syn, options):
    data, b = _batch(syn, history_lags=(288,), day_input="day_branch" in options)
    b["exo"] = torch.randn(8, 12, 3)
    model = STTransformer(num_nodes=6, input_dim=2, adj=data.adj, graph_bias=True, exo_dim=3, exo_embedding_dim=8,
                          norm_first=True, num_temporal_layers=2, num_spatial_layers=2, **dict.fromkeys(options, True))
    out = _forward(model, b)
    assert out.shape == (8, 12, 6)
    out.square().mean().backward()
    assert [name for name, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0] == []


def test_only_what_passes_the_gate_spreads_between_sensors(syn):
    _, b = _batch(syn)
    model = STTransformer(num_nodes=6, decoupled=True, **TINY).eval()
    moved = b["x"].clone()
    moved[:, :, 0] += 1.0                               # sensor 0 reports something else

    @torch.no_grad()
    def effect_on_the_others():
        return (model(moved, b["tod"], b["dow"]) - model(b["x"], b["tod"], b["dow"]))[:, :, 1:].abs().max()

    assert effect_on_the_others() > 1e-4
    torch.nn.init.constant_(model.decoupling.gates[0][2].bias, -1e4)        # shut: sigmoid(-1e4) = 0
    assert effect_on_the_others() == 0


def test_day_branch_adds_a_forecast_from_each_sensors_own_day(syn):
    _, b = _batch(syn, day_input=True)
    model = STTransformer(num_nodes=6, day_branch=True, **TINY).eval()
    v19 = STTransformer(num_nodes=6, **TINY).eval()
    v19.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("day_branch.")})
    moved = b["day"].clone()
    moved[:, :50, 2, 0] += 1.0                          # what sensor 2 reported about a day ago
    with torch.no_grad():
        out = _forward(model, b)
        branch = model.day_branch(b["day"], model.adaptive_embedding).transpose(1, 2)
        assert torch.allclose(out, _forward(v19, b) + branch, atol=1e-6)
        change = (_forward(model, {**b, "day": moved}) - out).abs().amax(dim=(0, 1))
    assert change[2] > 1e-4 and change[[0, 1, 3, 4, 5]].max() == 0
    both, alone = (torch.autograd.grad(_forward(m, b).sum(), m.adaptive_embedding)[0] for m in (model, v19))
    assert not torch.allclose(both, alone)              # the branch trains the shared embedding too


@pytest.mark.parametrize("option", OPTIONS)
def test_forecast_layers_of_the_options_run_in_full_precision(syn, option):
    _, b = _batch(syn, day_input=True)
    model = STTransformer(num_nodes=6, **TINY, **{option: True}).eval()
    last, types = model.decoupling.head[-1] if option == "decoupled" else model.day_branch.out, []
    last.register_forward_hook(lambda module, args, out: types.append(out.dtype))
    with torch.no_grad():
        full = _forward(model, b)
        with torch.autocast("cpu", torch.bfloat16):
            mixed = _forward(model, b)
    assert mixed.dtype == types[-1] == torch.float32
    assert torch.allclose(mixed, full, atol=0.05) and not torch.equal(mixed, full)      # the other layers did use bf16


def test_network_options_say_what_they_need(syn):
    with pytest.raises(ValueError, match="as many temporal as spatial layers, not 3 and 2"):
        STTransformer(num_nodes=6, num_temporal_layers=3, num_spatial_layers=2, decoupled=True)
    _, b = _batch(syn)
    with pytest.raises(ValueError, match="no day input"):
        _forward(STTransformer(num_nodes=6, day_branch=True, **TINY), b)


def test_hop_distances_on_a_chain():
    adj = np.eye(6, dtype=np.float32) + np.eye(6, k=1, dtype=np.float32)
    hops = hop_distance_matrix(adj, max_hops=6)
    assert hops[0, 1] == 1 and hops[0, 3] == 3
    assert hops[3, 0] == 7            # unreachable -> max_hops + 1


def test_padded_fused_attention_equals_the_explicit_path(syn):
    _, b = _batch(syn)
    model = STTransformer(num_nodes=6, **TINY).eval()   # head size 38 -> padded to 40 in SDPA
    with torch.no_grad():
        fused = model(b["x"], b["tod"], b["dow"])
        model.set_attention_capture(True)
        explicit = model(b["x"], b["tod"], b["dow"])
    assert torch.allclose(fused, explicit, atol=1e-5)


def test_adapt_to_graph_keeps_shared_weights(syn):
    data, b = _batch(syn)
    model = STTransformer(num_nodes=6, adj=data.adj, graph_bias=True, exo_dim=3, exo_embedding_dim=8, **TINY)
    with torch.no_grad():
        model.graph_bias.fwd.weight.fill_(0.5)
    shared = model.temporal_layers[0].attn.qkv.weight.clone()
    adj9 = np.eye(9, dtype=np.float32) + np.eye(9, k=1, dtype=np.float32)
    model.adapt_to_graph(9, adj=adj9, freeze_shared=True)
    out = model(torch.randn(2, 12, 9, 1), b["tod"][:2], b["dow"][:2], torch.randn(2, 12, 3))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert out.shape == (2, 12, 9)
    assert torch.equal(model.temporal_layers[0].attn.qkv.weight, shared)
    assert float(model.graph_bias.fwd.weight.mean().detach()) == 0.5
    assert trainable == {"adaptive_embedding", "graph_bias.fwd.weight", "graph_bias.bwd.weight"}
    assert model.config["num_nodes"] == 9


def test_build_model_restores_the_same_network(syn):
    data, b = _batch(syn)
    model = STTransformer(num_nodes=6, adj=data.adj, graph_bias=True, **TINY).eval()
    clone = build_model("STTransformer", model.config, adj=data.adj).eval()
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.equal(model(b["x"], b["tod"], b["dow"]), clone(b["x"], b["tod"], b["dow"]))


@pytest.mark.parametrize("option", OPTIONS)
def test_network_options_survive_a_checkpoint(syn, tmp_path, option):
    _, b = _batch(syn, day_input=True)
    model = STTransformer(num_nodes=6, **TINY, **{option: True}).eval()
    torch.save({"model": model.state_dict(), "model_class": "STTransformer", "model_config": model.config},
               tmp_path / "best.pt")
    clone, _, _ = load_checkpoint(str(tmp_path / "best.pt"))
    with torch.no_grad():
        assert torch.equal(_forward(clone, b), _forward(model, b))


@pytest.mark.parametrize("option", OPTIONS)
def test_adapt_to_graph_renews_the_sensor_embeddings_of_the_options(syn, option):
    _, b = _batch(syn)
    model = STTransformer(num_nodes=6, **TINY, **{option: True})
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.adapt_to_graph(9, freeze_shared=True)
    out = model(torch.randn(8, 12, 9, 1), b["tod"], b["dow"], day=torch.randn(8, 288, 9, 4))
    assert out.shape == (8, 12, 9)
    out.square().mean().backward()
    renewed = {"adaptive_embedding"}
    if option == "decoupled":
        renewed |= {"decoupling.sensor_embeddings.0", "decoupling.sensor_embeddings.1"}
    assert {name for name, p in model.named_parameters() if p.grad is not None} == renewed
    for name, value in model.state_dict().items():
        assert value.shape[-2] == 9 if name in renewed else torch.equal(value, before[name])
