"""J2 to J4: what the finished networks rely on.

    python inside_j.py maps DATASET [KIND ...]      influence maps of 60 windows (as inside/measure.py of the repository), and by traffic state from 240 windows;
                                            KIND: a, g, al, gl (V19, D2STGNN, both with older readings), default all
    python inside_j.py parts DATASET        rise of the validation error when one part carries no information
    python inside_j.py vectors DATASET      learned vectors of V19: neighbours, hours, weekdays; attention along time in its first layer

Writes into OUT. Nothing is trained and nothing is chosen."""
import sys

import numpy as np
import pandas as pd
import torch

import visu_predict.d2stgnn as d2
from j_common import DATA, DEVICE, OUT, QUICK, SEEDS, bundles, limits, load, networks, save_json

part, dataset, kinds = sys.argv[1], sys.argv[2], sys.argv[3:]
both = bundles(dataset)
data = both[()]
N, ts = data.num_nodes, data.timestamps
eye = np.eye(N, dtype=bool)


def road_km():
    """Distance by road from sensor i (row) to sensor j (column) in km, inf where the list released with DCRNN has no entry."""
    d = pd.read_csv(f"{DATA}/{ {'METR-LA': 'distances_la_2012.csv', 'PEMS-BAY': 'distances_bay_2017.csv'}[dataset] }", header=None, names=["from", "to", "cost"], dtype=str)
    at = {s: i for i, s in enumerate(data.sensor_ids)}
    d = d[d["from"].isin(at) & d["to"].isin(at)]
    road = np.full((N, N), np.inf)
    road[d["from"].map(at), d["to"].map(at)] = d["cost"].astype(float) / 1000
    np.fill_diagonal(road, 0)
    assert np.isfinite(road[~eye]).sum() > 1000, "the sensors of the distance list were not found"
    return road


# =================================================================================================================================
if part == "maps":
    road = road_km()
    near = np.minimum(road, road.T)
    np.savez_compressed(f"{OUT}/roads_{dataset}.npz", road_km=road.astype(np.float32), sensors=np.array(data.sensor_ids))
    print("pairs with a distance", int((np.isfinite(near) & ~eye).sum()), "within 5 km", int(((near <= 5) & ~eye).sum()), "longest", near[np.isfinite(near)].max().round(2), flush=True)
    first, final = int(data.test.starts.min()), int(data.test.starts.max())
    every = np.arange(first, final + 1)
    now = ts[every + 11]
    work = every[(now.dayofweek < 5) & (now.hour >= 6) & (now.hour < 20)]          # last reading on a working day between 6:00 and 20:00
    sixty = np.sort(np.random.default_rng(1).choice(work, 60, replace=False))       # the same windows as in inside/measure.py
    many = np.sort(np.random.default_rng(2).choice(work, 240, replace=False))
    if QUICK:
        sixty, many = sixty[:2], many[:3]
    readings, limit = data.val.t["y"], limits(data)
    me = torch.arange(N, device=DEVICE)

    @torch.no_grad()
    def falls(model, scaler, windows, s, drop=10.0):
        """How far the forecast of i falls when the last twelve readings of j are 10 mph lower, mph: (3 horizons, i, j)."""
        b = next(iter(windows.at([int(s)], 1)))
        x = b["x"].expand(N + 1, -1, -1, -1).clone()
        x[me, :, me, 0] -= drop / scaler.std                                       # channel 0 is the last hour; older readings stay as they are
        out = torch.cat([model(x[i:i + 52], b["tod"].expand(N + 1, -1)[i:i + 52], b["dow"].expand(N + 1, -1)[i:i + 52])[:, [2, 5, 11]] for i in range(0, N + 1, 52)]) * scaler.std
        return (out[N:] - out[:N]).permute(1, 2, 0)

    for key, (folder, lags) in networks(dataset).items():
        if kinds and key.rstrip("0123456789") not in kinds:
            continue
        bundle = both[lags]
        model, scaler = load(folder, bundle)
        total = sum(falls(model, scaler, bundle.test, s) for s in sixty) / len(sixty)
        np.save(f"{OUT}/influence_{dataset}_{key}.npy", total.cpu().numpy().astype(np.float32))
        line = f"{key}: own {total[1].diagonal().mean():.2f}, others {total[1][~torch.as_tensor(eye, device=DEVICE)].abs().sum() / N:.2f} mph at 30 minutes"
        if not lags:                                                               # by state: [slowed sensor congested?][forecast sensor congested?]
            split = torch.zeros(2, 2, 3, N, N, device=DEVICE)
            number = torch.zeros(2, 2, N, N, device=DEVICE)
            for s in many:
                fall, x = falls(model, scaler, bundle.test, s), readings[int(s):int(s) + 12]
                whole, free = (x > 0).all(0), x[-1] >= limit
                for a, slowed in enumerate((whole & free, whole & ~free)):
                    for b, target in enumerate(((x[-1] > 0) & free, (x[-1] > 0) & ~free)):
                        use = target[:, None] & slowed[None, :]
                        split[a, b] += fall * use
                        number[a, b] += use
            np.savez_compressed(f"{OUT}/states_{dataset}_{key}.npz", total=split.cpu().numpy(), number=number.cpu().numpy().astype(np.int16), windows=many)
            line += f"; by state: congested {float(number[1].sum() / number.sum()):.3f} of the cases"
        print(line, flush=True)
        del model

# =================================================================================================================================
if part == "parts":
    starts = data.val.starts.cpu().numpy()[::4]
    if QUICK:
        starts = starts[::40]
    batches = list(data.val.at(starts, 64))
    print("validation windows", len(starts), flush=True)
    result = {}

    @torch.no_grad()
    def error(model, scaler):
        wrong = number = 0
        for b in batches:
            there = b["y"] != 0
            wrong += (scaler.inverse_transform(model(b["x"], b["tod"], b["dow"])) - b["y"]).abs()[there].double().sum().item()
            number += int(there.sum())
        return wrong / number

    class Instead:
        """Replaces attributes of objects for a while: with Instead((object, name, value), ...)."""
        def __init__(self, *changes):
            self.changes = changes

        def __enter__(self):
            self.old = [(o, n, o.__dict__.get(n)) for o, n, _ in self.changes]
            for o, n, v in self.changes:
                o.__dict__[n] = v

        def __exit__(self, *_):
            for o, n, v in self.old:
                if v is None:
                    del o.__dict__[n]
                else:
                    o.__dict__[n] = v

    class Mean:
        """Puts the mean of a parameter over one axis in place of its values, for a while."""
        def __init__(self, tensor, axis):
            self.tensor, self.axis = tensor.data, axis

        def __enter__(self):
            self.old = self.tensor.clone()
            self.tensor[:] = self.old.mean(self.axis, keepdim=True)

        def __exit__(self, *_):
            self.tensor[:] = self.old

    # ---------------------------------------------------------------- V19
    def even_attention(attn):
        def forward(x, bias=None):
            *lead, length, width = x.shape
            x = x.reshape(-1, length, width)
            v = attn.qkv(x).view(x.shape[0], length, 3, attn.num_heads, attn.head_dim)[:, :, 2]
            return attn.proj(v.mean(1, keepdim=True).expand(-1, length, -1, -1).reshape(*lead, length, width))
        return forward

    def without_head(attn, head):
        def forward(x, bias=None):
            *lead, length, width = x.shape
            x = x.reshape(-1, length, width)
            q, k, v = attn.qkv(x).view(x.shape[0], length, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=attn.scale)
            out[:, head] = 0
            return attn.proj(out.transpose(1, 2).reshape(*lead, length, width))
        return forward

    for s in SEEDS:
        m, scaler = load(f"{dataset}_v19_s{s}", data)
        full, r = error(m, scaler), {}
        for words, change in (("vectors of step and sensor", Mean(m.adaptive_embedding, 1)), ("vectors of the time of day", Mean(m.tod_embedding.weight, 0)), ("vectors of the weekday", Mean(m.dow_embedding.weight, 0)),
                              ("attention across sensors", Instead(*((b.attn, "forward", even_attention(b.attn)) for b in m.spatial_layers))),
                              ("attention along time", Instead(*((b.attn, "forward", even_attention(b.attn)) for b in m.temporal_layers)))):
            with change:
                r[words] = error(m, scaler) - full
        heads = {}
        for name, layers in (("along time", m.temporal_layers), ("across sensors", m.spatial_layers)):
            for number, b in enumerate(layers, 1):
                for h in range(b.attn.num_heads):
                    with Instead((b.attn, "forward", without_head(b.attn, h))):
                        heads[f"{name}, layer {number}, head {h + 1}"] = error(m, scaler) - full
        assert abs(error(m, scaler) - full) < 1e-6, "not everything was put back"
        result[f"V19 {s}"] = {"full": full, "rise": r, "one head switched off": heads}
        print(f"V19 {s}: full {full:.4f}", {k: round(v, 3) for k, v in r.items()}, "| heads that matter less than 0.01:", sum(v < .01 for v in heads.values()), "of", len(heads), "| largest", round(max(heads.values()), 3), flush=True)
        save_json(f"parts_{dataset}", result)

    # ---------------------------------------------------------------- D2STGNN
    real_hops = d2.one_and_two_hops

    def hops(model, road=None, learned=None):
        """one_and_two_hops with other graphs: 'even' = every sensor listens to all others alike, 'fixed' = the road graph without the weights of the window."""
        def changed(graph):
            how = learned if graph.dim() == 2 else road                             # the learned graph is one matrix, the road graphs are (2, B, N, N)
            if how == "even":
                graph = torch.full_like(graph, 1 / graph.shape[-1])
            elif how == "fixed":
                roads = model.window_graphs.roads
                graph = (roads / roads.sum(-1, keepdim=True))[:, None].expand_as(graph).contiguous()
            return real_hops(graph)
        return Instead((d2, "one_and_two_hops", changed))

    def forgetful(block):
        def recur(x, state=None):                                                   # one call for every step, always from a state of zero
            return torch.cat([block.gru(step[None].to(block.gru.weight_ih_l0.dtype))[0] for step in x])
        return recur

    def even_along_time(block):
        def attend(x, memory):
            value = block.key_value(memory).chunk(2, dim=-1)[1]
            return block.out(value.mean(0, keepdim=True)).expand(len(x), -1, -1)
        return attend

    for s in SEEDS:
        m, scaler = load(f"{dataset}_d2stgnn_s{s}", data)
        # the means that take the place of the gate and of what is subtracted, over the same windows
        seen, hooks = {}, []

        def note(name, shape):
            def hook(module, inputs, output):
                v = output if shape == "gate" else torch.relu(module.proj(inputs[1]))
                v = v.reshape(-1, v.shape[-1]).double()
                total, number = seen.get(name, (0, 0))
                seen[name] = (total + v.sum(0), number + len(v))
            return hook
        for number, layer in enumerate(m.layers):
            hooks += [layer.gate.register_forward_hook(note(("gate", number), "gate")), layer.without_diffusion.register_forward_hook(note(("first", number), "subtract")),
                      layer.without_inherent.register_forward_hook(note(("second", number), "subtract"))]
        full = error(m, scaler)
        for h in hooks:
            h.remove()
        mean = {k: (total / number).float() for k, (total, number) in seen.items()}

        def constant_gate(number):
            return lambda key: mean["gate", number].expand(*key.shape[:-1], 1)

        def constant_subtraction(sub, name):
            return lambda h, found: sub.norm(h - mean[name])
        layers, r = list(enumerate(m.layers)), {}
        for words, change in (("vectors of the sensor", Mean(m.sensor_embeddings, 1)), ("vectors of the time of day", Mean(m.tod_embedding.weight, 0)), ("vectors of the weekday", Mean(m.dow_embedding.weight, 0)),
                              ("road graphs", hops(m, road="even")), ("learned graph", hops(m, learned="even")), ("all three graphs", hops(m, road="even", learned="even")),
                              ("weights that the road graphs get from the window", hops(m, road="fixed")),
                              ("gate", Instead(*((x.gate, "forward", constant_gate(i)) for i, x in layers))),
                              ("memory of the recurrent unit", Instead(*((x.inherent, "recur", forgetful(x.inherent)) for _, x in layers))),
                              ("attention along time", Instead(*((x.inherent, "attend", even_along_time(x.inherent)) for _, x in layers))),
                              ("first subtraction", Instead(*((x.without_diffusion, "forward", constant_subtraction(x.without_diffusion, ("first", i))) for i, x in layers))),
                              ("second subtraction", Instead(*((x.without_inherent, "forward", constant_subtraction(x.without_inherent, ("second", i))) for i, x in layers)))):
            with change:
                r[words] = error(m, scaler) - full
        assert abs(error(m, scaler) - full) < 1e-6 and d2.one_and_two_hops is real_hops, "not everything was put back"
        result[f"D2STGNN {s}"] = {"full": full, "rise": r, "mean gate by layer": [round(float(mean["gate", i]), 4) for i, _ in layers]}
        print(f"D2STGNN {s}: full {full:.4f}", {k: round(v, 3) for k, v in r.items()}, flush=True)
        save_json(f"parts_{dataset}", result)

# =================================================================================================================================
if part == "vectors":
    near = np.minimum(road_km(), road_km().T)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)                                                      # noqa: E731
    sims, clocks, weeks, report = [], [], [], {}
    first, final = int(data.test.starts.min()), int(data.test.starts.max())
    forty = np.sort(np.random.default_rng(0).choice(np.arange(first, final + 1), 2 if QUICK else 40, replace=False))
    for s in SEEDS:
        m, _ = load(f"{dataset}_v19_s{s}", data)
        e = unit(m.adaptive_embedding.detach().cpu().numpy().transpose(1, 0, 2).reshape(N, -1))
        c = m.tod_embedding.weight.detach().cpu().numpy().reshape(48, 6, -1).mean(1)
        w = m.dow_embedding.weight.detach().cpu().numpy()
        c, w = unit(c - c.mean(0)), unit(w - w.mean(0))
        sims.append(e @ e.T); clocks.append(c @ c.T); weeks.append(w @ w.T)
        order = np.argsort(-np.where(eye, -9, sims[-1]), 1)
        m.set_attention_capture(True)
        away = torch.zeros(3)
        with torch.no_grad():
            for b in data.test.at(forty, 1):
                m(b["x"], b["tod"], b["dow"])
                # attention weights of one window: mean over the sensors, (heads, 12, 12); 1/12 each would be a plain average
                away = torch.maximum(away, torch.stack([(layer.attn.last_attention.mean(0) * 12 - 1).abs().amax() for layer in m.temporal_layers]).cpu())
        week = weeks[-1]
        report[s] = {"most similar vector within 5 km": float(np.mean([near[i, order[i, 0]] <= 5 for i in range(N)])), "first five within 5 km": float(np.mean([(near[i, order[i, :5]] <= 5).mean() for i in range(N)])),
                     "largest departure from even weights by layer along time": [round(float(v), 4) for v in away],
                     "Monday to Thursday": float(week[:4, :4][np.triu_indices(4, 1)].mean()), "Friday with them": float(week[4, :4].mean()), "Friday with the weekend": float(week[4, 5:].mean()), "weekend": float(week[5, 6]),
                     "Monday to Thursday with the weekend": float(week[:4, 5:].mean())}
        print(s, report[s], flush=True)
    sim = np.mean(sims, 0)
    report["by chance"] = float(((near <= 5) & ~eye).sum() / (N * (N - 1)))
    np.savez_compressed(f"{OUT}/vectors_{dataset}.npz", similar=np.argsort(-np.where(eye, -9, sim), 1)[:, :5], clock=np.mean(clocks, 0).astype(np.float32), week=np.mean(weeks, 0).astype(np.float32), near=near.astype(np.float32))
    save_json(f"vectors_{dataset}", report)
print("done", part, dataset)
