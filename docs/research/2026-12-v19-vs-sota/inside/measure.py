"""What the trained METR-LA networks rely on.   python measure.py seeds | parts SEED | flow        (needs a GPU; README.md says what each part measures)

This is the script that ran on 24 December 2026; since then only the places of the files have been changed. TRAININGS: the folder with the
trainings METR-LA_v19_s42 and so on (huggingface.co/almointellect/visu-predict), DATA: the folder with METR-LA (DATA.md of this repository)."""

import sys
import numpy as np
import torch
from visu_predict.data import load_st_benchmark
from visu_predict.training import load_checkpoint

TRAININGS, DATA, part = ("trainings", "data", sys.argv[1])
data = load_st_benchmark(DATA, "METR-LA", batch_size=32, device="cuda")
road = np.load("maps.npz")["road_km"]
near = np.minimum(road, road.T)
N, eye, ts = (data.num_nodes, np.eye(data.num_nodes, dtype=bool), data.timestamps)
first, last = (int(data.test.starts.min()), int(data.test.starts.max()))
allstarts = np.arange(first, last + 1)
now = ts[allstarts + 11]
# windows whose last reading is on a working day between 6:00 and 20:00
work = allstarts[(now.dayofweek < 5) & (now.hour >= 6) & (now.hour < 20)]
load = lambda n: load_checkpoint(f"{TRAININGS}/METR-LA_{n}/best.pt", adj=data.adj, device="cuda")


@torch.no_grad()
def influence(model, scaler, starts, drop=10.0):
    """Mean over the windows of (forecast of i with sensor j slower) - (forecast), mph: (3 horizons, i, j)."""
    total = 0
    for s in starts:
        b = next(iter(data.test.at([int(s)], 1)))
        x = b["x"].expand(N + 1, -1, -1, -1).clone()
        x[torch.arange(N), :, torch.arange(N), 0] -= drop / scaler.std
        out = (
            torch.cat(
                [
                    model(x[i : i + 52], b["tod"].expand(N + 1, -1)[i : i + 52], b["dow"].expand(N + 1, -1)[i : i + 52])[:, [2, 5, 11]]
                    for i in range(0, N + 1, 52)
                ]
            )
            * scaler.std
        )
        total = total + (out[:N] - out[N:]).permute(1, 2, 0)
    return (total / len(starts)).cpu().numpy()


# Learned vectors, attention weights and gates of all trainings
if part == "seeds":
    rng = np.random.default_rng(0)
    some = np.sort(rng.choice(allstarts, 40, replace=False))
    for s in (42, 43, 44):
        m, scaler, _ = load(f"v19_s{s}")
        e = m.adaptive_embedding.detach().cpu().numpy().transpose(1, 0, 2).reshape(N, -1)
        u = e / np.linalg.norm(e, axis=1, keepdims=True)
        sim = u @ u.T
        np.fill_diagonal(sim, -9)
        top = np.argsort(-sim, 1)
        share = [np.mean([(near[i, top[i, :k]] <= 5).mean() for i in range(N)]).round(3) for k in (1, 3, 5)]
        t1 = top[:, 0]
        same = np.mean([min(road[i, t1[i]], road[t1[i], i]) <= 5 for i in range(N)])
        m.set_attention_capture(True)
        T, S = ([], [])
        with torch.no_grad():
            for b in data.test.at(some, 1):
                m(b["x"], b["tod"], b["dow"])
                T.append(torch.stack([l.attn.last_attention.mean(0) for l in m.temporal_layers]))
                S.append(torch.stack([l.attn.last_attention.mean(0) for l in m.spatial_layers]))
        T, S = (torch.stack(T).cpu().numpy(), torch.stack(S).cpu().numpy())
        flat_t, flat_s = (np.abs(T * 12 - 1).max((0, 3, 4)), np.abs(S * N - 1).mean((0, 3, 4)))
        local = (S.mean(0) * (near <= 5)).sum(-1).mean(-1)
        cols = S.mean((0, 3))
        hub = np.sort(cols, -1)[..., ::-1][..., :10].sum(-1)
        print(
            f"V19 seed {s}: most similar vector within 5 km: first {share[0]}, first three {share[1]}, first five {share[2]} (chance 0.093); on the same road {same:.2f}"
        )
        print("  temporal heads, largest departure from an even spread (0 = plain average):\n", flat_t.round(2))
        print("  spatial heads, mean departure:\n", flat_s.round(2))
        print("  spatial heads, attention within 5 km by road (even: 0.098):\n", local.round(3))
        print("  spatial heads, attention on the ten most consulted sensors (even: 0.048):\n", hub.round(3))
        w = m.dow_embedding.weight.detach().cpu().numpy()
        w = w - w.mean(0)
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        c = w @ w.T
        print(
            "  week: Mon-Thu among themselves",
            c[:4, :4][np.triu_indices(4, 1)].mean().round(2),
            "| Friday with Mon-Thu",
            c[4, :4].mean().round(2),
            "| Friday with weekend",
            c[4, 5:].mean().round(2),
            "| Sat-Sun",
            c[5, 6].round(2),
            "| Mon-Thu with weekend",
            c[:4, 5:].mean().round(2),
            flush=True,
        )
    for s in (42, 43, 44):
        m, _, _ = load(f"d2stgnn_s{s}")
        with torch.no_grad():
            a, b = m.sensor_embeddings
            g = {}
            for d in (1, 6):
                slots = torch.arange(288, device="cuda")
                cal = torch.cat([m.tod_embedding(slots), m.dow_embedding(torch.full_like(slots, d))], -1)[:, None].expand(-1, N, -1)
                key = torch.cat([cal, a.expand(288, -1, -1), b.expand(288, -1, -1)], -1)
                g[d] = np.stack([l.gate(key)[..., 0].mean(1).cpu().numpy() for l in m.layers])
            r = lambda x, a, b: x[:, a * 12 : b * 12].mean(1)
            print(
                f"D2STGNN seed {s}: gate by layer, Tuesday 6-9h",
                r(g[1], 6, 9).round(2),
                "10-14h",
                r(g[1], 10, 14).round(2),
                "16-18h",
                r(g[1], 16, 18).round(2),
                "0-4h",
                r(g[1], 0, 4).round(2),
                "| Sunday 6-9h",
                r(g[6], 6, 9).round(2),
                "16-18h",
                r(g[6], 16, 18).round(2),
                flush=True,
            )
# Influence: which sensors move a forecast
if part == "flow":
    some = np.sort(np.random.default_rng(1).choice(work, 60, replace=False))
    up, down = (road.T, road)
    U, D = ((up <= 5) & (down > 10) & ~eye, (down <= 5) & (up > 10) & ~eye)
    print("windows", len(some), "pairs with j upstream", U.sum(), "downstream", D.sum())
    for n in ("v19_s42", "v19_s43", "v19_s44", "d2stgnn_s42", "d2stgnn_s43", "d2stgnn_s44"):
        m, scaler, _ = load(n)
        J = -influence(m, scaler, some)
        np.save(f"influence_{n}.npy", J.astype(np.float32))
        print(
            n,
            "| own",
            [round(float(np.diag(j).mean()), 2) for j in J],
            "| others, sum",
            [round(float(j[~eye].sum() / N), 2) for j in J],
            "| j downstream",
            [round(float(j[D].mean()), 3) for j in J],
            "upstream",
            [round(float(j[U].mean()), 3) for j in J],
            "ratio",
            [round(float(j[D].mean() / j[U].mean()), 1) for j in J],
            flush=True,
        )
# Parts of V19 without information: how much the validation error rises
if part == "parts":
    from visu_predict.training import predict

    m, scaler, _ = load(f"v19_s{sys.argv[2]}")
    starts = data.val.starts.cpu().numpy()[::4]
    batches = list(data.val.at(starts, 64))
    blocks = {**{f"T{l + 1}": b for l, b in enumerate(m.temporal_layers)}, **{f"S{l + 1}": b for l, b in enumerate(m.spatial_layers)}}

    @torch.no_grad()
    def error():
        e, n = (0, 0)
        for b in batches:
            p = scaler.inverse_transform(m(b["x"], b["tod"], b["dow"]))
            ok = b["y"] != 0
            e += (p - b["y"]).abs()[ok].sum().item()
            n += ok.sum().item()
        return e / n

    full = error()
    print(f"seed {sys.argv[2]}: validation error on {len(starts)} windows {full:.4f}")

    def without(attn, head, how):
        """how = 'off': the head adds nothing; 'even': it looks everywhere alike."""
        old = attn.forward

        def forward(x, bias=None):
            *lead, L, D = x.shape
            x2 = x.reshape(-1, L, D)
            q, k, v = attn.qkv(x2).view(x2.shape[0], L, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=attn.scale)
            out[:, head] = 0 if how == "off" else v[:, head].mean(-2, keepdim=True)
            return attn.proj(out.transpose(1, 2).reshape(*lead, L, D))

        attn.forward = forward
        e = error()
        attn.forward = old
        return e - full

    for how in ("off", "even"):
        print(f"  one head {('switched off' if how == 'off' else 'looking everywhere alike')}: error rises by")
        for name, block in blocks.items():
            print(f"    {name}", [round(without(block.attn, h, how), 3) for h in range(4)], flush=True)
    keep = {n: getattr(m, n).weight.data.clone() for n in ("tod_embedding", "dow_embedding")}
    a = m.adaptive_embedding.data.clone()
    for n, words in (("tod_embedding", "time of day"), ("dow_embedding", "weekday")):
        w = getattr(m, n).weight
        w.data[:] = keep[n].mean(0)
        print(f"  without {words}: +{error() - full:.3f}")
        w.data[:] = keep[n]
    m.adaptive_embedding.data[:] = a.mean(1, keepdim=True)
    print(f"  without the vector of each sensor: +{error() - full:.3f}")
    m.adaptive_embedding.data[:] = a
    for name, layers in (("all temporal attention even", m.temporal_layers), ("all spatial attention even", m.spatial_layers)):
        old = [l.attn.forward for l in layers]
        for l in layers:

            def forward(x, bias=None, attn=l.attn):
                *lead, L, D = x.shape
                x2 = x.reshape(-1, L, D)
                v = attn.qkv(x2).view(x2.shape[0], L, 3, attn.num_heads, attn.head_dim)[:, :, 2]
                return attn.proj(v.mean(1, keepdim=True).expand(-1, L, -1, -1).reshape(*lead, L, D))

            l.attn.forward = forward
        print(f"  {name}: +{error() - full:.3f}", flush=True)
        for l, f in zip(layers, old):
            l.attn.forward = f
