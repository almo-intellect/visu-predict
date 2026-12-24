"""
D2STGNN (Shao et al., VLDB 2022, https://arxiv.org/abs/2206.09112), a second model beside V19.

V19 compares all steps and all sensors with attention and forecasts all steps at once.
D2STGNN follows the road graph and moves through time step by step, so its errors
differ and it can be averaged with V19. It needs the adjacency matrix of the roads.

Each of its layers splits the signal of every sensor in two:

* **Diffusion**, what spreads between sensors. A gate (time of day, weekday, sensor) lets
  that part pass, and graph convolutions over 3 steps model it. They use three graphs: one
  learned for all windows, and two made from each window, for the traffic upstream and
  downstream along the roads.
* **Inherent**, what is left after subtracting it: the traffic of the sensor itself, modelled
  by a recurrent unit followed by attention along time. What this finds is subtracted too,
  before the next layer.

Both parts are carried on into the future, one state for every 3 forecast steps, and the
forecast is made from the sum over all layers.

Re-implemented after the authors' code (https://github.com/zezhishao/D2STGNN, commit 82c2d38,
and its copy in BasicTS, https://github.com/GestaltCogTeam/BasicTS, Apache License 2.0). With
the same weights it gives the same forecasts and gradients. Three things are done differently,
without changing the result: a graph is multiplied once with the sum over the 3 steps, not with
three copies of itself; the recurrent unit runs through whole sequences at once; layers that the
original creates but never uses are left out.
"""

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Subtract

KERNEL = 3      # input steps of one graph convolution
CHUNK = 3       # forecast steps made from one future state


def road_shares(adj: np.ndarray) -> torch.Tensor:
    """(2, N, N): for sensor i (row), the share it gets of all that leaves the upstream sensor j
    (column), and the share it has in all that reaches the downstream sensor j."""
    a = torch.as_tensor(np.asarray(adj), dtype=torch.float32)
    return torch.stack([torch.nan_to_num(roads / roads.sum(1, keepdim=True), nan=0.0, posinf=0.0).T for roads in (a, a.T)])


def one_and_two_hops(graph: torch.Tensor) -> torch.Tensor:
    """(..., N, N) -> (..., 2, N, N): one and two steps along the graph, without ending at the start."""
    others = 1 - torch.eye(graph.shape[-1], dtype=graph.dtype, device=graph.device)
    return torch.stack([graph, graph @ graph], dim=-3) * others


class WindowGraphs(nn.Module):
    """Two graphs for every window, upstream and downstream: attention between the sensors, from their
    last hour, the time and their embeddings, times the :func:`road_shares`."""

    def __init__(self, adj: np.ndarray, in_steps: int, dim: int, sensor_dim: int, calendar_dim: int,
                 dropout: float) -> None:
        super().__init__()
        # the tiny number keeps a sensor without roads from dividing by zero
        self.register_buffer("roads", road_shares(adj) + 1e-7, persistent=False)
        self.series = nn.Sequential(nn.Linear(in_steps, 2 * dim), nn.ReLU(), nn.BatchNorm1d(2 * dim), nn.Dropout(dropout),
                                    nn.Linear(2 * dim, dim))
        features = dim + 2 * calendar_dim + sensor_dim
        self.query, self.key = (nn.Linear(features, dim, bias=False) for _ in range(2))

    def forward(self, readings: torch.Tensor, calendar: torch.Tensor, sensors: torch.Tensor) -> torch.Tensor:
        """``readings`` (B, T, N), ``calendar`` of the last step (B, N, 2C) and the embeddings of the
        sensors for the two graphs (2, N, S) -> (B, 4, N, N), one and two hops for each graph."""
        B, T, N = readings.shape
        series = self.series(readings.transpose(1, 2).reshape(B * N, T)).view(B, N, -1)
        x = torch.cat([series.expand(2, -1, -1, -1), calendar.expand(2, -1, -1, -1),
                       sensors[:, None].expand(-1, B, -1, -1)], dim=-1)                         # (2, B, N, features)
        q, k = self.query(x), self.key(x)
        graphs = self.roads[:, None] * torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        graphs = one_and_two_hops(graphs / graphs.sum(-1, keepdim=True))                        # (2, B, 2, N, N)
        return graphs.transpose(0, 1).flatten(1, 2)


class DiffusionBlock(nn.Module):
    """What spreads between sensors: graph convolutions over windows of ``KERNEL`` steps."""

    def __init__(self, dim: int, num_graphs: int, forecast_dim: int, future_states: int, dropout: float) -> None:
        super().__init__()
        self.future_states = future_states
        self.mix = nn.Linear(KERNEL * dim, KERNEL * dim, bias=False)
        self.update = nn.Linear((1 + num_graphs) * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.forecast = nn.Linear(dim, forecast_dim)

    def convolve(self, x: torch.Tensor, graphs: torch.Tensor) -> torch.Tensor:
        """(B, T, N, D) and the graphs (B, G, N, N) -> (B, T - KERNEL + 1, N, D)"""
        windows = x.unfold(1, KERNEL, 1).transpose(-1, -2)                                      # (B, T', N, KERNEL, D)
        B, T, N, _, D = windows.shape
        # a graph is the same for all steps of a window, so it can be multiplied with their sum
        total = F.relu(self.mix(windows.flatten(-2))).view(B, T, N, KERNEL, D).sum(-2)
        spread = graphs.flatten(1, 2) @ total.transpose(1, 2).flatten(2)                        # (B, G * N, T' * D)
        spread = spread.view(B, -1, N, T, D).permute(0, 3, 2, 1, 4).flatten(-2)                 # (B, T', N, G * D)
        return self.dropout(self.update(torch.cat([total / KERNEL, spread], dim=-1)))

    def forward(self, x: torch.Tensor, graphs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (B, T, N, D) -> what it finds (B, T - KERNEL + 1, N, D) and its part of the forecast
        (B, future_states, N, forecast_dim)."""
        found = self.convolve(x, graphs)
        states = torch.cat([x[:, 1 - KERNEL:], found[:, -1:]], dim=1)
        for _ in range(self.future_states - 1):
            states = torch.cat([states, self.convolve(states[:, -KERNEL:], graphs)], dim=1)
        return found, self.forecast(states[:, KERNEL - 1:])


class InherentBlock(nn.Module):
    """The traffic of each sensor itself: a recurrent unit, then attention along time."""

    def __init__(self, dim: int, num_heads: int, forecast_dim: int, future_states: int, max_steps: int,
                 dropout: float) -> None:
        super().__init__()
        self.num_heads, self.future_states = num_heads, future_states
        self.gru = nn.GRU(dim, dim)
        self.query, self.key_value, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        bound = math.sqrt(6 / (4 * dim))                # start weights of nn.MultiheadAttention, used by the authors
        for layer in (self.query, self.key_value):
            nn.init.uniform_(layer.weight, -bound, bound)
        for layer in (self.query, self.key_value, self.out):
            nn.init.zeros_(layer.bias)
        self.dropout = nn.Dropout(dropout)
        self.forecast = nn.Linear(dim, forecast_dim)
        angle = torch.arange(max_steps)[:, None] * torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        self.register_buffer("position", torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(1)[:, None],
                             persistent=False)          # (max_steps, 1, D)

    def recur(self, x: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        # at full precision, also when the rest is trained in bf16
        dtype = self.gru.weight_ih_l0.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.gru(x.to(dtype), None if state is None else state.to(dtype))[0]

    def attend(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Attention of ``x`` (Q, S, D) to ``memory`` (M, S, D), separately for each of the S series."""
        def heads(z: torch.Tensor) -> torch.Tensor:
            return z.unflatten(-1, (self.num_heads, -1)).permute(1, 2, 0, 3)                    # (S, H, steps, D / H)

        # written out, because PyTorch's fused kernels are made for long sequences: with these few steps they
        # took two thirds of the training time
        key, value = self.key_value(memory).chunk(2, dim=-1)
        weights = heads(self.query(x)) @ heads(key).transpose(-1, -2) / math.sqrt(key.shape[-1] / self.num_heads)
        found = self.dropout(weights.softmax(dim=-1)) @ heads(value)
        return self.dropout(self.out(found.permute(2, 0, 1, 3).flatten(-2)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (B, T, N, D) -> what it finds (B, T, N, D) and its part of the forecast
        (B, future_states, N, forecast_dim)."""
        B, T, N, _ = x.shape

        def by_window(z: torch.Tensor) -> torch.Tensor:
            return z.unflatten(1, (B, N)).transpose(0, 1)

        states = self.dropout(self.recur(x.transpose(0, 1).flatten(1, 2)))                      # (T, B * N, D)
        states = self.dropout(states + self.position[:T])
        found = self.attend(states, states)
        ahead = [found[-1:]]
        for _ in range(self.future_states - 1):
            new = self.recur(ahead[-1], states[-1:])
            # as in the original, the old states get their position (and dropout) once more
            states = self.dropout(torch.cat([states, new]) + self.position[:len(states) + 1])
            ahead.append(self.attend(new, states))
        return by_window(found), self.forecast(by_window(torch.cat(ahead)))


class DecoupledLayer(nn.Module):
    """Splits the signal into its diffusion and its inherent part, and passes on what neither explains."""

    def __init__(self, dim: int, key_dim: int, num_graphs: int, num_heads: int, forecast_dim: int, future_states: int,
                 max_steps: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(key_dim, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.diffusion = DiffusionBlock(dim, num_graphs, forecast_dim, future_states, dropout)
        self.inherent = InherentBlock(dim, num_heads, forecast_dim, future_states, max_steps, dropout)
        self.without_diffusion, self.without_inherent = Subtract(dim), Subtract(dim)

    def forward(self, x: torch.Tensor, key: torch.Tensor, graphs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (B, T, N, D) and ``key`` (B, at least T, N, K) -> the rest (B, T - KERNEL + 1, N, D) and the
        layer's part of the forecast (B, future_states, N, forecast_dim)."""
        found, spreading = self.diffusion(self.gate(key[:, -x.shape[1]:]) * x, graphs)
        x = self.without_diffusion(x[:, -found.shape[1]:], found)
        found, own = self.inherent(x)
        return self.without_inherent(x, found), spreading + own


class D2STGNN(nn.Module):
    """Decoupled dynamic spatial-temporal graph network. The defaults are the authors' settings for METR-LA;
    for PEMS-BAY they use ``sensor_dim`` and ``calendar_dim`` 12 (``visu-predict train`` chooses them by dataset).

    Inputs and output are those of :class:`visu_predict.model.STTransformer`. ``exo`` must be None. Of history
    lags, the graphs of a window use none. The constructor arguments (except ``adj``) are kept in ``self.config``.
    """

    def __init__(
        self,
        num_nodes: int,
        adj: np.ndarray | None = None,
        in_steps: int = 12,
        out_steps: int = 12,
        steps_per_day: int = 288,
        num_day_types: int = 7,
        input_dim: int = 1,
        dim: int = 32,
        sensor_dim: int = 10,
        calendar_dim: int = 10,
        num_layers: int = 5,
        num_heads: int = 4,
        forecast_dim: int = 256,
        head_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if adj is None:
            raise ValueError("D2STGNN needs an adjacency matrix")
        if in_steps <= num_layers * (KERNEL - 1):
            raise ValueError(f"every layer shortens the input by {KERNEL - 1} steps, so {num_layers} layers need more "
                             f"than {num_layers * (KERNEL - 1)} input steps, not {in_steps}")
        if out_steps % CHUNK:
            raise ValueError(f"the forecast is made in pieces of {CHUNK} steps, so out_steps cannot be {out_steps}")
        self.config: dict[str, Any] = {
            "num_nodes": num_nodes, "in_steps": in_steps, "out_steps": out_steps, "steps_per_day": steps_per_day,
            "num_day_types": num_day_types, "input_dim": input_dim, "dim": dim, "sensor_dim": sensor_dim,
            "calendar_dim": calendar_dim, "num_layers": num_layers, "num_heads": num_heads,
            "forecast_dim": forecast_dim, "head_dim": head_dim, "dropout": dropout,
        }
        future_states = out_steps // CHUNK
        self.input_proj = nn.Linear(input_dim, dim)
        self.tod_embedding = nn.Embedding(steps_per_day, calendar_dim)
        self.dow_embedding = nn.Embedding(num_day_types, calendar_dim)
        self.sensor_embeddings = nn.Parameter(torch.empty(2, num_nodes, sensor_dim))
        for table in (self.tod_embedding.weight, self.dow_embedding.weight, *self.sensor_embeddings.data):
            nn.init.xavier_uniform_(table)
        self.window_graphs = WindowGraphs(adj, in_steps, dim, sensor_dim, calendar_dim, dropout)
        self.layers = nn.ModuleList([
            DecoupledLayer(dim, 2 * (calendar_dim + sensor_dim), 6, num_heads, forecast_dim, future_states,
                           in_steps - KERNEL + future_states, dropout) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(forecast_dim, head_dim), nn.ReLU(), nn.Linear(head_dim, CHUNK))

    def forward(self, x: torch.Tensor, tod: torch.Tensor, dow: torch.Tensor,
                exo: torch.Tensor | None = None) -> torch.Tensor:
        if exo is not None:
            raise ValueError("D2STGNN has no input for weather")
        B, T, N, _ = x.shape
        calendar = torch.cat([self.tod_embedding(tod), self.dow_embedding(dow)], dim=-1)[:, :, None].expand(-1, -1, N, -1)
        first, second = self.sensor_embeddings
        key = torch.cat([calendar, first.expand(B, T, -1, -1), second.expand(B, T, -1, -1)], dim=-1)
        learned = one_and_two_hops(torch.softmax(F.relu(first @ second.T), dim=1))
        graphs = torch.cat([self.window_graphs(x[..., 0], calendar[:, -1], self.sensor_embeddings.flip(0)),
                            learned.expand(B, -1, -1, -1)], dim=1)                              # (B, 6, N, N)

        rest, ahead = self.input_proj(x), []            # what the last layer leaves is not used, as in the original
        for layer in self.layers:
            rest, part = layer(rest, key, graphs)
            ahead.append(part)
        # in fp32, like the output head of STTransformer
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.head(sum(ahead).to(self.sensor_embeddings.dtype))                        # (B, states, N, CHUNK)
        return out.transpose(2, 3).flatten(1, 2)                                                # (B, out_steps, N)
