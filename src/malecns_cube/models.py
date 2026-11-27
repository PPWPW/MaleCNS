"""Small adapters plus fixed-topology, trainable sparse recurrent dynamics."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .graph import ConnectomeGraph, select_ports


def encode_states(states: torch.Tensor) -> torch.Tensor:
    return F.one_hot(states.long(), num_classes=6).flatten(start_dim=1).float()


class MLPValue(nn.Module):
    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(324, hidden_size), nn.ReLU(),
                                 nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                                 nn.Linear(hidden_size, 1), nn.Softplus())

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(encode_states(states)).squeeze(-1)


class ConnectomeValue(nn.Module):
    def __init__(self, graph: ConnectomeGraph, internal_steps: int = 4,
                 ports: int = 16, freeze_recurrent: bool = False,
                 input_body_ids: list[int] | None = None, output_body_ids: list[int] | None = None,
                 encoder_hidden: int = 0, readout_hidden: int = 0, propagation: str = "sparse"):
        super().__init__()
        graph.validate()
        torch.sparse.check_sparse_tensor_invariants.enable()
        if internal_steps < 1 or ports < 1:
            raise ValueError("internal_steps and ports must be positive")
        if (type(encoder_hidden) is not int or encoder_hidden < 0
                or type(readout_hidden) is not int or readout_hidden < 0
                or propagation not in ("sparse", "dense")):
            raise ValueError("Adapter hidden sizes must be nonnegative integers; propagation must be sparse or dense")
        self.internal_steps = internal_steps
        self.propagation = propagation
        n = len(graph.node_ids)
        inputs, outputs = select_ports(graph, ports)
        if (input_body_ids is None) != (output_body_ids is None):
            raise ValueError("Explicit input and output body IDs must be supplied together")
        if input_body_ids is not None:
            lookup = {int(body): i for i, body in enumerate(graph.node_ids)}
            try:
                inputs = np.array([lookup[int(body)] for body in input_body_ids], dtype=np.int64)
                outputs = np.array([lookup[int(body)] for body in output_body_ids], dtype=np.int64)
            except KeyError as error:
                raise ValueError(f"Adapter body ID missing from graph: {error}") from error
            if (len(inputs) != len(outputs) or len(inputs) < 1
                    or len(np.unique(np.concatenate([inputs, outputs]))) != 2 * len(inputs)):
                raise ValueError("Adapters must have equal nonempty disjoint unique input/output IDs")
        ports = len(inputs)
        incoming = np.bincount(graph.targets, weights=graph.counts, minlength=n)
        self.register_buffer("input_nodes", torch.tensor(inputs, dtype=torch.long))
        self.register_buffer("output_nodes", torch.tensor(outputs, dtype=torch.long))
        self.register_buffer("indices", torch.tensor(np.stack([graph.targets, graph.sources]), dtype=torch.long))
        normalized = graph.counts / np.maximum(incoming[graph.targets], 1)
        self.register_buffer("base_weights", torch.tensor(
            normalized * graph.signs[graph.sources] * 0.5, dtype=torch.float32))
        self.edge_logscale = nn.Parameter(torch.zeros(len(graph.sources)))
        self.bias = nn.Parameter(torch.full((n,), 0.01))
        self.alpha_logit = nn.Parameter(torch.zeros(n))
        self.encoder = (nn.Sequential(nn.Linear(324, encoder_hidden), nn.ReLU(),
                                      nn.Linear(encoder_hidden, ports))
                        if encoder_hidden else nn.Linear(324, ports))
        self.readout = (nn.Sequential(nn.Linear(ports, readout_hidden), nn.ReLU(),
                                      nn.Linear(readout_hidden, 1))
                        if readout_hidden else nn.Linear(ports, 1))
        self.nodes = n
        if freeze_recurrent:
            for parameter in (self.edge_logscale, self.bias, self.alpha_logit):
                parameter.requires_grad_(False)

    def connection_weights(self) -> torch.Tensor:
        scale = (F.softplus(self.edge_logscale) + 1e-6) / (math.log(2) + 1e-6)
        return self.base_weights * scale

    def connection_matrix(self) -> torch.Tensor:
        if not torch.is_grad_enabled():
            cache_key = (
                self.propagation,
                self.edge_logscale.device,
                self.edge_logscale.data_ptr(),
                self.edge_logscale._version,
                self.base_weights.data_ptr(),
                self.base_weights._version,
                self.indices.data_ptr(),
                self.indices._version,
            )
            cached = self.__dict__.get("_eval_matrix_cache")
            if cached is not None and cached[0] == cache_key:
                return cached[1]
        weights = self.connection_weights()
        if self.propagation == "dense":
            # Only the original edges have parameters. Absent edges stay zero;
            # dense storage enables GPU matrix multiplication without rewiring.
            matrix = weights.new_zeros((self.nodes, self.nodes)).index_put(
                (self.indices[0], self.indices[1]), weights)
        else:
            matrix = torch.sparse_coo_tensor(
                self.indices, weights, (self.nodes, self.nodes), check_invariants=True).coalesce()
        if not torch.is_grad_enabled():
            self.__dict__["_eval_matrix_cache"] = (cache_key, matrix)
        return matrix

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        encoded = F.softplus(self.encoder(encode_states(states)))
        drive = encoded.new_zeros((len(states), self.nodes)).index_copy(1, self.input_nodes, encoded)
        activity = torch.zeros_like(drive)  # every state starts independently
        alpha = torch.sigmoid(self.alpha_logit)
        matrix = self.connection_matrix()
        for _ in range(self.internal_steps):
            recurrent = (matrix @ activity.T if self.propagation == "dense"
                         else torch.sparse.mm(matrix, activity.T)).T
            updated = F.relu(recurrent + drive + self.bias).clamp(max=5.0)
            activity = (1 - alpha) * activity + alpha * updated
        return F.softplus(self.readout(activity[:, self.output_nodes])).squeeze(-1)

    @torch.no_grad()
    def trace_states(self, states: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return scalar value estimates plus per-wave neuron activities for visualization."""
        encoded = F.softplus(self.encoder(encode_states(states)))
        drive = encoded.new_zeros((len(states), self.nodes)).index_copy(1, self.input_nodes, encoded)
        waves: list[torch.Tensor] = [drive.clamp(max=5.0)]
        activity = torch.zeros_like(drive)
        alpha = torch.sigmoid(self.alpha_logit)
        matrix = self.connection_matrix()
        for _ in range(self.internal_steps):
            recurrent = (matrix @ activity.T if self.propagation == "dense"
                         else torch.sparse.mm(matrix, activity.T)).T
            updated = F.relu(recurrent + drive + self.bias).clamp(max=5.0)
            activity = (1 - alpha) * activity + alpha * updated
            waves.append(activity)
        values = F.softplus(self.readout(activity[:, self.output_nodes])).squeeze(-1)
        return values, waves

    @torch.no_grad()
    def forward_fp16(self, states: torch.Tensor) -> torch.Tensor:
        """Standard FP16 TensorCore inference for dense CUDA evaluation."""
        if self.propagation != "dense" or not states.is_cuda:
            return self.forward(states)
        cache_key = (
            self.edge_logscale.device,
            self.edge_logscale.data_ptr(),
            self.edge_logscale._version,
            self.base_weights.data_ptr(),
            self.base_weights._version,
            self.indices.data_ptr(),
            self.indices._version,
            self.alpha_logit.data_ptr(),
            self.alpha_logit._version,
            self.bias.data_ptr(),
            self.bias._version,
        )
        cached = self.__dict__.get("_fp16_eval_cache")
        if cached is None or cached[0] != cache_key:
            matrix_t16 = self.connection_matrix().T.half().contiguous()
            alpha32 = torch.sigmoid(self.alpha_logit)
            alpha16 = alpha32.half()
            one_minus_alpha16 = (1.0 - alpha32).half()
            bias16 = self.bias.half()
            eye16 = torch.eye(6, dtype=torch.float16, device=states.device)
            cached = (cache_key, matrix_t16, alpha16, one_minus_alpha16, bias16, eye16)
            self.__dict__["_fp16_eval_cache"] = cached
        _, matrix_t16, alpha16, one_minus_alpha16, bias16, eye16 = cached
        with torch.amp.autocast("cuda", dtype=torch.float16):
            encoded = F.softplus(self.encoder(eye16[states.long()].flatten(1))).half()
        drive = encoded.new_zeros((len(states), self.nodes))
        drive[:, self.input_nodes] = encoded
        drive_bias = drive + bias16
        activity = torch.zeros_like(drive)
        for _ in range(self.internal_steps):
            updated = F.relu(torch.addmm(drive_bias, activity, matrix_t16)).clamp_(max=5.0)
            activity.mul_(one_minus_alpha16).addcmul_(alpha16, updated)
        return F.softplus(self.readout(activity[:, self.output_nodes].float())).squeeze(-1)


def make_model(kind: str, args: dict, graph: ConnectomeGraph | None = None) -> nn.Module:
    if kind == "mlp":
        return MLPValue(**args)
    if kind == "connectome" and graph is not None:
        return ConnectomeValue(graph, **args)
    raise ValueError("kind must be mlp or connectome; connectome requires an explicit graph")


def choose_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested, but unavailable in this Python environment")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    return torch.device(device)
