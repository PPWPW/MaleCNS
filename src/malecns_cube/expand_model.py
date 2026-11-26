"""Auditable CPU warm starts on a larger, original MaleCNS connectome.

This module creates untrained initialization checkpoints, never deployment
models. Existing body IDs, adapter ports, signs and effective old edges survive.
New real edges still change the recurrent function and require further training.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .graph import ConnectomeGraph
from .models import make_model
from .project import validate_project_checkpoint
from .train import graph_from_checkpoint, graph_to_checkpoint, load_checkpoint


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _real_graph(graph: ConnectomeGraph) -> None:
    graph.validate()
    metadata = graph.metadata
    if (metadata.get("synthetic") is not False or metadata.get("control")
            or not str(metadata.get("source", "")).startswith("MaleCNS")):
        raise ValueError("Expansion requires an original real MaleCNS graph")
    if any(not np.issubdtype(value.dtype, np.integer)
           for value in (graph.node_ids, graph.sources, graph.targets)):
        raise ValueError("MaleCNS body IDs and edge indices must be integers")


def _hidden_size(adapter: nn.Module) -> int:
    if isinstance(adapter, nn.Linear):
        return 0
    if (isinstance(adapter, nn.Sequential) and len(adapter) == 3
            and isinstance(adapter[0], nn.Linear) and isinstance(adapter[1], nn.ReLU)
            and isinstance(adapter[2], nn.Linear)):
        return adapter[0].out_features
    raise ValueError("Expansion supports only linear or Linear/ReLU/Linear adapters")


def _requested_hidden(adapter: nn.Module, requested: int | None, label: str) -> int:
    old_hidden = _hidden_size(adapter)
    width = old_hidden if requested is None else requested
    if type(width) is not int or width < 0 or width < old_hidden:
        raise ValueError(f"{label} hidden size must preserve or increase the old width")
    if isinstance(adapter, nn.Linear) and width and width < 2 * adapter.out_features:
        raise ValueError(f"{label} linear-to-ReLU expansion needs at least {2 * adapter.out_features} hidden units")
    return width


@torch.no_grad()
def _copy_adapter(old: nn.Module, new: nn.Module, *, role: str = "encoder") -> None:
    if isinstance(old, nn.Linear) and isinstance(new, nn.Linear):
        if old.in_features == new.in_features and old.out_features == new.out_features:
            new.load_state_dict(old.state_dict())
            return
        if role == "encoder":
            new.weight[:old.out_features].copy_(old.weight)
            new.bias[:old.out_features].copy_(old.bias)
            new.weight[old.out_features:].mul_(0.05)
            new.bias[old.out_features:].fill_(-8.0)
        else:
            new.weight.zero_()
            new.weight[:, :old.in_features].copy_(old.weight)
            new.bias.copy_(old.bias)
    elif isinstance(old, nn.Sequential) and isinstance(new, nn.Sequential):
        width = old[0].out_features
        if role == "encoder":
            old_ports = old[2].out_features
            new[0].weight[:width].copy_(old[0].weight)
            new[0].bias[:width].copy_(old[0].bias)
            new[0].weight[width:].mul_(0.2)
            new[2].weight[:old_ports].zero_()
            new[2].weight[:old_ports, :width].copy_(old[2].weight)
            new[2].bias[:old_ports].copy_(old[2].bias)
            if new[2].out_features > old_ports:
                new[2].weight[old_ports:].mul_(0.02)
                new[2].bias[old_ports:].fill_(-8.0)
        else:
            old_ports = old[0].in_features
            new[0].weight[:width].zero_()
            new[0].weight[:width, :old_ports].copy_(old[0].weight)
            new[0].bias[:width].copy_(old[0].bias)
            new[0].weight[width:].mul_(0.2)
            new[2].weight.zero_()
            new[2].weight[:, :width].copy_(old[2].weight)
            new[2].bias.copy_(old[2].bias)
    elif isinstance(old, nn.Linear) and isinstance(new, nn.Sequential):
        # ReLU(z) - ReLU(-z) == z embeds an arbitrary old linear adapter.
        width = old.out_features
        new[0].weight[:width].zero_()
        new[0].weight[:width, :old.in_features].copy_(old.weight)
        new[0].bias[:width].copy_(old.bias)
        new[0].weight[width:2 * width].zero_()
        new[0].weight[width:2 * width, :old.in_features].copy_(-old.weight)
        new[0].bias[width:2 * width].copy_(-old.bias)
        new[2].weight.zero_()
        identity = torch.eye(width, dtype=new[2].weight.dtype)
        new[2].weight[:width, :width].copy_(identity)
        new[2].weight[:width, width:2 * width].copy_(-identity)
        new[2].bias.zero_()
        if role == "encoder" and new[2].out_features > width:
            new[2].bias[width:].fill_(-8.0)
    else:
        raise ValueError("Adapter migration would remove a trained nonlinear layer")


def _expand_port_ids(graph: ConnectomeGraph, old_in_ids: list[int],
                     old_out_ids: list[int], requested_ports: int) -> tuple[list[int], list[int]]:
    extra = requested_ports - len(old_in_ids)
    if extra == 0:
        return old_in_ids, old_out_ids
    n = len(graph.node_ids)
    if extra < 0 or 2 * requested_ports > n:
        raise ValueError("Requested ports must be >= old ports and at most half the graph nodes")
    reserved = set(old_in_ids) | set(old_out_ids)
    outgoing = np.bincount(graph.sources, weights=graph.counts, minlength=n)
    incoming = np.bincount(graph.targets, weights=graph.counts, minlength=n)
    new_in = list(old_in_ids)
    for idx in np.argsort(-outgoing, kind="stable"):
        body = int(graph.node_ids[idx])
        if body not in reserved:
            new_in.append(body)
            reserved.add(body)
            if len(new_in) == requested_ports:
                break
    new_out = list(old_out_ids)
    for idx in np.argsort(-incoming, kind="stable"):
        body = int(graph.node_ids[idx])
        if body not in reserved:
            new_out.append(body)
            reserved.add(body)
            if len(new_out) == requested_ports:
                break
    if len(new_in) != requested_ports or len(new_out) != requested_ports:
        raise ValueError("Target graph lacks enough disjoint nodes for requested ports")
    return new_in, new_out


def expand_model(checkpoint_path: str | Path, graph_path: str | Path,
                 output_path: str | Path, encoder_hidden: int | None = None,
                 readout_hidden: int | None = None, new_edge_logscale: float = -2.0,
                 force: bool = False, ports: int | None = None) -> dict:
    """Create a trainable initialization checkpoint without evaluating/training it."""
    source = Path(checkpoint_path).expanduser().resolve()
    graph_path = Path(graph_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    card_path = output.with_suffix(".json")
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary_card = card_path.with_suffix(card_path.suffix + ".tmp")
    if (output.suffix.lower() != ".pt"
            or {output, card_path, temporary, temporary_card} & {source, graph_path}):
        raise ValueError("Expansion output must be a different .pt file and preserve both input files")
    if not force and (output.exists() or card_path.exists()):
        raise ValueError("Expansion output already exists; use --force to replace it")
    if (isinstance(new_edge_logscale, bool) or not isinstance(new_edge_logscale, (int, float))
            or not math.isfinite(new_edge_logscale)):
        raise ValueError("new_edge_logscale must be finite")
    source_hash, graph_hash = _file_hash(source), _file_hash(graph_path)
    old, _, saved = load_checkpoint(source, "cpu")
    if _file_hash(source) != source_hash:
        raise ValueError("Source checkpoint changed while loading; retry with a stable file")
    if saved.get("expansion_untrained"):
        raise ValueError("Expand a trained checkpoint, not another untrained expansion")
    validate_project_checkpoint(saved)
    old_graph = graph_from_checkpoint(saved["graph"])
    graph = ConnectomeGraph.load(graph_path)
    if _file_hash(graph_path) != graph_hash:
        raise ValueError("Target graph changed while loading; retry with a stable file")
    _real_graph(old_graph)
    _real_graph(graph)
    for key in ("dataset_sha256", "dataset_split_sha256"):
        value = saved.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("Source checkpoint must record both dataset and split fingerprints")
    # Checkpoint buffers must describe the embedded graph rather than a rewiring.
    indices = torch.tensor(np.stack([old_graph.targets, old_graph.sources]), dtype=torch.long)
    incoming = np.bincount(old_graph.targets, weights=old_graph.counts, minlength=len(old_graph.node_ids))
    base = torch.tensor(old_graph.counts / np.maximum(incoming[old_graph.targets], 1)
                        * old_graph.signs[old_graph.sources] * 0.5, dtype=torch.float32)
    if not torch.equal(old.indices, indices) or not torch.equal(old.base_weights, base):
        raise ValueError("Source checkpoint recurrent buffers disagree with its original graph")
    node_lookup = {int(body): index for index, body in enumerate(graph.node_ids)}
    missing = [int(body) for body in old_graph.node_ids if int(body) not in node_lookup]
    if missing:
        raise ValueError(f"Target graph omits old body IDs: {missing[:5]}")
    node_map = np.asarray([node_lookup[int(body)] for body in old_graph.node_ids], dtype=np.int64)
    if not np.array_equal(old_graph.signs, graph.signs[node_map]):
        raise ValueError("Target graph changes the fixed transmitter sign of an old body ID")
    edge_lookup = {(int(graph.node_ids[source_id]), int(graph.node_ids[target_id])): index
                   for index, (source_id, target_id) in enumerate(zip(graph.sources, graph.targets))}
    old_pairs = [(int(old_graph.node_ids[source_id]), int(old_graph.node_ids[target_id]))
                 for source_id, target_id in zip(old_graph.sources, old_graph.targets)]
    missing_edges = [pair for pair in old_pairs if pair not in edge_lookup]
    if missing_edges:
        raise ValueError(f"Target graph omits old real edges: {missing_edges[:5]}")
    edge_map = np.asarray([edge_lookup[pair] for pair in old_pairs], dtype=np.int64)
    input_indices, output_indices = old.input_nodes.cpu().numpy(), old.output_nodes.cpu().numpy()
    old_ports = len(input_indices)
    all_ports = np.concatenate([input_indices, output_indices])
    if (old_ports < 1 or len(output_indices) != old_ports or len(np.unique(all_ports)) != 2 * old_ports
            or np.any(all_ports < 0) or np.any(all_ports >= len(old_graph.node_ids))):
        raise ValueError("Source checkpoint adapters have invalid or overlapping ports")
    target_ports = old_ports if ports is None else ports
    if type(target_ports) is not int or target_ports < old_ports:
        raise ValueError("ports must be an integer >= source ports")
    in_ids, out_ids = _expand_port_ids(
        graph,
        [int(body) for body in old_graph.node_ids[input_indices]],
        [int(body) for body in old_graph.node_ids[output_indices]],
        target_ports,
    )
    args = {
        "internal_steps": old.internal_steps, "ports": target_ports, "freeze_recurrent": False,
        "input_body_ids": in_ids,
        "output_body_ids": out_ids,
        "encoder_hidden": _requested_hidden(old.encoder, encoder_hidden, "encoder"),
        "readout_hidden": _requested_hidden(old.readout, readout_hidden, "readout"),
        "propagation": old.propagation,
    }
    seed = saved.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        seed = 42
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = make_model("connectome", args, graph)
    with torch.no_grad():
        model.bias[node_map] = old.bias
        model.alpha_logit[node_map] = old.alpha_logit
        model.edge_logscale.fill_(new_edge_logscale)
        old_weights = old.connection_weights().detach()
        new_base = model.base_weights[edge_map]
        unchanged = new_base == old.base_weights
        migrated = old.edge_logscale.detach().clone()
        if (~unchanged).any():
            desired = old_weights[~unchanged].double() / new_base[~unchanged].double()
            positive = desired * (math.log(2) + 1e-6) - 1e-6
            if not torch.isfinite(positive).all() or (positive <= 0).any():
                raise ValueError("Changed incoming normalization cannot represent an old effective edge weight")
            migrated[~unchanged] = (positive + torch.log(-torch.expm1(-positive))).float()
        model.edge_logscale[edge_map] = migrated
        _copy_adapter(old.encoder, model.encoder, role="encoder")
        _copy_adapter(old.readout, model.readout, role="readout")
        retained = model.connection_weights()[edge_map]
        if (not torch.isfinite(model.edge_logscale).all()
                or not torch.allclose(retained, old_weights, rtol=2e-6, atol=1e-8)):
            raise ValueError("Expansion failed to preserve the old effective edge weights")
    state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in state_dict.values()):
        raise ValueError("Expansion produced non-finite initialization weights")
    provenance = {
        "format_version": 1, "source_checkpoint": str(source), "source_checkpoint_sha256": source_hash,
        "source_graph_sha256": old_graph.fingerprint(), "target_graph": str(graph_path),
        "target_graph_file_sha256": graph_hash, "target_graph_sha256": graph.fingerprint(),
        "source_metrics": {key: saved.get(key) for key in ("learning", "val_mae", "epoch", "step", "search_validation")},
        "source_nodes": len(old_graph.node_ids), "target_nodes": len(graph.node_ids),
        "source_edges": len(old_pairs), "target_edges": len(graph.sources),
        "retained_nodes": len(node_map), "retained_edges": len(edge_map),
        "new_edges": len(graph.sources) - len(edge_map), "new_edge_logscale": float(new_edge_logscale),
        "old_edge_max_abs_error": float(torch.max(torch.abs(retained - old_weights))),
        "old_encoder_hidden": _hidden_size(old.encoder), "old_readout_hidden": _hidden_size(old.readout),
        "initialization_seed": seed,
        "preservation": "old body IDs, adapter ports, fixed signs, node parameters and effective old edges",
        "usage": "untrained warm start; new graph function requires training and fresh validation before deployment",
    }
    payload = {
        "format_version": 1, "kind": "connectome", "model_args": args,
        "graph": graph_to_checkpoint(graph), "state_dict": state_dict,
        "dataset_sha256": saved["dataset_sha256"], "dataset_split_sha256": saved["dataset_split_sha256"],
        "seed": seed, "learning": "expansion_untrained warm-start initialization",
        "expansion_untrained": True, "expansion_provenance": provenance,
    }
    report = {
        "checkpoint": str(output), "initialization_card": str(card_path), "expansion_untrained": True,
        "model_args": args, "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "graph": graph.summary(), "expansion_provenance": provenance,
    }
    # Serialize audit metadata before touching output files.
    json.dumps(report, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, temporary)
    temporary.replace(output)
    report["checkpoint_sha256"] = _file_hash(output)
    temporary_card.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary_card.replace(card_path)
    return report
