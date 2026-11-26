"""Reproducible supervised distance fitting and checkpoint-backed inference."""
from __future__ import annotations

import json
from pathlib import Path
import random
import time
import tomllib

import numpy as np
import torch
from torch.nn import functional as F

from .dataset import load_dataset
from .graph import ConnectomeGraph
from .models import choose_device, make_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def graph_to_checkpoint(graph: ConnectomeGraph | None):
    if graph is None:
        return None
    return {**{name: torch.from_numpy(getattr(graph, name).copy()) for name in
                ("node_ids", "sources", "targets", "counts", "signs")},
            "metadata": graph.metadata}


def graph_from_checkpoint(data):
    if data is None:
        return None
    return ConnectomeGraph(*(data[name].numpy() for name in
                             ("node_ids", "sources", "targets", "counts", "signs")),
                           data["metadata"])


@torch.no_grad()
def predict(model, states: np.ndarray, device, batch_size: int | None = None) -> np.ndarray:
    model.eval()
    target_device = torch.device(device)
    use_fp16 = (target_device.type == "cuda"
                and hasattr(model, "forward_fp16")
                and getattr(model, "propagation", None) == "dense")
    chunk = (4096 if use_fp16 else 2048 if target_device.type == "cuda" else 256) if batch_size is None else batch_size
    if chunk < 1:
        raise ValueError("batch_size must be positive")
    if not len(states):
        return np.empty(0, dtype=np.float32)
    infer = model.forward_fp16 if use_fp16 else model
    results = []
    for start in range(0, len(states), chunk):
        tensor = torch.as_tensor(states[start:start + chunk], dtype=torch.uint8, device=target_device)
        results.append(infer(tensor).cpu().numpy())
    return results[0] if len(results) == 1 else np.concatenate(results)


def distance_metrics(model, data: dict, split: str, device) -> dict:
    indices = data[split]
    prediction = predict(model, data["states"][indices], device)
    truth = data["distances"][indices]
    error = prediction - truth
    return {
        "split": split, "states": len(indices),
        "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
        "per_depth_mae": {
            str(int(depth)): float(np.abs(error[truth == depth]).mean())
            for depth in np.unique(truth)},
        "per_depth_states": {str(int(depth)): int((truth == depth).sum()) for depth in np.unique(truth)},
        "per_depth_rmse": {str(int(depth)): float(np.sqrt((error[truth == depth] ** 2).mean()))
                           for depth in np.unique(truth)},
    }


def train(config_path: str | Path, device_override: str | None = None,
          epochs_override: int | None = None, output_override: str | None = None) -> dict:
    with Path(config_path).open("rb") as handle:
        config = tomllib.load(handle)
    settings = config["training"]
    epochs = epochs_override if epochs_override is not None else settings.get("epochs", 30)
    if epochs < 1 or settings.get("batch_size", 128) < 1:
        raise ValueError("epochs and batch_size must be positive")
    seed = settings.get("seed", 42)
    seed_everything(seed)
    torch.set_num_threads(settings.get("cpu_threads", 4))
    device = choose_device(device_override or settings.get("device", "auto"))
    precision = settings.get("matmul_precision", "highest")
    if precision not in ("highest", "high", "medium"):
        raise ValueError("matmul_precision must be highest, high or medium")
    torch.set_float32_matmul_precision(precision)
    data = load_dataset(config["data"]["dataset"])
    model_config = dict(config["model"])
    kind = model_config.pop("kind")
    graph_path = model_config.pop("graph", None)
    graph = ConnectomeGraph.load(graph_path) if graph_path else None
    model = make_model(kind, model_config, graph).to(device)
    output = Path(output_override or settings["output"])
    if (output / "best.pt").exists():
        raise ValueError(f"Checkpoint already exists at {output}. Use --output for a new run directory.")
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=settings.get("learning_rate", 0.001))
    train_ids = data["train"]
    rng = np.random.default_rng(seed)
    probability = None
    if settings.get("balance_depth", True):
        labels = data["distances"][train_ids].astype(int)
        counts = np.bincount(labels)
        probability = 1.0 / counts[labels]
        probability /= probability.sum()
    manifest = {
        "config": config, "seed": seed, "device": str(device),
        "torch_version": str(torch.__version__), "dataset": data["metadata"],
        "graph": graph.summary() if graph else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "epochs": epochs, "output": str(output.resolve()),
        "learning": "supervised exact shallow distances, not reinforcement learning",
    }
    if graph is not None:
        from .diagnostics import inspect_graph
        manifest["connectivity"] = inspect_graph(graph, model.internal_steps, len(model.input_nodes),
                                                  model.input_nodes.cpu().numpy(), model.output_nodes.cpu().numpy())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"event": "start", **manifest}, ensure_ascii=True), flush=True)
    best_mae, history = float("inf"), []
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        model.train()
        order = (rng.choice(train_ids, len(train_ids), replace=True, p=probability)
                 if probability is not None else rng.permutation(train_ids))
        total, items = 0.0, 0
        batch_size = settings.get("batch_size", 128)
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            states = torch.tensor(data["states"][indices], dtype=torch.uint8, device=device)
            truth = torch.tensor(data["distances"][indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(states), truth)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; stop instead of saving an invalid model")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            items += len(indices)
        validation = distance_metrics(model, data, "val", device)
        record = {"epoch": epoch, "train_mse": total / items,
                  "val_mae": validation["mae"], "seconds": time.perf_counter() - start_time}
        history.append(record)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if validation["mae"] < best_mae:
            best_mae = validation["mae"]
            checkpoint = {
                "format_version": 1, "kind": kind, "model_args": model_config,
                "graph": graph_to_checkpoint(graph),
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "epoch": epoch, "val_mae": best_mae,
                "dataset_sha256": data["metadata"]["sha256"], "seed": seed,
                "dataset_split_sha256": data["metadata"]["split_sha256"],
            }
            torch.save(checkpoint, output / "best.pt")
    result = {"best_val_mae": best_mae, "epochs": epochs,
              "checkpoint": str((output / "best.pt").resolve()),
              "graph_source": graph.metadata["source"] if graph else "MLP baseline",
              "seconds": time.perf_counter() - start_time}
    result["training_states_per_second"] = len(train_ids) * epochs / result["seconds"]
    result["peak_cuda_memory_mib"] = (torch.cuda.max_memory_allocated(device) / 2**20
                                       if device.type == "cuda" else None)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_checkpoint(path: str | Path, device_name: str = "auto"):
    device = choose_device(device_name)
    torch.set_num_threads(4)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    graph = graph_from_checkpoint(checkpoint["graph"])
    model = make_model(checkpoint["kind"], checkpoint["model_args"], graph)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    if device.type == "cuda" and checkpoint["model_args"].get("propagation") == "dense":
        torch.set_float32_matmul_precision("high")
    return model, device, checkpoint


def evaluate(checkpoint_path: str | Path, dataset_path: str | Path,
             device_name: str = "auto", solver_samples: int = 0,
             max_expansions: int = 5000, max_seconds: float = 5.0,
             split: str = "test") -> dict:
    from .search import solve
    data = load_dataset(dataset_path)
    model, device, checkpoint = load_checkpoint(checkpoint_path, device_name)
    if data["metadata"]["sha256"] != checkpoint["dataset_sha256"]:
        raise ValueError("Evaluation dataset differs from the checkpoint's recorded dataset")
    if (checkpoint.get("dataset_split_sha256") is not None
            and data["metadata"]["split_sha256"] != checkpoint["dataset_split_sha256"]):
        raise ValueError("Evaluation split differs from the checkpoint's recorded split")
    if solver_samples < 0:
        raise ValueError("solver_samples must be nonnegative")
    result = distance_metrics(model, data, split, device)
    result["graph_source"] = (checkpoint["graph"]["metadata"]["source"]
                              if checkpoint["graph"] else "MLP baseline")
    if solver_samples:
        samples = data[split][:solver_samples]
        results = []
        for index in samples:
            outcome = solve(data["states"][index],
                            heuristic=lambda states: predict(model, states, device),
                            heuristic_name=result["graph_source"],
                            max_expansions=max_expansions, max_seconds=max_seconds)
            results.append({"exact_distance": int(data["distances"][index]), **outcome.to_dict()})
        result["solver"] = {
            "samples": len(results), "solved": sum(row["solved"] for row in results),
            "max_expansions": max_expansions, "max_seconds_per_cube": max_seconds,
            "results": results,
        }
    return result
