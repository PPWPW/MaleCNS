"""Select and export the real MaleCNS inference model for the local project."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .cube import MOVES
from .train import graph_from_checkpoint, load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CANDIDATES = (
    "models/malecns-cube-xl.pt", "models/malecns-cube-large.pt", "models/malecns-cube.pt", "runs/course-value/best.pt", "runs/course-value-pilot/best.pt",
    "runs/course-supervised/best.pt", "runs/real-benchmark/real-seed42/best.pt",
)


def resolve_checkpoint(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {candidate}")
        return candidate
    for relative in MODEL_CANDIDATES:
        candidate = PROJECT_ROOT / relative
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("No trained MaleCNS model found. Run train with "
                            "configs/connectome-supervised.toml, or provide --checkpoint.")


def validate_project_checkpoint(saved: dict) -> None:
    if saved.get("expansion_untrained"):
        raise ValueError("Expanded initialization must be trained and validated before deployment")
    graph = saved.get("graph")
    metadata = graph.get("metadata", {}) if isinstance(graph, dict) else {}
    if (saved.get("kind") != "connectome" or metadata.get("synthetic") is not False
            or not str(metadata.get("source", "")).startswith("MaleCNS") or metadata.get("control")):
        raise ValueError("The project requires a trained model on an original real MaleCNS graph")
    for value in saved["state_dict"].values():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Model checkpoint contains non-finite weights")


def export_model(checkpoint_path: str | Path | None = None,
                 output_path: str | Path = "models/malecns-cube.pt", force: bool = False) -> dict:
    """Write portable inference weights and a model card, preserving topology."""
    source = resolve_checkpoint(checkpoint_path)
    output = Path(output_path).expanduser().resolve()
    card_path = output.with_suffix(".json")
    if output.suffix.lower() != ".pt" or source == output:
        raise ValueError("Export to a different .pt file, without overwriting the source checkpoint")
    if not force and (output.exists() or card_path.exists()):
        raise ValueError("Export already exists; use --force to replace the deployment model")
    model, _, saved = load_checkpoint(source, "cpu")
    validate_project_checkpoint(saved)
    graph = graph_from_checkpoint(saved["graph"])
    payload = {key: saved[key] for key in (
        "format_version", "kind", "model_args", "graph", "dataset_sha256", "dataset_split_sha256",
        "val_mae", "seed", "epoch", "step", "learning", "search_validation", "expansion_provenance") if key in saved}
    payload["state_dict"] = {key: value.detach().cpu().clone()
                             for key, value in model.state_dict().items()}
    payload["deployment"] = {"format_version": 1, "source_checkpoint_sha256":
                              hashlib.sha256(source.read_bytes()).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    card = {
        "format_version": 1, "model_file": output.name,
        "model_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_checkpoint": source.name, **payload["deployment"],
        "graph": graph.summary(), "model_args": saved["model_args"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input": "54 facelets, 6-colour one-hot encoding (324 dimensions)",
        "output": "nonnegative estimated HTM cost-to-go",
        "actions": list(MOVES), "metric": "face-turn / HTM",
        "learning": saved.get("learning", "supervised exact shallow distances"),
        "selected_epoch": saved.get("epoch"), "selected_step": saved.get("step"),
        "validation_mae": saved.get("val_mae"), "dataset_sha256": saved.get("dataset_sha256"),
        "dataset_split_sha256": saved.get("dataset_split_sha256"),
        "search_validation": saved.get("search_validation"),
        "expansion_provenance": saved.get("expansion_provenance"),
        "usage": "Learned heuristic plus bounded search; no shortest-path or deep-scramble guarantee",
    }
    temporary_card = card_path.with_suffix(".json.tmp")
    temporary_card.write_text(json.dumps(card, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary_card.replace(card_path)
    return {"checkpoint": str(output), "model_card": str(card_path),
            "source": graph.metadata["source"], "nodes": len(graph.node_ids),
            "edges": len(graph.sources), "bytes": output.stat().st_size}
