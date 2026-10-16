"""Reproducible final search acceptance, independent of checkpoint selection."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .cube import MOVES, SOLVED, apply_moves, is_solved, successors
from .dataset import load_dataset
from .project import validate_project_checkpoint
from .search_validation import (
    build_search_validation_suite, evaluate_search_validation,
    search_validation_settings, suite_forbidden_keys,
)
from .train import load_checkpoint


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_fingerprints(value: dict, metadata: dict, label: str,
                          data_key="dataset_sha256", split_key="dataset_split_sha256") -> None:
    if (not isinstance(value, dict) or value.get(data_key) != metadata["sha256"]
            or value.get(split_key) != metadata["split_sha256"]):
        raise ValueError(f"{label} dataset and split fingerprints must match the evaluation dataset")


def _validate_file_suite(suite: dict, exact_keys: frozenset) -> None:
    """Never trust serialized states or claims of isolation in a manifest."""
    if (not isinstance(suite, dict) or type(suite.get("format_version")) is not int
            or suite["format_version"] != 1):
        raise ValueError("Validation manifest contains an unsupported search suite")
    settings = search_validation_settings({"search_validation": suite.get("settings")})
    rows = suite.get("samples")
    expected = {(depth, sample) for depth in settings["depths"]
                for sample in range(settings["samples_per_depth"])}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Validation search suite has an invalid sample count")
    seen, reserved = set(), set()
    fields = {"generating_depth", "sample", "scramble", "state_hex", "state_sha256"}
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("Validation search suite has malformed sample fields")
        depth, sample = row["generating_depth"], row["sample"]
        if (type(depth) is not int or type(sample) is not int
                or (depth, sample) not in expected or (depth, sample) in seen):
            raise ValueError("Validation search suite has invalid or repeated sample identities")
        seen.add((depth, sample))
        scramble = row["scramble"]
        if (not isinstance(scramble, list) or len(scramble) != depth
                or any(not isinstance(move, str) or move not in MOVES for move in scramble)):
            raise ValueError("Validation search suite contains an illegal scramble")
        state_hex = row["state_hex"]
        try:
            key = bytes.fromhex(state_hex) if isinstance(state_hex, str) else b""
        except ValueError as error:
            raise ValueError("Validation search suite contains malformed state_hex") from error
        if len(key) != 54 or key.hex() != state_hex:
            raise ValueError("Validation search suite state_hex must encode exactly 54 facelets")
        state = np.frombuffer(key, dtype=np.uint8)
        if (np.any(state > 5) or not np.array_equal(apply_moves(SOLVED, scramble), state)
                or is_solved(state)):
            raise ValueError("Validation search suite state does not match its legal scramble")
        if row["state_sha256"] != hashlib.sha256(key).hexdigest():
            raise ValueError("Validation search suite state fingerprint differs from its contents")
        cluster = {key, *(child.tobytes() for child in successors(state))}
        if cluster & exact_keys or cluster & reserved:
            raise ValueError("Validation search suite overlaps the exact dataset or another sample cluster")
        reserved.update(cluster)
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if suite.get("sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError("Validation search suite fingerprint differs from its contents")


def _manifest_exclusion(path: Path, metadata: dict, checkpoint: dict, exact_keys: frozenset):
    manifest_hash = _file_hash(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if _file_hash(path) != manifest_hash:
        raise ValueError("Validation manifest changed while loading; retry with a stable file")
    if not isinstance(manifest, dict):
        raise ValueError("Validation manifest must be a JSON object")
    _require_fingerprints(manifest.get("dataset"), metadata, "Validation manifest", "sha256", "split_sha256")
    protocol = manifest.get("protocol")
    _require_fingerprints(protocol, metadata, "Validation manifest protocol")
    suite = manifest.get("search_validation")
    _validate_file_suite(suite, exact_keys)
    recorded = protocol.get("search_validation")
    if (not isinstance(recorded, dict) or recorded.get("suite_sha256") != suite["sha256"]
            or recorded.get("settings") != suite["settings"]):
        raise ValueError("Validation manifest protocol and search suite disagree")
    selected = checkpoint.get("search_validation")
    if selected is not None and (not isinstance(selected, dict)
                                 or selected.get("suite_sha256") != suite["sha256"]):
        raise ValueError("Checkpoint search-validation fingerprint differs from the manifest")
    forbidden = suite_forbidden_keys(suite)
    return forbidden, {
        "path": str(path), "file_sha256": manifest_hash,
        "suite_sha256": suite["sha256"], "samples": len(suite["samples"]),
        "excluded_parent_and_successor_states": len(forbidden),
    }


def evaluate_search(checkpoint_path: str | Path, dataset_path: str | Path,
                    device_name: str = "auto", depths: list[int] | None = None,
                    samples_per_depth: int = 2, seed: int = 4210,
                    max_seconds: float = 15.0, max_expansions: int = 100_000,
                    heuristic_weight: float = 5.0, expansion_batch_size: int = 32,
                    validation_manifest: str | Path | None = None,
                    output_path: str | Path | None = None,
                    search_strategy: str = "forward") -> dict:
    """Test one model; generating lengths are sampling bounds, never labels."""
    if search_strategy not in ("forward", "bidirectional"):
        raise ValueError("search_strategy must be forward or bidirectional")
    settings = search_validation_settings({"search_validation": {
        "depths": [10, 12, 14] if depths is None else depths,
        "samples_per_depth": samples_per_depth, "seed": seed,
        "max_seconds": max_seconds, "max_expansions": max_expansions,
        "heuristic_weight": heuristic_weight, "expansion_batch_size": expansion_batch_size,
    }})
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    dataset_path = Path(dataset_path).expanduser().resolve()
    manifest_path = (Path(validation_manifest).expanduser().resolve()
                     if validation_manifest is not None else None)
    output = Path(output_path).expanduser().resolve() if output_path is not None else None
    suite_path = output.with_suffix(".suite.json") if output is not None else None
    if output is not None:
        protected = {checkpoint_path, dataset_path, manifest_path}
        if output.suffix.lower() != ".json" or output in protected or suite_path in protected:
            raise ValueError("Evaluation output must be a .json path distinct from all input files")
    data = load_dataset(dataset_path)
    checkpoint_hash = _file_hash(checkpoint_path)
    model, device, checkpoint = load_checkpoint(checkpoint_path, device_name)
    if _file_hash(checkpoint_path) != checkpoint_hash:
        raise ValueError("Checkpoint changed while loading; retry with a stable checkpoint")
    validate_project_checkpoint(checkpoint)
    _require_fingerprints(checkpoint, data["metadata"], "Checkpoint")
    val_mae = checkpoint.get("val_mae")
    if (isinstance(val_mae, bool) or not isinstance(val_mae, (int, float))
            or not math.isfinite(val_mae)):
        raise ValueError("Checkpoint must record a finite exact validation MAE")
    exact_keys = frozenset(row.tobytes() for row in data["states"])
    excluded, validation = exact_keys, None
    if manifest_path is not None:
        forbidden, validation = _manifest_exclusion(manifest_path, data["metadata"], checkpoint, exact_keys)
        excluded |= forbidden
    suite = build_search_validation_suite(settings, excluded)
    suite["isolation"] = ("test parents and all 18 successors are disjoint from the complete exact dataset "
                          "and the supplied search-validation parent/successor clusters")
    suite["purpose"] = "final search acceptance; not checkpoint selection"
    if search_strategy == "forward":
        summary = evaluate_search_validation(model, device, suite, val_mae)
    else:
        summary = evaluate_search_validation(model, device, suite, val_mae,
                                             search_strategy=search_strategy)
    if len(summary["results"]) != len(suite["samples"]):
        raise ValueError("Evaluation returned an inconsistent result count")
    verified_results = []
    for row, record in zip(suite["samples"], summary["results"]):
        if any(record.get(key) != row[key] for key in ("generating_depth", "sample", "state_sha256")):
            raise ValueError("Evaluation result does not match its test sample")
        if type(record.get("solved")) is not bool or not isinstance(record.get("moves"), list):
            raise ValueError("Evaluation returned malformed solution metadata")
        if any(not isinstance(move, str) or move not in MOVES for move in record["moves"]):
            raise ValueError("Evaluation returned illegal solution moves")
        state = np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8)
        restored = is_solved(apply_moves(state, record["moves"]))
        if record["solved"] and not restored:
            raise ValueError("Evaluation solution fails final cube replay verification")
        if not record["solved"] and record["moves"]:
            raise ValueError("Unsolved evaluation result must not publish a solution path")
        verified_results.append({**record, "scramble": row["scramble"], "state_hex": row["state_hex"],
                                 "replay_verified": bool(record["solved"] and restored)})
    summary["results"] = verified_results
    report = {
        "format_version": 1, "purpose": "final search acceptance of one MaleCNS model",
        "labels": "none; generating depths are scramble-length upper bounds, not exact distances",
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "device": str(device), "graph_source": checkpoint["graph"]["metadata"]["source"],
        "search_strategy": search_strategy,
        "dataset": str(dataset_path), "dataset_sha256": data["metadata"]["sha256"],
        "dataset_split_sha256": data["metadata"]["split_sha256"],
        "excluded_exact_states": len(exact_keys), "validation_exclusion": validation,
        "budget": {key: settings[key] for key in
                   ("max_seconds", "max_expansions", "heuristic_weight", "expansion_batch_size")},
        "test_suite": suite, **summary,
    }
    if output is not None:
        report["output"] = str(output)
        report["suite_file"] = str(suite_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        for path, value in ((suite_path, suite), (output, report)):
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
    return report
