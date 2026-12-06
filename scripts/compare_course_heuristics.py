"""Compare the deployed XL heuristic and zero heuristic on the same frozen states."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median

import numpy as np
import torch

from malecns_cube.bidirectional_search import solve
from malecns_cube.cube import apply_moves, is_solved
from malecns_cube.dataset import load_dataset
from malecns_cube.search_validation import (
    build_search_validation_suite,
    search_validation_settings,
    validate_search_suite,
)
from malecns_cube.train import load_checkpoint, predict


CHECKPOINT = Path("models/malecns-cube-xl.pt")
DATASET = Path("data/processed/shallow-depth5.npz")
HELD_OUT_SUITES = (
    ("runs/large-value/manifest.json", "search_validation"),
    ("runs/large-value/search-acceptance.suite.json", None),
    ("runs/xl-value/manifest.json", "search_validation"),
    ("runs/xl-development/manifest.json", "development"),
    ("runs/xl-development/manifest.json", "final_acceptance"),
    ("runs/xl-wide-value/manifest.json", "search_validation"),
    ("runs/xl-wide-value/arbitrary-scramble-acceptance.suite.json", None),
)


def compare(device_name: str) -> dict:
    torch.set_num_threads(4)
    model, device, checkpoint = load_checkpoint(CHECKPOINT, device_name)
    data = load_dataset(DATASET)
    metadata = data["metadata"]
    if (checkpoint["dataset_sha256"], checkpoint["dataset_split_sha256"]) != (
        metadata["sha256"], metadata["split_sha256"]
    ):
        raise ValueError("Checkpoint and dataset fingerprints disagree")

    excluded = {state.tobytes() for state in data["states"]}
    source_suites = []
    for path, key in HELD_OUT_SUITES:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        suite = payload if key is None else payload[key]
        excluded.update(validate_search_suite(suite))
        source_suites.append({"path": path, "key": key, "sha256": suite["sha256"]})

    settings = search_validation_settings({"search_validation": {
        "seed": 4227, "depths": [10, 14, 20, 25, 30, 100, 1000, 5000],
        "samples_per_depth": 3, "max_seconds": 60.0, "max_expansions": 20_000,
        "heuristic_weight": 15.0, "expansion_batch_size": 128,
        "search_strategy": "bidirectional",
    }})
    suite = build_search_validation_suite(settings, excluded)
    validate_search_suite(suite, excluded)
    suite["isolation"] = ("Parents and one-turn successors are disjoint from the complete exact dataset, "
                          "the listed archived suite clusters, and all other paired samples.")
    suite["selection"] = "No model or parameter selection on these samples."
    budget = {key: settings[key] for key in (
        "max_expansions", "max_seconds", "heuristic_weight", "expansion_batch_size"
    )}
    heuristics = {"xl": lambda states: predict(model, states, device), "zero": None}
    results = []
    for index, sample in enumerate(suite["samples"]):
        state = np.frombuffer(bytes.fromhex(sample["state_hex"]), dtype=np.uint8)
        # Alternate which arm goes first to reduce ordering bias in the wall time.
        order = ("xl", "zero") if index % 2 == 0 else ("zero", "xl")
        pair = {key: sample[key] for key in ("generating_depth", "sample", "state_sha256")}
        for name in order:
            result = solve(state, heuristics[name], heuristic_name=name, **budget)
            replay_verified = result.solved and is_solved(apply_moves(state, result.moves))
            if result.solved and not replay_verified:
                raise RuntimeError("A returned path did not restore the starting state")
            pair[name] = {**result.to_dict(), "replay_verified": bool(replay_verified)}
        results.append(pair)
        print(
            f"{index + 1}/{len(suite['samples'])} generated={sample['generating_depth']} "
            + " ".join(f"{name}={pair[name]['reason']} ({pair[name]['expanded']})" for name in order),
            flush=True,
        )

    return {
        "purpose": "Supplementary paired search comparison with a fixed reduced expansion budget",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "dataset_sha256": metadata["sha256"],
        "dataset_split_sha256": metadata["split_sha256"],
        "excluded_exact_states": len(data["states"]),
        "excluded_suites": source_suites,
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "device": str(device), "cpu_threads": torch.get_num_threads(),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "test_suite": suite,
        "summary": {name: {
            "solved": sum(pair[name]["solved"] for pair in results),
            "median_expansions_all": median(pair[name]["expanded"] for pair in results),
            "median_seconds_all": median(pair[name]["seconds"] for pair in results),
        } for name in heuristics},
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = compare(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report["summary"]))
