"""Exact shallow distances; split by state, never by scramble string."""
from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from .cube import SOLVED, SOLVED_KEY, successors


def split_fingerprint(data: dict) -> str:
    digest = hashlib.sha256()
    for name in ("train", "val", "test"):
        indices = np.asarray(data[name], dtype="<i8")
        digest.update(name.encode("ascii"))
        digest.update(len(indices).to_bytes(8, "little"))
        digest.update(indices.tobytes())
    return digest.hexdigest()


def exact_shallow_states(depth: int, max_states: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    if depth < 0 or max_states < 1:
        raise ValueError("depth must be nonnegative and max_states positive")
    discovered = {SOLVED_KEY: 0}
    queue = deque([SOLVED_KEY])
    while queue:
        key = queue.popleft()
        distance = discovered[key]
        if distance == depth:
            continue
        for state in successors(np.frombuffer(key, dtype=np.uint8)):
            next_key = state.tobytes()
            if next_key in discovered:
                continue
            if len(discovered) >= max_states:
                raise ValueError(
                    f"Exact BFS exceeded {max_states} states. Reduce depth or increase --max-states. "
                    "No incomplete distance dataset was saved."
                )
            discovered[next_key] = distance + 1
            queue.append(next_key)
    states = np.stack([np.frombuffer(key, dtype=np.uint8) for key in discovered])
    distances = np.asarray(list(discovered.values()), dtype=np.float32)
    return states, distances


def build_dataset(output: str | Path, depth: int = 3, seed: int = 42,
                  max_states: int = 100_000) -> dict:
    states, distances = exact_shallow_states(depth, max_states)
    if len(states) < 10:
        raise ValueError("Use depth >= 1 to generate enough states for three disjoint splits")
    # Keep the solved anchor in training; hold out actual, distinct states.
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.arange(1, len(states)))
    train_end, val_end = int(len(shuffled) * 0.8), int(len(shuffled) * 0.9)
    train = np.concatenate(([0], shuffled[:train_end]))
    val = shuffled[train_end:val_end]
    test = shuffled[val_end:]
    metadata = {
        "format_version": 1, "metric": "face-turn", "labels": "exact BFS distance",
        "max_exact_depth": depth, "seed": seed, "states": len(states),
        "depth_counts": {str(i): int((distances == i).sum()) for i in range(depth + 1)},
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "sha256": hashlib.sha256(states.tobytes() + distances.tobytes()).hexdigest(),
        "split_sha256": split_fingerprint({"train": train, "val": val, "test": test}),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=states, distances=distances, train=train,
                        val=val, test=test, metadata=json.dumps(metadata))
    return metadata


def load_dataset(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        result = {name: data[name].copy() for name in ("states", "distances", "train", "val", "test")}
        result["metadata"] = json.loads(str(data["metadata"]))
    states, distances = result["states"], result["distances"]
    if states.ndim != 2 or states.shape[1] != 54 or len(states) != len(distances):
        raise ValueError("Invalid cube dataset shape")
    if not np.all((states >= 0) & (states <= 5)):
        raise ValueError("Invalid facelet colour")
    all_indices = np.concatenate([result[name] for name in ("train", "val", "test")])
    if len(all_indices) != len(states) or not np.array_equal(np.sort(all_indices), np.arange(len(states))):
        raise ValueError("Dataset splits must cover every state exactly once")
    if len({row.tobytes() for row in states}) != len(states):
        raise ValueError("Duplicate cube states would leak across dataset splits")
    actual_hash = hashlib.sha256(states.tobytes() + distances.tobytes()).hexdigest()
    if actual_hash != result["metadata"]["sha256"]:
        raise ValueError("Dataset fingerprint does not match its contents")
    actual_split_hash = split_fingerprint(result)
    if result["metadata"].get("split_sha256", actual_split_hash) != actual_split_hash:
        raise ValueError("Dataset split fingerprint does not match its contents")
    result["metadata"]["split_sha256"] = actual_split_hash
    return result
