"""Fixed, isolated scramble suites for selecting a deployable search heuristic.

Generating lengths describe the sampling distribution; they are never exact
distance labels. This validation measures successful search, not distance MAE.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from .cube import MOVES, SOLVED, apply_moves, is_solved, successors
from .bidirectional_search import solve as bidirectional_solve
from .search import solve
from .train import predict


SEARCH_SELECTION = (
    "maximum solved count, then sum of solved generating depths, then minimum "
    "successful path length and expansions, then minimum exact validation MAE"
)


def search_validation_settings(config: dict) -> dict | None:
    if "search_validation" not in config:
        return None
    supplied = config["search_validation"]
    if not isinstance(supplied, dict):
        raise ValueError("search_validation must be a configuration table")
    settings = {
        "seed": 424242, "depths": [8, 10, 12, 14], "samples_per_depth": 2,
        "interval": 1000, "max_seconds": 3.0, "max_expansions": 5000,
        "heuristic_weight": 1.5, "expansion_batch_size": 32,
    }
    unknown = supplied.keys() - settings.keys()
    if unknown:
        raise ValueError(f"Unknown search_validation settings: {sorted(unknown)}")
    settings.update(supplied)
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("search_validation.seed must be an unsigned 32-bit integer")
    for key in ("samples_per_depth", "interval", "max_expansions", "expansion_batch_size"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"search_validation.{key} must be a positive integer")
    depths = settings["depths"]
    if (not isinstance(depths, list) or not depths
            or any(type(value) is not int or value < 1 for value in depths)
            or len(depths) != len(set(depths))):
        raise ValueError("search_validation.depths must be distinct positive integers")
    for key in ("max_seconds", "heuristic_weight"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"search_validation.{key} must be finite")
    if settings["max_seconds"] <= 0 or settings["heuristic_weight"] < 0:
        raise ValueError("Search seconds must be positive and heuristic weight nonnegative")
    return settings


def build_search_validation_suite(settings: dict, excluded_keys=frozenset()) -> dict:
    """Reject exact-dataset overlap, including every validation successor.

    Every suite state and its 18 successors is held out. Excluding that entire
    cluster from Bellman parent AND child inputs also excludes its two-hop
    neighborhood as parents, so no target forward pass sees a held-out input.
    """
    rng = np.random.default_rng(settings["seed"])
    rows, reserved = [], set()
    for depth in settings["depths"]:
        for sample in range(settings["samples_per_depth"]):
            for _ in range(10000):
                state, previous_face, scramble = SOLVED.copy(), -1, []
                for offset in range(depth):
                    if offset == 0:
                        face = int(rng.integers(0, 6))
                    else:
                        choice = int(rng.integers(0, 5))
                        face = choice + (choice >= previous_face)
                    action = 3 * face + int(rng.integers(0, 3))
                    scramble.append(MOVES[action])
                    state = apply_moves(state, [MOVES[action]])
                    previous_face = face
                key = state.tobytes()
                cluster = {key, *(child.tobytes() for child in successors(state))}
                if (is_solved(state) or cluster & excluded_keys or cluster & reserved):
                    continue
                reserved.update(cluster)
                rows.append({
                    "generating_depth": depth, "sample": sample, "scramble": scramble,
                    "state_hex": key.hex(), "state_sha256": hashlib.sha256(key).hexdigest(),
                })
                break
            else:
                raise ValueError(
                    f"Cannot generate isolated search validation depth {depth}; "
                    "use depths at least two moves beyond the exact dataset boundary"
                )
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "format_version": 1, "settings": settings, "samples": rows,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "labels": "none; generating_depth is a scramble-length upper bound",
        "isolation": "parents and all 18 successors excluded from anchors and Bellman inputs",
        "selection": SEARCH_SELECTION,
    }


def suite_forbidden_keys(suite: dict) -> frozenset[bytes]:
    keys = set()
    for row in suite["samples"]:
        key = bytes.fromhex(row["state_hex"])
        keys.add(key)
        keys.update(child.tobytes() for child in successors(np.frombuffer(key, dtype=np.uint8)))
    return frozenset(keys)


def evaluate_search_validation(model, device, suite: dict, val_mae: float,
                               search_strategy: str = "forward") -> dict:
    if search_strategy not in ("forward", "bidirectional"):
        raise ValueError("search_strategy must be forward or bidirectional")
    solver = bidirectional_solve if search_strategy == "bidirectional" else solve
    settings = suite["settings"]
    records = []
    model.eval()
    for row in suite["samples"]:
        state = np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8).copy()
        outcome = solver(
            state, heuristic=lambda states: predict(model, states, device),
            heuristic_name=("fixed held-out search validation" if search_strategy == "forward"
                            else "fixed held-out bidirectional search validation"),
            max_expansions=settings["max_expansions"], max_seconds=settings["max_seconds"],
            heuristic_weight=settings["heuristic_weight"],
            expansion_batch_size=settings["expansion_batch_size"],
        )
        if outcome.solved and not is_solved(apply_moves(state, outcome.moves)):
            raise RuntimeError("Search validation returned a solution that does not restore the cube")
        records.append({
            "generating_depth": row["generating_depth"], "sample": row["sample"],
            "state_sha256": row["state_sha256"], **outcome.to_dict(),
        })
    solved = [row for row in records if row["solved"]]
    return {
        "suite_sha256": suite["sha256"], "samples": len(records), "solved": len(solved),
        "weighted_solved": sum(row["generating_depth"] for row in solved),
        "successful_path_length": sum(len(row["moves"]) for row in solved),
        "successful_expansions": sum(row["expanded"] for row in solved),
        "seconds": sum(row["seconds"] for row in records), "val_mae": float(val_mae),
        "per_generating_depth": {
            str(depth): {
                "samples": sum(row["generating_depth"] == depth for row in records),
                "solved": sum(row["generating_depth"] == depth and row["solved"] for row in records),
            } for depth in settings["depths"]
        },
        "has_success_evidence": bool(solved), "selection": SEARCH_SELECTION,
        "results": records,
    }


def search_validation_rank(result: dict) -> tuple:
    """Wall-clock time is reported, but not a nondeterministic tie-breaker."""
    if not math.isfinite(result["val_mae"]):
        raise ValueError("Search selection requires finite exact validation MAE")
    return (result["solved"], result["weighted_solved"], -result["successful_path_length"],
            -result["successful_expansions"], -result["val_mae"])
