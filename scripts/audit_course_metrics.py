"""Recompute the course report's calibration, local ranking and solution checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from malecns_cube.cube import MOVES, PERMUTATIONS, apply_moves, is_solved, successors
from malecns_cube.dataset import load_dataset
from malecns_cube.models import encode_states
from malecns_cube.search_validation import validate_search_suite
from malecns_cube.train import distance_metrics, load_checkpoint, predict


RANKING_SEED = 20261127
RANKING_STATES_PER_DEPTH = 512
HTM_DIAMETER = 20
TRAINING_STAGE_CHECKPOINTS = (
    ("large_supervised", Path("runs/large-supervised/best.pt")),
    ("large_search_selected", Path("models/malecns-cube-large.pt")),
    ("xl_narrow", Path("runs/xl-value/last.pt")),
    ("xl_wide_before_fine_tuning", Path("runs/xl-wide-initialization/model.pt")),
)


def audit_shallow(model, device, data, goal_distances: dict[bytes, int]) -> dict:
    test_indices = data["test"]
    states = data["states"][test_indices]
    distances = data["distances"][test_indices]
    estimates = predict(model, states, device)
    errors = estimates - distances
    constant = float(np.median(data["distances"][data["train"]]))
    rng = np.random.default_rng(RANKING_SEED)

    per_depth = {}
    for depth in np.unique(distances).astype(int):
        group = np.flatnonzero(distances == depth)
        group_errors = errors[group]
        picked = rng.choice(group, min(RANKING_STATES_PER_DEPTH, len(group)), replace=False)
        children = states[picked][:, PERMUTATIONS]
        flat_children = children.reshape(-1, states.shape[1])
        # An unlisted child is beyond the complete goal ball, so it cannot have depth - 1.
        correct = np.array([goal_distances.get(child.tobytes()) == depth - 1
                            for child in flat_children]).reshape(len(picked), len(MOVES))
        child_values = predict(model, flat_children, device).reshape(correct.shape)
        chosen = child_values.argmin(axis=1)
        best_reducing = np.where(correct, child_values, np.inf).min(axis=1)
        best_other = np.where(~correct, child_values, np.inf).min(axis=1)
        per_depth[str(depth)] = {
            "states": len(group),
            "mae": float(np.abs(group_errors).mean()),
            "rmse": float(np.sqrt(np.square(group_errors).mean())),
            "signed_mean_error": float(group_errors.mean()),
            "overestimates": int((group_errors > 0).sum()),
            "constant_mae": abs(constant - depth),
            "ranking_parents": len(picked),
            "ranking_greedy_reducing_actions": int(correct[np.arange(len(picked)), chosen].sum()),
            "ranking_strict_reducing_actions": int((best_reducing < best_other).sum()),
            "ranking_uniform_action_probability": float(correct.mean()),
        }

    return {
        "states": len(distances),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "macro_depth_mae": float(np.mean([row["mae"] for row in per_depth.values()])),
        "signed_mean_error": float(errors.mean()),
        "overestimates": int((errors > 0).sum()),
        "underestimates": int((errors < 0).sum()),
        "constant_from_training_median": constant,
        "constant_mae": float(np.abs(constant - distances).mean()),
        "constant_macro_depth_mae": float(np.mean([row["constant_mae"] for row in per_depth.values()])),
        "ranking_seed": RANKING_SEED,
        "ranking_maximum_parents_per_depth": RANKING_STATES_PER_DEPTH,
        "ranking_method": ("Sample distinct test parents independently in each distance stratum. "
                           "Score all 18 children, count argmin children with exact distance d-1, "
                           "and break ties by the project's move order. Children may be in the training split."),
        "ranking_parents": sum(row["ranking_parents"] for row in per_depth.values()),
        "ranking_greedy_reducing_actions": sum(row["ranking_greedy_reducing_actions"]
                                                for row in per_depth.values()),
        "per_depth": per_depth,
    }


def exact_distance_and_first_moves(start: bytes, goal_distances: dict[bytes, int],
                                   goal_radius: int) -> tuple[int, list[int]]:
    # Track all first moves on shortest prefixes that reach the same BFS vertex.
    frontier = {start: 0}
    visited = {start}
    for depth in range(goal_radius + 1):
        hits = [(depth + goal_distances[key], first_moves)
                for key, first_moves in frontier.items() if key in goal_distances]
        if hits:
            # The first contact with the full goal ball lies on a shortest path.
            distance = min(length for length, _ in hits)
            mask = 0
            for length, first_moves in hits:
                if length == distance:
                    mask |= first_moves
            if depth == 0 and distance:
                children = successors(np.frombuffer(start, dtype=np.uint8))
                return distance, [action for action, child in enumerate(children)
                                  if goal_distances.get(child.tobytes()) == distance - 1]
            return distance, [index for index in range(len(MOVES)) if mask & (1 << index)]

        if depth == goal_radius:
            break
        next_frontier = {}
        for key, first_moves in frontier.items():
            for action, child in enumerate(successors(np.frombuffer(key, dtype=np.uint8))):
                child_key = child.tobytes()
                if child_key not in visited:
                    mask = first_moves if depth else 1 << action
                    next_frontier[child_key] = next_frontier.get(child_key, 0) | mask
        frontier = next_frontier
        visited.update(frontier)
    raise ValueError("No midpoint found within the complete BFS radius of each endpoint")


def audit_acceptance(model, device, archive: dict, goal_distances: dict[bytes, int],
                     goal_radius: int) -> dict:
    suite = archive["test_suite"]
    validate_search_suite(suite, frozenset(goal_distances))
    results = archive["results"]
    if len(results) != len(suite["samples"]) or archive["suite_sha256"] != suite["sha256"]:
        raise ValueError("Acceptance results and fixed sample suite disagree")

    eligible = []
    nonoptimal = 0
    solved = 0
    excess_lower_bounds = []
    for row, case in zip(results, suite["samples"]):
        if any(row[field] != value for field, value in case.items()):
            raise ValueError("Acceptance result does not match its fixed sample")
        key = bytes.fromhex(row["state_hex"])
        if row["solved"] != is_solved(apply_moves(np.frombuffer(key, dtype=np.uint8), row["moves"])):
            raise ValueError("Replay disagrees with the archived solve result")
        if row["generating_depth"] <= 2 * goal_radius:
            eligible.append(row)
        if row["solved"]:
            solved += 1
            excess = max(0, len(row["moves"]) - min(HTM_DIAMETER, row["generating_depth"]))
            excess_lower_bounds.append(excess)
            nonoptimal += excess > 0

    if not eligible:
        raise ValueError("The suite has no sample with a generating path short enough for this exact BFS audit")
    short_states = np.stack([np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8)
                             for row in eligible])
    values = predict(model, short_states, device)
    child_values = predict(model, short_states[:, PERMUTATIONS].reshape(-1, short_states.shape[1]), device)
    short_cases = []
    for row, value, children in zip(eligible, values, child_values.reshape(-1, len(MOVES))):
        distance, optimal = exact_distance_and_first_moves(bytes.fromhex(row["state_hex"]),
                                                           goal_distances, goal_radius)
        best = int(children.argmin())
        short_cases.append({
            "generating_depth": row["generating_depth"],
            "sample": row["sample"],
            "state_sha256": row["state_sha256"],
            "exact_distance": distance,
            "heuristic_value": float(value),
            "solution_length": len(row["moves"]) if row["solved"] else None,
            "optimal_first_moves": [MOVES[index] for index in optimal],
            "greedy_first_move": MOVES[best],
            "greedy_first_move_value": float(children[best]),
            "minimum_optimal_first_move_value": float(children[optimal].min()),
            "greedy_is_optimal_first_move": best in optimal,
        })

    detailed_errors = np.array([case["heuristic_value"] - case["exact_distance"] for case in short_cases])
    exact_optimal = sum(case["solution_length"] == case["exact_distance"] for case in short_cases)
    return {
        "samples": len(results),
        "replay_verified_solutions": solved,
        "nonoptimal_certified_by_generating_length_and_htm_diameter": nonoptimal,
        "mean_lower_bound_on_excess_steps": float(np.mean(excess_lower_bounds)),
        "maximum_lower_bound_on_excess_steps": max(excess_lower_bounds),
        "exact_audit_method": ("For samples with generating length at most twice the complete goal BFS "
                               "radius, run exact BFS from the sample state to the first intersection "
                               "with the goal table. Union optimal first actions from all minimum-distance hits."),
        "exact_goal_radius": goal_radius,
        "exact_distance_audited_samples": len(short_cases),
        "exact_shortest_paths_in_audited_samples": exact_optimal,
        "exact_audit_heuristic_mae": float(np.abs(detailed_errors).mean()),
        "exact_audit_heuristic_signed_mean_error": float(detailed_errors.mean()),
        "exact_audit_greedy_optimal_first_moves": sum(case["greedy_is_optimal_first_move"]
                                                     for case in short_cases),
        "exact_audit_cases": short_cases,
    }


def verify_dataset_fingerprints(record: dict, metadata: dict) -> None:
    if (record["dataset_sha256"] != metadata["sha256"]
            or record["dataset_split_sha256"] != metadata["split_sha256"]):
        raise ValueError("Dataset or split fingerprint differs from the checkpoint or acceptance archive")


@torch.no_grad()
def first_update_clipping(model, states: torch.Tensor) -> dict:
    # At the first update recurrent activity is zero, so only drive and bias contribute.
    drive = torch.nn.functional.softplus(model.encoder(encode_states(states)))
    hits = drive + model.bias[model.input_nodes] > 5
    first_ports = hits[:, :128]
    return {
        "inputs": drive.shape[1],
        "states": len(states),
        "clipped_input_fraction": float(hits.float().mean()),
        "clipped_first_128_fraction": float(first_ports.float().mean()),
    }


def audit_training_stages(data: dict, device, final: dict, final_model, suite: dict) -> list[dict]:
    states = torch.as_tensor(np.stack([np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8)
                                       for row in suite["samples"]]), device=device)
    rows = []
    for stage, path in TRAINING_STAGE_CHECKPOINTS:
        model, _, checkpoint = load_checkpoint(path, str(device))
        verify_dataset_fingerprints(checkpoint, data["metadata"])
        metrics = distance_metrics(model, data, "test", device)
        rows.append({
            "stage": stage,
            "checkpoint": path.as_posix(),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "first_update_input_clipping": first_update_clipping(model, states),
            **{key: metrics[key] for key in ("states", "mae", "rmse")},
        })
        del model
    rows.append({
        "stage": "deployed_xl_wide",
        "checkpoint": final["checkpoint"],
        "checkpoint_sha256": final["checkpoint_sha256"],
        "first_update_input_clipping": first_update_clipping(final_model, states),
        **{key: final["shallow_test"][key] for key in ("states", "mae", "rmse")},
    })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/malecns-cube-xl.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/shallow-depth5.npz"))
    parser.add_argument("--acceptance", type=Path,
                        default=Path("runs/xl-wide-value/arbitrary-scramble-acceptance.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compare-stages", action="store_true",
                        help="Also compare the saved training-stage weights on the same shallow test split.")
    parser.add_argument("--output", type=Path, help="Optional fresh JSON path. Existing files are preserved.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    data = load_dataset(args.dataset)
    source = data["metadata"]
    archive = json.loads(args.acceptance.read_text(encoding="utf-8"))
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != archive["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash does not match the acceptance archive")
    model, device, checkpoint = load_checkpoint(args.checkpoint, args.device)
    for record in (archive, checkpoint):
        verify_dataset_fingerprints(record, source)

    goal_distances = {state.tobytes(): int(distance)
                      for state, distance in zip(data["states"], data["distances"])}
    goal_radius = max(goal_distances.values())
    result = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "dataset": args.dataset.as_posix(),
        "dataset_sha256": source["sha256"],
        "dataset_split_sha256": source["split_sha256"],
        "acceptance": args.acceptance.as_posix(),
        "suite_sha256": archive["suite_sha256"],
        "shallow_test": audit_shallow(model, device, data, goal_distances),
        "acceptance_replay": audit_acceptance(model, device, archive, goal_distances, goal_radius),
    }
    if args.compare_stages:
        result["training_stage_shallow_test"] = audit_training_stages(
            data, device, result, model, archive["test_suite"]
        )
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
