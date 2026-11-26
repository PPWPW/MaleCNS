"""Post-training diagnostics on known validation data; no final tests or optimizer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from torch.nn import functional as F

from malecns_cube.cube import SOLVED, apply_moves, is_solved, successors
from malecns_cube.dataset import load_dataset
from malecns_cube.models import encode_states
from malecns_cube.train import load_checkpoint, predict


def main() -> None:
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    run = root / "runs/xl-value"
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    training = [row for row in records if "train_mse" in row]
    validations = [row for row in records if row.get("event") == "search_validation"]
    suite = manifest["search_validation"]
    states = np.stack([np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8) for row in suite["samples"]])
    for state, row in zip(states, suite["samples"]):
        assert np.array_equal(state, apply_moves(SOLVED, row["scramble"]))
    children = np.stack([successors(state) for state in states])
    data = load_dataset(root / "data/processed/shallow-depth5.npz")
    truth_map = {row.tobytes(): int(distance) for row, distance in zip(data["states"], data["distances"])}
    rng = np.random.default_rng(4208)
    shallow_ids = np.concatenate([rng.choice(
        group := data["val"][data["distances"][data["val"]] == depth], min(len(group), 200), replace=False
    ) for depth in range(1, 5)])
    shallow_states = data["states"][shallow_ids]
    shallow_children = np.stack([successors(state) for state in shallow_states])
    shallow_truth = np.asarray([[truth_map[child.tobytes()] for child in row] for row in shallow_children])

    def greedy_diagnostic(model, device):
        current = states.copy()
        seen = [{state.tobytes(): 0} for state in current]
        current_values = predict(model, current, device)
        reasons, steps = [None] * len(states), [0] * len(states)
        cycle_lengths, closing_residuals = [None] * len(states), [None] * len(states)
        for _ in range(100):
            active = [index for index, reason in enumerate(reasons) if reason is None]
            if not active:
                break
            candidates = np.stack([successors(current[index]) for index in active])
            estimates = predict(model, candidates.reshape(-1, 54), device).reshape(len(active), 18)
            estimates[(candidates == SOLVED).all(axis=2)] = 0
            actions = estimates.argmin(axis=1)
            for offset, index in enumerate(active):
                next_value = float(estimates[offset, actions[offset]])
                residual = float(current_values[index] - (1 + next_value))
                current[index] = candidates[offset, actions[offset]]
                current_values[index] = next_value
                steps[index] += 1
                key = current[index].tobytes()
                if is_solved(current[index]):
                    reasons[index] = "solved"
                elif key in seen[index]:
                    reasons[index] = "cycle"
                    cycle_lengths[index] = steps[index] - seen[index][key]
                    closing_residuals[index] = residual
                else:
                    seen[index][key] = steps[index]
        rows = [{**{key: sample[key] for key in ("generating_depth", "sample")},
                 "reason": reasons[index] or "100-step limit", "steps": steps[index],
                 "cycle_length": cycle_lengths[index],
                 "cycle_closing_self_bellman_residual": closing_residuals[index]}
                for index, sample in enumerate(suite["samples"])]
        return {"purpose": "forward greedy value-ranking diagnostic, not solver acceptance",
                "solved": sum(row["reason"] == "solved" for row in rows),
                "cycles": sum(row["reason"] == "cycle" for row in rows),
                "two_move_cycles": sum(row["cycle_length"] == 2 for row in rows), "results": rows}

    diagnostics = []
    for name in ("best-search.pt", "last.pt"):
        path = run / name
        model, device, saved = load_checkpoint(path, "auto")
        assert saved["dataset_sha256"] == data["metadata"]["sha256"]
        assert saved["dataset_split_sha256"] == data["metadata"]["split_sha256"]
        assert saved["search_validation"]["suite_sha256"] == suite["sha256"]
        parent_values = predict(model, states, device)
        child_values = predict(model, children.reshape(-1, 54), device).reshape(len(states), 18)
        child_values[(children == SOLVED).all(axis=2)] = 0
        residual = parent_values - (1 + child_values.min(axis=1))
        shallow_values = predict(model, shallow_children.reshape(-1, 54), device).reshape(len(shallow_ids), 18)
        shallow_values[(shallow_children == SOLVED).all(axis=2)] = 0
        selected_truth = shallow_truth[np.arange(len(shallow_ids)), shallow_values.argmin(axis=1)]
        optimal = selected_truth == data["distances"][shallow_ids] - 1
        with torch.no_grad():
            tensors = torch.as_tensor(states, device=device)
            encoded = F.softplus(model.encoder(encode_states(tensors)))
            drive = encoded.new_zeros((len(tensors), model.nodes)).index_copy(1, model.input_nodes, encoded)
            activity = torch.zeros_like(drive)
            alpha = torch.sigmoid(model.alpha_logit)
            matrix = model.connection_matrix()
            for _ in range(model.internal_steps):
                updated = F.relu((matrix @ activity.T).T + drive + model.bias)
                activity = (1 - alpha) * activity + alpha * updated.clamp(max=5.0)
            input_clamped = (updated[:, model.input_nodes] >= 5).float().mean(dim=1).cpu().numpy()
            output_clamped = (updated[:, model.output_nodes] >= 5).float().mean(dim=1).cpu().numpy()
        by_depth = {}
        for depth in suite["settings"]["depths"]:
            mask = np.asarray([row["generating_depth"] == depth for row in suite["samples"]])
            values = parent_values[mask]
            by_depth[str(depth)] = {
                "samples": int(mask.sum()), "estimated_h_mean": float(values.mean()),
                "estimated_h_std": float(values.std()),
                "self_bellman_abs_residual_mean": float(np.abs(residual[mask]).mean()),
                "input_clamped_fraction": float(input_clamped[mask].mean()),
                "output_clamped_fraction": float(output_clamped[mask].mean()),
            }
        diagnostics.append({
            "checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "step": saved["step"], "exact_val_mae": saved["val_mae"],
            "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
            "existing_validation_estimates": by_depth,
            "shallow_optimal_neighbor_ranking": {
                "purpose": "exact depth 1-4 validation parents, all 18 children labelled by BFS depth5",
                "samples": len(shallow_ids), "accuracy": float(optimal.mean()),
                "per_depth": {str(depth): {
                    "samples": int((data["distances"][shallow_ids] == depth).sum()),
                    "accuracy": (float(optimal[data["distances"][shallow_ids] == depth].mean())
                                 if (data["distances"][shallow_ids] == depth).any() else None),
                } for depth in range(1, 5)},
            },
            "greedy": greedy_diagnostic(model, device),
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    search_rows = [{**{key: row[key] for key in ("step", "seconds")},
                    **{key: row["search_validation"][key] for key in
                       ("solved", "weighted_solved", "val_mae", "successful_path_length", "successful_expansions")},
                    "per_generating_depth": row["search_validation"]["per_generating_depth"]}
                   for row in validations]
    report = {
        "purpose": "analysis of completed 4096-node training; validation-only diagnostics",
        "final_test_seed_4211_used": False, "summary": summary,
        "training": training, "search_validation_history": search_rows,
        "search_validation_seconds": sum(row["search_validation"]["seconds"] for row in validations),
        "model_diagnostics": diagnostics,
        "presentations": {"total": summary["steps"] * 256, "bellman": summary["steps"] * 192,
                          "exact_anchors": summary["steps"] * 64, "note": "presentations, not distinct states"},
        "limits": "No exact deep distances; four existing search-validation states per generating length; "
                  "greedy diagnostics are not bounded-search or online bidirectional success rates.",
    }
    output = run / "training-analysis.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "diagnostics": [
        {"step": row["step"], "shallow_neighbor_accuracy": row["shallow_optimal_neighbor_ranking"]["accuracy"],
         "greedy_solved": row["greedy"]["solved"], "greedy_cycles": row["greedy"]["cycles"],
         "deep_estimates": row["existing_validation_estimates"]} for row in diagnostics]}, indent=2))


if __name__ == "__main__":
    main()
