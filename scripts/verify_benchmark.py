"""Verify saved experiment states, solutions and trained graph constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from malecns_cube.cube import apply_moves, is_solved
from malecns_cube.dataset import load_dataset
from malecns_cube.train import graph_from_checkpoint, load_checkpoint


def verify(root: Path) -> dict:
    comparison = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    protocol = comparison["protocol"]
    assert comparison["complete"], "Benchmark did not finish"
    expected = {(variant, seed) for variant in ("real", "frozen", "rewired", "mlp") for seed in protocol["seeds"]}
    assert {(row["variant"], row["seed"]) for row in comparison["runs"]} == expected
    original = None
    records = []
    for row in comparison["runs"]:
        model, _, saved = load_checkpoint(row["checkpoint"], "cpu")
        assert saved["dataset_sha256"] == protocol["dataset_sha256"]
        assert saved["dataset_split_sha256"] == protocol["dataset_split_sha256"]
        run = Path(row["checkpoint"]).parent
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        data = load_dataset(manifest["config"]["data"]["dataset"])
        assert data["metadata"]["sha256"] == protocol["dataset_sha256"]
        assert data["metadata"]["split_sha256"] == protocol["dataset_split_sha256"]
        assert set(protocol["solver_indices"]).issubset(set(data["test"]))
        outcomes = row["solver"]["results"]
        assert [r["state_index"] for r in outcomes] == protocol["solver_indices"]
        for outcome in outcomes:
            state = data["states"][outcome["state_index"]]
            np.testing.assert_array_equal(state, outcome["initial_state"])
            if outcome["solved"]:
                assert is_solved(apply_moves(state, outcome["moves"])), "Saved solution does not restore its state"
        record = {"variant": row["variant"], "seed": row["seed"], "solutions_verified": sum(r["solved"] for r in outcomes)}
        if saved["graph"] is not None:
            graph = graph_from_checkpoint(saved["graph"])
            graph.validate()
            np.testing.assert_array_equal(model.indices.numpy(), np.stack([graph.targets, graph.sources]))
            weights = model.connection_weights().detach().numpy()
            np.testing.assert_array_equal(np.sign(weights), graph.signs[graph.sources])
            assert np.isfinite(weights).all() and (weights != 0).all()
            np.testing.assert_array_equal(graph.node_ids[model.input_nodes.numpy()], protocol["input_body_ids"])
            np.testing.assert_array_equal(graph.node_ids[model.output_nodes.numpy()], protocol["output_body_ids"])
            changed = int(torch.count_nonzero(model.edge_logscale.detach()))
            record.update(graph_sha256=graph.fingerprint(), edges_with_changed_scale=changed,
                          mean_absolute_edge_logscale=float(model.edge_logscale.detach().abs().mean()))
            if row["variant"] == "frozen":
                assert changed == 0
                torch.testing.assert_close(model.bias.detach(), torch.full_like(model.bias, 0.01))
                assert torch.count_nonzero(model.alpha_logit.detach()) == 0
            else:
                assert changed > 0, "Trainable graph scales did not change"
            if row["variant"] == "real":
                assert graph.fingerprint() == protocol["graph_sha256"]
                original = graph
            if row["variant"] == "rewired":
                assert original is not None
                assert graph.fingerprint() != original.fingerprint()
                np.testing.assert_array_equal(graph.node_ids, original.node_ids)
                np.testing.assert_array_equal(graph.signs, original.signs)
                for field in ("sources", "targets"):
                    np.testing.assert_array_equal(np.bincount(getattr(graph, field), minlength=len(graph.node_ids)),
                                                  np.bincount(getattr(original, field), minlength=len(graph.node_ids)))
                np.testing.assert_array_equal(np.bincount(graph.sources, weights=graph.counts, minlength=len(graph.node_ids)),
                                              np.bincount(original.sources, weights=original.counts, minlength=len(graph.node_ids)))
        records.append(record)
    zero = comparison["uniform_cost"]["results"]
    assert [r["state_index"] for r in zero] == protocol["solver_indices"]
    for outcome in zero:
        state = data["states"][outcome["state_index"]]
        np.testing.assert_array_equal(state, outcome["initial_state"])
        if outcome["solved"]:
            assert is_solved(apply_moves(state, outcome["moves"]))
    return {"passed": True, "runs_verified": len(records), "records": records,
            "uniform_cost_solutions_verified": sum(row["solved"] for row in zero),
            "note": "Graph indices/signs and frozen parameters checked against saved training provenance; every saved solved path executed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="runs/real-benchmark")
    args = parser.parse_args()
    root = Path(args.benchmark).resolve()
    result = verify(root)
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
