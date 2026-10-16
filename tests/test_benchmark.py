from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from malecns_cube.benchmark import run_benchmark, select_solver_states
from malecns_cube.controls import rewire_graph
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.diagnostics import inspect_graph
from malecns_cube.graph import ConnectomeGraph, select_ports, synthetic_graph
from malecns_cube.models import ConnectomeValue


class BenchmarkTests(unittest.TestCase):
    def test_directed_paths_need_one_more_update_than_hops(self):
        graph = ConnectomeGraph(np.arange(6), np.arange(5), np.arange(1, 6),
                                np.ones(5, dtype=np.float32), np.ones(6, dtype=np.int8),
                                {"source": "test"})
        before = inspect_graph(graph, 5, 1, [0], [5])
        after = inspect_graph(graph, 6, 1, [0], [5])
        self.assertEqual(before["strongly_connected_components"], 6)
        self.assertEqual(before["input_output_min_hops"], [[5]])
        self.assertEqual(before["outputs_receiving_input_within_updates"], 0)
        self.assertEqual(after["outputs_receiving_input_within_updates"], 1)
        self.assertEqual(after["nodes_on_effective_paths"], 6)

    def test_components_and_unreachable_output(self):
        graph = ConnectomeGraph(np.arange(6), np.arange(6), np.array([1, 2, 0, 4, 5, 3]),
                                np.ones(6, dtype=np.float32), np.ones(6, dtype=np.int8),
                                {"source": "test"})
        report = inspect_graph(graph, 8, 1, [0], [4])
        self.assertEqual(report["scc_sizes"], [3, 3])
        self.assertEqual(report["reachable_pairs"], 0)
        self.assertEqual(report["unreachable_output_body_ids"], [4])

    def test_controls_share_explicit_ports(self):
        graph = synthetic_graph(16, 3)
        control = rewire_graph(graph)
        inputs, outputs = select_ports(graph, 3)
        args = {"ports": 3, "input_body_ids": graph.node_ids[inputs].tolist(),
                "output_body_ids": graph.node_ids[outputs].tolist()}
        original, rewired = ConnectomeValue(graph, **args), ConnectomeValue(control, **args)
        torch.testing.assert_close(original.input_nodes, rewired.input_nodes)
        torch.testing.assert_close(original.output_nodes, rewired.output_nodes)
        with self.assertRaises(ValueError):
            ConnectomeValue(graph, input_body_ids=[0], output_body_ids=[0])
        with self.assertRaises(ValueError):
            ConnectomeValue(graph, input_body_ids=[0], output_body_ids=[999])

    def test_split_tampering_is_detected_and_search_samples_are_held_out(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            build_dataset(path, depth=2)
            data = load_dataset(path)
            selected = select_solver_states(data, 8)
            self.assertEqual(selected, select_solver_states(data, 8))
            self.assertTrue(set(selected).issubset(set(data["test"])))
            self.assertFalse(set(selected) & set(data["train"]))
            self.assertEqual(len(selected), len(set(selected)))
            self.assertEqual(set(data["distances"][selected]), set(data["distances"][data["test"]]))
            data["train"][1], data["test"][0] = data["test"][0], data["train"][1]
            np.savez_compressed(path, **{k: v for k, v in data.items() if k != "metadata"},
                                metadata=json.dumps(data["metadata"]))
            with self.assertRaisesRegex(ValueError, "split fingerprint"):
                load_dataset(path)

    def test_tiny_benchmark_runs_four_controls_and_reuses_completed_runs(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            graph_path, data_path, output = root / "graph.npz", root / "data.npz", root / "run"
            synthetic_graph(16, 3).save(graph_path)
            build_dataset(data_path, depth=1)
            args = {"seeds": [42], "epochs": 1, "ports": 2, "batch_size": 8,
                    "solver_samples": 2, "max_seconds": 1.0, "device": "cpu"}
            run_benchmark(graph_path, data_path, output, **args)
            comparison = json.loads((output / "comparison.json").read_text())
            self.assertTrue(comparison["complete"])
            self.assertEqual({r["variant"] for r in comparison["runs"]}, {"real", "frozen", "rewired", "mlp"})
            identities = [[r["state_index"] for r in row["solver"]["results"]] for row in comparison["runs"]]
            self.assertTrue(all(x == identities[0] for x in identities))
            checkpoint = output / "real-seed42" / "best.pt"
            modified = checkpoint.stat().st_mtime_ns
            run_benchmark(graph_path, data_path, output, **args)
            self.assertEqual(checkpoint.stat().st_mtime_ns, modified)
            self.assertIn("全部完成", (output / "REPORT.md").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                run_benchmark(graph_path, data_path, output, **{**args, "epochs": 2})
