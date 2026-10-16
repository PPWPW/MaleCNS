import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from malecns_cube.cube import SOLVED, apply_moves
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.graph import ConnectomeGraph, synthetic_graph, import_malecns
from malecns_cube.models import ConnectomeValue, MLPValue
from malecns_cube.train import graph_to_checkpoint, load_checkpoint


class DataAndGraphTests(unittest.TestCase):
    def test_dataset_disjoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "states.npz"
            metadata = build_dataset(path, depth=2)
            data = load_dataset(path)
            self.assertEqual(metadata["states"], 262)
            state_sets = [{data["states"][i].tobytes() for i in data[name]}
                          for name in ("train", "val", "test")]
            self.assertFalse(state_sets[0] & state_sets[1])
            self.assertFalse(state_sets[0] & state_sets[2])
            self.assertFalse(state_sets[1] & state_sets[2])
            self.assertEqual(sum(map(len, state_sets)), 262)

    def test_demo_provenance_and_roundtrip(self):
        graph = synthetic_graph(nodes=16, degree=3)
        self.assertTrue(graph.metadata["synthetic"])
        self.assertIn("NOT MaleCNS", graph.metadata["source"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.npz"
            graph.save(path)
            self.assertEqual(ConnectomeGraph.load(path).fingerprint(), graph.fingerprint())

    def test_rewiring_preserves_degrees_and_explicit_provenance(self):
        from malecns_cube.controls import rewire_graph
        graph = synthetic_graph(16, 3)
        control = rewire_graph(graph, swaps_per_edge=2)
        np.testing.assert_array_equal(np.bincount(graph.sources, minlength=16), np.bincount(control.sources, minlength=16))
        np.testing.assert_array_equal(np.bincount(graph.targets, minlength=16), np.bincount(control.targets, minlength=16))
        np.testing.assert_array_equal(graph.signs, control.signs)
        self.assertIn("REWIRED CONTROL", control.metadata["source"])
        self.assertNotEqual(graph.fingerprint(), control.fingerprint())

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional pyarrow unavailable")
    def test_real_adapter_filters_fragments_and_aggregates(self):
        import pyarrow as pa
        import pyarrow.feather as feather
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feather.write_feather(pa.table({
                "bodyId": [101, 102, 103, 104, 105, 106, 107],
                "status": ["Traced", "Traced", "Traced", "Traced", "Glia", "Orphan", "Traced"],
                "superclass": ["cb_intrinsic"] * 7,
            }), root / "annotations.feather")
            feather.write_feather(pa.table({
                "body": [101, 102, 103, 104, 105, 106, 107],
                "consensus_nt": ["acetylcholine", "gaba", "glutamate", "acetylcholine",
                                 "acetylcholine", "acetylcholine", "dopamine"],
            }), root / "nt.feather")
            feather.write_feather(pa.table({
                "body_pre": [101, 101, 102, 103, 104, 105, 106, 107],
                "body_post": [102, 102, 103, 104, 101, 101, 101, 101],
                "weight": [3, 5, 2, 4, 6, 100, 100, 100],
            }), root / "weights.feather")
            summary = import_malecns(root / "annotations.feather", root / "nt.feather",
                                    root / "weights.feather", root / "graph.npz")
            graph = ConnectomeGraph.load(root / "graph.npz")
            self.assertFalse(summary["synthetic"])
            self.assertEqual(summary["nodes"], 4)
            self.assertEqual(summary["edges"], 4)
            self.assertEqual(summary["contact_sum"], 20)
            np.testing.assert_array_equal(graph.signs, [1, -1, -1, 1])
            self.assertEqual(summary["rows_scanned"], 8)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def states(self, device="cpu"):
        return torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U")]), device=device)

    def test_baseline_gradients(self):
        model = MLPValue(hidden_size=16)
        prediction = model(self.states())
        self.assertEqual(tuple(prediction.shape), (2,))
        prediction.sum().backward()
        self.assertGreater(float(model.net[0].weight.grad.abs().sum()), 0)

    def check_sparse_gradients(self, device):
        torch.manual_seed(42)
        graph = synthetic_graph(nodes=16, degree=3)
        model = ConnectomeValue(graph, internal_steps=4, ports=4).to(device)
        indices_before = model.indices.detach().clone()
        signs_before = model.connection_weights().detach().sign()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        prediction = model(self.states(device))
        ((prediction - torch.tensor([0.0, 2.0], device=device)) ** 2).mean().backward()
        self.assertTrue(torch.isfinite(model.edge_logscale.grad).all())
        self.assertGreater(float(model.edge_logscale.grad.abs().sum()), 0)
        optimizer.step()
        self.assertTrue(torch.equal(model.indices, indices_before))
        self.assertTrue(torch.equal(model.connection_weights().sign(), signs_before))
        self.assertTrue(torch.isfinite(model(self.states(device))).all())

    def test_sparse_internal_gradients_cpu(self):
        self.check_sparse_gradients("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_sparse_internal_gradients_cuda(self):
        self.check_sparse_gradients("cuda")

    def test_state_activity_is_reset_and_graph_can_be_frozen(self):
        model = ConnectomeValue(synthetic_graph(16, 3), ports=4, freeze_recurrent=True).eval()
        self.assertFalse(model.edge_logscale.requires_grad)
        self.assertFalse(model.bias.requires_grad)
        self.assertFalse(model.alpha_logit.requires_grad)
        self.assertTrue(model.encoder.weight.requires_grad)
        with torch.no_grad():
            before = model(self.states()[:1])
            model(self.states()[1:])
            after = model(self.states()[:1])
        torch.testing.assert_close(before, after)

    def test_checkpoint_roundtrip_safe_load(self):
        torch.manual_seed(42)
        graph = synthetic_graph(16, 3)
        model = ConnectomeValue(graph, ports=4).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({
                "format_version": 1, "kind": "connectome", "model_args": {"ports": 4},
                "graph": graph_to_checkpoint(graph), "state_dict": model.state_dict(),
                "dataset_sha256": "test-fixture",
            }, path)
            loaded, device, metadata = load_checkpoint(path, "cpu")
            torch.testing.assert_close(loaded(self.states()), model(self.states()))
            self.assertTrue(metadata["graph"]["metadata"]["synthetic"])
