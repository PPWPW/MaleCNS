"""Warm-start expansion preserves learned parts without claiming new training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from malecns_cube.cli import make_parser, run
from malecns_cube.cube import SOLVED, apply_moves
from malecns_cube.expand_model import expand_model
from malecns_cube.graph import ConnectomeGraph
from malecns_cube.models import ConnectomeValue
from malecns_cube.project import validate_project_checkpoint
from malecns_cube.train import graph_to_checkpoint, load_checkpoint


def _graph(larger=False):
    ids = [101, 103, 107, 109]
    pairs = [(101, 103), (103, 107), (107, 109), (109, 101),
             (101, 107), (103, 109), (107, 101), (109, 103)]
    counts = [3, 5, 7, 11, 13, 17, 19, 23]
    if larger:
        ids = [211, 109, 103, 223, 101, 107]
        pairs += [(211, 103), (223, 109), (101, 211), (107, 223), (211, 223)]
        counts += [31, 41, 53, 59, 61]
    lookup = {body: index for index, body in enumerate(ids)}
    sign = {101: 1, 103: -1, 107: 1, 109: -1, 211: 1, 223: -1}
    return ConnectomeGraph(
        np.asarray(ids, dtype=np.int64),
        np.asarray([lookup[source] for source, _ in pairs], dtype=np.int64),
        np.asarray([lookup[target] for _, target in pairs], dtype=np.int64),
        np.asarray(counts, dtype=np.float32), np.asarray([sign[body] for body in ids], dtype=np.int8),
        {"source": "MaleCNS v1.0 TEST fixture", "synthetic": False},
    )


class ExpandModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.graph = _graph()
        self.graph_path = self.root / "graph.npz"
        self.graph.save(self.graph_path)
        self.checkpoint = self.root / "trained.pt"
        self.output = self.root / "expanded.pt"
        self.make_checkpoint()

    def make_checkpoint(self, hidden=8):
        torch.manual_seed(17)
        self.args = {"internal_steps": 3, "ports": 2, "encoder_hidden": hidden,
                     "readout_hidden": hidden, "propagation": "dense", "freeze_recurrent": False,
                     "input_body_ids": [101, 107], "output_body_ids": [103, 109]}
        self.model = ConnectomeValue(self.graph, **self.args)
        with torch.no_grad():
            self.model.edge_logscale.copy_(torch.linspace(-1, 1, len(self.graph.sources)))
            self.model.bias.copy_(torch.linspace(0.01, 0.04, 4))
            self.model.alpha_logit.copy_(torch.linspace(-0.8, 0.8, 4))
        self.saved = {
            "format_version": 1, "kind": "connectome", "model_args": self.args,
            "graph": graph_to_checkpoint(self.graph), "state_dict": self.model.state_dict(),
            "dataset_sha256": "a" * 64, "dataset_split_sha256": "b" * 64,
            "seed": 17, "learning": "trained fitted value iteration", "val_mae": 0.125,
            "epoch": 9, "step": 1000, "search_validation": {"solved": 2},
        }
        torch.save(self.saved, self.checkpoint)

    def expand(self, **overrides):
        options = {"encoder_hidden": 16, "readout_hidden": 16, **overrides}
        return expand_model(self.checkpoint, self.graph_path, self.output, **options)

    def test_same_graph_adapter_widening_preserves_exact_predictions(self):
        self.expand()
        expanded, device, saved = load_checkpoint(self.output, "cpu")
        states = torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U F"),
                                        apply_moves(SOLVED, "L2 B' D")]), dtype=torch.uint8)
        with torch.no_grad():
            torch.testing.assert_close(expanded(states), self.model(states), rtol=0, atol=0)
            torch.testing.assert_close(expanded.connection_weights(), self.model.connection_weights(), rtol=0, atol=0)
        self.assertEqual(str(device), "cpu")
        self.assertEqual(saved["model_args"]["internal_steps"], 3)
        self.assertEqual(saved["model_args"]["input_body_ids"], [101, 107])
        self.assertEqual(saved["model_args"]["output_body_ids"], [103, 109])
        torch.testing.assert_close(expanded.encoder[0].weight[:8], self.model.encoder[0].weight, rtol=0, atol=0)
        self.assertTrue(torch.count_nonzero(expanded.encoder[2].weight[:, 8:]) == 0)
        self.assertTrue(torch.count_nonzero(expanded.readout[2].weight[:, 8:]) == 0)

    def test_linear_to_relu_adapter_preserves_exact_predictions(self):
        self.make_checkpoint(hidden=0)
        self.expand(encoder_hidden=8, readout_hidden=8)
        expanded, _, _ = load_checkpoint(self.output, "cpu")
        states = torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U F")]), dtype=torch.uint8)
        with torch.no_grad():
            torch.testing.assert_close(expanded(states), self.model(states), rtol=0, atol=0)

    def test_larger_reordered_graph_preserves_ports_nodes_signs_and_effective_edges(self):
        larger = _graph(larger=True)
        larger.save(self.graph_path)
        report = self.expand()
        expanded, _, saved = load_checkpoint(self.output, "cpu")
        node_lookup = {int(body): index for index, body in enumerate(larger.node_ids)}
        node_map = [node_lookup[int(body)] for body in self.graph.node_ids]
        edge_lookup = {(int(larger.node_ids[source]), int(larger.node_ids[target])): index
                       for index, (source, target) in enumerate(zip(larger.sources, larger.targets))}
        edge_map = [edge_lookup[(int(self.graph.node_ids[source]), int(self.graph.node_ids[target]))]
                    for source, target in zip(self.graph.sources, self.graph.targets)]
        torch.testing.assert_close(expanded.bias[node_map], self.model.bias, rtol=0, atol=0)
        torch.testing.assert_close(expanded.alpha_logit[node_map], self.model.alpha_logit, rtol=0, atol=0)
        torch.testing.assert_close(expanded.connection_weights()[edge_map], self.model.connection_weights(), rtol=2e-6, atol=1e-8)
        np.testing.assert_array_equal(larger.node_ids[expanded.input_nodes.numpy()], [101, 107])
        np.testing.assert_array_equal(larger.node_ids[expanded.output_nodes.numpy()], [103, 109])
        new_edges = sorted(set(range(len(larger.sources))) - set(edge_map))
        torch.testing.assert_close(expanded.edge_logscale[new_edges], torch.full((5,), -2.0), rtol=0, atol=0)
        self.assertTrue(all(parameter.requires_grad for parameter in expanded.parameters()))
        np.testing.assert_array_equal(saved["graph"]["signs"].numpy(), larger.signs)
        self.assertEqual(report["expansion_provenance"]["retained_edges"], 8)
        self.assertEqual(report["expansion_provenance"]["new_edges"], 5)
        self.assertLess(report["expansion_provenance"]["old_edge_max_abs_error"], 1e-7)

    def test_untrained_provenance_never_reuses_old_metrics_as_new_results(self):
        source_before, graph_before = self.checkpoint.read_bytes(), self.graph_path.read_bytes()
        report = self.expand()
        saved = torch.load(self.output, map_location="cpu", weights_only=True)
        self.assertTrue(saved["expansion_untrained"])
        self.assertIn("expansion_untrained", saved["learning"])
        for key in ("val_mae", "epoch", "step", "search_validation", "training_state", "deployment"):
            self.assertNotIn(key, saved)
        self.assertEqual(saved["expansion_provenance"]["source_metrics"]["val_mae"], 0.125)
        self.assertEqual(saved["expansion_provenance"]["source_metrics"]["learning"], "trained fitted value iteration")
        self.assertEqual(saved["dataset_sha256"], "a" * 64)
        self.assertEqual(saved["dataset_split_sha256"], "b" * 64)
        with self.assertRaises(ValueError):
            validate_project_checkpoint(saved)
        self.assertEqual(self.checkpoint.read_bytes(), source_before)
        self.assertEqual(self.graph_path.read_bytes(), graph_before)
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text(encoding="utf-8")), report)

    def test_missing_old_node_edge_and_sign_change_are_rejected(self):
        changes = [
            lambda graph: graph.node_ids.__setitem__(0, 997),
            lambda graph: (setattr(graph, "sources", graph.sources[1:]),
                           setattr(graph, "targets", graph.targets[1:]), setattr(graph, "counts", graph.counts[1:])),
            lambda graph: graph.signs.__setitem__(0, -1),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                graph = deepcopy(self.graph)
                change(graph)
                graph.save(self.graph_path)
                with self.assertRaises(ValueError):
                    self.expand()
                self.assertFalse(self.output.exists())

    def test_synthetic_control_and_corrupted_source_buffers_are_rejected(self):
        for metadata in ({"source": "SYNTHETIC", "synthetic": True},
                         {"source": "MaleCNS v1.0", "synthetic": False, "control": "rewired"}):
            graph = deepcopy(self.graph)
            graph.metadata = metadata
            graph.save(self.graph_path)
            with self.assertRaises(ValueError):
                self.expand()
        self.graph.save(self.graph_path)
        saved = deepcopy(self.saved)
        saved["state_dict"]["base_weights"][0] *= 2
        torch.save(saved, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "buffers disagree"):
            self.expand()

    def test_shrinking_invalid_width_and_nonfinite_initialization_are_rejected(self):
        for options in ({"encoder_hidden": 4}, {"readout_hidden": -1},
                        {"encoder_hidden": True}, {"new_edge_logscale": float("nan")},
                        {"new_edge_logscale": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.expand(**options)
        self.make_checkpoint(hidden=0)
        with self.assertRaisesRegex(ValueError, "at least 4"):
            self.expand(encoder_hidden=3)
        self.assertFalse(self.output.exists())

    def test_existing_output_requires_force_and_inputs_are_protected(self):
        self.expand()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.expand()
        self.expand(force=True)
        for protected in (self.checkpoint, self.graph_path):
            with self.subTest(protected=protected), self.assertRaises(ValueError):
                expand_model(self.checkpoint, self.graph_path, protected, force=True)

    def test_new_random_parameters_are_reproducible_and_hidden_defaults_preserve_width(self):
        self.expand()
        first = torch.load(self.output, map_location="cpu", weights_only=True)["state_dict"]
        second_output = self.root / "second.pt"
        expand_model(self.checkpoint, self.graph_path, second_output, encoder_hidden=16, readout_hidden=16)
        second = torch.load(second_output, map_location="cpu", weights_only=True)["state_dict"]
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
        default_output = self.root / "defaults.pt"
        report = expand_model(self.checkpoint, self.graph_path, default_output)
        self.assertEqual(report["model_args"]["encoder_hidden"], 8)
        self.assertEqual(report["model_args"]["readout_hidden"], 8)

    def test_cli_dispatch_is_cpu_initialization_only(self):
        args = make_parser().parse_args(["expand-model", "--checkpoint", "old.pt", "--graph", "larger.npz",
                                        "--output", "init.pt", "--encoder-hidden", "1024", "--readout-hidden", "1024"])
        with patch("malecns_cube.expand_model.expand_model", return_value={"expansion_untrained": True}) as expand, \
                patch("malecns_cube.cli.emit") as emit:
            run(args)
        expand.assert_called_once_with("old.pt", "larger.npz", "init.pt", 1024, 1024, -2.0, False)
        emit.assert_called_once_with({"expansion_untrained": True})


if __name__ == "__main__":
    unittest.main()
