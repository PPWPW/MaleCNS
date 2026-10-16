import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from malecns_cube.cube import SOLVED, apply_moves
from malecns_cube.graph import synthetic_graph
from malecns_cube.models import ConnectomeValue
from malecns_cube.project import export_model, resolve_checkpoint
from malecns_cube.search import solve
from malecns_cube.train import graph_to_checkpoint, load_checkpoint


class ProjectModelTests(unittest.TestCase):
    def checkpoint(self, root, synthetic=False):
        graph = synthetic_graph(8, 2)
        graph.metadata.update(source="MaleCNS test fixture", synthetic=synthetic)
        model = ConnectomeValue(graph, ports=2, internal_steps=2).eval()
        path = root / "source.pt"
        torch.save({
            "format_version": 1, "kind": "connectome", "model_args": {"ports": 2, "internal_steps": 2},
            "graph": graph_to_checkpoint(graph), "state_dict": model.state_dict(),
            "dataset_sha256": "test", "dataset_split_sha256": "test-split",
            "val_mae": 0.2, "seed": 42, "step": 100,
            "learning": "anchored fitted value iteration v1", "training_state": {"optimizer": "fixture"},
        }, path)
        return path, model

    def test_portable_export_preserves_prediction_topology_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, model = self.checkpoint(root)
            destination = root / "package" / "model.pt"
            result = export_model(source, destination)
            loaded, device, payload = load_checkpoint(destination, "cpu")
            states = torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U")]), device=device)
            torch.testing.assert_close(loaded(states), model(states))
            torch.testing.assert_close(loaded.indices, model.indices)
            self.assertNotIn("training_state", payload)
            card = json.loads(Path(result["model_card"]).read_text(encoding="utf-8"))
            self.assertEqual(card["model_sha256"], hashlib.sha256(destination.read_bytes()).hexdigest())
            self.assertEqual(card["graph"]["nodes"], 8)
            self.assertEqual(card["selected_step"], 100)
            # Loading the exported model has no dependency on the original files.
            source.unlink()
            load_checkpoint(destination, "cpu")

    def test_export_protects_source_existing_files_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = self.checkpoint(root)
            with self.assertRaises(ValueError):
                export_model(source, source, force=True)
            destination = root / "model.pt"
            export_model(source, destination)
            before = destination.read_bytes()
            with self.assertRaises(ValueError):
                export_model(source, destination)
            self.assertEqual(before, destination.read_bytes())
            export_model(source, destination, force=True)
            fake, _ = self.checkpoint(root, synthetic=True)
            with self.assertRaisesRegex(ValueError, "real MaleCNS"):
                export_model(fake, root / "fake.pt")
            self.assertFalse((root / "fake.pt").exists())

    def test_default_model_selection_and_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            later = root / "later.pt"
            later.touch()
            with patch("malecns_cube.project.PROJECT_ROOT", root), \
                    patch("malecns_cube.project.MODEL_CANDIDATES", ("first.pt", "later.pt")):
                self.assertEqual(resolve_checkpoint(), later.resolve())
                with self.assertRaises(FileNotFoundError):
                    resolve_checkpoint(root / "missing.pt")

    def test_untrained_expansion_cannot_be_exported_as_deployment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = self.checkpoint(root)
            _, _, saved = load_checkpoint(source, "cpu")
            saved["expansion_untrained"] = True
            torch.save(saved, source)
            destination = root / "expanded.pt"
            with self.assertRaisesRegex(ValueError, "must be trained"):
                export_model(source, destination)
            self.assertFalse(destination.exists())


class InteractiveSearchTests(unittest.TestCase):
    def test_cancellation_reports_progress_without_a_fake_solution(self):
        observations = []
        result = solve(apply_moves(SOLVED, "R U F"), progress=observations.append,
                       cancelled=lambda: True)
        self.assertFalse(result.solved)
        self.assertEqual(result.moves, [])
        self.assertEqual(result.reason, "cancelled")
        self.assertEqual(result.expanded, 0)
        self.assertEqual(observations[-1]["generated"], result.generated)

    def test_progress_reports_verified_completion_and_finite_budgets(self):
        observations = []
        result = solve(apply_moves(SOLVED, "R"), progress=observations.append, max_seconds=2)
        self.assertTrue(result.solved)
        self.assertEqual(observations[-1]["expanded"], result.expanded)
        self.assertEqual(observations[-1]["generated"], result.generated)
        for budget in (float("nan"), float("inf"), 0):
            with self.assertRaises(ValueError):
                solve(SOLVED, max_seconds=budget)
        with self.assertRaises(ValueError):
            solve(np.zeros(53, dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
