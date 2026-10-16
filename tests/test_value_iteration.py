"""Correctness and restart guarantees for Bellman distance training."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from malecns_cube.cube import SOLVED, SOLVED_KEY, apply_moves, successors
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.graph import synthetic_graph
from malecns_cube.models import ConnectomeValue
from malecns_cube.train import evaluate, graph_to_checkpoint, load_checkpoint
from malecns_cube.value_iteration import (
    bellman_targets, sample_scrambled_states, train_value,
)


class LookupValue(torch.nn.Module):
    """Deliberately gives the goal a bad value to test the exact boundary."""

    def __init__(self, values):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(0.0))
        self.values = values
        self.batch_sizes = []
        self.gradient_modes = []

    def forward(self, states):
        self.batch_sizes.append(len(states))
        self.gradient_modes.append(torch.is_grad_enabled())
        values = [self.values[row.tobytes()] for row in states.cpu().numpy()]
        return torch.tensor(values, dtype=torch.float32, device=states.device) + self.offset


class BellmanTests(unittest.TestCase):
    def test_exact_goal_and_minimum_over_all_actions_without_gradients(self):
        states = np.stack([SOLVED, apply_moves(SOLVED, "R"),
                           apply_moves(SOLVED, "R U"), apply_moves(SOLVED, "F R U2")])
        values = {}
        for state in states:
            for index, child in enumerate(successors(state)):
                values[child.tobytes()] = 2.0 + (index * 7 % 19) / 4
        values[SOLVED_KEY] = 999.0
        model = LookupValue(values)
        expected = []
        for state in states:
            expected.append(0.0 if np.array_equal(state, SOLVED) else 1.0 + min(
                0.0 if np.array_equal(child, SOLVED) else values[child.tobytes()]
                for child in successors(state)))
        target = bellman_targets(model, states, torch.device("cpu"), batch_size=7)
        torch.testing.assert_close(target, torch.tensor(expected))
        self.assertEqual(float(target[1]), 1.0)
        self.assertFalse(target.requires_grad)
        self.assertIsNone(target.grad_fn)
        self.assertIsNone(model.offset.grad)
        self.assertGreater(len(model.batch_sizes), 1)
        self.assertLessEqual(max(model.batch_sizes), 7)
        self.assertFalse(any(model.gradient_modes))


class ScrambleSamplingTests(unittest.TestCase):
    def test_seeded_sampling_blocks_held_out_parents_and_children(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            build_dataset(path, depth=2, seed=42)
            data = load_dataset(path)
            held_out = np.concatenate([data["val"], data["test"]])
            forbidden = frozenset(data["states"][index].tobytes() for index in held_out)
            first = sample_scrambled_states(np.random.default_rng(137), 64, 5,
                                            forbidden_keys=forbidden)
            second = sample_scrambled_states(np.random.default_rng(137), 64, 5,
                                             forbidden_keys=forbidden)
        states, lengths, rejected = first
        np.testing.assert_array_equal(states, second[0])
        np.testing.assert_array_equal(lengths, second[1])
        self.assertEqual(rejected, second[2])
        self.assertEqual(states.shape, (64, 54))
        self.assertEqual(states.dtype, np.uint8)
        self.assertTrue(np.issubdtype(lengths.dtype, np.integer))
        self.assertTrue(np.all((lengths >= 1) & (lengths <= 5)))
        self.assertGreaterEqual(rejected, 0)
        for state in states:
            self.assertNotIn(state.tobytes(), forbidden)
            self.assertFalse({child.tobytes() for child in successors(state)} & forbidden)
            np.testing.assert_array_equal(np.bincount(state, minlength=6), np.full(6, 9))
            np.testing.assert_array_equal(state.reshape(6, 9)[:, 4], np.arange(6))

    def test_rejection_is_counted_and_impossible_request_fails(self):
        forbidden = frozenset([SOLVED_KEY, *(s.tobytes() for s in successors(SOLVED))])
        states, lengths, rejected = sample_scrambled_states(
            np.random.default_rng(13), 32, 5, forbidden_keys=forbidden)
        self.assertGreater(rejected, 0)
        self.assertTrue(np.all(lengths >= 3))
        self.assertEqual(len(states), 32)
        with self.assertRaises((ValueError, RuntimeError)):
            sample_scrambled_states(np.random.default_rng(13), 2, 1,
                                    forbidden_keys=frozenset([SOLVED_KEY]), max_rounds=2)


class ValueTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, root):
        """Synthetic fixture exercises the connectome model without claiming provenance."""
        data_path = root / "data.npz"
        build_dataset(data_path, depth=2, seed=42)
        data = load_dataset(data_path)
        torch.manual_seed(19)
        graph = synthetic_graph(8, 2, seed=19)
        args = {"internal_steps": 2, "ports": 2, "freeze_recurrent": False}
        model = ConnectomeValue(graph, **args).eval()
        checkpoint = root / "supervised.pt"
        torch.save({
            "format_version": 1, "kind": "connectome", "model_args": args,
            "graph": graph_to_checkpoint(graph), "state_dict": model.state_dict(),
            "dataset_sha256": data["metadata"]["sha256"],
            "dataset_split_sha256": data["metadata"]["split_sha256"],
            "epoch": 1, "seed": 19,
        }, checkpoint)
        return data_path, checkpoint, data, model

    def config(self, root, data_path, checkpoint, output, steps, **overrides):
        settings = {
            "init_checkpoint": checkpoint.as_posix(), "seed": 71, "device": "cpu",
            "cpu_threads": 1, "steps": steps, "batch_size": 8,
            "learning_rate": 0.001, "anchor_fraction": 0.25,
            "target_batch_size": 7, "target_update_interval": 3,
            "eval_interval": 2, "gradient_clip": 1.0, "output": output.as_posix(),
        }
        settings.update(overrides)
        lines = ["[data]", "dataset = " + json.dumps(data_path.as_posix()), "", "[training]"]
        lines.extend(f"{key} = {json.dumps(value)}" for key, value in settings.items())
        lines.extend(["", "[sampling]", "initial_max_depth = 3", "max_depth = 4",
                      "increment_every = 2", "max_rounds = 256", ""])
        path = root / f"config-{output.name}-{steps}.toml"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(first, second)

    def test_expansion_marker_survives_step_zero_and_clears_after_training(self):
        from malecns_cube import value_iteration

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data_path, initial_path, _, _ = self.fixture(root)
            _, _, saved = load_checkpoint(initial_path, "cpu")
            saved["expansion_untrained"] = True
            saved["expansion_provenance"] = {"source_checkpoint_sha256": "prior-trained-model"}
            torch.save(saved, initial_path)
            output = root / "run"
            config = self.config(root, data_path, initial_path, output, 1)
            records = []
            writer = value_iteration._save_checkpoint

            def capture(path, payload):
                records.append((payload["step"], payload.get("expansion_untrained"),
                                payload.get("expansion_provenance")))
                return writer(path, payload)

            with patch("malecns_cube.value_iteration._save_checkpoint", side_effect=capture):
                train_value(config)
            self.assertTrue(any(step == 0 and flag is True for step, flag, _ in records))
            self.assertTrue(any(step == 1 and flag is False for step, flag, _ in records))
            self.assertTrue(all(flag is (step == 0) for step, flag, _ in records))
            self.assertTrue(all(provenance == saved["expansion_provenance"]
                                for _, _, provenance in records))

    def test_tiny_connectome_training_preserves_topology_and_checkpoint_api(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data_path, checkpoint, data, initial = self.fixture(root)
            output = root / "run"
            config = self.config(root, data_path, checkpoint, output, 4)
            captured = []
            sampler = sample_scrambled_states

            def checked_sampler(*args, **kwargs):
                captured.append(kwargs.get("forbidden_keys", args[3] if len(args) > 3 else frozenset()))
                return sampler(*args, **kwargs)

            with patch("malecns_cube.value_iteration.sample_scrambled_states", checked_sampler):
                result = train_value(config)
            self.assertIsInstance(result, dict)
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "last.pt").is_file())
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue((output / "metrics.jsonl").is_file())
            held_out = set(data["states"][index].tobytes()
                           for index in np.concatenate([data["val"], data["test"]]))
            self.assertTrue(captured)
            self.assertTrue(all(held_out.issubset(keys) for keys in captured))
            best, device, metadata = load_checkpoint(output / "best.pt", "cpu")
            self.assertIsInstance(best, ConnectomeValue)
            self.assertTrue(metadata["graph"]["metadata"]["synthetic"])
            torch.testing.assert_close(best.indices, initial.indices)
            torch.testing.assert_close(best.base_weights, initial.base_weights)
            inputs = torch.tensor(data["states"][data["test"]], device=device)
            self.assertTrue(torch.isfinite(best(inputs)).all())
            evaluation = evaluate(output / "best.pt", data_path, "cpu")
            self.assertEqual(evaluation["states"], len(data["test"]))
            self.assertTrue(np.isfinite(evaluation["mae"]))
            initial_error = evaluate(checkpoint, data_path, "cpu", split="val")["mae"]
            best_error = evaluate(output / "best.pt", data_path, "cpu", split="val")["mae"]
            self.assertLessEqual(best_error, initial_error + 1e-7)
            final = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(final["step"], 4)
            torch.testing.assert_close(final["state_dict"]["indices"], initial.indices)
            self.assertTrue(any(not torch.equal(final["state_dict"][name], value)
                                for name, value in initial.state_dict().items()
                                if name in dict(initial.named_parameters())))

    def test_resume_matches_uninterrupted_online_target_and_adam(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data_path, checkpoint, _, _ = self.fixture(root)
            continuous, resumed = root / "continuous", root / "resumed"
            train_value(self.config(root, data_path, checkpoint, continuous, 4))
            config = self.config(root, data_path, checkpoint, resumed, 2)
            train_value(config)
            train_value(config, steps_override=4, resume_path=resumed / "last.pt")
            full = torch.load(continuous / "last.pt", map_location="cpu", weights_only=True)
            split = torch.load(resumed / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(full["step"], 4)
            self.assertEqual(split["step"], 4)
            self.assert_nested_equal(full["state_dict"], split["state_dict"])
            for key in ("target_state_dict", "optimizer", "numpy_rng_state", "torch_rng_state",
                        "cuda_rng_states", "best_val_mae", "best_step"):
                self.assert_nested_equal(full["training_state"][key], split["training_state"][key])
            best_full = torch.load(continuous / "best.pt", map_location="cpu", weights_only=True)
            best_split = torch.load(resumed / "best.pt", map_location="cpu", weights_only=True)
            self.assert_nested_equal(best_full["state_dict"], best_split["state_dict"])

    def test_existing_run_and_mismatched_resume_are_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data_path, checkpoint, _, _ = self.fixture(root)
            output = root / "run"
            config = self.config(root, data_path, checkpoint, output, 2)
            train_value(config)
            last = output / "last.pt"
            before = last.read_bytes()
            with self.assertRaises(ValueError):
                train_value(config)
            wrong = self.config(root, data_path, checkpoint, output, 4, learning_rate=0.002)
            with self.assertRaises(ValueError):
                train_value(wrong, resume_path=last)
            with self.assertRaises(ValueError):
                train_value(config, steps_override=4, output_override=root / "other", resume_path=last)
            self.assertEqual(last.read_bytes(), before)

    def test_resume_restores_committed_best_after_future_save_or_missing_file(self):
        for best_status in ("future", "missing"):
            with self.subTest(best_status=best_status), tempfile.TemporaryDirectory() as directory, \
                    redirect_stdout(io.StringIO()):
                root = Path(directory)
                data_path, checkpoint, _, _ = self.fixture(root)
                output = root / "run"
                config = self.config(root, data_path, checkpoint, output, 2)
                train_value(config)
                committed_best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                if best_status == "future":
                    # A best-file commit can finish immediately before a process interruption,
                    # while last.pt still belongs to an earlier completed validation.
                    future = deepcopy(committed_best)
                    future["step"], future["val_mae"] = 999, -100.0
                    future["state_dict"]["readout.bias"].add_(123.0)
                    torch.save(future, output / "best.pt")
                else:
                    (output / "best.pt").unlink()
                # Stop before any new update: restoration must happen from last.pt itself,
                # rather than relying on a later improved validation to overwrite best.pt.
                with patch("malecns_cube.value_iteration.sample_scrambled_states",
                           side_effect=RuntimeError("stop after resume preparation")):
                    with self.assertRaisesRegex(RuntimeError, "stop after resume preparation"):
                        train_value(config, steps_override=4, resume_path=output / "last.pt")
                restored = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                self.assert_nested_equal(restored, committed_best)

    def test_last_metadata_reports_current_validation_instead_of_historical_best(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data_path, checkpoint, _, _ = self.fixture(root)
            output = root / "run"
            # This deterministic fixture overshoots its best validation with a large rate.
            # It verifies the distinction between the current and the selected models.
            config = self.config(root, data_path, checkpoint, output, 4, learning_rate=0.5)
            train_value(config)
            last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            measured = evaluate(output / "last.pt", data_path, "cpu", split="val")["mae"]
            self.assertGreater(measured, last["training_state"]["best_val_mae"] + 1e-4)
            self.assertAlmostEqual(last["val_mae"], measured, places=7)


if __name__ == "__main__":
    unittest.main()
