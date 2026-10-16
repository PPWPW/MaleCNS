"""Search-driven model selection, isolation, and committed resume snapshots."""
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

from malecns_cube.cube import SOLVED, apply_moves, successors
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.models import MLPValue
from malecns_cube.search import SearchResult
from malecns_cube.search_validation import (
    build_search_validation_suite, evaluate_search_validation,
    search_validation_rank, search_validation_settings, suite_forbidden_keys,
)
from malecns_cube.train import load_checkpoint
from malecns_cube.value_iteration import sample_scrambled_states, train_value


class SearchSuiteTests(unittest.TestCase):
    def settings(self, **overrides):
        supplied = {"depths": [4, 6], "samples_per_depth": 2, "seed": 913,
                    "max_expansions": 1, "max_seconds": 0.1, "expansion_batch_size": 2}
        supplied.update(overrides)
        return search_validation_settings({"search_validation": supplied})

    def test_settings_are_optional_and_validate_numeric_types(self):
        self.assertIsNone(search_validation_settings({}))
        for change in ({"interval": True}, {"seed": -1}, {"depths": [8, 8]},
                       {"depths": [True]}, {"max_seconds": float("nan")},
                       {"heuristic_weight": -1}, {"unexpected": 3}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.settings(**change)

    def test_suite_is_reproducible_and_excludes_anchors_and_all_target_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            build_dataset(path, depth=2)
            data = load_dataset(path)
            exact = frozenset(row.tobytes() for row in data["states"])
            first = build_search_validation_suite(self.settings(), exact)
            second = build_search_validation_suite(self.settings(), exact)
            self.assertEqual(first, second)
            self.assertEqual(len(first["samples"]), 4)
            forbidden = suite_forbidden_keys(first)
            self.assertFalse(forbidden & exact)
            for row in first["samples"]:
                state = apply_moves(SOLVED, row["scramble"])
                self.assertEqual(state.tobytes().hex(), row["state_hex"])
                self.assertEqual(len(row["scramble"]), row["generating_depth"])
                self.assertNotIn("distance", row)
            states, _, _ = sample_scrambled_states(np.random.default_rng(19), 32, 6, forbidden)
            for state in states:
                self.assertNotIn(state.tobytes(), forbidden)
                self.assertFalse({child.tobytes() for child in successors(state)} & forbidden)

    def test_selection_rewards_success_before_depth_length_and_mae(self):
        base = {"solved": 0, "weighted_solved": 0, "successful_path_length": 0,
                "successful_expansions": 0, "val_mae": 0.01}
        success = {**base, "solved": 1, "weighted_solved": 8,
                   "successful_path_length": 10, "successful_expansions": 999,
                   "val_mae": 10.0}
        self.assertGreater(search_validation_rank(success), search_validation_rank(base))
        deeper = {**success, "weighted_solved": 12, "successful_path_length": 14}
        self.assertGreater(search_validation_rank(deeper), search_validation_rank(success))
        shorter = {**success, "successful_path_length": 8}
        self.assertGreater(search_validation_rank(shorter), search_validation_rank(success))
        fewer = {**success, "successful_expansions": 20}
        self.assertGreater(search_validation_rank(fewer), search_validation_rank(success))
        with self.assertRaises(ValueError):
            search_validation_rank({**base, "val_mae": float("nan")})

    def test_zero_success_is_explicit_and_budgets_remain_identical(self):
        suite = build_search_validation_suite(self.settings(samples_per_depth=1))
        outcome = SearchResult(False, [], 1, 18, 0.1, "expansion budget exhausted", "fixture")
        model = MLPValue(hidden_size=8)
        with patch("malecns_cube.search_validation.solve", return_value=outcome) as mocked:
            result = evaluate_search_validation(model, torch.device("cpu"), suite, 0.5)
        self.assertEqual(result["solved"], 0)
        self.assertFalse(result["has_success_evidence"])
        self.assertEqual(mocked.call_count, 2)
        for call in mocked.call_args_list:
            self.assertEqual(call.kwargs["max_expansions"], 1)
            self.assertEqual(call.kwargs["max_seconds"], 0.1)
            self.assertEqual(call.kwargs["expansion_batch_size"], 2)
        invalid = SearchResult(True, [], 1, 18, 0.1, "goal reached", "fixture")
        with patch("malecns_cube.search_validation.solve", return_value=invalid):
            with self.assertRaisesRegex(RuntimeError, "does not restore"):
                evaluate_search_validation(model, torch.device("cpu"), suite, 0.5)


class SearchTrainingTests(unittest.TestCase):
    def fixture(self, root):
        torch.set_num_threads(1)
        data_path = root / "data.npz"
        build_dataset(data_path, depth=2)
        data = load_dataset(data_path)
        torch.manual_seed(19)
        model = MLPValue(hidden_size=8)
        checkpoint = root / "supervised.pt"
        torch.save({
            "format_version": 1, "kind": "mlp", "model_args": {"hidden_size": 8},
            "graph": None, "state_dict": model.state_dict(), "epoch": 1, "seed": 19,
            "dataset_sha256": data["metadata"]["sha256"],
            "dataset_split_sha256": data["metadata"]["split_sha256"],
        }, checkpoint)
        output = root / "run"
        config = root / "config.toml"
        lines = ["[data]", "dataset = " + json.dumps(data_path.as_posix()), "", "[training]"]
        settings = {
            "init_checkpoint": checkpoint.as_posix(), "output": output.as_posix(),
            "seed": 71, "device": "cpu", "cpu_threads": 1, "steps": 3,
            "batch_size": 8, "learning_rate": 0.001, "anchor_fraction": 0.25,
            "target_batch_size": 7, "target_update_interval": 2, "eval_interval": 2,
        }
        lines.extend(f"{key} = {json.dumps(value)}" for key, value in settings.items())
        lines.extend(["", "[sampling]", "initial_max_depth = 4", "max_depth = 6",
                      "increment_every = 2", "max_rounds = 256", "", "[search_validation]",
                      "seed = 913", "depths = [4, 6]", "samples_per_depth = 1",
                      "interval = 2", "max_expansions = 1", "max_seconds = 0.1",
                      "expansion_batch_size = 2", ""])
        config.write_text("\n".join(lines), encoding="utf-8")
        return config, output, data

    def test_enabled_run_commits_distinct_search_model_and_isolation(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            config, output, data = self.fixture(Path(directory))
            captured = []

            def checked(*args, **kwargs):
                captured.append(args[3])
                return sample_scrambled_states(*args, **kwargs)

            with patch("malecns_cube.value_iteration.sample_scrambled_states", checked):
                result = train_value(config)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            suite = manifest["search_validation"]
            forbidden = suite_forbidden_keys(suite)
            self.assertTrue(all(forbidden.issubset(keys) for keys in captured))
            self.assertFalse(forbidden & {row.tobytes() for row in data["states"]})
            self.assertIn("search_validation", manifest["protocol"])
            events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in events if row.get("event") == "search_validation"],
                             [0, 2, 3])
            self.assertFalse(result["search_validation_has_success_evidence"])
            model, _, saved = load_checkpoint(output / "best-search.pt", "cpu")
            self.assertIsInstance(model, MLPValue)
            self.assertNotIn("training_state", saved)
            self.assertEqual(saved["search_validation"], result["best_search_validation"])
            last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            committed = last["training_state"]["search_validation"]
            self.assertEqual(committed["best_checkpoint"]["step"], committed["best_step"])
            self.assertEqual(committed["best_checkpoint"]["search_validation"], committed["best_result"])
            self.assertEqual(committed["current_step"], 3)

    def test_resume_recovers_missing_or_future_search_checkpoint(self):
        for status in ("future", "missing"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory, \
                    redirect_stdout(io.StringIO()):
                config, output, _ = self.fixture(Path(directory))
                train_value(config)
                committed = torch.load(output / "best-search.pt", map_location="cpu", weights_only=True)
                if status == "future":
                    future = deepcopy(committed)
                    future["step"] = 999
                    future["state_dict"]["net.0.bias"].add_(999)
                    torch.save(future, output / "best-search.pt")
                else:
                    (output / "best-search.pt").unlink()
                with patch("malecns_cube.value_iteration.sample_scrambled_states",
                           side_effect=RuntimeError("stop after recovery")):
                    with self.assertRaisesRegex(RuntimeError, "stop after recovery"):
                        train_value(config, steps_override=4, resume_path=output / "last.pt")
                restored = torch.load(output / "best-search.pt", map_location="cpu", weights_only=True)
                self.assertEqual(restored["step"], committed["step"])
                self.assertEqual(restored["search_validation"], committed["search_validation"])
                for key in committed["state_dict"]:
                    torch.testing.assert_close(restored["state_dict"][key], committed["state_dict"][key],
                                               rtol=0, atol=0)

    def test_missing_committed_search_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            config, output, _ = self.fixture(Path(directory))
            train_value(config)
            last_path = output / "last.pt"
            last = torch.load(last_path, map_location="cpu", weights_only=True)
            del last["training_state"]["search_validation"]
            torch.save(last, last_path)
            before = (output / "best-search.pt").read_bytes()
            with self.assertRaisesRegex(ValueError, "committed search-validation"):
                train_value(config, steps_override=4, resume_path=last_path)
            self.assertEqual((output / "best-search.pt").read_bytes(), before)

    def test_enabled_resume_matches_training_weights_and_selected_search_step(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            continuous_root, resumed_root = root / "continuous", root / "resumed"
            continuous_root.mkdir()
            resumed_root.mkdir()
            continuous_config, continuous, _ = self.fixture(continuous_root)
            resumed_config, resumed, _ = self.fixture(resumed_root)
            train_value(continuous_config, steps_override=4)
            train_value(resumed_config, steps_override=2)
            train_value(resumed_config, steps_override=4, resume_path=resumed / "last.pt")
            first = torch.load(continuous / "last.pt", map_location="cpu", weights_only=True)
            second = torch.load(resumed / "last.pt", map_location="cpu", weights_only=True)
            for key in first["state_dict"]:
                torch.testing.assert_close(first["state_dict"][key], second["state_dict"][key],
                                           rtol=0, atol=0)
            for key in ("target_state_dict",):
                for name in first["training_state"][key]:
                    torch.testing.assert_close(first["training_state"][key][name],
                                               second["training_state"][key][name], rtol=0, atol=0)
            torch.testing.assert_close(first["training_state"]["torch_rng_state"],
                                       second["training_state"]["torch_rng_state"], rtol=0, atol=0)
            left, right = (saved["training_state"]["search_validation"] for saved in (first, second))
            self.assertEqual(left["best_step"], right["best_step"])
            self.assertEqual(search_validation_rank(left["best_result"]),
                             search_validation_rank(right["best_result"]))


if __name__ == "__main__":
    unittest.main()
