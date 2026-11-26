"""Final acceptance must identify its model and independently reproduce inputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from malecns_cube import xl_development as xl
from malecns_cube.cli import make_parser, run
from malecns_cube.cube import SOLVED, apply_moves, inverse_move, is_solved
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.evaluate_search import evaluate_search
from malecns_cube.search import SearchResult
from malecns_cube.search_validation import (
    build_search_validation_suite, search_validation_settings, suite_forbidden_keys,
)


class _CPUValue(nn.Module):
    def forward(self, states):
        return torch.zeros(len(states), device=states.device)


class EvaluateSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "exact.npz"
        build_dataset(self.dataset, depth=1)
        self.data = load_dataset(self.dataset)
        self.checkpoint = self.root / "model.pt"
        self.checkpoint.write_bytes(b"mock MaleCNS checkpoint for CPU tests")
        self.saved = {
            "kind": "connectome", "state_dict": {}, "val_mae": 0.5,
            "dataset_sha256": self.data["metadata"]["sha256"],
            "dataset_split_sha256": self.data["metadata"]["split_sha256"],
            "graph": {"metadata": {"source": "MaleCNS v1.0 fixture", "synthetic": False}},
        }
        loader = patch("malecns_cube.evaluate_search.load_checkpoint",
                       return_value=(_CPUValue(), torch.device("cpu"), self.saved))
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def evaluate(self, **kwargs):
        settings = {"depths": [4, 5], "samples_per_depth": 1, "max_seconds": 0.1,
                    "max_expansions": 1, "device_name": "cpu", **kwargs}
        return evaluate_search(self.checkpoint, self.dataset, **settings)

    def manifest(self):
        settings = search_validation_settings({"search_validation": {
            "depths": [4], "seed": 900, "samples_per_depth": 1, "max_expansions": 1,
        }})
        exact = frozenset(row.tobytes() for row in self.data["states"])
        suite = build_search_validation_suite(settings, exact)
        manifest = {
            "dataset": self.data["metadata"],
            "protocol": {
                "dataset_sha256": self.saved["dataset_sha256"],
                "dataset_split_sha256": self.saved["dataset_split_sha256"],
                "search_validation": {"settings": settings, "suite_sha256": suite["sha256"]},
            }, "search_validation": suite,
        }
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path, manifest

    def test_real_cpu_search_reports_failure_without_success_claim(self):
        report = self.evaluate()
        self.assertEqual(report["samples"], 2)
        self.assertEqual(report["solved"], 0)
        self.assertFalse(report["has_success_evidence"])
        self.assertEqual(report["checkpoint"], str(self.checkpoint.resolve()))
        self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(report["dataset_split_sha256"], self.saved["dataset_split_sha256"])
        self.assertEqual(report["budget"]["expansion_batch_size"], 32)
        for row in report["results"]:
            self.assertEqual(row["moves"], [])
            self.assertFalse(row["replay_verified"])
            self.assertNotIn("distance", row)
            self.assertEqual(apply_moves(SOLVED, row["scramble"]).tobytes().hex(), row["state_hex"])

    def test_suite_is_reproducible_and_excludes_exact_and_validation_clusters(self):
        path, manifest = self.manifest()
        outcome = SearchResult(False, [], 1, 19, 0.01, "expansion budget exhausted", "fixture")
        with patch("malecns_cube.search_validation.solve", return_value=outcome):
            first = self.evaluate(validation_manifest=path)
            second = self.evaluate(validation_manifest=path)
        self.assertEqual(first["test_suite"], second["test_suite"])
        test_keys = suite_forbidden_keys(first["test_suite"])
        self.assertFalse(test_keys & suite_forbidden_keys(manifest["search_validation"]))
        self.assertFalse(test_keys & {state.tobytes() for state in self.data["states"]})
        self.assertEqual(first["validation_exclusion"]["suite_sha256"], manifest["search_validation"]["sha256"])
        self.assertEqual(first["validation_exclusion"]["file_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_bidirectional_engine_is_used_and_recorded_without_forward_search(self):
        with patch("malecns_cube.search_validation.solve", side_effect=AssertionError("Unexpected forward search")):
            report = self.evaluate(search_strategy="bidirectional")
        self.assertEqual(report["search_strategy"], "bidirectional")
        self.assertEqual(report["solved"], 0)
        self.assertTrue(all("bidirectional" in row["heuristic"] for row in report["results"]))

    def test_xl_holdout_evaluates_only_frozen_rows_with_the_manifest_budget(self):
        old_path, _ = self.manifest()
        frozen_path = self.root / "xl.json"
        output = self.root / "report.json"
        outcome = SearchResult(False, [], 1, 19, 0.01, "expansion budget exhausted", "fixture")
        with patch.multiple(xl, DATASET=self.dataset, TRAINING_MANIFEST=old_path,
                            DEVELOPMENT_DEPTHS=[4], DEVELOPMENT_PER_DEPTH=2, FINAL_DEPTHS=[5]):
            xl.prepare_xl_suites(frozen_path)
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            with patch("malecns_cube.evaluate_search.build_search_validation_suite") as build, \
                    patch("malecns_cube.search_validation.solve") as forward, \
                    patch("malecns_cube.search_validation.bidirectional_solve", return_value=outcome) as search:
                report = self.evaluate(xl_manifest=frozen_path, output_path=output)
                build.assert_not_called()
                forward.assert_not_called()
        suite = frozen["final_acceptance"]
        self.assertEqual(report["test_suite"], suite)
        self.assertEqual(report["xl_holdout_manifest"], {"path": str(frozen_path.resolve()),
                                                       "manifest_sha256": frozen["manifest_sha256"]})
        self.assertEqual(report["search_strategy"], "bidirectional")
        self.assertEqual(report["budget"], xl.BUDGET)
        self.assertEqual([call.args[0].tobytes().hex() for call in search.call_args_list],
                         [row["state_hex"] for row in suite["samples"]])
        for call in search.call_args_list:
            self.assertEqual({key: call.kwargs[key] for key in xl.BUDGET}, xl.BUDGET)
        self.assertEqual(json.loads(output.with_suffix(".suite.json").read_text(encoding="utf-8")), suite)

    def test_xl_manifest_is_mutually_exclusive_and_cannot_be_overwritten(self):
        frozen_path = self.root / "xl.suite.json"
        with self.assertRaisesRegex(ValueError, "either an XL holdout manifest or a validation manifest"):
            self.evaluate(xl_manifest=frozen_path, validation_manifest=self.root / "old.json")
        for output in (frozen_path, self.root / "xl.json"):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "distinct"):
                self.evaluate(xl_manifest=frozen_path, output_path=output)
        self.loader.assert_not_called()

    def test_output_saves_full_suite_and_replay_verified_solutions(self):
        settings = search_validation_settings({"search_validation": {
            "depths": [4], "samples_per_depth": 1, "seed": 4210,
            "max_seconds": 0.1, "max_expansions": 1,
            "heuristic_weight": 5.0, "expansion_batch_size": 32,
        }})
        expected = build_search_validation_suite(settings, frozenset(state.tobytes() for state in self.data["states"]))
        sample = expected["samples"][0]
        reference_path = [inverse_move(move) for move in reversed(sample["scramble"])]

        def mocked_search(state, **kwargs):
            self.assertEqual(state.tobytes().hex(), sample["state_hex"])
            self.assertEqual(kwargs["max_expansions"], 1)
            self.assertEqual(kwargs["heuristic_weight"], 5)
            self.assertEqual(kwargs["expansion_batch_size"], 32)
            return SearchResult(True, reference_path, 1, 19, 0.01, "goal reached", "test reference")

        output = self.root / "acceptance.json"
        with patch("malecns_cube.search_validation.solve", side_effect=mocked_search):
            report = self.evaluate(depths=[4], output_path=output)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)
        suite_path = self.root / "acceptance.suite.json"
        self.assertEqual(json.loads(suite_path.read_text(encoding="utf-8")), report["test_suite"])
        self.assertTrue(report["has_success_evidence"])
        self.assertTrue(report["results"][0]["replay_verified"])
        self.assertTrue(is_solved(apply_moves(apply_moves(SOLVED, sample["scramble"]), report["results"][0]["moves"])))
        self.assertEqual(report["solved"], 1)

    def test_checkpoint_requires_both_matching_fingerprints(self):
        for key in ("dataset_sha256", "dataset_split_sha256"):
            for status in ("wrong", "missing"):
                with self.subTest(key=key, status=status):
                    saved = deepcopy(self.saved)
                    if status == "wrong":
                        saved[key] = "0" * 64
                    else:
                        del saved[key]
                    with patch("malecns_cube.evaluate_search.load_checkpoint", return_value=(_CPUValue(), "cpu", saved)):
                        with self.assertRaisesRegex(ValueError, "fingerprints"):
                            self.evaluate()

    def test_loaded_checkpoint_hash_is_stable_even_if_training_updates_file(self):
        original_hash = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        outcome = SearchResult(False, [], 1, 19, 0.01, "expansion budget exhausted", "fixture")

        def search(*args, **kwargs):
            self.checkpoint.write_bytes(b"later training checkpoint")
            return outcome

        with patch("malecns_cube.search_validation.solve", side_effect=search):
            report = self.evaluate()
        self.assertEqual(report["checkpoint_sha256"], original_hash)
        self.assertNotEqual(report["checkpoint_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())

    def test_loading_race_rejects_mismatched_checkpoint_identity(self):
        def load(*args, **kwargs):
            self.checkpoint.write_bytes(b"checkpoint changed during load")
            return _CPUValue(), torch.device("cpu"), self.saved
        with patch("malecns_cube.evaluate_search.load_checkpoint", side_effect=load):
            with self.assertRaisesRegex(ValueError, "changed while loading"):
                self.evaluate()

    def test_independent_final_replay_rejects_falsely_reported_success(self):
        def evaluation(model, device, suite, val_mae):
            return {"results": [{**{key: row[key] for key in
                                    ("generating_depth", "sample", "state_sha256")},
                                  "solved": True, "moves": []} for row in suite["samples"]]}
        output = self.root / "invalid-report.json"
        with patch("malecns_cube.evaluate_search.evaluate_search_validation", side_effect=evaluation):
            with self.assertRaisesRegex(ValueError, "final cube replay"):
                self.evaluate(output_path=output)
        self.assertFalse(output.exists())

    def test_manifest_rejects_mismatched_fingerprints_and_serialized_suite(self):
        path, original = self.manifest()
        changes = [
            lambda m: m["dataset"].update(sha256="wrong"),
            lambda m: m["protocol"].update(dataset_split_sha256="wrong"),
            lambda m: m["search_validation"].update(sha256="wrong"),
            lambda m: m["protocol"]["search_validation"].update(suite_sha256="wrong"),
            lambda m: m["search_validation"]["samples"][0]["scramble"].__setitem__(0, "bad"),
            lambda m: m["search_validation"]["samples"][0].update(state_hex="00" * 53),
            lambda m: m["search_validation"]["samples"][0].update(state_hex="zz" * 54),
            lambda m: m["search_validation"]["samples"][0].update(state_hex=SOLVED.tobytes().hex()),
            lambda m: m["search_validation"]["samples"][0].update(state_sha256="wrong"),
            lambda m: m["search_validation"]["samples"][0].update(distance=4),
            lambda m: m["search_validation"]["settings"].update(depths=[4, 4]),
            lambda m: m.update(search_validation=None),
        ]
        with patch("malecns_cube.search_validation.solve") as solver:
            for index, change in enumerate(changes):
                with self.subTest(index=index):
                    manifest = deepcopy(original)
                    change(manifest)
                    path.write_text(json.dumps(manifest), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.evaluate(validation_manifest=path)
            solver.assert_not_called()

    def test_selected_checkpoint_must_match_manifest_search_fingerprint(self):
        path, _ = self.manifest()
        self.saved["search_validation"] = {"suite_sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "Checkpoint search-validation"):
            self.evaluate(validation_manifest=path)

    def test_output_cannot_overwrite_manifest_or_its_suite_companion(self):
        path, _ = self.manifest()
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.evaluate(validation_manifest=path, output_path=path)
        companion = self.root / "acceptance.suite.json"
        companion.write_bytes(before)
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.evaluate(validation_manifest=companion, output_path=self.root / "acceptance.json")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(companion.read_bytes(), before)

    def test_cli_defaults_and_dispatch(self):
        parser = make_parser()
        args = parser.parse_args(["evaluate-search", "--checkpoint", "model.pt", "--dataset", "exact.npz"])
        self.assertEqual(args.depths, [10, 12, 14])
        self.assertEqual(args.samples_per_depth, 2)
        self.assertEqual(args.seed, 4210)
        self.assertEqual(args.max_seconds, 15)
        self.assertEqual(args.max_expansions, 100000)
        self.assertEqual(args.search_strategy, "forward")
        with patch("malecns_cube.evaluate_search.evaluate_search", return_value={"solved": 0}) as evaluator, \
                patch("malecns_cube.cli.emit") as emit:
            run(args)
        evaluator.assert_called_once_with("model.pt", "exact.npz", "auto", [10, 12, 14], 2,
                                          4210, 15, 100000, 5.0, 32, None, None, "forward")
        emit.assert_called_once_with({"solved": 0})

    def test_invalid_sampling_and_budget_are_rejected_before_loading(self):
        for invalid in ({"depths": [10, 10]}, {"depths": [0]}, {"seed": -1},
                        {"samples_per_depth": True}, {"max_expansions": 0},
                        {"max_seconds": float("nan")}, {"expansion_batch_size": 0},
                        {"search_strategy": "traditional_fallback"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.evaluate(**invalid)
        self.loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
