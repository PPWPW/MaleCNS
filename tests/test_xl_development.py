"""XL development evaluates frozen paired states without using the final holdout."""
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from malecns_cube import xl_development as xl
from malecns_cube.dataset import build_dataset, load_dataset
from malecns_cube.search import SearchResult
from malecns_cube.search_validation import (
    build_search_validation_suite, search_validation_settings, suite_forbidden_keys, suite_sha256,
)


class XLDevelopmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / "holdouts.json"
        self.report_path = self.root / "paired.json"
        dataset = self.root / "exact.npz"
        build_dataset(dataset, depth=1)
        data = load_dataset(dataset)
        metadata = data["metadata"]
        self.exact = frozenset(row.tobytes() for row in data["states"])
        settings = search_validation_settings({"search_validation": {
            "depths": [4], "samples_per_depth": 1, "seed": 4207,
        }})
        self.old_suite = build_search_validation_suite(settings, self.exact)
        fingerprints = {"dataset_sha256": metadata["sha256"],
                        "dataset_split_sha256": metadata["split_sha256"]}
        old_manifest = self.root / "training.json"
        old_manifest.write_text(json.dumps({
            "dataset": metadata, "search_validation": self.old_suite,
            "protocol": {**fingerprints, "search_validation": {
                "suite_sha256": self.old_suite["sha256"], "settings": settings,
            }},
        }), encoding="utf-8")
        candidates, checkpoints = [], {}
        for step in (5000, 60000):
            path = self.root / f"{step}.pt"
            path.write_bytes(str(step).encode("ascii"))
            candidates.append((step, path, hashlib.sha256(path.read_bytes()).hexdigest()))
            checkpoints[path] = {
                **fingerprints, "step": step, "kind": "connectome", "state_dict": {},
                "graph": {"metadata": {"source": "MaleCNS fixture", "synthetic": False}},
                "search_validation": {"suite_sha256": self.old_suite["sha256"]},
            }
        protocol = patch.multiple(
            xl, DATASET=dataset, TRAINING_MANIFEST=old_manifest, CANDIDATES=tuple(candidates),
            DEVELOPMENT_DEPTHS=[4, 5, 6], FINAL_DEPTHS=[4, 5, 7], PRIMARY_DEPTHS=[4, 5],
            DEVELOPMENT_PER_DEPTH=4, SCREEN_PER_DEPTH=2,
            PRESET={**xl.PRESET, "screen_per_depth": 2, "primary_depths": [4, 5]},
        )
        protocol.start()
        self.addCleanup(protocol.stop)
        loader = patch.object(xl, "load_checkpoint",
                              side_effect=lambda path, device: (Mock(), device, checkpoints[path]))
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def prepare(self):
        xl.prepare_xl_suites(self.manifest_path)
        return self.read_json(self.manifest_path)

    def compare(self):
        with redirect_stderr(io.StringIO()):
            return xl.compare_xl_checkpoints(self.manifest_path, self.report_path, "cpu")

    @staticmethod
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_freezes_deterministic_disjoint_clusters_without_search_or_checkpoint_loading(self):
        with patch.object(xl, "evaluate_search_sample") as search:
            manifest = self.prepare()
            second = self.root / "another.json"
            xl.prepare_xl_suites(second)
            self.assertEqual(second.read_bytes(), self.manifest_path.read_bytes())
            with self.assertRaises(FileExistsError):
                xl.prepare_xl_suites(self.manifest_path)
            search.assert_not_called()
        self.loader.assert_not_called()
        old = suite_forbidden_keys(self.old_suite)
        dev = suite_forbidden_keys(manifest["development"])
        final = suite_forbidden_keys(manifest["final_acceptance"])
        self.assertEqual((len(old), len(dev), len(final)), (19, 12 * 19, 30 * 19))
        self.assertFalse(dev & (self.exact | old))
        self.assertFalse(final & (self.exact | old | dev))

    def test_rejects_rehashed_final_suite_with_a_development_collision(self):
        manifest = self.prepare()
        final = manifest["final_acceptance"]
        final["samples"][0] = manifest["development"]["samples"][0]
        final["sha256"] = suite_sha256(final["samples"])
        del manifest["manifest_sha256"]
        manifest["manifest_sha256"] = xl._manifest_hash(manifest)
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.compare()
        self.loader.assert_not_called()

    def test_inclusive_primary_tie_uses_overall_success_then_common_expansions(self):
        steps = ["5000", "60000"]
        second_wins = {(4, 0), (4, 1), (5, 0)}
        for net, first_wins, later_wins, selected in (
            (2, {(4, 0), (6, 0), (6, 1)}, second_wins, 5000),
            (2, {(4, 0), (6, 0), (6, 1)}, second_wins | {(6, 0)}, 60000),
            (3, {(6, 0), (6, 1)}, second_wins, 60000),
        ):
            with self.subTest(net=net, later_wins=later_wins):
                results = []
                for depth in xl.DEVELOPMENT_DEPTHS:
                    for sample in range(xl.SCREEN_PER_DEPTH):
                        for step, wins, expanded in zip(steps, (first_wins, later_wins), (8, 20)):
                            results.append({"step": step, "state_sha256": f"{depth}-{sample}",
                                            "generating_depth": depth, "solved": (depth, sample) in wins,
                                            "expanded": expanded})
                summary = xl._comparison(results, xl.SCREEN_PER_DEPTH, steps)
                self.assertEqual(summary["primary_net_successes_later_minus_earlier"], net)
                self.assertEqual(summary["primary_tie"], net <= 2)
                self.assertEqual(summary["training_start_step"], selected)

    def test_resumes_paired_screen_prefix_and_expands_only_on_development_states(self):
        manifest = self.prepare()
        rows = manifest["development"]["samples"]
        screen = [row for row in rows if row["sample"] < xl.SCREEN_PER_DEPTH]
        reserve = [row for row in rows if row["sample"] >= xl.SCREEN_PER_DEPTH]
        expected = [(step, row["state_sha256"]) for i, row in enumerate(screen + reserve)
                    for step in (("5000", "60000") if i % 2 == 0 else ("60000", "5000"))]
        failure = SearchResult(False, [], 1, 2, 0.01, "expansion budget exhausted", "fixture")
        target = "malecns_cube.search_validation.bidirectional_solve"
        with patch(target, side_effect=[failure] * 3 + [InterruptedError("interrupted")]):
            with self.assertRaises(InterruptedError):
                self.compare()
        prefix = self.read_json(self.report_path)["results"]
        self.assertEqual([(row["step"], row["state_sha256"]) for row in prefix], expected[:3])
        with patch(target, return_value=failure) as search:
            summary = self.compare()
            self.assertEqual(search.call_count, len(expected) - len(prefix))
            self.assertEqual(search.call_args.kwargs["max_seconds"], xl.BUDGET["max_seconds"])
            self.assertEqual(search.call_args.kwargs["expansion_batch_size"], xl.BUDGET["expansion_batch_size"])
            self.compare()
            self.assertEqual(search.call_count, len(expected) - len(prefix))
        report = self.read_json(self.report_path)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["results"][:3], prefix)
        self.assertEqual([(row["step"], row["state_sha256"]) for row in report["results"]], expected)
        self.assertTrue(summary["screen"]["primary_tie"])
        self.assertEqual(summary["expanded"]["samples_per_depth"], xl.DEVELOPMENT_PER_DEPTH)
        self.assertFalse({row["state_sha256"] for row in report["results"]} & {
            row["state_sha256"] for row in manifest["final_acceptance"]["samples"]})


if __name__ == "__main__":
    unittest.main()
