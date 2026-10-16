import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from malecns_cube.cube import BASIS, FACES, MOVES, PERMUTATIONS, SOLVED, apply_move, apply_moves
from malecns_cube.search import SearchResult
from malecns_cube.visualize import build_visualization


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.template = self.root / "visualizer.html"
        self.template.write_text(
            '<!doctype html><script id="cube-bootstrap" type="application/json">'
            '__CUBE_BOOTSTRAP__</script>', encoding="utf-8")
        source_patch = patch("malecns_cube.visualize.__file__", str(self.root / "visualize.py"))
        source_patch.start()
        self.addCleanup(source_patch.stop)
        self.output = self.root / "nested" / "player.html"

    def payload(self, result):
        html = Path(result["output"]).read_text(encoding="utf-8")
        return json.loads(html.split('type="application/json">', 1)[1].split("</script>", 1)[0])

    def search_result(self, solved=True, moves=None, reason="goal reached"):
        return SearchResult(solved, ["R'"] if moves is None else moves,
                            1, 19, 0.01, reason, "test heuristic")

    def test_manual_export_uses_exact_training_geometry_and_moves(self):
        result = build_visualization("R U F2", "F2 U' R'", self.output)
        payload = self.payload(result)
        self.assertEqual(result["output"], str(self.output.resolve()))
        self.assertEqual(result["url"], self.output.resolve().as_uri())
        self.assertEqual(result["source"], "manual/demo")
        self.assertEqual(payload["faces"], list(FACES))
        self.assertEqual(payload["allowedMoves"], list(MOVES))
        np.testing.assert_array_equal(payload["basis"], BASIS)
        np.testing.assert_array_equal(payload["permutations"], PERMUTATIONS)
        np.testing.assert_array_equal(payload["solved"], SOLVED)
        labelled = np.arange(54, dtype=np.uint8)
        for action, move in enumerate(payload["allowedMoves"]):
            np.testing.assert_array_equal(labelled[payload["permutations"][action]],
                                          apply_move(labelled, move))
        episode = payload["episode"]
        self.assertEqual(episode["scramble"], ["R", "U", "F2"])
        self.assertEqual(episode["moves"], ["F2", "U'", "R'"])
        self.assertTrue(episode["metadata"]["solved"])
        np.testing.assert_array_equal(apply_moves(apply_moves(SOLVED, episode["scramble"]),
                                                 episode["moves"]), SOLVED)
        self.assertEqual(self.template.read_text(encoding="utf-8").count("__CUBE_BOOTSTRAP__"), 1)

    def test_invalid_moves_and_ambiguous_checkpoint_rejected(self):
        for kwargs in ({"scramble": "R nope"}, {"moves": "U R3"},
                       {"checkpoint": "model.pt", "moves": "R"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_visualization(output=self.output, **kwargs)
        self.assertFalse(self.output.exists())

    def test_output_cannot_overwrite_source_or_template(self):
        for output in (self.root / "visualize.py", self.root / "README.md", self.template):
            with self.subTest(output=output), self.assertRaises(ValueError):
                build_visualization(output=output)
        self.assertIn("__CUBE_BOOTSTRAP__", self.template.read_text(encoding="utf-8"))

    def test_template_requires_exactly_one_marker(self):
        for contents in ("no marker", "__CUBE_BOOTSTRAP____CUBE_BOOTSTRAP__"):
            self.template.write_text(contents, encoding="utf-8")
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                build_visualization(output=self.output)
        self.assertFalse(self.output.exists())

    def test_checkpoint_provenance_is_safe_json_and_search_receives_budgets(self):
        source = "SYNTHETIC </script><script>alert(1)</script> & \u2028"
        model = object()
        saved = {"graph": {"metadata": {"source": source}}}
        search_result = self.search_result()
        with patch("malecns_cube.train.load_checkpoint", return_value=(model, "cpu", saved)) as load, \
                patch("malecns_cube.train.predict", return_value=np.array([1.0])) as predict, \
                patch("malecns_cube.search.solve", return_value=search_result) as solve:
            result = build_visualization("R", output=self.output, checkpoint="model.pt",
                                         device="cpu", max_expansions=71, max_seconds=2.5)
            load.assert_called_once_with("model.pt", "cpu")
            args, kwargs = solve.call_args
            np.testing.assert_array_equal(args[0], apply_moves(SOLVED, "R"))
            self.assertEqual(kwargs["heuristic_name"], source)
            self.assertEqual(kwargs["max_expansions"], 71)
            self.assertEqual(kwargs["max_seconds"], 2.5)
            batch = np.stack([SOLVED])
            np.testing.assert_array_equal(kwargs["heuristic"](batch), [1.0])
            predict.assert_called_once_with(model, batch, "cpu")
        html = self.output.read_text(encoding="utf-8")
        self.assertNotIn("</script><script>", html)
        for escaped in ("\\u003c", "\\u003e", "\\u0026", "\\u2028"):
            self.assertIn(escaped, html)
        episode = self.payload(result)["episode"]
        self.assertEqual(episode["metadata"]["source"], source)
        self.assertEqual(episode["metadata"]["search"], search_result.to_dict())
        self.assertEqual(result["moves"], ["R'"])
        self.assertTrue(episode["metadata"]["solved"])

    def test_baseline_checkpoint_is_labelled(self):
        with patch("malecns_cube.train.load_checkpoint", return_value=(object(), "cpu", {"graph": None})), \
                patch("malecns_cube.search.solve", return_value=self.search_result()):
            result = build_visualization("R", output=self.output, checkpoint="model.pt")
        self.assertEqual(result["source"], "MLP baseline")
        self.assertEqual(self.payload(result)["episode"]["metadata"]["source"], "MLP baseline")

    def test_failed_search_does_not_export_or_claim_success(self):
        result = self.search_result(False, [], "time budget exhausted")
        with patch("malecns_cube.train.load_checkpoint", return_value=(object(), "cpu", {"graph": None})), \
                patch("malecns_cube.search.solve", return_value=result), \
                self.assertRaisesRegex(ValueError, "time budget exhausted"):
            build_visualization("R", output=self.output, checkpoint="model.pt")
        self.assertFalse(self.output.exists())

    def test_reported_success_requires_an_actual_solution(self):
        with patch("malecns_cube.train.load_checkpoint", return_value=(object(), "cpu", {"graph": None})), \
                patch("malecns_cube.search.solve", return_value=self.search_result(True, ["U"])), \
                self.assertRaisesRegex(ValueError, "invalid solution"):
            build_visualization("R", output=self.output, checkpoint="model.pt")
        self.assertFalse(self.output.exists())
