import http.client
import json
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from malecns_cube.app import make_server
from malecns_cube.cube import SOLVED, apply_moves, is_solved
from malecns_cube.search import SearchResult


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module()
        self.model.encoder = nn.Linear(324, 2)
        self.model.internal_steps = 8
        self.model.register_buffer("input_nodes", torch.arange(2))
        self.saved = {
            "kind": "connectome", "state_dict": {}, "val_mae": 0.3,
            "graph": {"node_ids": np.arange(4), "sources": np.arange(6),
                      "metadata": {"source": "MaleCNS v1.0 test fixture", "synthetic": False}},
        }
        self.loader_patch = patch("malecns_cube.app.load_checkpoint", return_value=(self.model, "cpu", self.saved))
        self.loader = self.loader_patch.start()
        self.addCleanup(self.loader_patch.stop)
        self.server = make_server("fixture.pt", "cpu", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method, path, payload=None, *, raw=None, headers=None, server=None):
        connection = http.client.HTTPConnection("127.0.0.1", (server or self.server).server_port, timeout=3)
        body = raw if raw is not None else json.dumps(payload).encode("utf-8") if payload is not None else None
        request_headers = {"Content-Type": "application/json", **(headers or {})}
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        result = json.loads(body) if response.getheader("Content-Type").startswith("application/json") else body
        status = response.status
        connection.close()
        return status, result

    def wait_job(self, identifier, server=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status, job = self.request("GET", f"/api/jobs/{identifier}", server=server)
            self.assertEqual(status, 200)
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.01)
        self.fail("Search worker did not finish")

    def start(self, **payload):
        status, result = self.request("POST", "/api/solve", payload)
        self.assertEqual(status, 202, result)
        return result["job_id"]

    def test_status_page_routes_and_model_loaded_once(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for _ in range(2):
            status, result = self.request("GET", "/api/status")
            self.assertEqual(status, 200)
            self.assertTrue(result["ready"])
            self.assertEqual(result["model"]["nodes"], 4)
            self.assertEqual(result["model"]["edges"], 6)
            self.assertEqual(result["model"]["source"], self.saved["graph"]["metadata"]["source"])
            self.assertEqual(result["model"]["parameters"], 650)
            self.assertEqual(result["model"]["internal_steps"], 8)
            self.assertEqual(result["model"]["ports"], 2)
            self.assertEqual(result["model"]["search_batch_size"], 1)
            self.assertEqual(result["default_budget"]["max_expansions"], 20_000)
            self.assertIsNone(result["job"])
        self.loader.assert_called_once_with("fixture.pt", "cpu")
        with patch("malecns_cube.visualize.render_visualization", return_value="<!doctype html><p>魔方</p>") as render:
            status, html = self.request("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("魔方", html)
            render.assert_called_once_with(service=True)
        for path in ("/../../fixture.pt", "/src/malecns_cube/app.py", "/api/jobs/" + "0" * 32, "/api/status?x=1"):
            self.assertEqual(self.request("GET", path)[0], 404)
        self.assertEqual(self.request("PUT", "/api/solve", {})[0], 501)

    def test_model_provenance_rejects_baseline_demo_and_controls(self):
        cases = [
            {**self.saved, "kind": "mlp"},
            {**self.saved, "graph": None},
            {**self.saved, "graph": {**self.saved["graph"], "metadata": {"source": "SYNTHETIC", "synthetic": True}}},
            {**self.saved, "graph": {**self.saved["graph"], "metadata": {"source": "MaleCNS v1.0", "synthetic": False, "control": "rewired"}}},
        ]
        for saved in cases:
            with self.subTest(saved=saved), patch("malecns_cube.app.load_checkpoint", return_value=(self.model, "cpu", saved)):
                with self.assertRaises(ValueError):
                    make_server("fixture.pt", "cpu", 0)

    def test_invalid_inputs_budgets_and_json_are_rejected_before_search(self):
        cases = [[], {"scramble": 7}, {"scramble": "R nope"}, {"scramble": ["R", 5]},
                 {"scramble": ["R"] * 10001}, {"max_seconds": 0}, {"max_seconds": 61},
                 {"max_seconds": True}, {"max_seconds": "5"}, {"max_seconds": float("nan")},
                 {"max_seconds": float("inf")}, {"max_seconds": 10 ** 400},
                 {"max_seconds": -(10 ** 400)}, {"max_expansions": 1.5},
                 {"max_expansions": True}, {"max_expansions": 0}, {"max_expansions": 300_001},
                 {"heuristic_weight": -0.1}, {"heuristic_weight": 26}, {"unknown": 1}]
        with patch("malecns_cube.app.solve") as solve:
            for payload in cases:
                with self.subTest(payload=payload):
                    status, result = self.request("POST", "/api/solve", payload)
                    self.assertEqual(status, 400, result)
                    self.assertIn("error", result)
            for raw in (b"not json", b"\xff", b'{"scramble":'):
                self.assertEqual(self.request("POST", "/api/solve", raw=raw)[0], 400)
            self.assertEqual(self.request("POST", "/api/solve", raw=b"null")[0], 400)
            self.assertEqual(self.request("POST", "/api/jobs/" + "0" * 32 + "/cancel", raw=b"null")[0], 400)
            solve.assert_not_called()
        self.assertEqual(self.request("GET", "/api/status")[1]["job"], None)

    def test_body_limit_content_type_and_write_origin(self):
        self.assertEqual(self.request("POST", "/api/solve", raw=b" " * (64 * 1024 + 1))[0], 413)
        self.assertEqual(self.request("POST", "/api/solve", {}, headers={"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.request("POST", "/api/solve", {}, headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/solve", {}, headers={"Origin": "null"})[0], 403)
        self.assertEqual(self.request("POST", "/api/solve", {}, headers={"Origin": "http://["})[0], 403)
        self.assertEqual(self.request("GET", "/api/status", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/solve", {}, headers={"Transfer-Encoding": "chunked"})[0], 400)
        with patch("malecns_cube.app.solve", return_value=SearchResult(True, [], 0, 1, 0, "goal reached", "fixture")):
            status, response = self.request("POST", "/api/solve", {}, headers={"Origin": self.server.url[:-1]})
            self.assertEqual(status, 202)
            self.wait_job(response["job_id"])

    def test_success_is_verified_and_returns_replay_with_budgets(self):
        def solve(state, heuristic, heuristic_name, **kwargs):
            np.testing.assert_array_equal(state, apply_moves(SOLVED, "R U"))
            np.testing.assert_array_equal(heuristic(np.stack([state])), [2.0])
            self.assertEqual(kwargs["max_seconds"], 2)
            self.assertEqual(kwargs["max_expansions"], 35)
            self.assertEqual(kwargs["heuristic_weight"], 0)
            self.assertEqual(kwargs["expansion_batch_size"], 1)
            self.assertFalse(kwargs["cancelled"]())
            kwargs["progress"]({"expanded": 1, "generated": 19, "seconds": 0.01})
            return SearchResult(True, ["U'", "R'"], 2, 37, 0.02, "goal reached", heuristic_name)

        with patch("malecns_cube.app.solve", side_effect=solve), patch("malecns_cube.app.predict", return_value=np.array([2.0])) as predict:
            identifier = self.start(scramble=["R", "U"], max_seconds=2, max_expansions=35, heuristic_weight=0)
            job = self.wait_job(identifier)
            self.assertEqual(job["status"], "completed")
            self.assertTrue(job["result"]["solved"])
            episode = job["result"]["episode"]
            self.assertEqual(episode["metadata"]["label"], "模型求解")
            self.assertTrue(is_solved(apply_moves(apply_moves(SOLVED, episode["scramble"]), episode["moves"])))
            predict.assert_called_once()
            self.assertIs(predict.call_args.args[0], self.model)
        self.assertEqual(self.request("GET", "/api/status")[1]["job"]["id"], identifier)
        self.loader.assert_called_once()

    def test_large_graph_selects_batching_at_1024_nodes(self):
        for nodes, expected_batch in ((1023, 1), (1024, 32), (4095, 32), (4096, 128)):
            with self.subTest(nodes=nodes):
                saved = {**self.saved, "graph": {**self.saved["graph"], "node_ids": np.arange(nodes)}}
                with patch("malecns_cube.app.load_checkpoint", return_value=(self.model, "cpu", saved)):
                    server = make_server("large-fixture.pt", "cpu", port=0)
                thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
                thread.start()
                try:
                    status, result = self.request("GET", "/api/status", server=server)
                    self.assertEqual(status, 200)
                    self.assertEqual(result["model"]["nodes"], nodes)
                    self.assertEqual(result["model"]["search_batch_size"], expected_batch)
                    self.assertEqual(result["model"]["search_strategy"],
                                     "bidirectional" if nodes >= 4096 else "forward")
                    self.assertEqual(result["default_budget"]["heuristic_weight"],
                                     15.0 if nodes >= 4096 else 5.0 if expected_batch > 1 else 1.5)
                    self.assertEqual(result["default_budget"]["max_expansions"],
                                     200_000 if nodes >= 4096 else 100_000 if expected_batch > 1 else 20_000)
                    self.assertEqual(result["default_budget"]["max_seconds"],
                                     60.0 if nodes >= 4096 else 15.0)
                    self.assertEqual(result["model"]["parameters"], 650)
                    self.assertIsNone(result["job"])

                    def solve(state, **kwargs):
                        np.testing.assert_array_equal(state, apply_moves(SOLVED, "R"))
                        self.assertEqual(kwargs["expansion_batch_size"], expected_batch)
                        self.assertEqual(kwargs["max_expansions"],
                                         200_000 if nodes >= 4096 else 100_000 if expected_batch > 1 else 20_000)
                        self.assertEqual(kwargs["max_seconds"], 60.0 if nodes >= 4096 else 15.0)
                        return SearchResult(True, ["R'"], 1, 19, 0.01, "goal reached", kwargs["heuristic_name"])

                    solver_name = "bidirectional_solve" if nodes >= 4096 else "solve"
                    with patch(f"malecns_cube.app.{solver_name}", side_effect=solve) as solver:
                        status, started = self.request("POST", "/api/solve", {"scramble": "R"}, server=server)
                        self.assertEqual(status, 202)
                        job = self.wait_job(started["job_id"], server=server)
                        self.assertEqual(job["status"], "completed")
                        self.assertTrue(job["result"]["solved"])
                        self.assertEqual(job["result"]["search_strategy"],
                                         "bidirectional" if nodes >= 4096 else "forward")
                        self.assertEqual(job["result"]["episode"]["moves"], ["R'"])
                        solver.assert_called_once()
                    status, result = self.request("GET", "/api/status", server=server)
                    self.assertEqual(status, 200)
                    self.assertEqual(result["job"]["id"], started["job_id"])
                    self.assertEqual(result["job"]["status"], "completed")
                    self.assertIsNone(server.active_id)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

    def test_budget_failure_does_not_publish_solution(self):
        failure = SearchResult(False, ["R'"], 1, 19, 0.1, "time budget exhausted", "fixture")
        with patch("malecns_cube.app.solve", return_value=failure):
            job = self.wait_job(self.start(scramble="R"))
        self.assertEqual(job["status"], "completed")
        self.assertFalse(job["result"]["solved"])
        self.assertEqual(job["result"]["reason"], "time budget exhausted")
        self.assertEqual(job["result"]["moves"], [])
        self.assertEqual(job["result"]["episode"]["moves"], [])
        self.assertFalse(job["result"]["episode"]["metadata"]["solved"])

    def test_reported_success_must_really_solve_the_cube(self):
        false_solution = SearchResult(True, ["U"], 1, 19, 0.1, "goal reached", "fixture")
        with patch("malecns_cube.app.solve", return_value=false_solution):
            job = self.wait_job(self.start(scramble="R"))
        self.assertEqual(job["status"], "failed")
        self.assertIn("invalid solution", job["error"])
        self.assertNotIn("result", job)

    def test_concurrent_search_is_rejected_and_cancellation_releases_worker(self):
        entered = threading.Event()

        def blocking(state, **kwargs):
            kwargs["progress"]({"expanded": 8, "generated": 90, "seconds": 0.25})
            entered.set()
            deadline = time.monotonic() + 3
            while not kwargs["cancelled"]() and time.monotonic() < deadline:
                time.sleep(0.01)
            return SearchResult(False, [], 8, 90, 0.3, "cancelled", "fixture")

        with patch("malecns_cube.app.solve", side_effect=blocking):
            identifier = self.start(scramble="R U F")
            self.assertTrue(entered.wait(1))
            self.assertEqual(self.request("POST", "/api/solve", {"scramble": "R"})[0], 409)
            running = self.request("GET", f"/api/jobs/{identifier}")[1]
            self.assertEqual(running["status"], "running")
            self.assertEqual(running["progress"]["expanded"], 8)
            self.assertEqual(self.request("POST", f"/api/jobs/{identifier}/cancel")[1], {"cancel_requested": True})
            job = self.wait_job(identifier)
            self.assertEqual(job["status"], "cancelled")
            self.assertFalse(job["result"]["solved"])
        with patch("malecns_cube.app.solve", return_value=SearchResult(True, [], 0, 1, 0, "goal reached", "fixture")):
            self.assertEqual(self.wait_job(self.start(scramble=""))["status"], "completed")
        self.assertEqual(self.request("POST", "/api/jobs/" + "0" * 32 + "/cancel")[0], 404)

    def test_worker_error_is_visible_and_does_not_block_next_job(self):
        with patch("malecns_cube.app.solve", side_effect=ValueError("bad heuristic")):
            job = self.wait_job(self.start(scramble="R"))
            self.assertEqual(job["status"], "failed")
            self.assertEqual(job["error"], "bad heuristic")
            self.assertIsNone(self.server.active_id)

    def test_only_latest_sixteen_jobs_are_kept(self):
        identifiers = []
        with patch("malecns_cube.app.solve", return_value=SearchResult(True, [], 0, 1, 0, "goal reached", "fixture")):
            for _ in range(18):
                identifiers.append(self.start())
                self.wait_job(identifiers[-1])
        self.assertEqual(len(self.server.jobs), 16)
        self.assertEqual(self.request("GET", f"/api/jobs/{identifiers[0]}")[0], 404)
        self.assertEqual(self.request("GET", f"/api/jobs/{identifiers[-1]}")[0], 200)

    def test_shutdown_cancels_search_and_releases_executor(self):
        entered = threading.Event()

        def blocking(state, **kwargs):
            entered.set()
            deadline = time.monotonic() + 3
            while not kwargs["cancelled"]() and time.monotonic() < deadline:
                time.sleep(0.01)
            return SearchResult(False, [], 1, 19, 0.1, "cancelled", "fixture")

        with patch("malecns_cube.app.solve", side_effect=blocking):
            identifier = self.start(scramble="R")
            self.assertTrue(entered.wait(1))
            self.close_server()
        self.assertTrue(self.server.closed)
        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.server.jobs[identifier].status, "cancelled")
        self.assertTrue(all(not thread.is_alive() for thread in self.server.worker._threads))
        with self.assertRaises(RuntimeError):
            self.server.start_job([], {})
        self.server.server_close()

    def test_port_validation_occurs_before_loading(self):
        for port in (-1, 65536, True, "8765"):
            with self.subTest(port=port), self.assertRaises(ValueError):
                make_server("fixture.pt", "cpu", port)
        self.loader.assert_called_once()

    def test_tempdir_fallback_allows_readonly_import(self):
        import tempfile
        from malecns_cube import _ensure_tempdir

        previous = tempfile.tempdir
        try:
            tempfile.tempdir = None
            with patch("tempfile.gettempdir", side_effect=FileNotFoundError(2, "No usable temporary directory")):
                _ensure_tempdir()
            self.assertIsInstance(tempfile.tempdir, str)
            self.assertTrue(len(tempfile.tempdir) > 0)
        finally:
            tempfile.tempdir = previous


if __name__ == "__main__":
    unittest.main()
