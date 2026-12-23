import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from malecns_cube.anatomy import ANATOMY_ASSET_PATH, build_model_anatomy, compute_neural_trace
from malecns_cube.app import make_server
from malecns_cube.cube import SOLVED, apply_moves
from malecns_cube.graph import synthetic_graph
from malecns_cube.models import ConnectomeValue
from malecns_cube.train import graph_to_checkpoint
from malecns_cube.visualize import build_visualization, render_embodied_visualization


class EmbodiedStageTests(unittest.TestCase):
    def test_connectome_trace_states_matches_forward_predictions(self):
        torch.manual_seed(7)
        graph = synthetic_graph(nodes=16, degree=3)
        model = ConnectomeValue(graph, internal_steps=4, ports=4).eval()
        states = torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, "R U F'")]))
        expected = model(states)
        values, waves = model.trace_states(states)
        torch.testing.assert_close(values, expected)
        self.assertEqual(len(waves), 5)
        for wave in waves:
            self.assertEqual(tuple(wave.shape), (2, 16))
            self.assertTrue(torch.isfinite(wave).all())

    def test_bundled_anatomy_asset_and_trace_packing(self):
        self.assertTrue(ANATOMY_ASSET_PATH.exists(), "Expected compact malecns_anatomy.npz asset")
        graph = synthetic_graph(nodes=12, degree=3)
        model = ConnectomeValue(graph, internal_steps=3, ports=3).eval()
        saved_graph = graph_to_checkpoint(graph)
        anat = build_model_anatomy(saved_graph, model)
        self.assertEqual(anat["public"]["node_count"], 12)
        self.assertGreater(anat["public"]["background_count"], 1000)
        states = np.stack([SOLVED, apply_moves(SOLVED, "R"), apply_moves(SOLVED, "R U")])
        trace = compute_neural_trace(model, "cpu", anat, states)
        self.assertEqual(trace["steps"], 3)
        self.assertEqual(trace["waves_per_step"], 4)
        self.assertEqual(len(trace["values"]), 3)
        self.assertEqual(len(trace["highlights"]), 3)

    def test_server_embodied_anatomy_and_trace_endpoints(self):
        graph = synthetic_graph(nodes=8, degree=2)
        graph.metadata.update(source="MaleCNS v1.0 test fixture", synthetic=False)
        model = ConnectomeValue(graph, internal_steps=2, ports=2).eval()
        saved = {
            "kind": "connectome",
            "state_dict": model.state_dict(),
            "val_mae": 0.25,
            "graph": graph_to_checkpoint(graph),
        }
        with patch("malecns_cube.app.load_checkpoint", return_value=(model, "cpu", saved)):
            server = make_server("fixture.pt", "cpu", port=0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            def req(method, path, payload=None):
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                body = json.dumps(payload).encode("utf-8") if payload is not None else None
                conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                data = json.loads(raw) if resp.getheader("Content-Type", "").startswith("application/json") else raw
                conn.close()
                return resp.status, data

            status, classic_html = req("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("/embodied", classic_html)
            self.assertIn('id="return-scramble"', classic_html)
            self.assertIn('id="solver-return-scramble"', classic_html)
            self.assertIn('id="solve-history-wrap"', classic_html)
            self.assertIn("returnToScramble", classic_html)

            status, embodied_html = req("GET", "/embodied")
            self.assertEqual(status, 200)
            self.assertIn("fly-canvas", embodied_html)
            self.assertIn("brain-canvas", embodied_html)
            self.assertIn('id="return-scramble"', embodied_html)
            self.assertIn('id="solve-weight"', embodied_html)
            self.assertIn("returnToScramble", embodied_html)

            status, anat = req("GET", "/api/anatomy")
            self.assertEqual(status, 200)
            self.assertEqual(anat["node_count"], 8)
            self.assertTrue(len(anat["bg_xyz_b64"]) > 0)

            status, trace = req("POST", "/api/trace", {"scramble": "R U", "moves": ["U'", "R'"]})
            self.assertEqual(status, 200)
            self.assertEqual(trace["steps"], 3)
            self.assertEqual(len(trace["values"]), 3)

            status, err = req("POST", "/api/trace", {"scramble": "INVALID"})
            self.assertEqual(status, 400)
            self.assertIn("error", err)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_offline_embodied_export(self):
        html = render_embodied_visualization("R", "R'", service=False)
        self.assertIn("MaleCNS", html)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "embodied-demo.html"
            result = build_visualization("R U", "U' R'", output=out, style="embodied")
            self.assertTrue(out.exists())
            self.assertEqual(result["moves"], ["U'", "R'"])
            text = out.read_text(encoding="utf-8")
            self.assertNotIn("__CUBE_BOOTSTRAP__", text)
            self.assertIn("bg_xyz_b64", text)


if __name__ == "__main__":
    unittest.main()
