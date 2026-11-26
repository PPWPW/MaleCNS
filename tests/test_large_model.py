import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from malecns_cube.cube import SOLVED, apply_moves
from malecns_cube.graph import synthetic_graph
from malecns_cube.models import ConnectomeValue
from malecns_cube.train import graph_to_checkpoint, load_checkpoint


class ExpandedModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.graph = synthetic_graph(16, 3)
        self.states = torch.tensor(np.stack([SOLVED, apply_moves(SOLVED, 'R U F')]))

    def test_dense_storage_preserves_sparse_predictions_and_edge_gradients(self):
        sparse = ConnectomeValue(self.graph, ports=4, internal_steps=5)
        dense = ConnectomeValue(self.graph, ports=4, internal_steps=5, propagation='dense')
        dense.load_state_dict(sparse.state_dict())
        torch.testing.assert_close(dense(self.states), sparse(self.states))
        sparse(self.states).sum().backward()
        dense(self.states).sum().backward()
        torch.testing.assert_close(dense.edge_logscale.grad, sparse.edge_logscale.grad)
        matrix = dense.connection_matrix()
        mask = torch.zeros_like(matrix, dtype=torch.bool)
        mask[dense.indices[0], dense.indices[1]] = True
        self.assertTrue(torch.all(matrix[~mask] == 0))
        self.assertTrue(torch.equal(matrix[mask].sign(),
                                   dense.connection_weights()[torch.argsort(dense.indices[0] * 16 + dense.indices[1])].sign()))

    def test_wide_adapters_train_and_roundtrip_without_external_graph(self):
        args = dict(ports=4, internal_steps=5, encoder_hidden=32,
                    readout_hidden=32, propagation='dense')
        model = ConnectomeValue(self.graph, **args)
        indices = model.indices.clone()
        signs = model.connection_weights().sign().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        ((model(self.states) - torch.tensor([0., 3.])) ** 2).mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        optimizer.step()
        self.assertTrue(torch.equal(indices, model.indices))
        self.assertTrue(torch.equal(signs, model.connection_weights().sign()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'wide.pt'
            torch.save(dict(format_version=1, kind='connectome', model_args=args,
                            graph=graph_to_checkpoint(self.graph), state_dict=model.state_dict()), path)
            loaded, _, _ = load_checkpoint(path, 'cpu')
            torch.testing.assert_close(loaded(self.states), model(self.states))

    def test_invalid_capacity_or_storage_rejected(self):
        for args in ({'encoder_hidden': -1}, {'readout_hidden': True}, {'propagation': 'rewire'}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ConnectomeValue(self.graph, ports=4, **args)

    def test_port_expansion_preserves_initial_predictions_nearly_and_widens_io(self):
        from malecns_cube.expand_model import expand_model
        graph = synthetic_graph(16, 4, seed=7)
        graph.metadata.update(source='MaleCNS v1.0 fixture', synthetic=False)
        args = dict(ports=2, internal_steps=3, encoder_hidden=8, readout_hidden=8, propagation='dense')
        base = ConnectomeValue(graph, **args).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpath = root / 'g.npz'
            cpath = root / 'base.pt'
            opath = root / 'wide.pt'
            graph.save(gpath)
            torch.save(dict(format_version=1, kind='connectome', model_args=args,
                            graph=graph_to_checkpoint(graph), state_dict=base.state_dict(),
                            dataset_sha256='a' * 64, dataset_split_sha256='b' * 64, seed=7), cpath)
            report = expand_model(cpath, gpath, opath, encoder_hidden=16, readout_hidden=16, ports=6)
            self.assertEqual(report['model_args']['ports'], 6)
            expanded, _, _ = load_checkpoint(opath, 'cpu')
            self.assertEqual(len(expanded.input_nodes), 6)
            self.assertEqual(len(expanded.output_nodes), 6)
            with torch.no_grad():
                torch.testing.assert_close(expanded(self.states), base(self.states), rtol=1e-3, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
