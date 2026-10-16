"""Measure the next real MaleCNS model; calibration weights are never exported."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from malecns_cube.graph import ConnectomeGraph
from malecns_cube.models import ConnectomeValue
from malecns_cube.train import load_checkpoint
from malecns_cube.value_iteration import bellman_targets, sample_scrambled_states

torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')
torch.manual_seed(43)
source_model, _, source = load_checkpoint('models/malecns-cube-large.pt', 'cpu')
graph = ConnectomeGraph.load('data/processed/malecns-4096.npz')
old_ids = np.asarray(source['graph']['node_ids'])
model = ConnectomeValue(
    graph, internal_steps=12, ports=128, encoder_hidden=1024,
    readout_hidden=1024, propagation='dense',
    input_body_ids=old_ids[source_model.input_nodes.numpy()].tolist(),
    output_body_ids=old_ids[source_model.output_nodes.numpy()].tolist(),
).cuda()
target = deepcopy(model).eval().requires_grad_(False)
optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)
rng = np.random.default_rng(43)
states, _, _ = sample_scrambled_states(rng, 256, 30)
batch = torch.as_tensor(states, dtype=torch.uint8, device='cuda')
torch.cuda.reset_peak_memory_stats()
times = []
for index in range(8):
    torch.cuda.synchronize()
    started = time.perf_counter()
    backup = bellman_targets(target, states[:192], 'cuda', 1024)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(batch)
    loss = .75 * ((prediction[:192] - backup) ** 2).mean() + .25 * ((prediction[192:] - 1.) ** 2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    times.append(time.perf_counter() - started)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite calibration loss')
result = {
    'nodes': graph.summary()['nodes'], 'edges': graph.summary()['edges'],
    'parameters': sum(p.numel() for p in model.parameters()),
    'internal_steps': 12, 'ports': 128, 'encoder_hidden': 1024, 'readout_hidden': 1024,
    'train_batch_size': 256, 'target_batch_size': 1024,
    'seconds_per_value_update': times[2:],
    'mean_seconds_per_value_update': float(np.mean(times[2:])),
    'peak_allocated_cuda_mib': torch.cuda.max_memory_allocated() / 2**20,
    'peak_reserved_cuda_mib': torch.cuda.max_memory_reserved() / 2**20,
    'finite_loss': True,
    'note': 'Hardware calibration only; random initialization not deployed or reported as trained.'
}
Path('runs/xl-resource-profile.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result), flush=True)
