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
from malecns_cube.value_iteration import bellman_targets, sample_scrambled_states

torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')
torch.manual_seed(42)
graph = ConnectomeGraph.load('data/processed/malecns-2048.npz')
model = ConnectomeValue(graph, internal_steps=12, ports=128, encoder_hidden=512,
                       readout_hidden=512, propagation='dense').cuda()
target = deepcopy(model).eval().requires_grad_(False)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
rng = np.random.default_rng(42)
states, _, _ = sample_scrambled_states(rng, 256, 16)
batch = torch.as_tensor(states, dtype=torch.uint8, device='cuda')
torch.cuda.reset_peak_memory_stats()
times = []
for index in range(6):
    torch.cuda.synchronize()
    started = time.perf_counter()
    backup = bellman_targets(target, states[:192], 'cuda', 1024)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(batch)
    loss = ((prediction[:192] - backup) ** 2).mean()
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
    'train_batch_size': 256, 'target_batch_size': 1024,
    'seconds_per_value_update': times[1:],
    'mean_seconds_per_value_update': float(np.mean(times[1:])),
    'peak_allocated_cuda_mib': torch.cuda.max_memory_allocated() / 2**20,
    'peak_reserved_cuda_mib': torch.cuda.max_memory_reserved() / 2**20,
    'finite_loss': True,
    'note': 'Hardware calibration only; random initialization not exported or evaluated as a trained model.'
}
Path('runs/large-resource-profile.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result), flush=True)
