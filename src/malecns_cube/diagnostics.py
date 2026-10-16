"""Audit directed pathways that can influence the selected output adapters."""
from __future__ import annotations

from collections import deque
import numpy as np

from .graph import ConnectomeGraph, select_ports


def _distances(adjacency: list[list[int]], origins) -> np.ndarray:
    distance = np.full(len(adjacency), -1, dtype=np.int64)
    queue = deque(int(i) for i in origins)
    for i in queue:
        distance[i] = 0
    while queue:
        source = queue.popleft()
        for target in adjacency[source]:
            if distance[target] < 0:
                distance[target] = distance[source] + 1
                queue.append(target)
    return distance


def _component_sizes(adjacency, reverse) -> list[int]:
    # Iterative Kosaraju avoids recursion limits on larger imported graphs.
    seen, order = set(), []
    for origin in range(len(adjacency)):
        if origin in seen:
            continue
        seen.add(origin)
        stack = [(origin, iter(adjacency[origin]))]
        while stack:
            node, children = stack[-1]
            target = next(children, None)
            if target is None:
                order.append(node)
                stack.pop()
            elif target not in seen:
                seen.add(target)
                stack.append((target, iter(adjacency[target])))
    seen, sizes = set(), []
    for origin in reversed(order):
        if origin in seen:
            continue
        seen.add(origin)
        stack, size = [origin], 0
        while stack:
            node = stack.pop()
            size += 1
            for target in reverse[node]:
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def inspect_graph(graph: ConnectomeGraph, internal_steps: int = 8, ports: int = 16,
                  input_nodes=None, output_nodes=None) -> dict:
    graph.validate()
    if internal_steps < 1:
        raise ValueError("internal_steps must be positive")
    n = len(graph.node_ids)
    adjacency, reverse = [[] for _ in range(n)], [[] for _ in range(n)]
    for source, target in zip(graph.sources, graph.targets):
        adjacency[int(source)].append(int(target))
        reverse[int(target)].append(int(source))
    inputs, outputs = select_ports(graph, ports)
    if input_nodes is not None and output_nodes is not None:
        inputs, outputs = np.asarray(input_nodes), np.asarray(output_nodes)
    distances = np.stack([_distances(adjacency, [i]) for i in inputs])
    pairs = distances[:, outputs]
    reachable = pairs >= 0
    # Drive first enters the input nodes at update 1; a k-edge path needs k+1 updates.
    available_hops = internal_steps - 1
    within = reachable & (pairs <= available_hops)
    from_input = _distances(adjacency, inputs)
    to_output = _distances(reverse, outputs)
    effective = ((from_input >= 0) & (to_output >= 0)
                 & (from_input + to_output <= available_hops))
    sizes = _component_sizes(adjacency, reverse)
    return {
        "graph": graph.summary(), "internal_steps": internal_steps,
        "available_path_hops": available_hops, "ports_per_side": len(inputs),
        "input_body_ids": graph.node_ids[inputs].tolist(),
        "output_body_ids": graph.node_ids[outputs].tolist(),
        "strongly_connected_components": len(sizes), "largest_scc_nodes": sizes[0],
        "scc_sizes": sizes, "input_output_pairs": int(pairs.size),
        "reachable_pairs": int(reachable.sum()), "pairs_within_updates": int(within.sum()),
        "pair_coverage_within_updates": float(within.mean()),
        "outputs_receiving_input_within_updates": int(within.any(axis=0).sum()),
        "unreachable_output_body_ids": graph.node_ids[outputs[~within.any(axis=0)]].tolist(),
        "nodes_on_effective_paths": int(effective.sum()),
        "input_output_min_hops": pairs.tolist(),
        "interpretation": "Structural reachability only; signs, rectification and learned gains may silence paths.",
    }
