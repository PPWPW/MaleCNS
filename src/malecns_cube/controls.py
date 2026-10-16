"""Directed degree-preserving rewiring control; contact-weight totals are not all preserved."""
from __future__ import annotations
import numpy as np
from .graph import ConnectomeGraph


def rewire_graph(graph: ConnectomeGraph, seed: int = 43, swaps_per_edge: int = 5) -> ConnectomeGraph:
    graph.validate()
    if swaps_per_edge < 1 or len(graph.sources) < 2:
        raise ValueError("Rewiring needs swaps_per_edge >= 1 and at least two edges")
    rng = np.random.default_rng(seed)
    sources, targets = graph.sources.copy(), graph.targets.copy()
    pairs = set(zip(sources.tolist(), targets.tolist()))
    goal, accepted, attempts = swaps_per_edge * len(sources), 0, 0
    while accepted < goal and attempts < goal * 20:
        attempts += 1
        a, b = rng.choice(len(sources), 2, replace=False)
        source_a, source_b = int(sources[a]), int(sources[b])
        target_a, target_b = int(targets[a]), int(targets[b])
        if source_a == source_b or target_a == target_b:
            continue
        new_a, new_b = (source_a, target_b), (source_b, target_a)
        if source_a == target_b or source_b == target_a or new_a in pairs or new_b in pairs:
            continue
        pairs.remove((source_a, target_a))
        pairs.remove((source_b, target_b))
        pairs.add(new_a)
        pairs.add(new_b)
        targets[a], targets[b] = target_b, target_a
        accepted += 1
    if not accepted:
        raise ValueError("This graph admits no swaps under the simple no-new-self-edge rule")
    result = ConnectomeGraph(
        graph.node_ids.copy(), sources, targets, graph.counts.copy(), graph.signs.copy(),
        {**graph.metadata, "source": f"REWIRED CONTROL of {graph.metadata['source']}",
         "control": "directed degree-preserving double-edge swaps",
         "original_graph_sha256": graph.fingerprint(), "rewire_seed": seed,
         "accepted_swaps": accepted, "attempts": attempts,
         "preserved": "node IDs, signs, in/out degrees, edge counts, outgoing contact sums",
         "not_preserved": "incoming contact sums and original biological pathways"})
    result.validate()
    return result
