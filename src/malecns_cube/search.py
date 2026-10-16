"""Bounded batched weighted A*; learned estimates need not be admissible."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import itertools
import time
from typing import Callable

import numpy as np

from .cube import MOVES, SOLVED_KEY, apply_moves, is_solved, successors


@dataclass
class SearchResult:
    solved: bool
    moves: list[str]
    expanded: int
    generated: int
    seconds: float
    reason: str
    heuristic: str

    def to_dict(self) -> dict:
        return asdict(self)


def solve(state: np.ndarray, heuristic: Callable | None = None,
          heuristic_name: str = "zero (uniform-cost; no trained network)",
          max_expansions: int = 20_000, max_seconds: float = 30.0,
          heuristic_weight: float = 1.0, progress: Callable | None = None,
          cancelled: Callable | None = None, expansion_batch_size: int = 1) -> SearchResult:
    """Expand up to a frontier batch before evaluating its unique children.

    A batch of one preserves sequential weighted A* ordering. Larger batches
    trade that ordering for fewer inference calls; neither learned variant
    guarantees a shortest path. Cancellation and time are checked between
    expansions and around each inference call, which itself is not interruptible.
    """
    if (not isinstance(max_expansions, (int, np.integer)) or isinstance(max_expansions, bool)
            or max_expansions < 1 or not np.isfinite(max_seconds) or max_seconds <= 0
            or not np.isfinite(heuristic_weight) or heuristic_weight < 0):
        raise ValueError("Search budgets must be positive and heuristic_weight nonnegative")
    if (not isinstance(expansion_batch_size, (int, np.integer))
            or isinstance(expansion_batch_size, bool) or expansion_batch_size < 1):
        raise ValueError("expansion_batch_size must be a positive integer")
    start = time.perf_counter()
    state = np.asarray(state)
    if (state.shape != (54,) or not np.issubdtype(state.dtype, np.integer)
            or np.any(state < 0) or np.any(state > 5)):
        raise ValueError("Expected a cube state with 54 integer colours from 0 to 5")
    origin = state.astype(np.uint8).tobytes()
    serial = itertools.count()
    heap = [(0.0, next(serial), 0, origin)]
    best = {origin: 0}
    parents: dict[bytes, tuple[bytes, int]] = {}
    expanded, generated = 0, 1
    next_progress = 0.0

    def report(force=False):
        nonlocal next_progress
        elapsed = time.perf_counter() - start
        if progress is not None and (force or elapsed >= next_progress):
            progress({"expanded": expanded, "generated": generated, "seconds": elapsed})
            next_progress = elapsed + 0.15

    def finish(key: bytes | None, reason: str) -> SearchResult:
        path = []
        if key is not None:
            cursor = key
            while cursor != origin:
                cursor, action = parents[cursor]
                path.append(MOVES[action])
            path.reverse()
            if not is_solved(apply_moves(state, path)):
                raise RuntimeError("Search returned an invalid solution")
        report(force=True)
        return SearchResult(key is not None, path, expanded, generated,
                            time.perf_counter() - start, reason, heuristic_name)

    report(force=True)
    while heap:
        if cancelled is not None and cancelled():
            return finish(None, "cancelled")
        report()
        if time.perf_counter() - start >= max_seconds:
            return finish(None, "time budget exhausted")
        pending: dict[bytes, tuple[int, np.ndarray]] = {}
        batch_expanded = 0
        while heap and batch_expanded < expansion_batch_size:
            if cancelled is not None and cancelled():
                return finish(None, "cancelled")
            report()
            if time.perf_counter() - start >= max_seconds:
                return finish(None, "time budget exhausted")
            entry = heapq.heappop(heap)
            _, _, cost, key = entry
            if cost != best[key]:
                continue
            if key == SOLVED_KEY:
                return finish(key, "goal reached")
            if expanded >= max_expansions:
                if batch_expanded:
                    # Queue this batch's children before deciding whether the
                    # remaining valid frontier contains a goal at the limit.
                    heapq.heappush(heap, entry)
                    break
                return finish(None, "expansion budget exhausted")
            expanded += 1
            batch_expanded += 1
            for action, child in enumerate(successors(np.frombuffer(key, dtype=np.uint8))):
                next_key = child.tobytes()
                if cost + 1 < best.get(next_key, float("inf")):
                    best[next_key] = cost + 1
                    parents[next_key] = (key, action)
                    pending[next_key] = (cost + 1, child)
        if not pending:
            continue
        if cancelled is not None and cancelled():
            return finish(None, "cancelled")
        if time.perf_counter() - start >= max_seconds:
            return finish(None, "time budget exhausted")
        candidates = list(pending.items())
        estimates = (np.zeros(len(candidates)) if heuristic is None else
                     np.asarray(heuristic(np.stack([record[1] for _, record in candidates]))))
        if estimates.shape != (len(candidates),) or not np.all(np.isfinite(estimates)):
            raise ValueError("Heuristic must return one finite scalar per state")
        if cancelled is not None and cancelled():
            return finish(None, "cancelled")
        if time.perf_counter() - start >= max_seconds:
            return finish(None, "time budget exhausted")
        for (child_key, (next_cost, _)), estimate in zip(candidates, estimates):
            if next_cost != best[child_key]:
                continue
            if child_key == SOLVED_KEY:
                estimate = 0.0
            priority = next_cost + heuristic_weight * max(0.0, float(estimate))
            heapq.heappush(heap, (priority, next(serial), next_cost, child_key))
            generated += 1
    return finish(None, "search frontier exhausted")
