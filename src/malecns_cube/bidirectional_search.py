"""Learned bidirectional search using exact cube group transforms.

An internal permutation maps each current sticker position to its original
sticker ID. cube.apply_move uses p[move], so moves are right multiplication.
Left translation inverse(target)[current] preserves that same move adjacency;
its colours can therefore be passed to the existing learned value function.
No pattern database, handcrafted distance, or external cube solver is used.

The XL application uses this strategy; fixed training validation stays forward.
Alternating batches and early meetings do not guarantee a shortest solution or
an improvement in speed. The network sees a different relative-state sampling
distribution on the reverse side. generated counts accepted state discoveries
and improved costs on both sides, including their two initial roots.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import itertools
import math
import time
from typing import Callable

import numpy as np

from .cube import BASIS, MOVES, PERMUTATIONS, SOLVED, apply_moves, inverse_move, is_solved
from .search import SearchResult


SOLVED_LABELS = np.arange(54, dtype=np.uint8)
_SOLVED_PERM_KEY = SOLVED_LABELS.tobytes()
_ACTIONS_AFTER = tuple(
    tuple(action for action in range(len(MOVES)) if prev < 0 or action // 3 != prev // 3)
    for prev in range(-1, 6)
)


def _geometry():
    points, normals = [], []
    for normal, right, up in BASIS:
        n, r, u = map(np.asarray, (normal, right, up))
        for row in range(3):
            for column in range(3):
                points.append(n + (column - 1) * r + (1 - row) * u)
                normals.append(n)
    return np.asarray(points), np.asarray(normals)


STICKER_POSITIONS, STICKER_NORMALS = _geometry()
_GROUPS = {}
for _sticker, _point in enumerate(STICKER_POSITIONS):
    _GROUPS.setdefault(tuple(_point), []).append(_sticker)
_CENTERS = np.asarray([indices[0] for point, indices in sorted(_GROUPS.items()) if len(indices) == 1])


def _ordered_pieces(size):
    pieces = []
    for point, indices in sorted(_GROUPS.items()):
        if len(indices) != size:
            continue
        by_axis = {int(np.flatnonzero(STICKER_NORMALS[index])[0]): index for index in indices}
        if size == 3:
            # All ordered corner normal bases have determinant -1. Proper
            # physical corner rotations consequently preserve cyclic order.
            axes = (1, 0, 2) if math.prod(point) == 1 else (1, 2, 0)
        else:
            # U/D first for upper/lower edges, F/B first for middle edges.
            axes = (1, 0 if point[0] else 2) if point[1] else (2, 0)
        pieces.append(np.asarray([by_axis[axis] for axis in axes], dtype=np.int64))
    return pieces


_CORNERS, _EDGES = _ordered_pieces(3), _ordered_pieces(2)
_CORNER_LOOKUP = {tuple(sorted(SOLVED[indices])): number for number, indices in enumerate(_CORNERS)}
_EDGE_LOOKUP = {tuple(sorted(SOLVED[indices])): number for number, indices in enumerate(_EDGES)}
for _constant in (SOLVED_LABELS, STICKER_POSITIONS, STICKER_NORMALS, _CENTERS):
    _constant.setflags(write=False)


def _parity(permutation: list[int]) -> int:
    return sum(permutation[first] > permutation[second]
               for first in range(len(permutation))
               for second in range(first + 1, len(permutation))) % 2


def state_to_perm(state: np.ndarray) -> np.ndarray:
    """Recover all 54 original sticker IDs and reject physically illegal cubes.

    The fixed-centre 3x3 invariants are: each cubie once, proper local corner
    handedness, total edge flip even, corner twist sum zero modulo three, and
    equal corner/edge permutation parity. These checks constrain state validity
    only; none is used as a heuristic or a solving procedure.
    """
    state = np.asarray(state)
    if (state.shape != (54,) or not np.issubdtype(state.dtype, np.integer)
            or np.any(state < 0) or np.any(state > 5)):
        raise ValueError("Expected 54 integer facelets with colours from 0 to 5")
    state = state.astype(np.uint8, copy=False)
    if not np.array_equal(np.bincount(state, minlength=6), np.full(6, 9)):
        raise ValueError("Each cube colour must occur exactly nine times")
    if not np.array_equal(state[_CENTERS], SOLVED[_CENTERS]):
        raise ValueError("Cube centre colours must remain fixed")
    permutation = np.empty(54, dtype=np.uint8)
    permutation[_CENTERS] = _CENTERS
    corner_positions, edge_positions = [], []
    twists, flips = 0, 0
    for pieces, lookup, corner in ((_CORNERS, _CORNER_LOOKUP, True), (_EDGES, _EDGE_LOOKUP, False)):
        assigned = set()
        for indices in pieces:
            colours = state[indices]
            identity = lookup.get(tuple(sorted(colours)))
            if identity is None or identity in assigned:
                raise ValueError("Cube contains an impossible or repeated cubie colour set")
            assigned.add(identity)
            original = pieces[identity]
            source_by_colour = {int(SOLVED[index]): int(index) for index in original}
            mapped = np.asarray([source_by_colour[int(colour)] for colour in colours], dtype=np.uint8)
            permutation[indices] = mapped
            if corner:
                if not any(np.array_equal(mapped, np.roll(original, offset)) for offset in range(3)):
                    raise ValueError("Corner sticker arrangement has reflected handedness")
                twists += int(np.flatnonzero(mapped == original[0])[0])
                corner_positions.append(identity)
            else:
                flips += int(mapped[0] != original[0])
                edge_positions.append(identity)
    if flips % 2:
        raise ValueError("Cube has an illegal total edge flip")
    if twists % 3:
        raise ValueError("Cube has an illegal total corner twist")
    if _parity(corner_positions) != _parity(edge_positions):
        raise ValueError("Cube corner and edge permutation parity disagree")
    return permutation


def _permutation_array(permutation) -> np.ndarray:
    result = np.asarray(permutation)
    if (result.shape != (54,) or not np.issubdtype(result.dtype, np.integer)
            or not np.array_equal(np.sort(result), SOLVED_LABELS)):
        raise ValueError("Expected a bijection of all 54 distinct sticker IDs")
    return result.astype(np.uint8, copy=False)


def compose_permutations(left, right) -> np.ndarray:
    """Compose pullback permutations; legal cube group inputs remain legal."""
    return _permutation_array(left)[_permutation_array(right)]


def inverse_permutation(permutation) -> np.ndarray:
    return np.argsort(_permutation_array(permutation)).astype(np.uint8)


def perm_to_state(permutation) -> np.ndarray:
    """Convert a physically coherent sticker permutation to 54 colours."""
    permutation = _permutation_array(permutation)
    state = SOLVED[permutation]
    if not np.array_equal(state_to_perm(state), permutation):
        raise ValueError("Sticker permutation does not describe coherent physical cubies")
    return state


def relative_permutation(target, current) -> np.ndarray:
    """Left translate current by target inverse, preserving right-move edges."""
    return inverse_permutation(target)[_permutation_array(current)]


def relative_state(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    return SOLVED[relative_permutation(state_to_perm(target), state_to_perm(current))]


@dataclass
class _Frontier:
    root: bytes
    target_inverse: np.ndarray
    heap: list = field(default_factory=list)
    best: dict[bytes, int] = field(default_factory=dict)
    parents: dict[bytes, tuple[bytes, int]] = field(default_factory=dict)


def solve(state: np.ndarray, heuristic: Callable | None = None,
          heuristic_name: str = "zero (uniform-cost; no trained network)",
          max_expansions: int = 20_000, max_seconds: float = 30.0,
          heuristic_weight: float = 1.0, progress: Callable | None = None,
          cancelled: Callable | None = None, expansion_batch_size: int = 1) -> SearchResult:
    """Alternating learned frontiers with one shared hard budget.

    Cancellation/time checks surround each inference batch and occur between
    parent expansions. An inference call itself cannot be interrupted. Forward
    and reverse searches retain independent best costs and parent chains; their
    first discovered common permutation yields a verified, nonoptimal path.
    """
    for name, value in (("max_expansions", max_expansions), ("expansion_batch_size", expansion_batch_size)):
        if (not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    for name, value, zero in (("max_seconds", max_seconds, False), ("heuristic_weight", heuristic_weight, True)):
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or (value < 0 if zero else value <= 0)):
            raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    start = time.perf_counter()
    origin_permutation = state_to_perm(state)
    state = np.asarray(state, dtype=np.uint8)
    origin = origin_permutation.tobytes()
    serial = itertools.count()
    frontiers = [
        _Frontier(origin, SOLVED_LABELS),
        _Frontier(_SOLVED_PERM_KEY, inverse_permutation(origin_permutation)),
    ]
    for frontier in frontiers:
        frontier.heap.append((0.0, next(serial), 0, -1, frontier.root))
        frontier.best[frontier.root] = 0
    expanded, generated, next_progress = 0, 2, 0.0

    def report(force=False):
        nonlocal next_progress
        elapsed = time.perf_counter() - start
        if progress is not None and (force or elapsed >= next_progress):
            progress({"expanded": expanded, "generated": generated, "seconds": elapsed})
            next_progress = elapsed + 0.15

    def stop_reason():
        if cancelled is not None and cancelled():
            return "cancelled"
        if time.perf_counter() - start >= max_seconds:
            return "time budget exhausted"
        return None

    def path(frontier, meet):
        result, seen = [], set()
        cursor = meet
        while cursor != frontier.root:
            if cursor in seen:
                raise RuntimeError("Bidirectional search parent chain contains a cycle")
            seen.add(cursor)
            cursor, action = frontier.parents[cursor]
            result.append(MOVES[action])
        return list(reversed(result))

    def finish(meet: bytes | None, reason: str):
        moves = []
        if meet is not None:
            forward, backward = path(frontiers[0], meet), path(frontiers[1], meet)
            moves = forward + [inverse_move(move) for move in reversed(backward)]
            if not is_solved(apply_moves(state, moves)):
                raise RuntimeError("Bidirectional search returned an invalid cube solution")
        report(force=True)
        return SearchResult(meet is not None, moves, expanded, generated,
                            time.perf_counter() - start, reason, heuristic_name)

    report(force=True)
    reason = stop_reason()
    if reason is not None:
        return finish(None, reason)
    if origin == _SOLVED_PERM_KEY:
        return finish(origin, "goal reached")
    side = 0
    while frontiers[0].heap or frontiers[1].heap:
        reason = stop_reason()
        if reason is not None:
            return finish(None, reason)
        report()
        frontier, other = frontiers[side], frontiers[1 - side]
        if not frontier.heap:
            side = 1 - side
            continue
        pending, batch_expanded = {}, 0
        while frontier.heap and batch_expanded < expansion_batch_size:
            reason = stop_reason()
            if reason is not None:
                return finish(None, reason)
            report()
            _, _, cost, last_face, key = heapq.heappop(frontier.heap)
            if cost != frontier.best[key]:
                continue
            if key in other.best:
                return finish(key, "frontiers met")
            if expanded >= max_expansions:
                return finish(None, "expansion budget exhausted")
            expanded += 1
            batch_expanded += 1
            current = np.frombuffer(key, dtype=np.uint8)
            for action in _ACTIONS_AFTER[last_face + 1]:
                child = current[PERMUTATIONS[action]]
                child_key = child.tobytes()
                if cost + 1 < frontier.best.get(child_key, float("inf")):
                    frontier.best[child_key] = cost + 1
                    frontier.parents[child_key] = (key, action)
                    pending[child_key] = (cost + 1, action // 3)
                    generated += 1
                if child_key in other.best and child_key in frontier.best:
                    return finish(child_key, "frontiers met")
        if pending:
            reason = stop_reason()
            if reason is not None:
                return finish(None, reason)
            candidates = list(pending.items())
            permutations = np.stack([np.frombuffer(key, dtype=np.uint8) for key, _ in candidates])
            states = SOLVED[frontier.target_inverse[permutations]]
            estimates = (np.zeros(len(candidates)) if heuristic is None else np.asarray(heuristic(states)))
            if estimates.shape != (len(candidates),) or not np.all(np.isfinite(estimates)):
                raise ValueError("Heuristic must return one finite scalar per relative cube state")
            reason = stop_reason()
            if reason is not None:
                return finish(None, reason)
            for (key, (cost, next_face)), estimate in zip(candidates, estimates):
                if cost != frontier.best[key]:
                    continue
                priority = cost + heuristic_weight * max(0.0, float(estimate))
                heapq.heappush(frontier.heap, (priority, next(serial), cost, next_face, key))
        side = 1 - side
    return finish(None, "search frontier exhausted")
