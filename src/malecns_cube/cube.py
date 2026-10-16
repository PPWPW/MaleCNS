"""3x3 facelets, generated from integer sticker geometry.

Face order is U R F D L B. Moves are clockwise when viewed from outside
the moved face. Half turns count as one action (the face-turn metric).
"""
from __future__ import annotations

import numpy as np

FACES = ("U", "R", "F", "D", "L", "B")
MOVES = tuple(face + suffix for face in FACES for suffix in ("", "'", "2"))
MOVE_INDEX = {move: i for i, move in enumerate(MOVES)}
SOLVED = np.repeat(np.arange(6, dtype=np.uint8), 9)
SOLVED_KEY = SOLVED.tobytes()

# normal, screen-right, screen-up, all in a fixed world coordinate system.
BASIS = (
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
)


def _make_permutations() -> np.ndarray:
    stickers = []
    for normal, right, up in BASIS:
        n, r, u = map(np.array, (normal, right, up))
        for row in range(3):
            for col in range(3):
                point = n + (col - 1) * r + (1 - row) * u
                stickers.append((tuple(point), tuple(n)))
    lookup = {sticker: i for i, sticker in enumerate(stickers)}
    permutations = []
    for normal, _, _ in BASIS:
        n = np.array(normal)
        perm = np.arange(54, dtype=np.int64)
        for source, (point, direction) in enumerate(stickers):
            p, d = np.array(point), np.array(direction)
            if np.dot(p, n) == 1:
                # -90 degrees around the outward normal.
                p = n * np.dot(n, p) - np.cross(n, p)
                d = n * np.dot(n, d) - np.cross(n, d)
            perm[lookup[(tuple(p), tuple(d))]] = source
        permutations.extend((perm, perm[perm[perm]], perm[perm]))
    return np.stack(permutations)


PERMUTATIONS = _make_permutations()


def apply_move(state: np.ndarray, move: str | int) -> np.ndarray:
    action = MOVE_INDEX[move] if isinstance(move, str) else move
    if not 0 <= action < len(MOVES):
        raise ValueError(f"Action must be in [0, {len(MOVES) - 1}]")
    return np.asarray(state, dtype=np.uint8)[PERMUTATIONS[action]]


def successors(state: np.ndarray) -> np.ndarray:
    return np.asarray(state, dtype=np.uint8)[PERMUTATIONS]


def inverse_move(move: str) -> str:
    if move not in MOVE_INDEX:
        raise ValueError(f"Unknown move: {move}")
    return move if move.endswith("2") else move[:-1] if move.endswith("'") else move + "'"


def parse_moves(sequence: str) -> list[str]:
    moves = sequence.split()
    invalid = [move for move in moves if move not in MOVE_INDEX]
    if invalid:
        raise ValueError(f"Unknown moves {invalid}. Allowed: {' '.join(MOVES)}")
    return moves


def apply_moves(state: np.ndarray, moves: str | list[str]) -> np.ndarray:
    result = np.asarray(state, dtype=np.uint8).copy()
    for move in parse_moves(moves) if isinstance(moves, str) else moves:
        result = apply_move(result, move)
    return result


def is_solved(state: np.ndarray) -> bool:
    return np.array_equal(state, SOLVED)


def render_net(state: np.ndarray) -> str:
    faces = np.array(FACES)[np.asarray(state).reshape(6, 3, 3)]
    lines = ["       " + " ".join(row) for row in faces[0]]
    for row in range(3):
        lines.append("  ".join(" ".join(faces[face, row]) for face in (4, 2, 1, 5)))
    lines.extend("       " + " ".join(row) for row in faces[3])
    return "\n".join(lines)
