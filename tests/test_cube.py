import unittest
import numpy as np
from malecns_cube.cube import (
    SOLVED, MOVES, PERMUTATIONS, apply_move, apply_moves,
    inverse_move, parse_moves, is_solved,
)
from malecns_cube.dataset import exact_shallow_states
from malecns_cube.search import solve


class CubeTests(unittest.TestCase):
    def test_all_actions_are_bijections(self):
        for perm in PERMUTATIONS:
            np.testing.assert_array_equal(np.sort(perm), np.arange(54))

    def test_face_clockwise_rotation_independent_reference(self):
        labelled = np.arange(54, dtype=np.uint8)
        for face in ("U", "R", "F", "D", "L", "B"):
            face_index = ("U", "R", "F", "D", "L", "B").index(face)
            offset = face_index * 9
            rotated = apply_move(labelled, face)[offset:offset + 9]
            np.testing.assert_array_equal(rotated - offset, [6, 3, 0, 7, 4, 1, 8, 5, 2])

    def test_upper_face_neighbor_cycle(self):
        state = apply_move(SOLVED, "U").reshape(6, 9)
        for face, source in ((2, 1), (1, 5), (5, 4), (4, 2)):
            np.testing.assert_array_equal(state[face, :3], [source] * 3)

    def test_inverses_and_fixed_centers(self):
        labelled = np.arange(54, dtype=np.uint8)
        centers = [4, 13, 22, 31, 40, 49]
        for move in MOVES:
            np.testing.assert_array_equal(apply_move(apply_move(labelled, move), inverse_move(move)), labelled)
            np.testing.assert_array_equal(apply_move(labelled, move)[centers], labelled[centers])

    def test_four_quarter_turns_and_opposite_faces(self):
        for face in ("U", "R", "F", "D", "L", "B"):
            self.assertTrue(is_solved(apply_moves(SOLVED, [face] * 4)))
            np.testing.assert_array_equal(apply_moves(SOLVED, [face] * 2), apply_move(SOLVED, face + "2"))
        for sequence_a, sequence_b in (("U D", "D U"), ("R L", "L R"), ("F B", "B F")):
            np.testing.assert_array_equal(apply_moves(SOLVED, sequence_a), apply_moves(SOLVED, sequence_b))

    def test_known_commutator_order(self):
        self.assertTrue(is_solved(apply_moves(SOLVED, ["R", "U", "R'", "U'"] * 6)))
        self.assertFalse(is_solved(apply_moves(SOLVED, "R U R' U'")))

    def test_shallow_group_counts_and_exact_labels(self):
        states, distances = exact_shallow_states(2)
        self.assertEqual(len(states), 262)
        self.assertEqual(int((distances == 1).sum()), 18)
        self.assertEqual(int((distances == 2).sum()), 243)
        self.assertEqual(float(distances[0]), 0)
        with self.assertRaises(ValueError):
            exact_shallow_states(3, max_states=100)

    def test_search_returns_shortest_shallow_path(self):
        for scramble, expected in (("", 0), ("R", 1), ("R U", 2), ("F2 L'", 2)):
            state = apply_moves(SOLVED, scramble)
            result = solve(state, max_expansions=300, max_seconds=5)
            self.assertTrue(result.solved, result)
            self.assertEqual(len(result.moves), expected)
            self.assertTrue(is_solved(apply_moves(state, result.moves)))

    def test_search_budget_and_invalid_heuristic(self):
        state = apply_moves(SOLVED, "R U F")
        result = solve(state, max_expansions=1, max_seconds=5)
        self.assertFalse(result.solved)
        self.assertEqual(result.reason, "expansion budget exhausted")
        with self.assertRaises(ValueError):
            solve(state, heuristic=lambda batch: np.full(len(batch), np.nan))

    def test_invalid_move_rejected(self):
        with self.assertRaises(ValueError):
            parse_moves("R invalid")
