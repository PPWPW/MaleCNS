"""Group identities, physical legality, and bounded prototype search checks."""
import threading
import time
import unittest

import numpy as np

from malecns_cube.bidirectional_search import (
    SOLVED_LABELS, STICKER_NORMALS, STICKER_POSITIONS,
    compose_permutations, inverse_permutation, perm_to_state,
    relative_permutation, relative_state, solve, state_to_perm,
)
from malecns_cube.cube import MOVES, PERMUTATIONS, SOLVED, apply_move, apply_moves, is_solved


def _stickers(point):
    return np.flatnonzero((STICKER_POSITIONS == np.asarray(point)).all(axis=1))


def _edge_order(point):
    indices = _stickers(point)
    first_colour = 0 if point[1] == 1 else 3 if point[1] == -1 else 2 if point[2] == 1 else 5
    first = int(indices[np.flatnonzero(SOLVED[indices] == first_colour)[0]])
    return np.asarray([first, int(indices[indices != first][0])])


class CubeGroupTests(unittest.TestCase):
    def test_geometry_and_every_move_match_exact_distinct_sticker_permutations(self):
        self.assertEqual(len({(tuple(point), tuple(normal))
                              for point, normal in zip(STICKER_POSITIONS, STICKER_NORMALS)}), 54)
        np.testing.assert_array_equal(state_to_perm(SOLVED), SOLVED_LABELS)
        for action, move in enumerate(MOVES):
            with self.subTest(move=move):
                state = apply_move(SOLVED, move)
                expected = SOLVED_LABELS[PERMUTATIONS[action]]
                np.testing.assert_array_equal(state_to_perm(state), expected)
                np.testing.assert_array_equal(perm_to_state(expected), state)

    def test_random_legal_sequences_recover_sticker_identity_and_inverse_closure(self):
        rng = np.random.default_rng(7123)
        for sample in range(50):
            actions = rng.integers(0, len(MOVES), 60)
            labels = SOLVED_LABELS.copy()
            for action in actions:
                labels = labels[PERMUTATIONS[action]]
            state = SOLVED[labels]
            with self.subTest(sample=sample):
                np.testing.assert_array_equal(state_to_perm(state), labels)
                inverse = inverse_permutation(labels)
                np.testing.assert_array_equal(compose_permutations(labels, inverse), SOLVED_LABELS)
                np.testing.assert_array_equal(compose_permutations(inverse, labels), SOLVED_LABELS)
                np.testing.assert_array_equal(state_to_perm(perm_to_state(inverse)), inverse)

    def test_relative_identity_move_compatibility_and_group_closure(self):
        target = apply_moves(SOLVED, "R U F' L2 D B2")
        current = apply_moves(SOLVED, "F R2 U' B L2")
        np.testing.assert_array_equal(relative_state(target, target), SOLVED)
        np.testing.assert_array_equal(relative_state(SOLVED, current), current)
        target_perm, current_perm = state_to_perm(target), state_to_perm(current)
        relative = relative_permutation(target_perm, current_perm)
        np.testing.assert_array_equal(state_to_perm(perm_to_state(relative)), relative)
        product = compose_permutations(target_perm, current_perm)
        np.testing.assert_array_equal(state_to_perm(perm_to_state(product)), product)
        relative_colours = relative_state(target, current)
        for move in MOVES:
            with self.subTest(move=move):
                np.testing.assert_array_equal(relative_state(target, apply_move(current, move)),
                                              apply_move(relative_colours, move))

    def test_illegal_counts_centres_handedness_flip_twist_and_parity_are_rejected(self):
        invalid = []
        counts = SOLVED.copy()
        counts[0] = 1
        invalid.append(("nine times", counts))
        centres = SOLVED.copy()
        centres[[4, 13]] = centres[[13, 4]]
        invalid.append(("centre", centres))
        edge = _stickers((1, 1, 0))
        flipped = SOLVED.copy()
        flipped[edge] = flipped[edge[::-1]]
        invalid.append(("edge flip", flipped))
        corner = _stickers((1, 1, 1))
        twisted = SOLVED.copy()
        twisted[corner] = twisted[np.roll(corner, 1)]
        invalid.append(("corner twist", twisted))
        reflected = SOLVED.copy()
        reflected[corner[:2]] = reflected[corner[:2][::-1]]
        invalid.append(("handedness", reflected))
        swapped = SOLVED.copy()
        first, second = _edge_order((1, 1, 0)), _edge_order((-1, 1, 0))
        swapped[first], swapped[second] = SOLVED[second], SOLVED[first]
        invalid.append(("parity", swapped))
        for reason, state in invalid:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    state_to_perm(state)
                with self.assertRaises(ValueError):
                    solve(state, max_expansions=1)

    def test_incoherent_same_colour_sticker_permutation_is_rejected(self):
        permutation = SOLVED_LABELS.copy()
        permutation[[0, 1]] = permutation[[1, 0]]
        with self.assertRaisesRegex(ValueError, "coherent"):
            perm_to_state(permutation)
        with self.assertRaises(ValueError):
            inverse_permutation(np.zeros(54, dtype=np.uint8))
        with self.assertRaises(ValueError):
            state_to_perm(np.ones(54, dtype=np.float32))


class BidirectionalSearchTests(unittest.TestCase):
    def test_solved_origin_needs_no_network_call(self):
        def unexpected(_):
            self.fail("Solved input must not invoke a heuristic")
        result = solve(SOLVED, heuristic=unexpected)
        self.assertTrue(result.solved)
        self.assertEqual(result.moves, [])
        self.assertEqual(result.expanded, 0)

    def test_single_move_solution_is_valid_even_at_shared_budget_one(self):
        for move in MOVES:
            state = apply_move(SOLVED, move)
            with self.subTest(move=move):
                result = solve(state, max_expansions=1, max_seconds=2, expansion_batch_size=32)
                self.assertTrue(result.solved)
                self.assertEqual(result.expanded, 1)
                self.assertEqual(len(result.moves), 1)
                self.assertTrue(is_solved(apply_moves(state, result.moves)))

    def test_two_parent_chains_restore_three_move_cube(self):
        state = apply_moves(SOLVED, "R U F")
        for batch in (1, 8, 32):
            with self.subTest(batch=batch):
                result = solve(state, max_seconds=3, max_expansions=1000, expansion_batch_size=batch)
                self.assertTrue(result.solved)
                self.assertTrue(is_solved(apply_moves(state, result.moves)))
                self.assertLessEqual(result.expanded, 1000)
                self.assertEqual(result.reason, "frontiers met")

    def test_frontiers_send_legal_relative_states_and_unique_children_per_batch(self):
        origin = apply_moves(SOLVED, "R U F L D B")
        origin_inverse = inverse_permutation(state_to_perm(origin))
        batches = []
        def heuristic(states):
            batches.append(states.copy())
            self.assertEqual(len({state.tobytes() for state in states}), len(states))
            for state in states:
                state_to_perm(state)
            return np.zeros(len(states))
        result = solve(origin, heuristic=heuristic, max_expansions=5, max_seconds=3, expansion_batch_size=2)
        self.assertFalse(result.solved)
        self.assertEqual(result.expanded, 5)
        self.assertGreaterEqual(len(batches), 2)
        # The second batch expands the reverse root. Its children are left
        # translated by inverse(start), rather than passing raw goal-neighbours.
        expected = {SOLVED[origin_inverse[SOLVED_LABELS[permutation]]].tobytes()
                    for permutation in PERMUTATIONS}
        self.assertEqual({state.tobytes() for state in batches[1]}, expected)
        self.assertEqual(result.reason, "expansion budget exhausted")

    def test_progress_and_shared_expansion_budget_cover_both_frontiers(self):
        progress = []
        result = solve(apply_moves(SOLVED, "R U F L D B"), max_seconds=2,
                       max_expansions=7, expansion_batch_size=32, progress=progress.append)
        self.assertFalse(result.solved)
        self.assertEqual(result.expanded, 7)
        self.assertEqual(result.reason, "expansion budget exhausted")
        self.assertEqual(progress[0]["expanded"], 0)
        self.assertEqual(progress[-1]["expanded"], 7)
        self.assertEqual(progress[-1]["generated"], result.generated)

    def test_cancel_and_time_are_checked_after_uninterruptible_inference(self):
        state = apply_moves(SOLVED, "R U F L D B")
        cancelled = threading.Event()
        calls = []
        def cancelling(states):
            calls.append(len(states))
            cancelled.set()
            return np.zeros(len(states))
        result = solve(state, heuristic=cancelling, cancelled=cancelled.is_set, expansion_batch_size=32)
        self.assertEqual(result.reason, "cancelled")
        self.assertEqual(result.moves, [])
        self.assertEqual(len(calls), 1)

        def slow(states):
            time.sleep(0.03)
            return np.zeros(len(states))
        result = solve(state, heuristic=slow, max_seconds=0.015, expansion_batch_size=32)
        self.assertEqual(result.reason, "time budget exhausted")
        self.assertGreaterEqual(result.seconds, 0.03)
        self.assertEqual(result.moves, [])

    def test_bad_budgets_and_relative_heuristic_outputs_are_rejected(self):
        for settings in ({"max_expansions": 0}, {"expansion_batch_size": True},
                         {"max_seconds": float("nan")}, {"heuristic_weight": -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                solve(SOLVED, **settings)
        state = apply_moves(SOLVED, "R U F L D B")
        for heuristic in (lambda states: np.zeros((len(states), 1)),
                          lambda states: np.full(len(states), np.nan)):
            with self.assertRaises(ValueError):
                solve(state, heuristic=heuristic)


if __name__ == "__main__":
    unittest.main()
