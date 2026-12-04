from functools import lru_cache
from itertools import combinations_with_replacement
from unittest import TestCase

from .ground_score import score_taps


class GroundScoreTests(TestCase):
    def score(self, targets, presses, tolerance=40):
        return score_taps(targets, presses, duration_ms=30_000, tolerance_ms=tolerance)

    def test_empty_false_alarm_and_late(self):
        empty = self.score([], [])
        self.assertEqual((empty["matched"], empty["missed"], empty["false_per_minute"]), (0, 0, 0))
        result = self.score([(100, 1)], [(141, 1), (300, 3)])
        self.assertEqual((result["matched"], result["missed"], result["false"]), (0, 1, 2))
        self.assertEqual(result["false_per_minute"], 4)
        self.assertEqual(result["wrong_lane"], 0)

    def test_signed_inclusive_boundary_and_unsorted_original_indices(self):
        result = self.score([(200, 2), (100, 1)], [(240, 2), (60, 1)])
        self.assertEqual(result["signed_errors_ms"], [-40, 40])
        self.assertEqual([(m["target_index"], m["press_index"]) for m in result["matches"]],
                         [(1, 1), (0, 0)])

    def test_dense_window_prioritizes_cardinality_then_absolute_error(self):
        result = self.score([(0, 1), (100, 1)], [(70, 1), (130, 1)], tolerance=70)
        self.assertEqual(result["signed_errors_ms"], [70, 30])
        result = self.score([(100, 1), (110, 1)], [(109, 1)])
        self.assertEqual(result["signed_errors_ms"], [-1])
        self.assertEqual(result["misses"][0]["target_index"], 0)
        result = self.score([(100, 1)], [(80, 1), (100, 1), (115, 1)])
        self.assertEqual(result["signed_errors_ms"], [0])
        self.assertEqual([p["press_index"] for p in result["false_presses"]], [0, 2])

    def test_wrong_lane_one_to_one_diagnostic_preserves_false_and_missed_counts(self):
        result = self.score([(100, 1), (104, 2), (200, 2)], [(103, 3), (204, 2), (209, 4)])
        self.assertEqual((result["matched"], result["wrong_lane"], result["missed"], result["false"]),
                         (1, 1, 2, 2))
        self.assertEqual(result["wrong_lane_pairs"][0], dict(target_index=1, target_lane=2,
                         target_ms=104, press_index=0, press_lane=3, press_ms=103, signed_error_ms=-1))

    def test_chords_one_arm_duplicates_and_multiple_groups(self):
        targets = [(50, 3), (50, 1), (110, 2), (110, 3), (300, 4), (300, 4)]
        presses = [(50, 1), (50, 1), (110, 2), (110, 3), (300, 4)]
        result = self.score(targets, presses)
        self.assertEqual((result["chords"], result["chords_matched"]), (2, 1))
        self.assertEqual(result["chord_details"][0]["missed_lanes"], [3])
        self.assertEqual((result["matched"], result["missed"], result["false"]), (4, 2, 1))

    def test_small_dense_windows_match_an_exhaustive_unrestricted_assignment(self):
        # Allow crossing and unequal-length residuals in the independent oracle.
        for targets in combinations_with_replacement((0, 2, 5), 3):
            for presses in combinations_with_replacement((-1, 2, 4, 6), 3):
                @lru_cache(None)
                def oracle(i, used):
                    if i == len(targets):
                        return 0, 0
                    best = oracle(i + 1, used)
                    for j, timestamp in enumerate(presses):
                        delta = abs(timestamp - targets[i])
                        if delta <= 2 and not used & (1 << j):
                            hits, neg_cost = oracle(i + 1, used | (1 << j))
                            best = max(best, (hits + 1, neg_cost - delta))
                    return best

                result = self.score([(t, 1) for t in targets], [(t, 1) for t in presses], tolerance=2)
                self.assertEqual((result["matched"], -sum(map(abs, result["signed_errors_ms"]))),
                                 oracle(0, 0), (targets, presses))

    def test_invalid_values_and_zero_width_window(self):
        self.assertEqual(self.score([(5, 4)], [(5, 4)], tolerance=0)["matched"], 1)
        for tap in ((2, 0), (3, 4.5), (float("nan"), 1), (0, True)):
            with self.subTest(tap=tap), self.assertRaises(ValueError):
                self.score([tap], [])
        with self.assertRaises(ValueError):
            score_taps([], [], duration_ms=0)
        with self.assertRaises(ValueError):
            self.score([], [], tolerance=-1)
