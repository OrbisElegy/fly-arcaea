import unittest
from importlib.util import find_spec

import numpy as np

from .lane_benchmark import Note, Predictor, metrics, original_pattern, targets


class LaneBenchmarkTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("cv2") and find_spec("av"), "requires the realtime extra")
    def test_game_floor_input_keeps_wide_cyan_chords_and_rejects_narrow_trails(self):
        from .lane_game_shadow import FloorAperture

        geometry = {"judgement_line": [[.1, .78], [.9, .78]], "detector": {
            "lane_edges_at_line": [.1, .3, .5, .7, .9], "lane_top_y": .19,
            "lane_vanishing": [.5, 0.]}}
        rgb = np.zeros((270, 480, 3), np.uint8)
        # At the strike line, the projection preserves each lane's x position.
        rgb[202:211, 70:122] = (80, 180, 230)
        rgb[202:211, 190:194] = (80, 180, 230)
        rgb[202:211, 262:314] = (80, 180, 230)
        rgb[202:211, 360:407] = (230, 180, 80)
        bands = FloorAperture(geometry, floor_input="cyan_bands")
        result = bands(rgb)
        np.testing.assert_array_equal(result[209, [96, 192, 288, 384], 0], [255, 0, 255, 0])
        self.assertFalse(bands(np.zeros_like(rgb)).any())
        np.testing.assert_array_equal(FloorAperture(geometry)(rgb),
                                      FloorAperture(geometry, floor_input="rgb")(rgb))
        with self.assertRaises(ValueError):
            FloorAperture(geometry, floor_input="unknown")

    def test_mirror_preserves_times_and_appearance(self):
        original = original_pattern(271)
        mirrored = original_pattern(271, mirrored=True)
        for note, flipped in zip(original, mirrored, strict=True):
            self.assertEqual(flipped, Note(3 - note.lane, note.time_ms, note.speed,
                                          note.width, note.height, note.brightness))

    def test_four_heads_can_produce_independent_chord_and_suppress_repeat(self):
        planner = Predictor(None, None, .5)
        probability = [.8, .2, .95, .1]
        decision = planner.decide(probability, [60., 60., 60., 60.], 0)
        self.assertEqual([item["lane"] for item in decision], [0, 2])
        self.assertEqual(planner.decide(probability, [55., 55., 55., 55.], 5_000_000), [])

    def test_labels_keep_simultaneous_lanes_and_scoring_counts_chord_once(self):
        notes = [Note(lane, 200, .7, .06, .03, 240) for lane in (0, 2)]
        labels = targets(np.array([100_000_000, 196_000_000]), notes)
        np.testing.assert_array_equal(labels, [[100, np.nan, 100, np.nan], [np.nan] * 4])
        records = [{"lane": lane, "target_ms": 202, "decision_pts_ns": 120_000_000}
                   for lane in (0, 2, 2)]
        result = metrics(notes, records)
        self.assertEqual((result["matched"], result["false"], result["chords_matched"]), (2, 1, 1))
