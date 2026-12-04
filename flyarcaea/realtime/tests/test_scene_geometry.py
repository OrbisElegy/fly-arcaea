import unittest

import numpy as np

from flyarcaea.realtime.scene import PlayfieldReference, SceneAnchors


class SceneGeometryTests(unittest.TestCase):
    pink = (235, 70, 130)

    def test_faded_intro_cannot_seed_a_session_hud_reference(self):
        image = np.full((720, 1280, 3), 210, np.uint8)
        image[610:617, 98:1182] = (75, 60, 88)
        state = SceneAnchors().analyze(image)
        self.assertFalse(PlayfieldReference(image).ready)
        for patch in PlayfieldReference._hud(image):
            patch[:, ::4] = 35
        reference = PlayfieldReference(image)
        self.assertTrue(reference.ready)
        self.assertTrue(reference.matches(image, state))
        other = image.copy()
        other[135:221, 959:1047] = 210
        self.assertFalse(reference.matches(other, state))

    def test_rolled_stripe_with_an_occluded_section(self):
        for height, width in ((720, 1280), (180, 320)):
            for slope in (-0.09, 0.09):
                with self.subTest(height=height, slope=slope):
                    frame = np.zeros((height, width, 3), dtype=np.uint8)
                    x = np.arange(width)[None, :] / width
                    y = np.arange(height)[:, None] / height
                    stripe = np.abs(y - (0.85 + slope * (x - 0.5))) <= 0.006
                    outside_gap = (x > 0.08) & (x < 0.92) & ((x < 0.39) | (x > 0.60))
                    frame[stripe & outside_gap] = self.pink

                    self.assertTrue(SceneAnchors().analyze(frame).playfield)

    def test_pink_area_on_one_side_is_not_a_stripe(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[595:635, 820:875] = self.pink
        frame[616:636, 875:980] = self.pink

        state = SceneAnchors().analyze(frame)

        self.assertGreater(state.pink_fraction, state.threshold)
        self.assertFalse(state.playfield)

    def test_diffuse_pink_region_has_no_distinct_stripe(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[585:660, 100:1180] = self.pink

        state = SceneAnchors().analyze(frame)

        self.assertGreater(state.pink_fraction, state.threshold)
        self.assertFalse(state.playfield)

    def test_configured_area_threshold_is_preserved(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[607:613, 100:1180] = self.pink

        state = SceneAnchors(min_pink_fraction=0.10).analyze(frame)

        self.assertAlmostEqual(6 * 1080 / (108 * 1152), state.pink_fraction)
        self.assertEqual(0.10, state.threshold)
        self.assertFalse(state.playfield)
