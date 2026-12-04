from pathlib import Path
import unittest

import numpy as np

from flyarcaea.perception.calibration import Calibration
from flyarcaea.realtime.hold_tail_replay import HoldTailReplay


MS = 1_000_000
CALIBRATION = Path(__file__).resolve().parents[2] / "perception/presets/grimheart_past2_1280x720.json"
VANISHING_Y = 53.28
STRIPE_Y = 613.44
TAIL_HIT_MS = 216


def _render_tail(time_ms: int, *, lane: int = 0, one_side: bool = False,
                 obscured_band: tuple[int, int] | None = None,
                 hidden_left: float = 0, hidden_right: float = 0) -> np.ndarray:
    image = np.full((720, 1280, 3), 241, dtype=np.uint8)
    edge = (95, 370, 640, 910, 1185)
    left_at_stripe, right_at_stripe = edge[lane:lane + 2]
    if one_side:
        right_at_stripe = (left_at_stripe + right_at_stripe) / 2
    start_depth = 1 / (390 - VANISHING_Y)
    end_depth = 1 / (STRIPE_Y - VANISHING_Y)
    depth = start_depth + (end_depth - start_depth) * time_ms / TAIL_HIT_MS
    upper_y = round(VANISHING_Y + 1 / depth)
    for y in range(upper_y, 628):
        scale = (y - VANISHING_Y) / (STRIPE_Y - VANISHING_Y)
        left = round(640 + (left_at_stripe - 640) * scale)
        right = round(640 + (right_at_stripe - 640) * scale)
        if obscured_band is not None and obscured_band[0] <= y < obscured_band[1]:
            width = right - left
            left += round(width * hidden_left)
            right -= round(width * hidden_right)
        image[y, left:right] = (198, 204, 232)  # relaxed lavender, below the strict green threshold
    return image


class HoldTailReplayTests(unittest.TestCase):
    def setUp(self):
        self.vision = HoldTailReplay(Calibration.load(CALIBRATION))

    def test_visible_relaxed_edge_predicts_with_causal_history(self):
        for time_ms in (0, 16, 33):
            self.assertEqual(self.vision.update(_render_tail(time_ms), time_ms * MS, {7: 0}), {})
        crossing = self.vision.update(_render_tail(50), 50 * MS, {7: 0})
        self.assertEqual(set(crossing), {7})
        self.assertAlmostEqual(crossing[7] / MS, TAIL_HIT_MS, delta=5)
        self.assertEqual(self.vision.update(_render_tail(66, one_side=True), 66 * MS, {7: 0}), {})
        self.assertAlmostEqual(self.vision.update(_render_tail(83), 83 * MS, {7: 0})[7] / MS,
                               TAIL_HIT_MS, delta=5)

    def test_identity_change_overlap_and_gap_discard_previous_history(self):
        for time_ms in (0, 16, 33, 50):
            self.vision.update(_render_tail(time_ms), time_ms * MS, {7: 0})
        self.assertEqual(self.vision.update(_render_tail(66), 66 * MS, {7: 0, 8: 0}), {})
        self.assertEqual(self.vision.update(_render_tail(83), 83 * MS, {7: 0}), {})
        self.assertEqual(self.vision.update(_render_tail(100, lane=1), 100 * MS, {7: 1}), {})
        for time_ms in (116, 133, 150):
            self.vision.update(_render_tail(time_ms, lane=1), time_ms * MS, {7: 1})
        self.assertEqual(self.vision.update(_render_tail(100, lane=1), 201 * MS, {7: 1}), {})

    def test_short_outer_occlusion_keeps_continuously_visible_interior_edge(self):
        for time_ms in (0, 16, 33, 50):
            rgb = _render_tail(time_ms, obscured_band=(505, 520), hidden_left=.31)
            crossing = self.vision.update(rgb, time_ms * MS, {7: 0})
        self.assertAlmostEqual(crossing[7] / MS, TAIL_HIT_MS, delta=5)

    def test_advancing_lane_center_recovers_an_edge_with_no_visible_wings(self):
        wing_only = HoldTailReplay(Calibration.load(CALIBRATION), use_motion=False)
        for time_ms in (100, 116, 133, 150, 166, 183, 200):
            rgb = _render_tail(time_ms, obscured_band=(270, 628), hidden_left=.42, hidden_right=.42)
            self.assertEqual(wing_only.update(rgb, time_ms * MS, {7: 0}), {})
            crossing = self.vision.update(rgb, time_ms * MS, {7: 0})
        self.assertAlmostEqual(crossing[7] / MS, TAIL_HIT_MS, delta=5)
        self.assertEqual(self.vision.update(rgb, 251 * MS, {7: 0}), {})

    def test_static_lane_center_does_not_forecast_a_tail(self):
        rgb = _render_tail(200, obscured_band=(270, 628), hidden_left=.42, hidden_right=.42)
        for time_ms in (100, 116, 133, 150, 166, 183, 200):
            self.assertEqual(self.vision.update(rgb, time_ms * MS, {7: 0}), {})

    def test_competing_body_edge_discards_only_its_track_history(self):
        for time_ms in (0, 16, 33, 50):
            both_lanes = np.minimum(_render_tail(time_ms), _render_tail(time_ms, lane=1))
            forecasts = self.vision.update(both_lanes, time_ms * MS, {7: 0, 8: 1})
        self.assertEqual(set(forecasts), {7, 8})

        time_ms = 66
        divided = _render_tail(time_ms, obscured_band=(486, 520), hidden_left=.55)
        both_lanes = np.minimum(divided, _render_tail(time_ms, lane=1))
        self.assertEqual(set(self.vision.update(both_lanes, time_ms * MS, {7: 0, 8: 1})), {8})

        for time_ms in (83, 100, 116):
            both_lanes = np.minimum(_render_tail(time_ms), _render_tail(time_ms, lane=1))
            self.assertEqual(set(self.vision.update(both_lanes, time_ms * MS, {7: 0, 8: 1})), {8})
        both_lanes = np.minimum(_render_tail(133), _render_tail(133, lane=1))
        crossing = self.vision.update(both_lanes, 133 * MS, {7: 0, 8: 1})
        self.assertAlmostEqual(crossing[7] / MS, TAIL_HIT_MS, delta=5)

    def test_occluded_tail_abstains_without_two_inner_sides_or_two_anchors(self):
        cases = (
            ((505, 520), .36, 0),  # left interior ray is missing
            ((505, 520), 0, .36),  # right interior ray is missing
            ((500, 520), .31, 0),  # length exceeds the bridge bound
            ((568, 586), .31, 0),  # no strong support near the line beyond the gap
        )
        for band, left, right in cases:
            with self.subTest(band=band, left=left, right=right):
                self.vision.reset()
                for time_ms in (0, 16, 33, 50):
                    rgb = _render_tail(time_ms, obscured_band=band, hidden_left=left, hidden_right=right)
                    self.assertEqual(self.vision.update(rgb, time_ms * MS, {7: 0}), {})

    def test_reset_and_unsupported_frame_do_not_keep_state(self):
        for time_ms in (0, 16, 33, 50):
            self.vision.update(_render_tail(time_ms), time_ms * MS, {7: 0})
        bad_frame = np.zeros((480, 852, 3), dtype=np.uint8)
        self.assertEqual(self.vision.update(bad_frame, 60 * MS, {7: 0}), {})
        self.assertEqual(self.vision.update(_render_tail(66), 66 * MS, {7: 0}), {})
        self.vision.reset()
        self.assertEqual(self.vision.update(_render_tail(50), 50 * MS, {7: 0}), {})

    def test_default_palette_has_no_floor_lane_geometry(self):
        vision = HoldTailReplay(Calibration.from_dict({}))
        for time_ms in (0, 16, 33, 50):
            self.assertEqual(vision.update(_render_tail(time_ms), time_ms * MS, {7: 0}), {})
