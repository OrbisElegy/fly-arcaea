from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from flyarcaea.perception.arctap import ArcTapObservation
from flyarcaea.perception.arctap_shadow import ArcTapShadowTracker, _Shadow
from flyarcaea.perception.vision import opencv_available


_TIMES = (0, 17_000_000, 33_000_000, 50_000_000, 67_000_000, 83_000_000)
_CROSSING = 180_000_000


def _cuboid(pts_ns: int, height_on_floor: int, *, shadow_x: int = 640, track_id: int = 1) -> ArcTapObservation:
    center_x = 640 + (shadow_x - 640) / 0.81
    width = round((height_on_floor - 135) / 1.21)
    left = round(center_x - width / 2)
    return ArcTapObservation(
        source_pts_ns=pts_ns, xy_px=(center_x, 240.0), bbox_xyxy_px=(left, 217, left + width, 265),
        track_id=track_id, history=(), fresh=True, confirmed=True,
    )


def _sample(
    background: np.ndarray, pts_ns: int, *targets: tuple[int, int]
) -> tuple[np.ndarray, tuple[ArcTapObservation, ...]]:
    import cv2

    view = background.copy()
    inverse = 1 / (613 - 53) + (1 / (455 - 53) - 1 / (613 - 53)) * (_CROSSING - pts_ns) / _CROSSING
    center_y = round(53 + 1 / inverse)
    width = 0.428 * center_y + 9
    depth = max(16, round(0.000185 * (center_y - 53) ** 2))
    far_y = center_y - depth // 2
    near_y = far_y + depth
    observations = []
    for shadow_x, track_id in targets:
        far_half_width = 0.48 * width
        near_half_width = 0.52 * width
        quad = np.array((
            (round(shadow_x - far_half_width), far_y), (round(shadow_x + far_half_width), far_y),
            (round(shadow_x + near_half_width), near_y), (round(shadow_x - near_half_width), near_y),
        ), dtype=np.int32)
        cv2.fillConvexPoly(view, quad, (60, 52, 70))
        observations.append(_cuboid(pts_ns, center_y, shadow_x=shadow_x, track_id=track_id))
    return view, tuple(observations)


@unittest.skipUnless(opencv_available(), "Arc-tap shadow tracking needs optional OpenCV")
class ArcTapShadowTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.background = np.full((720, 1280, 3), (39, 31, 49), dtype=np.uint8)

    def test_pairs_two_cuboids_and_preserves_exact_causal_geometry(self) -> None:
        tracker = ArcTapShadowTracker(self.background)
        for pts_ns in _TIMES:
            view, cubes = _sample(self.background, pts_ns, (470, 5), (810, 9))
            estimates = tracker.observe(view, pts_ns, cubes)
            if pts_ns < 50_000_000:
                self.assertEqual(estimates, {})
                continue
            self.assertEqual(set(estimates), {5, 9})
            for expected_x, track_id in ((470, 5), (810, 9)):
                estimate = estimates[track_id]
                self.assertEqual(estimate.source_pts_ns, pts_ns)
                self.assertEqual(estimate.shadow.source_pts_ns, pts_ns)
                self.assertEqual(estimate.history[-1], estimate.shadow)
                self.assertEqual(
                    [row.source_pts_ns for row in estimate.history], [t for t in _TIMES if t <= pts_ns],
                )
                self.assertGreater(estimate.crossing_pts_ns, pts_ns)
                self.assertAlmostEqual(estimate.crossing_pts_ns, _CROSSING, delta=7_000_000)
                self.assertAlmostEqual(estimate.shadow.center_xy_px[0], expected_x, delta=2)
                self.assertGreater(estimate.shadow.near_edge_xy_px[0][1], estimate.shadow.far_edge_xy_px[0][1])
                self.assertGreater(estimate.shadow.mask_pixels, 2_000)

    def test_stale_repeated_and_duplicate_track_records_cannot_create_a_crossing(self) -> None:
        tracker = ArcTapShadowTracker(self.background)
        for pts in _TIMES[:3]:
            view, cubes = _sample(self.background, pts, (640, 1))
            self.assertEqual(tracker.observe(view, pts, cubes), {})
        self.assertEqual(tracker.observe(view, _TIMES[2], cubes), {})

        pts = _TIMES[3]
        view, cubes = _sample(self.background, pts, (640, 1))
        contradictory = replace(cubes[0], source_pts_ns=pts - 1)
        self.assertEqual(tracker.observe(view, pts, (contradictory,)), {})

        pts = _TIMES[4]
        view, cubes = _sample(self.background, pts, (640, 1))
        self.assertEqual(tracker.observe(view, pts, (cubes[0], cubes[0])), {})

        pts = _TIMES[5]
        view, cubes = _sample(self.background, pts, (640, 1))
        self.assertEqual(tracker.observe(view, pts, cubes), {})

    def test_either_side_of_an_ambiguous_association_abstains(self) -> None:
        tracker = ArcTapShadowTracker(self.background)
        for pts in _TIMES:
            view, cubes = _sample(self.background, pts, (640, 1))
            duplicate_geometry_new_id = replace(cubes[0], track_id=2)
            self.assertEqual(tracker.observe(view, pts, (cubes[0], duplicate_geometry_new_id)), {})

        tracker.reset()
        # The two shapes have identical depth and are equally near the cube center.
        edges = ((539.0, 480.0), (741.0, 480.0))
        near = ((530.0, 520.0), (750.0, 520.0))
        shadows = [_Shadow((x, 500.0), edges, near, 211.0, 8000) for x in (629.0, 651.0)]
        with patch("flyarcaea.perception.arctap_shadow._shadows", return_value=shadows):
            for pts in _TIMES:
                self.assertEqual(tracker.observe(self.background, pts, (_cuboid(pts, 500),)), {})
        self.assertFalse(tracker._history)

    def test_malformed_frames_reset_history_and_explicit_reset_restarts_timestamp_epoch(self) -> None:
        with self.assertRaises(ValueError):
            ArcTapShadowTracker(self.background[::2])
        with self.assertRaises(ValueError):
            ArcTapShadowTracker(self.background, floor_y=float("nan"))
        with self.assertRaises(ValueError):
            ArcTapShadowTracker(self.background, floor_y=613)
        tracker = ArcTapShadowTracker(self.background)
        for pts in _TIMES[:3]:
            view, cubes = _sample(self.background, pts, (640, 1))
            self.assertEqual(tracker.observe(view, pts, cubes), {})

        pts = _TIMES[3]
        view, cubes = _sample(self.background, pts, (640, 1))
        self.assertEqual(tracker.observe(view[:, :-1], pts, cubes), {})
        self.assertEqual(tracker.observe(view, pts, cubes), {})
        tracker.reset()
        for pts in _TIMES[:4]:
            view, cubes = _sample(self.background, pts, (640, 1))
            estimates = tracker.observe(view, pts, cubes)
        self.assertEqual(set(estimates), {1})

    def test_pristine_reference_and_static_floor_shape_do_not_predict(self) -> None:
        exported = self.background.copy()
        tracker = ArcTapShadowTracker(exported)
        exported.fill(255)
        view, cubes = _sample(self.background, 0, (640, 1))
        for pts in _TIMES:
            fresh = replace(cubes[0], source_pts_ns=pts)
            self.assertEqual(tracker.observe(view, pts, (fresh,)), {})
        self.assertTrue(tracker._history[1])


if __name__ == "__main__":
    unittest.main()
