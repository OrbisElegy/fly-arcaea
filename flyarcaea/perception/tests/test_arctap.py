from __future__ import annotations

import unittest

import numpy as np

from flyarcaea.perception.arctap import ArcTapTracker
from flyarcaea.perception.arctap_timing import project_arctap
from flyarcaea.perception.vision import opencv_available


BLUE = (105, 148, 192)
FRAME_NS = 33_000_000


def _frame(
    *rectangles: tuple[int, int, int, int, tuple[int, int, int]], size: tuple[int, int] = (180, 256)
) -> np.ndarray:
    rgb = np.full((*size, 3), (41, 32, 55), dtype=np.uint8)
    for left, top, width, height, color in rectangles:
        rgb[top:top + height, left:left + width] = color
    return rgb


def _weak_frame(*rectangles: tuple[int, int, int, int]) -> np.ndarray:
    rgb = _frame()
    for left, top, width, height in rectangles:
        # Filled, otherwise horizontal cuboid with one gently nonparallel edge.
        for col in range(width):
            offset = int(.09 * col)
            rgb[top + offset:top + height, left + col] = BLUE
    return rgb


def _confirm_track(tracker: ArcTapTracker, y_offset: int = 0):
    for index in range(3):
        (sample,) = tracker.observe(_frame((70 - index, y_offset + 30 + 5 * index, 42 + 4 * index, 12, BLUE)),
                                    index * FRAME_NS)
    return sample


@unittest.skipUnless(opencv_available(), "Arc-tap tracking needs optional OpenCV")
class ArcTapTrackerTests(unittest.TestCase):
    def test_native_geometry_keeps_a_cuboid_below_the_floor_line(self) -> None:
        rgb = _frame(
            (64, 161, 100, 15, BLUE),
            (140, 55, 85, 14, (210, 205, 223)),
            (30, 110, 80, 16, (55, 176, 205)),
        )
        (point,) = ArcTapTracker().observe(rgb, 25)
        self.assertEqual(point.source_pts_ns, 25)
        self.assertEqual(point.bbox_xyxy_px, (64, 161, 164, 176))
        self.assertEqual(point.xy_px, (113.5, 168.0))
        self.assertEqual((point.width_px, point.height_px), (100.0, 15.0))
        self.assertIsInstance(point.width_px, float)
        self.assertIsInstance(point.height_px, float)
        self.assertTrue(point.fresh)
        self.assertFalse(point.confirmed)

    def test_two_moving_and_expanding_tracks_keep_separate_ids(self) -> None:
        tracker = ArcTapTracker()
        prior = ()
        for index in range(7):
            rgb = _frame(
                (42 - index, 39 + 4 * index, 45 + 2 * index, 9, BLUE),
                (165 + index, 50 + 5 * index, 49 + 2 * index, 9, BLUE),
            )
            points = tracker.observe(rgb, index * 16_000_000)
            self.assertEqual(len(points), 2)
            self.assertEqual([point.fresh for point in points], [True, True])
            self.assertEqual([point.confirmed for point in points], [index >= 2] * 2)
            if prior:
                self.assertEqual([point.track_id for point in prior], [point.track_id for point in points])
            prior = points
        first, second = prior
        self.assertLess(first.xy_px[0], second.xy_px[0])
        self.assertEqual(len(first.history), 5)
        self.assertEqual([point.source_pts_ns for point in first.history], list(range(32_000_000, 97_000_000, 16_000_000)))

    def test_static_candidate_remains_unconfirmed(self) -> None:
        tracker = ArcTapTracker()
        rgb = _frame((180, 18, 55, 10, BLUE))
        for n in range(6):
            (point,) = tracker.observe(rgb, n * 16_000_000)
            self.assertTrue(point.fresh)
            self.assertFalse(point.confirmed)

    def test_stale_observations_keep_source_timestamp_and_expire(self) -> None:
        tracker = ArcTapTracker()
        rgb = _frame((55, 90, 54, 11, BLUE))
        (initial,) = tracker.observe(rgb, 100_000_000)
        (stale,) = tracker.observe(_frame(), 150_000_000)
        self.assertEqual(stale.track_id, initial.track_id)
        self.assertEqual(stale.source_pts_ns, 100_000_000)
        self.assertEqual(stale.history, initial.history)
        self.assertFalse(stale.fresh)
        self.assertEqual(tracker.observe(_frame(), 168_000_000), ())
        (new,) = tracker.observe(rgb, 184_000_000)
        self.assertGreater(new.track_id, initial.track_id)

    def test_repeated_pts_bad_frames_and_reset_preserve_causality(self) -> None:
        tracker = ArcTapTracker()
        rgb = _frame((55, 90, 54, 11, BLUE))
        (first,) = tracker.observe(rgb, 40)
        self.assertEqual(tracker.observe(rgb, 40), ())
        self.assertEqual(tracker.observe(rgb, 39), ())
        self.assertEqual(tracker.observe(rgb.astype(np.float32), 42), ())
        (second,) = tracker.observe(rgb, np.int64(41))
        self.assertEqual([point.pts_ns for point in second.history], [40, 41])
        wider = _frame((55, 90, 54, 11, BLUE), size=(200, 270))
        (resized,) = tracker.observe(wider, 42)
        self.assertGreater(resized.track_id, first.track_id)
        tracker.reset()
        (reset,) = tracker.observe(rgb, 0)
        self.assertGreater(reset.track_id, resized.track_id)

    def test_opt_in_bridges_two_rejections_without_updating_geometry(self) -> None:
        traditional = ArcTapTracker()
        tracker = ArcTapTracker(bridge_edge_rejections=True)
        initial = _confirm_track(tracker)
        _confirm_track(traditional)
        self.assertTrue(initial.confirmed)

        for index, shape in enumerate(((65, 45, 56, 12), (62, 50, 64, 12)), 3):
            rgb = _weak_frame(shape)
            (bridge,) = tracker.observe(rgb, index * FRAME_NS)
            (old,) = traditional.observe(rgb, index * FRAME_NS)
            self.assertEqual(bridge, old)
            self.assertEqual(bridge.source_pts_ns, initial.source_pts_ns)
            self.assertEqual(bridge.history, initial.history)
            self.assertFalse(bridge.fresh)
            self.assertIsNone(project_arctap(bridge, (256, 180), .4))

        rgb = _frame((57, 55, 74, 12, BLUE))
        (recovered,) = tracker.observe(rgb, 5 * FRAME_NS)
        (new,) = traditional.observe(rgb, 5 * FRAME_NS)
        self.assertEqual(recovered.track_id, initial.track_id)
        self.assertNotEqual(new.track_id, initial.track_id)
        self.assertTrue(recovered.fresh)
        self.assertEqual(recovered.history[:-1], initial.history)
        self.assertNotIn(3 * FRAME_NS, [sample.source_pts_ns for sample in recovered.history])
        self.assertNotIn(4 * FRAME_NS, [sample.source_pts_ns for sample in recovered.history])

    def test_weak_evidence_never_creates_or_confirms_an_id(self) -> None:
        tracker = ArcTapTracker(bridge_edge_rejections=True)
        self.assertEqual(tracker.observe(_weak_frame((67, 32, 52, 12)), 0), ())
        (unconfirmed,) = tracker.observe(_frame((70, 35, 50, 12, BLUE)), FRAME_NS)
        self.assertFalse(unconfirmed.confirmed)
        for index in (2, 3):
            (stale,) = tracker.observe(_weak_frame((65, 45, 56, 12)), index * FRAME_NS)
            self.assertFalse(stale.confirmed)
            self.assertEqual(stale.history, unconfirmed.history)
        self.assertEqual(tracker.observe(_weak_frame((65, 50, 58, 12)), 4 * FRAME_NS), ())

    def test_two_plausible_weak_components_do_not_extend_the_track(self) -> None:
        first = (62, 40, 62, 12)
        second = (62, 60, 62, 12)
        strong = _frame((57, 55, 74, 12, BLUE))
        for candidates in ((first,), (second,), (first, second)):
            with self.subTest(candidates=candidates):
                tracker = ArcTapTracker(bridge_edge_rejections=True)
                initial = _confirm_track(tracker)
                tracker.observe(_weak_frame((65, 45, 56, 12)), 3 * FRAME_NS)
                tracker.observe(_weak_frame(*candidates), 4 * FRAME_NS)
                (observed,) = tracker.observe(strong, 5 * FRAME_NS)
                self.assertEqual(observed.track_id == initial.track_id, len(candidates) == 1)

    def test_one_weak_component_shared_by_two_tracks_extends_neither(self) -> None:
        competing = _weak_frame((62, 62, 64, 12))
        for y_offset in (0, 27):
            tracker = ArcTapTracker(bridge_edge_rejections=True)
            old = _confirm_track(tracker, y_offset)
            tracker.observe(_weak_frame((65, 45 + y_offset, 56, 12)), 3 * FRAME_NS)
            tracker.observe(competing, 4 * FRAME_NS)
            (same,) = tracker.observe(_frame((57, 55 + y_offset, 74, 12, BLUE)), 5 * FRAME_NS)
            self.assertEqual(same.track_id, old.track_id)

        tracker = ArcTapTracker(bridge_edge_rejections=True)
        for index in range(3):
            confirmed = tracker.observe(_frame(*((70 - index, top + 5 * index, 42 + 4 * index, 12, BLUE)
                                                  for top in (30, 57))), index * FRAME_NS)
        self.assertEqual(len(confirmed), 2)
        self.assertTrue(all(sample.confirmed for sample in confirmed))
        tracker.observe(_weak_frame((65, 45, 56, 12), (65, 72, 56, 12)), 3 * FRAME_NS)
        tracker.observe(competing, 4 * FRAME_NS)
        returned = tracker.observe(_frame((57, 55, 74, 12, BLUE), (57, 82, 74, 12, BLUE)), 5 * FRAME_NS)
        self.assertEqual(len(returned), 2)
        self.assertTrue({sample.track_id for sample in confirmed}.isdisjoint(sample.track_id for sample in returned))

    def test_bridged_id_expires_on_absence_sample_cap_and_elapsed_cap(self) -> None:
        for scenario, rgb, pts in (
            ("absent", _frame(), 5 * FRAME_NS),
            ("too many weak samples", _weak_frame((57, 55, 74, 12)), 5 * FRAME_NS),
            ("elapsed cap", _frame((57, 60, 74, 12, BLUE)), 187_000_000),
        ):
            with self.subTest(scenario=scenario):
                tracker = ArcTapTracker(bridge_edge_rejections=True)
                initial = _confirm_track(tracker)
                tracker.observe(_weak_frame((65, 45, 56, 12)), 3 * FRAME_NS)
                tracker.observe(_weak_frame((62, 50, 64, 12)), 4 * FRAME_NS)
                expired = tracker.observe(rgb, pts)
                self.assertNotIn(initial.track_id, [item.track_id for item in expired])
                if scenario != "elapsed cap":
                    self.assertEqual(expired, ())


if __name__ == "__main__":
    unittest.main()
