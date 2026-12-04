from dataclasses import replace
import unittest

from flyarcaea.perception.arctap import ArcTapObservation, ArcTapSample
from flyarcaea.perception.arctap_shadow import ArcTapShadowEstimate, ArcTapShadowEvidence
from flyarcaea.perception.arctap_timing import project_arctap, project_arctap_from_shadow


def make_track(height_offset, height_scale):
    now = 1_000_000_000
    points = []
    for w in (170, 180, 190, 200):
        elapsed_ms = (1 / 200 - 1 / w) / 0.000015625
        points.append(ArcTapSample(now + round(elapsed_ms * 1e6),
                                   (500 + 0.3 * w, height_offset + height_scale * w),
                                   (0, 20, w, 70)))
    last = points[-1]
    return ArcTapObservation(now, last.xy_px, last.bbox_xyxy_px, 7, tuple(points), True, True)


def make_shadow(track, crossing):
    history = tuple(ArcTapShadowEvidence(item.source_pts_ns, (640, 70 + 1.4 * item.width_px),
                                        ((0, 0), (1, 0)), ((0, 1), (1, 1)), 160, 1000, .1)
                    for item in track.history)
    return ArcTapShadowEstimate(track.track_id, crossing, history[-1], history, 518)


class ArcTapTimingTests(unittest.TestCase):
    def test_shadow_crossing_projects_xy_by_depth_without_assuming_cuboid_width(self):
        track = make_track(50, 1.75)
        crossing = track.source_pts_ns + 100_000_000
        shadow = make_shadow(track, crossing)
        result = project_arctap_from_shadow(track, (1280, 720), shadow)
        self.assertIsNotNone(result)
        self.assertEqual(crossing, result.hit_pts_ns)
        self.assertAlmostEqual(result.xy[0], 596 / 1280, places=7)
        self.assertAlmostEqual(result.xy[1], 610 / 720, places=7)
        stale = replace(shadow, shadow=shadow.history[-2])
        self.assertIsNone(project_arctap_from_shadow(track, (1280, 720), stale))
        past = replace(shadow, crossing_pts_ns=track.source_pts_ns - 1)
        self.assertIsNone(project_arctap_from_shadow(track, (1280, 720), past))

    def test_projection_forecasts_same_width_time_at_independent_heights(self):
        for offset, scale, expected_y in ((80, .35, 192), (50, 1.75, 610)):
            result = project_arctap(make_track(offset, scale), (1280, 720), 320 / 1280)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result.hit_pts_ns / 1e6, 1120.0, places=3)
            self.assertAlmostEqual(result.xy[0], 596 / 1280)
            self.assertAlmostEqual(result.xy[1], expected_y / 720)

    def test_projection_abstains_on_stale_wrong_way_or_unavailable_plane(self):
        track = make_track(50, 1.75)
        smaller = replace(track.history[-1], bbox_xyxy_px=(0, 20, 179, 70))
        reversed_motion = replace(track, history=track.history[:-1] + (smaller,))
        for invalid in (replace(track, fresh=False), replace(track, confirmed=False), reversed_motion):
            self.assertIsNone(project_arctap(invalid, (1280, 720), .25))
        self.assertIsNone(project_arctap(track, (1280, 720), .12))
        self.assertIsNone(project_arctap(make_track(100, 2.6), (1280, 720), .25))
