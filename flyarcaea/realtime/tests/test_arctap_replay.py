from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from flyarcaea.perception.models import Target, VisionFrame
from flyarcaea.perception.tests.test_arctap_timing import make_shadow, make_track
from flyarcaea.realtime.arctap_replay import ArcTapReplayFeed


class ArcTapReplayTests(unittest.TestCase):
    def test_prefers_fresh_shadow_time_over_width_and_never_admits_it_after_cutoff(self):
        with patch("flyarcaea.realtime.arctap_replay.ArcTapTracker") as tracker, \
             patch("flyarcaea.realtime.arctap_replay.SceneAnchors") as scene:
            shadow = Mock()
            feed = ArcTapReplayFeed(320.0, 35.0, shadow_tracker=shadow)
            track = make_track(50, 1.75)
            pts = track.source_pts_ns
            tracker.return_value.observe.return_value = (track,)
            scene.return_value.analyze.return_value = SimpleNamespace(playfield=True)
            shadow.observe.return_value = {track.track_id: make_shadow(track, pts + 100_000_000)}
            frame = VisionFrame(pts, .2, (), (), (), 0, 0, (180, 320))
            rgb = np.zeros((720, 1280, 3), dtype=np.uint8)

            early = feed.update(frame, rgb, pts + 50_000_000)
            self.assertEqual(.1, early.targets[0].eta_s)
            self.assertEqual("floor_shadow", feed.latest_projections[0]["prediction_source"])
            self.assertEqual(pts + 120_000_000, feed.latest_projections[0]["width_crossing_pts_ns"])

            shadow.observe.return_value = {}
            dropout = feed.update(frame, rgb, pts + 51_000_000)
            self.assertEqual((), dropout.targets)
            self.assertIsNone(dropout.notes[0].eta_s)
            self.assertTrue(feed.latest_projections[0]["width_deferred"])

            shadow.observe.return_value = {track.track_id: make_shadow(track, pts + 100_000_000)}
            late = feed.update(frame, rgb, pts + 70_000_000)
            self.assertEqual((), late.targets)
            self.assertFalse(feed.latest_projections[0]["admitted"])

    def test_decision_lead_and_scene_fences_preserve_raw_observation(self):
        with patch("flyarcaea.realtime.arctap_replay.ArcTapTracker") as tracker, \
             patch("flyarcaea.realtime.arctap_replay.SceneAnchors") as scene:
            feed = ArcTapReplayFeed(320.0, 35.0)
            track = make_track(50, 1.75)
            tracker.return_value.observe.return_value = (track,)
            scene.return_value.analyze.return_value = SimpleNamespace(playfield=True)
            floor = Target(7, "hold", (.5, .9), .1, .9, "floor", "hold")
            frame = VisionFrame(track.source_pts_ns, .2, (), (), (floor,), 1, 0, (180, 320))
            rgb = np.zeros((720, 1280, 3), dtype=np.uint8)

            too_late = feed.update(frame, rgb, track.source_pts_ns + 100_000_000)
            self.assertEqual((floor,), too_late.targets)
            self.assertEqual("arctap", too_late.notes[0].kind)
            self.assertEqual(track.xy_px[1] / 720, too_late.notes[0].xy[1])

            early = feed.update(frame, rgb, track.source_pts_ns + 70_000_000)
            self.assertEqual(("hold", "arctap"), tuple(target.kind for target in early.targets))
            self.assertAlmostEqual(early.targets[1].target_xy[1], 610 / 720)

            scene.return_value.analyze.return_value = SimpleNamespace(playfield=False)
            next_frame = replace(frame, pts_ns=frame.pts_ns + 16_000_000, time_s=.216)
            fenced = feed.update(next_frame, rgb, next_frame.pts_ns)
            self.assertEqual((floor,), fenced.targets)
            self.assertEqual((), fenced.notes)
            self.assertEqual(((track.track_id, "arctap"),),
                             tuple((item.track_id, item.kind) for item in fenced.vanished))
            tracker.return_value.reset.assert_called_once()
