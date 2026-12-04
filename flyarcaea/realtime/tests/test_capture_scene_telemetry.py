import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flyarcaea.live.transport import TouchController
from flyarcaea.realtime.clock import MediaClock
from flyarcaea.realtime.control import ContactController, TrackState
from flyarcaea.realtime.gate import GatedEvent, TouchInjector
from flyarcaea.realtime.pipeline import RealtimeRunner
from flyarcaea.realtime.scene import SceneState


class CaptureSceneTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.socket = Mock()
        self.touch = TouchController(self.socket, (101, 101))
        runner = self.runner = object.__new__(RealtimeRunner)
        runner.args = SimpleNamespace(inject=True, dry_run=False)
        runner.arm = SimpleNamespace(
            anchor_suspended=False,
            update=Mock(),
            check_timeout=Mock(return_value=None),
            note_scene=Mock(),
            result_fresh=Mock(return_value=True),
            veto_scene=Mock(side_effect=lambda now, reason: self._lost(reason)),
        )
        runner.scene = Mock()
        runner.scene.analyze.return_value = SceneState(False, 0.0, 0.0, 0.0, 0.004)
        runner._captured_scene = runner._suspended_capture = runner._negative_scene_pts_ns = None
        runner.recorder = Mock()
        runner.gate = Mock()
        runner.judgement_feed = Mock()
        runner._clear_playfield_rewards = Mock()
        runner._set_protected_frame_flags = Mock()
        runner.controller = ContactController(MediaClock())
        runner.injector = TouchInjector(
            SimpleNamespace(touch=self.touch), runner.controller, enabled=True
        )
        runner.injector.set_armed(True, 900)
        for pointer in (3, 7):
            self.touch.down(pointer, 10, 20)
            runner.injector.active.add(pointer)

    @staticmethod
    def _lost(reason):
        return SimpleNamespace(armed=False, reason=reason)

    def _events(self, kind):
        return [fields for (event,), fields in self.runner.recorder.event.call_args_list if event == kind]

    def test_immediate_capture_loss_records_source_and_pointer_release(self):
        self.runner.arm.update.return_value = self._lost("scene_anchor_lost")
        with patch("flyarcaea.realtime.pipeline.time.monotonic_ns", side_effect=(1100, 1200)):
            self.runner._inspect_capture_scene(object(), 500, 1000, 1090)

        (event,) = self._events("disarm")
        self.assertEqual(1090, event["host_ns"])
        self.assertEqual(500, event["capture_pts_ns"])
        self.assertEqual(1000, event["capture_recv_ns"])
        self.assertEqual(1100, event["capture_evaluated_host_ns"])
        self.assertFalse(event["capture_scene_ok"])
        self.assertEqual([3, 7], event["released_contact_ids"])
        self.assertEqual(2, event["released_contact_count"])
        self.assertEqual(1200, event["release_completed_host_ns"])
        release_payload = self.socket.sendall.call_args.args[0]
        packets = struct.Struct("!BBQiiHHHII").iter_unpack(release_payload)
        self.assertEqual([(1, 3), (1, 7)], [(phase, pointer) for _, phase, pointer, *_ in packets])
        self.assertFalse(self.touch.active)

    def test_anchor_timeout_keeps_the_initial_fenced_capture(self):
        def suspend(*args, **kwargs):
            self.runner.arm.anchor_suspended = True

        self.runner.arm.update.side_effect = suspend
        self.runner.arm.check_timeout.return_value = self._lost("scene_anchor_timeout")
        with patch("flyarcaea.realtime.pipeline.time.monotonic_ns", side_effect=(1100, 1300, 1500)):
            self.runner._inspect_capture_scene(object(), 500, 1000, 1090)
            self.runner._inspect_capture_scene(object(), 600, 1200, 1290)
            self.runner._check_physical_scene_at_send(1400, has_video=True)

        (suspended,) = self._events("scene_suspended")
        (event,) = self._events("disarm")
        self.assertEqual(500, suspended["pts_ns"])
        for key in ("capture_pts_ns", "capture_recv_ns", "capture_evaluated_host_ns"):
            self.assertEqual(suspended[key], event[key])
        self.assertEqual(1400, event["host_ns"])
        self.assertEqual(1500, event["release_completed_host_ns"])
        self.assertIsNone(self.runner._suspended_capture)

    def test_explicit_pause_never_waits_on_the_stripe_progress_grace(self):
        self.runner.scene.analyze.return_value = SceneState(False, .05, 0.0, 0.0, .004, paused=True)
        with patch("flyarcaea.realtime.pipeline.time.monotonic_ns", side_effect=(1100, 1200)):
            self.runner._inspect_capture_scene(object(), 500, 1000, 1090)
        self.runner.arm.update.assert_not_called()
        (event,) = self._events("disarm")
        self.assertEqual("pause_overlay", event["reason"])
        self.assertTrue(event["capture_paused"])
        self.assertEqual([3, 7], event["released_contact_ids"])
        self.assertFalse(self.touch.active)

    def test_stale_capture_records_last_positive_frame(self):
        self.runner.scene.analyze.return_value = SceneState(True, 0.04, 0.0, 0.0, 0.004)
        with patch("flyarcaea.realtime.pipeline.time.monotonic_ns", side_effect=(1100, 1500)):
            self.runner._inspect_capture_scene(object(), 700, 1000, 1090)
            self.runner._check_physical_scene_at_send(1400, has_video=False)

        (event,) = self._events("disarm")
        self.assertEqual("capture_scene_stale", event["reason"])
        self.assertEqual(700, event["capture_pts_ns"])
        self.assertEqual(1000, event["capture_recv_ns"])
        self.assertEqual(1100, event["capture_evaluated_host_ns"])
        self.assertTrue(event["capture_scene_ok"])

    def test_recovery_keeps_same_still_active_arc_and_releases_unconfirmed_pointer(self):
        runner = self.runner
        runner.injector.set_armed(False, 900, "test_setup")
        runner.injector.set_armed(True, 900)
        runner.clock = runner.controller.clock
        runner._poll_network_guard = Mock()
        for track_id, x in ((13, .3), (17, .6)):
            key = ("arc", track_id)
            track = TrackState(key, track_id, "arc", 900, 900, 500, color="cyan")
            runner.controller.tracks[key] = track
            track.contact = runner.controller._allocate_contact(track, 900)
            event = GatedEvent(track.contact.contact_id, "down", x, .35, 0, 900, None, 900)
            runner.injector.enqueue([event], 900)
        with patch("flyarcaea.realtime.pipeline.time.monotonic_ns", return_value=900):
            runner.injector.flush(900)
        self.socket.sendall.reset_mock()

        target = SimpleNamespace(track_id=13, kind="arc", color="cyan", eta_s=0.0, target_xy=(.32, .36))
        arc = SimpleNamespace(track_id=13, misses=0)
        frame = SimpleNamespace(pts_ns=700, notes=(), arcs=(arc,), targets=(target,))
        runner._resume_after_anchor_gap(50_000_900, frame)
        self.assertEqual({1}, set(self.touch.active))
        self.assertEqual({1}, set(runner.controller.contacts))
        self.assertEqual({("arc", 13)}, set(runner.controller.tracks))
        runner.gate.reset_at.assert_called_once_with(runner.clock, 50_000_900)
        (event,) = self._events("scene_resumed")
        self.assertEqual((1,), event["kept_contact_ids"])
        self.assertEqual((2,), event["released_contact_ids"])
        raw = self.socket.sendall.call_args.args[0]
        _, phase, pointer, *_ = struct.Struct("!BBQiiHHHII").unpack(raw)
        self.assertEqual((1, 2), (phase, pointer))
