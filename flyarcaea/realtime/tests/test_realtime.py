"""Synthetic, device-free integration tests for the realtime layer."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from flyarcaea.realtime.clock import MediaClock
from flyarcaea.realtime.control import ContactController
from flyarcaea.realtime.fusion import AudioFusion
from flyarcaea.realtime.gameplay import GameplayArm
from flyarcaea.realtime.gate import GatedEvent, TouchInjector
from flyarcaea.realtime.network_guard import NetworkGuardError, assert_guest_offline
from flyarcaea.realtime.sensors import AudioTap


def _clock() -> MediaClock:
    clock = MediaClock()
    clock.observe(1_000_000_000, 1_002_000_000, "video")
    clock.observe(1_000_000_000, 1_002_000_000, "audio")
    return clock


def _target(track_id: int, kind: str, eta_s: float, x: float = 0.5, y: float = 0.9, confidence: float = 0.8, lane=None):
    return SimpleNamespace(
        track_id=track_id,
        kind=kind,
        target_xy=(x, y),
        eta_s=eta_s,
        confidence=confidence,
        zone="floor" if kind == "note" else "sky",
        color="pink",
        lane=lane,
    )


def _frame(pts_ns: int, targets=(), notes=(), arcs=(), vanished=()):
    return SimpleNamespace(
        pts_ns=pts_ns,
        time_s=0.0,
        targets=tuple(targets),
        notes=tuple(notes),
        arcs=tuple(arcs),
        vanished=tuple(vanished),
        detections=len(targets),
        dropped_detections=0,
        processing_shape=(360, 640),
    )


def _track(track_id: int, kind: str, hits: int = 3, approaching: bool = True):
    return SimpleNamespace(
        track_id=track_id,
        hits=hits,
        approaching=approaching,
        confidence=0.8,
        color="pink",
        target_xy=(0.5, 0.9),
        eta_s=0.0,
        points=((0.2, 0.4), (0.5, 0.9)),
        touch_path=((0.2, 0.4), (0.5, 0.9)),
    )


class AudioTapTests(unittest.TestCase):
    def test_sequence_gap_is_measured(self):
        class Grabber:
            def __init__(self):
                self.seen = []

            def publish_audio(self, chunk):
                self.seen.append(chunk.sequence)

        grabber = Grabber()
        tap = AudioTap(grabber)
        tap.install()
        for sequence in (1, 2, 4):
            grabber.publish_audio(SimpleNamespace(sequence=sequence))
        self.assertEqual([1, 2, 4], [chunk.sequence for chunk in tap.drain()])
        stats = tap.stats()
        self.assertEqual(1, stats["sequence_gaps"])
        self.assertEqual(1, stats["missing_blocks"])
        self.assertEqual(0, stats["out_of_order"])


class GateQueueTests(unittest.TestCase):
    class Controller:
        def __init__(self):
            self.contacts = {}
            self.counts = {}
            self.closed = False

        def confirm_down(self, contact_id, host_ns):
            self.contacts.setdefault(contact_id, SimpleNamespace(down_sent_host_ns=host_ns, up_sent_host_ns=None))

        def confirm_up(self, contact_id, host_ns):
            contact = self.contacts.setdefault(contact_id, SimpleNamespace(down_sent_host_ns=0, up_sent_host_ns=None))
            contact.up_sent_host_ns = host_ns

        def force_close_active(self, reason):
            self.closed = True

    class Touch:
        def __init__(self):
            self.active = set()
            self.calls = []

        def down(self, contact_id, x, y, *, normalized=False):
            self.active.add(contact_id)
            self.calls.append((contact_id, "down", x, y))

        def move(self, contact_id, x, y, *, normalized=False):
            if contact_id not in self.active:
                raise ValueError("not down")
            self.calls.append((contact_id, "move", x, y))

        def up(self, contact_id, x, y, *, normalized=False):
            self.active.discard(contact_id)
            self.calls.append((contact_id, "up", x, y))

        def release_all(self):
            count = len(self.active)
            self.active.clear()
            return count

    class Session:
        def __init__(self):
            self.touch = GateQueueTests.Touch()

    def _event(self, contact_id, phase, event_host_ns, action=None):
        return GatedEvent(
            contact_id=contact_id,
            phase=phase,
            x=0.5,
            y=0.5,
            event_sim_ms=event_host_ns / 1e6,
            event_host_ns=event_host_ns,
            action=action,
            queued_host_ns=0,
        )

    def test_future_queue_is_not_duplicated_or_dropped(self):
        controller = self.Controller()
        injector = TouchInjector(self.Session(), controller, enabled=True, lead_ms=10)
        injector.set_armed(True, 1_000_000_000)
        now = 1_000_000_000
        injector.enqueue([self._event(1, "down", now + 100_000_000)], now)
        injector.flush(now)
        self.assertEqual(1, len(injector._queue))
        injector.flush(now + 20_000_000)
        self.assertEqual(1, len(injector._queue))
        self.assertEqual([], injector.session.touch.calls)

    def test_observe_only_shadows_active_lifecycle(self):
        controller = self.Controller()
        session = self.Session()
        injector = TouchInjector(session, controller, enabled=False, lead_ms=0)
        now = 1_000_000_000
        injector.enqueue(
            [
                self._event(7, "down", now),
                self._event(7, "move", now + 10_000_000),
                self._event(7, "up", now + 20_000_000),
            ],
            now,
        )
        injector.flush(now)
        self.assertEqual({7}, injector.active)
        injector.flush(now + 10_000_000)
        injector.flush(now + 20_000_000)
        self.assertEqual(set(), injector.active)
        self.assertEqual(3, injector.counts.get("would_inject"))
        self.assertEqual([], session.touch.calls)
        self.assertEqual(3, len(injector.sent))

    def test_shadow_arc_down_uses_receipt_ties_and_keeps_other_events_queued(self):
        now = 1_000_000_000
        injector = TouchInjector(self.Session(), self.Controller(), enabled=False, lead_ms=10)
        earlier = SimpleNamespace(kind="arc", status="gated")
        tied = SimpleNamespace(kind="arc", status="gated")
        future = SimpleNamespace(kind="arc", status="gated")
        note = SimpleNamespace(kind="note", status="gated")
        injector.enqueue([
            self._event(1, "down", now + 8_000_000, earlier),
            self._event(2, "down", now + 10_000_000, tied),
            self._event(3, "down", now + 11_000_000, future),
            self._event(4, "down", now, note),
        ], now)

        results = injector.flush(now, shadow_arc_down_before_ns=now, shadow_arc_downs_only=True)
        self.assertEqual([1], [event["contact_id"] for event in results])
        results = injector.flush(now, shadow_arc_down_before_ns=now)
        self.assertEqual([4], [event["contact_id"] for event in results])
        tied.status = "canceled"
        self.assertEqual([], injector.flush(now))
        results = injector.flush(now + 1_000_000)
        self.assertEqual([3], [event["contact_id"] for event in results])
        self.assertEqual([], injector.session.touch.calls)

    def test_live_injector_rejects_replay_receipt_ordering_options(self):
        injector = TouchInjector(self.Session(), self.Controller(), enabled=True)
        with self.assertRaises(ValueError):
            injector.flush(0, shadow_arc_down_before_ns=0)

    def test_shadow_arc_down_can_age_out_while_vision_is_unresolved(self):
        now = 1_000_000_000
        injector = TouchInjector(self.Session(), self.Controller(), enabled=False, lead_ms=0, max_lateness_ms=50)
        down = SimpleNamespace(kind="arc", status="gated")
        injector.enqueue([self._event(1, "down", now, down)], now)
        self.assertEqual([], injector.flush(now, shadow_arc_down_before_ns=now))
        self.assertEqual([], injector.flush(now + 60_000_000, shadow_arc_down_before_ns=now))
        self.assertEqual("dropped_stale", down.status)
        self.assertEqual([], injector.flush(now + 70_000_000))

    def test_move_before_down_is_held_then_sent_after_down(self):
        controller = self.Controller()
        session = self.Session()
        injector = TouchInjector(session, controller, enabled=True, lead_ms=0, max_lateness_ms=500)
        injector.set_armed(True, 1_000_000_000)
        now = 1_000_000_000
        action = SimpleNamespace(status="frozen", injected_host_ns=None)
        injector.enqueue([self._event(3, "move", now, action)], now)
        injector.flush(now)
        self.assertEqual([], session.touch.calls)
        injector.enqueue([self._event(3, "down", now + 1_000_000, action)], now)
        injector.flush(now + 2_000_000)
        injector.flush(now + 3_000_000)
        self.assertIn((3, "down", 0.5, 0.5), session.touch.calls)
        self.assertIn((3, "move", 0.5, 0.5), session.touch.calls)

    def test_stale_down_and_move_are_dropped(self):
        controller = self.Controller()
        session = self.Session()
        injector = TouchInjector(session, controller, enabled=True, lead_ms=0, max_lateness_ms=50)
        injector.set_armed(True, 1_000_000_000)
        now = 1_000_000_000
        action = SimpleNamespace(status="frozen", injected_host_ns=None)
        injector.enqueue([self._event(5, "down", now - 100_000_000, action)], now)
        injector.flush(now)
        self.assertEqual([], session.touch.calls)
        self.assertEqual(1, injector.counts.get("dropped_stale_down"))

    def test_prearm_events_are_skipped_and_queue_cleared(self):
        controller = self.Controller()
        session = self.Session()
        injector = TouchInjector(session, controller, enabled=True, lead_ms=0)
        now = 1_000_000_000
        injector.enqueue([self._event(4, "down", now)], now)
        injector.flush(now)
        self.assertEqual([], session.touch.calls)
        self.assertEqual(0, len(injector._queue))
        self.assertEqual(1, injector.counts.get("prearm_skipped"))
        injector.set_armed(True, now)
        injector.enqueue([self._event(4, "down", now + 100_000_000)], now)
        self.assertEqual(1, len(injector._queue))
        injector.set_armed(False, now + 1_000_000, "loss")
        self.assertEqual(0, len(injector._queue))
        self.assertEqual(set(), injector.active)

    def test_missed_up_safety_release_is_separate(self):
        controller = self.Controller()
        session = self.Session()
        controller.contacts[9] = SimpleNamespace(
            down_sent_host_ns=1,
            up_sent_host_ns=None,
            up=SimpleNamespace(target_host_ns=500_000_000),
            down=None,
            created_host_ns=1,
        )
        injector = TouchInjector(session, controller, enabled=True, lead_ms=0)
        injector.set_armed(True, 1_000_000_000)
        injector.active.add(9)
        session.touch.active.add(9)
        released = injector.enforce_release_deadline(1_000_000_000, controller, grace_ms=100)
        self.assertTrue(released)
        self.assertEqual(0, injector.counts.get("injected", 0))
        self.assertEqual(1, injector.counts.get("safety_release"))
        self.assertEqual(set(), session.touch.active)
        self.assertTrue(controller.closed)


class GameplayMotionRetentionTests(unittest.TestCase):
    def _rgb(self, value=0, moving=False, step=0):
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        image[24:52, 20:60, 0] = 20 if not moving else 20 + step * 30
        if value:
            image[24:52, 20:60, 1] = value
        return image

    def _progress_rgb(self, length):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[108:112, 900:900 + length, :] = 220
        return image

    def _frame(self, pts, x=0.5, held=False, *, hits=1, misses=0, actionable=True):
        note = SimpleNamespace(
            track_id=1,
            kind="hold" if held else "note",
            xy=(x, 0.5),
            target_xy=(x, 0.5),
            hold_active=held,
            lane=1,
            zone="floor",
            hits=hits,
            misses=misses,
        )
        target = SimpleNamespace(
            track_id=1,
            kind="hold" if held else "note",
            target_xy=(x, 0.5),
            eta_s=0.5,
            confidence=0.8,
            lane=1,
        )
        return SimpleNamespace(
            pts_ns=pts, notes=(note,), targets=(target,) if actionable else (), arcs=()
        )

    def _arm(self, arm, now, rgb, frame):
        return arm.update(
            frame,
            now,
            recv_ns=now,
            scene_ok=True,
            rgb=rgb,
            scene_state=SimpleNamespace(pink_fraction=0.05),
        )

    def _armed_with_progress(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        now = 1_010_000_000
        arm = GameplayArm(mode="both", evidence_frames=2, rearm_hold_ms=0)
        arm.request_handoff("test", now)
        for index in range(21):
            t = now + index * 50_000_000
            self._arm(
                arm, t, self._progress_rgb(40 + max(0, index - 3) // 8),
                self._frame(t, x=0.35 + index * 0.012),
            )
        self.assertTrue(arm.armed)
        self.assertIsNotNone(arm.status()["last_progress_advance_recv_ns"])
        return arm, t + 50_000_000

    def test_matching_moving_floor_track_retains_handoff_with_no_targets(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        arm = GameplayArm(
            mode="both",
            evidence_frames=2,
            rearm_hold_ms=0,
            scene_veto_frames=8,
        )
        now = 1_010_000_000
        arm.request_handoff("test", now)
        rgb = self._rgb()
        for index in range(3):
            self._arm(
                arm,
                now + index * 33_000_000,
                rgb,
                self._frame(now + index * 33_000_000, x=0.45 + index * 0.1),
            )
        self.assertTrue(arm.armed)
        base = now + 100_000_000
        for index in range(8):
            now_frame = base + index * 22_000_000
            state = self._arm(
                arm,
                now_frame,
                rgb,
                self._frame(now_frame, x=0.50 + index * 0.013, held=True,
                            hits=11 + index, actionable=False),
            )
            self.assertIsNone(state)
        self.assertTrue(arm.armed)
        self.assertTrue(arm.gameplay_visible(base + 7 * 22_000_000))
        self.assertTrue(arm._last_motion["matched_floor_motion"])
        self.assertFalse(arm._last_motion["valid"])  # raw RGB stayed constant
        self.assertEqual(0.05, arm._last_pink_fraction)

        alone = GameplayArm(
            mode="both",
            evidence_frames=1,
            rearm_hold_ms=0,
            scene_veto_frames=3,
        )
        alone.request_handoff("test", now)
        for index in range(5):
            now_frame = now + index * 33_000_000
            state = alone.update(
                self._frame(now_frame, x=0.50 + index * 0.013, held=True,
                            hits=11 + index, actionable=False),
                now_frame,
                recv_ns=now_frame,
                scene_ok=True,
                rgb=self._rgb(moving=True, step=index + 1),
                scene_state=SimpleNamespace(pink_fraction=0.05),
            )
            self.assertFalse(bool(state and state.armed))
        self.assertFalse(alone.armed)

    def test_rgb_changes_and_non_observed_tracks_cannot_retain(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        for misses, stale in ((1, False), (0, True)):
            with self.subTest(misses=misses, stale=stale):
                arm = GameplayArm(
                    mode="both", evidence_frames=2, rearm_hold_ms=0, scene_veto_frames=3
                )
                now = 1_010_000_000
                arm.request_handoff("test", now)
                for index in range(3):
                    now_frame = now + index * 33_000_000
                    self._arm(arm, now_frame, self._rgb(),
                              self._frame(now_frame, x=0.45 + index * 0.1))
                self.assertTrue(arm.armed)
                for index in range(3):
                    now_frame = now + 100_000_000 + index * 33_000_000
                    arm.update(
                        self._frame(now_frame, x=0.5 + index * 0.013, held=True,
                                    hits=11 + index, misses=misses, actionable=False),
                        now_frame,
                        recv_ns=now_frame - (300_000_000 if stale else 0),
                        scene_ok=True,
                        rgb=self._rgb(moving=True, step=index + 1),
                    )
                self.assertFalse(arm.armed)

    def test_progress_only_retains_existing_armed_play_and_expires(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        now = 1_010_000_000
        arm = GameplayArm(mode="both", evidence_frames=2, rearm_hold_ms=0, scene_veto_frames=3)
        arm.request_handoff("test", now)
        for index in range(3):
            t = now + index * 33_000_000
            self._arm(arm, t, self._progress_rgb(40), self._frame(t, x=0.45 + index * 0.03))
        self.assertTrue(arm.armed)
        base = now + 100_000_000
        # One physical pixel every 0.4s, with genuine actionable evidence
        # continuing until two forward changes establish a native signal.
        for index in range(17):
            t = base + index * 50_000_000
            self._arm(
                arm, t, self._progress_rgb(40 + index // 8),
                self._frame(t, x=0.36 + index * 0.011),
            )
        confirmed = base + 800_000_000
        self.assertEqual(confirmed, arm.status()["last_progress_advance_recv_ns"])
        for index in range(1, 23):
            t = confirmed + index * 50_000_000
            self._arm(arm, t, self._progress_rgb(42), _frame(t))
            self.assertIsNone(arm.check_timeout(t))
            self.assertTrue(arm.gameplay_visible(t))
            self.assertEqual(confirmed, arm.status()["last_progress_advance_recv_ns"])
        expired = confirmed + 1_200_000_000
        state = self._arm(arm, expired, self._progress_rgb(42), _frame(expired))
        self.assertFalse(state.armed)
        self.assertIsNone(arm.status()["last_progress_advance_recv_ns"])

        alone = GameplayArm(mode="both", evidence_frames=1, rearm_hold_ms=0)
        alone.request_handoff("test", now)
        for index in range(4):
            t = base + index * 400_000_000
            self._arm(alone, t, self._progress_rgb(40 + index), _frame(t))
        self.assertFalse(alone.armed)
        self.assertIsNone(alone.status()["last_progress_advance_recv_ns"])

    def test_progress_is_cleared_on_anchored_scene_veto_and_force_disarm(self):
        for loss in ("forced", "pause", "missing_bar", "stale"):
            with self.subTest(loss=loss):
                arm, t = self._armed_with_progress()
                frame = _frame(t)
                if loss == "forced":
                    state = arm.force_disarm(t, loss)
                else:
                    frame.paused = loss == "pause"
                    received = t - 300_000_000 if loss == "stale" else t
                    rgb = self._rgb() if loss == "missing_bar" else self._progress_rgb(43)
                    state = arm.update(frame, t, recv_ns=received, scene_ok=False, rgb=rgb)
                self.assertFalse(state.armed)
                self.assertIsNone(arm.status()["last_progress_advance_recv_ns"])

    def test_transient_anchor_dropout_fences_output_and_discards_stale_queue(self):
        from flyarcaea.realtime.pipeline import RealtimeRunner
        from flyarcaea.realtime.scene import SceneAnchors

        arm, t = self._armed_with_progress()
        runner = object.__new__(RealtimeRunner)
        runner.args = SimpleNamespace(inject=True, dry_run=False)
        runner.arm = arm
        runner.scene = SceneAnchors()
        runner._captured_scene = runner._negative_scene_pts_ns = None
        runner._hook_frame_allowed = runner._screenshots_allowed = True
        runner.clock = object()
        runner.judgement_feed = mock.Mock()
        runner.blank_taps = mock.Mock()
        runner.arc_releases = mock.Mock()
        runner.judgement = mock.Mock()
        runner.recorder = mock.Mock()
        runner.controller = GateQueueTests.Controller()
        runner.controller.recover_scene_lifecycle = mock.Mock()
        runner.injector = TouchInjector(GateQueueTests.Session(), runner.controller, enabled=True)
        touch = runner.injector.session.touch
        original_up = touch.up
        touch.up = lambda pointer, x=.4, y=.5, normalized=False: original_up(pointer, x, y)
        runner.gate = mock.Mock()
        runner._poll_network_guard = mock.Mock()
        runner.injector.set_armed(True, t - 1)
        active = GatedEvent(2, "down", 0.4, 0.5, 0, t - 1, None, t - 1)
        runner.injector.enqueue([active], t - 1)
        runner.injector.flush(t - 1)
        self.assertEqual({2}, runner.injector.session.touch.active)
        event = GatedEvent(1, "down", 0.5, 0.5, 0, t + 60_000_000, None, t)
        runner.injector.enqueue([event], t)

        # Native bar looks valid but no lower pink stripe on this frame.
        ambiguous = self._progress_rgb(42)
        runner._inspect_capture_scene(ambiguous, t, t, t)
        self.assertTrue(arm.armed)
        self.assertTrue(arm.anchor_suspended)
        self.assertTrue(runner._physical_disarmed())
        self.assertFalse(runner._screenshots_allowed)
        self.assertFalse(runner._hook_frame_allowed)
        runner.blank_taps.clear.assert_called_once()
        runner.arc_releases.clear.assert_called_once()
        runner.judgement.cancel_blank_tap_candidates.assert_called_once()
        self.assertEqual(1, len(runner.injector.session.touch.calls))
        self.assertEqual({2}, runner.injector.session.touch.active)

        anchored = self._progress_rgb(42)
        anchored[606:620, 100:1180] = (235, 70, 130)
        runner._update_arm_from_frame(_frame(t - 1), t + 1, t - 1, anchored)
        runner._update_arm_from_frame(_frame(t + 2), t + 3, t + 2, anchored)
        self.assertTrue(runner._physical_disarmed())

        later = t + 100_000_000
        runner._inspect_capture_scene(anchored, later, later, later)
        self.assertTrue(runner._physical_disarmed())  # wait for confirmed post-gap perception
        runner._update_arm_from_frame(_frame(later), later, later, anchored)
        self.assertFalse(runner._physical_disarmed())
        self.assertTrue(runner._screenshots_allowed)
        self.assertEqual(0, runner.injector.status()["queue"])
        self.assertEqual(2, len(runner.injector.session.touch.calls))
        self.assertEqual(set(), runner.injector.session.touch.active)
        runner.controller.recover_scene_lifecycle.assert_called_once_with(())
        runner.gate.reset_at.assert_called_once_with(runner.clock, later)

    def test_anchor_dropout_timeout_does_not_wait_for_a_new_frame(self):
        arm, t = self._armed_with_progress()
        self.assertIsNone(
            arm.update(_frame(t), t, recv_ns=t, scene_ok=False, rgb=self._progress_rgb(42))
        )
        self.assertTrue(arm.anchor_suspended)
        self.assertIsNone(arm.check_timeout(t + 179_000_000))
        state = arm.check_timeout(t + 180_000_000)
        self.assertEqual("scene_anchor_timeout", state.reason)
        self.assertFalse(state.armed)
        self.assertFalse(arm.handoff_granted)

    def test_stationary_palette_disarms_and_anchor_loss_is_immediate(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        arm = GameplayArm(
            mode="both",
            evidence_frames=2,
            rearm_hold_ms=0,
            scene_veto_frames=3,
        )
        now = 1_010_000_000
        arm.request_handoff("test", now)
        rgb = self._rgb()
        for index in range(3):
            self._arm(
                arm,
                now + index * 33_000_000,
                rgb,
                self._frame(now + index * 33_000_000, x=0.45 + index * 0.1),
            )
        self.assertTrue(arm.armed)
        state = None
        for index in range(4):
            state = self._arm(
                arm,
                now + 100_000_000 + index * 33_000_000,
                rgb,
                self._frame(now + 100_000_000 + index * 33_000_000, x=0.5, held=True),
            )
        self.assertIsNotNone(state)
        self.assertFalse(state.armed)
        self.assertEqual("scene_veto", state.reason)
        self.assertEqual("static", state.decline_reason)

        arm2 = GameplayArm(mode="both", evidence_frames=2, rearm_hold_ms=0)
        arm2.request_handoff("test", now)
        for index in range(3):
            self._arm(
                arm2,
                now + index * 33_000_000,
                self._rgb(moving=True, step=index + 1),
                self._frame(now + index * 33_000_000, x=0.45 + index * 0.1),
            )
        self.assertTrue(arm2.armed)
        lost = arm2.update(
            self._frame(now + 100_000_000, x=0.5, held=True),
            now + 100_000_000,
            recv_ns=now + 100_000_000,
            scene_ok=False,
            rgb=self._rgb(moving=True, step=5),
            scene_state=SimpleNamespace(pink_fraction=0.0),
        )
        self.assertFalse(lost.armed)
        self.assertEqual("scene_anchor_lost", lost.reason)
        self.assertFalse(lost.scene_ok)

    def test_stale_rgb_results_do_not_retain(self):
        from flyarcaea.realtime.gameplay import GameplayArm

        arm = GameplayArm(
            mode="both",
            evidence_frames=2,
            rearm_hold_ms=0,
            scene_veto_frames=3,
        )
        now = 1_010_000_000
        arm.request_handoff("test", now)
        for index in range(3):
            self._arm(
                arm,
                now + index * 33_000_000,
                self._rgb(moving=True, step=index + 1),
                self._frame(now + index * 33_000_000, x=0.45 + index * 0.1),
            )
        self.assertTrue(arm.armed)
        state = None
        for index in range(3):
            at = now + 100_000_000 + index * 33_000_000
            state = arm.update(
                self._frame(at, x=0.5, held=True),
                at,
                recv_ns=at - 1_000_000_000,
                scene_ok=True,
                rgb=self._rgb(moving=True, step=index + 4),
                scene_state=SimpleNamespace(pink_fraction=0.05),
            )
        self.assertIsNotNone(state)
        self.assertFalse(state.armed)
        self.assertEqual("scene_veto", state.reason)
        self.assertEqual("stale_result", state.decline_reason)


class PulseProjectionTests(unittest.TestCase):
    def test_future_pulse_wins_over_stale_direct_onset(self):
        from types import SimpleNamespace

        from flyarcaea.realtime.fusion import AudioFusion

        onsets = (
            69_461_333_333,
            69_546_666_667,
            69_632_000_000,
            69_728_000_000,
        )
        last_pts = 69_750_000_000
        target = 69_817_440_564
        frame = SimpleNamespace(
            pts_ns=last_pts,
            t_s=0.0,
            next_beat_pts_ns=None,
            bpm=None,
            beat_confidence=0.0,
            confident=False,
            onset_strength=0.0,
            new_onsets_s=(),
            onsets_s=(),
            onsets_pts_ns=onsets,
            new_onsets_pts_ns=(),
            silent=False,
            clock_reset=False,
        )
        fusion = AudioFusion()
        fusion.observe(frame, last_pts, last_pts + 1_000_000)
        result = fusion.refine(
            frame_pts_ns=69_800_000_000,
            eta_s=(target - 69_800_000_000) / 1e9,
            confidence=0.8,
            kind="note",
            now_host_ns=last_pts + 1_000_000,
        )
        self.assertTrue(result.used)
        self.assertEqual("pulse", result.source)
        self.assertLess(abs(result.fused_media_ns - target) / 1e6, 12.0)
        self.assertLess(abs(result.delta_ms), 12.0)
        # The 89 ms-old direct transient must not be accepted.
        self.assertGreater(abs((onsets[-1] - target) / 1e6), 55.0)
        hold = fusion.refine(
            frame_pts_ns=69_800_000_000,
            eta_s=(target - 69_800_000_000) / 1e9,
            confidence=0.8,
            kind="hold",
            now_host_ns=last_pts + 1_000_000,
        )
        self.assertFalse(hold.used)
        self.assertEqual("vision", hold.source)

    def test_irregular_pulse_history_and_behind_audio_do_not_project(self):
        from types import SimpleNamespace

        from flyarcaea.realtime.fusion import AudioFusion

        last_pts = 10_350_000_000
        frame = SimpleNamespace(
            pts_ns=last_pts,
            t_s=0.0,
            next_beat_pts_ns=None,
            bpm=None,
            beat_confidence=0.0,
            confident=False,
            onset_strength=0.0,
            new_onsets_s=(),
            onsets_s=(),
            onsets_pts_ns=(10_000_000_000, 10_080_000_000, 10_200_000_000, 10_310_000_000),
            new_onsets_pts_ns=(),
            silent=False,
            clock_reset=False,
        )
        fusion = AudioFusion()
        fusion.observe(frame, last_pts, last_pts + 1_000_000)
        self.assertIsNone(fusion._pulse_prediction(10_500_000_000))
        # A strike already behind the latest PCM cannot use future projection.
        self.assertIsNone(fusion._pulse_prediction(10_300_000_000))


class AudioGainTests(unittest.TestCase):
    def test_gain_copy_does_not_mutate_saved_pcm(self):
        from flyarcaea.realtime.sensors import AudioBlock, apply_audio_gain

        raw = np.full((128, 2), 1000, dtype=np.int16)
        block = AudioBlock(
            sequence=1,
            pcm=raw.mean(axis=1).astype(np.float32) / 32768.0,
            raw=raw,
            pts_ns=1_000_000_000,
            recv_ns=1_002_000_000,
            host_ns=None,
            sample_rate=48_000,
            channels=2,
        )
        gained = apply_audio_gain(block, 18.0)
        np.testing.assert_array_equal(raw, block.raw)
        self.assertGreater(int(np.max(np.abs(gained.raw))), 1000)
        self.assertLessEqual(int(np.max(np.abs(gained.raw))), 32767)

    def test_retained_quiet_onset_can_refine_vision(self):
        from types import SimpleNamespace

        from flyarcaea.realtime.fusion import AudioFusion

        fusion = AudioFusion()
        audio_pts = 6_500_000_000
        frame = SimpleNamespace(
            pts_ns=audio_pts,
            t_s=0.0,
            next_beat_pts_ns=None,
            bpm=None,
            beat_confidence=0.0,
            confident=False,
            onset_strength=0.0,       # latest block is below the old .03 gate
            new_onsets_s=(),
            onsets_s=(),
            onsets_pts_ns=(6_200_000_000,),
            new_onsets_pts_ns=(),
            silent=False,
            clock_reset=False,
        )
        fusion.observe(frame, audio_pts, audio_pts)
        result = fusion.refine(
            frame_pts_ns=5_000_000_000,
            eta_s=1.215,
            confidence=0.8,
            kind="note",
            now_host_ns=audio_pts,
        )
        self.assertTrue(result.used)
        self.assertEqual("onset", result.source)
        self.assertLess(abs(result.delta_ms), 20.0)


class CaptureFailureTests(unittest.TestCase):
    def _args(self, out):
        return SimpleNamespace(
            out=out,
            save_pcm=False,
            save_screens=False,
            screens_every=0,
            max_screens=1,
            serial="emulator-5554",
            server="server",
            adb="adb",
            decoder="auto",
            fps=60.0,
            allow_no_audio=False,
            calibration=None,
            no_audio_perception=True,
            audio_gain_db=0.0,
            duration=1.0,
            stale_ms=250.0,
            status_seconds=10.0,
            capture_orientation=None,
            force_adb_forward=False,
        )

    class Clock:
        def snapshot(self):
            return SimpleNamespace(
                offset_ns=0,
                video_offset_ns=0,
                audio_offset_ns=0,
                observations=1,
                pts_resets=0,
                last_video_pts_us=0,
                last_audio_pts_us=0,
            )

    class Session:
        def __init__(self, frame=None, chunk=None, alive=True):
            self.frame = frame
            self.chunk = chunk
            self.alive = alive
            self.closed = False
            self.info = SimpleNamespace(
                serial="emulator-5554",
                video_size=(1280, 720),
                audio_codec="raw",
                sample_rate=48000,
                channels=2,
                decoder="synthetic",
            )
            self.clock = CaptureFailureTests.Clock()
            self.touch = None
            self.grabber = self
            self._frame_seq = 0

        def latest_video(self, max_age_ms=None):
            if self.frame is not None and self._frame_seq == 0:
                self._frame_seq = 1
                return self.frame
            return None

        def publish_audio(self, chunk):
            self.chunk = chunk

        def stats(self):
            return SimpleNamespace(
                video_packets=1,
                video_frames=1,
                video_dropped=0,
                video_stale=0,
                video_decode_errors=0,
                video_resyncs=0,
                audio_packets=1,
                audio_chunks=1,
                audio_dropped=0,
                audio_errors=0,
                audio_error=None,
                video_error=None,
            )

        def close(self):
            self.closed = True

    def test_stream_death_saves_summary_and_returns_nonzero(self):
        from pathlib import Path
        import shutil

        from flyarcaea.realtime import capture
        from flyarcaea.realtime.synthetic import SyntheticScene

        scene = SyntheticScene()
        image = scene.render(1.8)
        frame = SimpleNamespace(
            sequence=1,
            width=1280,
            height=720,
            pixel_format="rgb24",
            pts_ns=5_000_000_000,
            received_ns=5_001_000_000,
            to_numpy=lambda: image,
        )
        chunk = SimpleNamespace(
            sequence=1,
            pts_us=5_000_000,
            received_ns=5_001_000,
            sample_rate=48_000,
            channels=2,
            to_numpy=lambda: np.zeros((1024, 2), dtype=np.int16),
        )
        session = self.Session(frame=frame, chunk=chunk, alive=True)
        original = capture._session
        capture._session = lambda *args, **kwargs: session
        out = Path(__file__).resolve().parent / "tmp-capture-failure"
        try:
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                code = capture.run_capture(self._args(out))
            self.assertNotEqual(0, code)
            self.assertTrue((out / "summary.json").exists())
            import json

            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(summary.get("failure"))
        finally:
            capture._session = original
            if out.exists() and "tmp-capture-failure" in str(out):
                shutil.rmtree(out, ignore_errors=True)


class NetworkGuardWorkerTests(unittest.TestCase):
    def test_single_worker_failure_and_expiry_without_device(self):
        from flyarcaea.realtime.network_guard import (
            GuardCheck,
            NetworkGuardResult,
            NetworkGuardWorker,
        )

        good = NetworkGuardResult(
            serial="emulator-5554",
            checks=(GuardCheck("airplane_mode_on", True, "1"),),
        )
        holder = {"result": good, "calls": 0}

        def checker():
            holder["calls"] += 1
            if isinstance(holder["result"], Exception):
                raise holder["result"]
            return holder["result"]

        now = 1_000_000_000
        worker = NetworkGuardWorker(
            "adb", "emulator-5554", interval_s=1.0, max_age_s=5.0, checker=checker
        )
        worker.note_external_pass(now, good.summary())
        self.assertEqual("ok", worker.poll(now + 4_000_000_000))
        self.assertEqual("expired", worker.poll(now + 9_000_000_000))
        worker.run_once()
        self.assertEqual("ok", worker.poll())
        holder["result"] = RuntimeError("network returned")
        worker.run_once()
        self.assertEqual("failure", worker.poll())
        self.assertEqual(2, holder["calls"])  # two run_once calls, no hidden ADB


class SceneAnchorTests(unittest.TestCase):
    def test_pink_stripe_detected_and_blank_vetoed(self):
        from flyarcaea.realtime.scene import SceneAnchors

        anchors = SceneAnchors()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(anchors.analyze(blank).playfield)
        frame = blank.copy()
        frame[600:620, 100:1180] = np.array([235, 70, 130], dtype=np.uint8)
        state = anchors.analyze(frame)
        self.assertTrue(state.playfield)
        self.assertGreater(state.pink_fraction, 0.004)


class NetworkGuardTests(unittest.TestCase):
    def _runner(self, routes="", connectivity="Active default network: none\n", wifi="0", mobile="0"):
        def run(adb, serial, *args):
            self.assertEqual("emulator-5554", serial)
            command = " ".join(args)
            if command == "settings get global airplane_mode_on":
                return "1"
            if command == "settings get global wifi_on":
                return wifi
            if command == "settings get global mobile_data":
                return mobile
            if command == "ip route":
                return routes
            if command == "ip -6 route":
                return ""
            if command == "dumpsys connectivity":
                return connectivity
            raise AssertionError(command)

        return run

    def test_offline_guest_passes(self):
        result = assert_guest_offline("adb", "emulator-5554", runner=self._runner())
        self.assertTrue(result.ok)

    def test_default_route_fails_closed(self):
        with self.assertRaises(NetworkGuardError):
            assert_guest_offline(
                "adb", "emulator-5554", runner=self._runner(routes="default via 10.0.2.2 dev eth0")
            )

    def test_wifi_on_fails_closed(self):
        with self.assertRaises(NetworkGuardError):
            assert_guest_offline("adb", "emulator-5554", runner=self._runner(wifi="1"))

    def test_active_network_fails_closed(self):
        with self.assertRaises(NetworkGuardError):
            assert_guest_offline(
                "adb", "emulator-5554", runner=self._runner(connectivity="Active default network: 100\n")
            )

    def test_missing_active_network_line_fails_closed(self):
        with self.assertRaises(NetworkGuardError):
            assert_guest_offline(
                "adb", "emulator-5554", runner=self._runner(connectivity="No matching line\n")
            )

    def test_read_only_command_targets_explicit_serial(self):
        from flyarcaea.realtime import network_guard

        completed = SimpleNamespace(returncode=0, stdout="1\n", stderr="")
        with mock.patch("subprocess.run", return_value=completed) as run:
            network_guard._run("adb", "emulator-5554", "settings", "get", "global", "airplane_mode_on")
        command = run.call_args.args[0]
        self.assertEqual(["adb", "-s", "emulator-5554", "shell"], command[:4])
        self.assertNotIn("ping", " ".join(command))
        self.assertNotIn("http", " ".join(command))


class GameplayArmTests(unittest.TestCase):
    def _gameplay_frame(self, y: float = 0.20, track_id: int = 1):
        note = SimpleNamespace(
            track_id=track_id,
            xy=(0.5, y),
            velocity=(0.0, 0.8),
            points=(),
        )
        return SimpleNamespace(
            targets=[_target(track_id, "note", 0.7)],
            notes=[note],
            arcs=[],
        )

    def _static_arc_frame(self):
        arc = SimpleNamespace(
            track_id=9, xy=(0.5, 0.3), velocity=(0.0, 0.0), points=((0.4, 0.3), (0.5, 0.3), (0.6, 0.3))
        )
        return SimpleNamespace(
            targets=[_target(9, "arc", 0.7)],
            notes=[],
            arcs=[arc],
        )

    def test_evidence_mode_arms_and_lost_field_disarms(self):
        arm = GameplayArm("evidence", evidence_frames=3, lost_after_ms=100, rearm_hold_ms=0)
        now = 1_000_000_000
        state = None
        for index in range(5):
            state = arm.update(
                self._gameplay_frame(0.20 + index * 0.02), now + index * 10_000_000
            )
        self.assertTrue(arm.armed)
        lost = arm.update(SimpleNamespace(targets=[], notes=[], arcs=[]), now + 200_000_000)
        self.assertIsNotNone(lost)
        self.assertFalse(lost.armed)
        self.assertFalse(arm.armed)
        self.assertEqual(1, arm.loss_count)

    def test_both_requires_handoff_and_sustained_evidence(self):
        arm = GameplayArm(
            "both", evidence_frames=3, lost_after_ms=1000, scene_veto_frames=2
        )
        now = 1_000_000_000
        for index in range(6):
            state = arm.update(
                self._gameplay_frame(0.20 + index * 0.02), now + index * 10_000_000
            )
        self.assertIsNone(state)
        self.assertFalse(arm.armed)
        arm.request_handoff(now_ns=now + 70_000_000)
        for index in range(6):
            state = arm.update(
                self._gameplay_frame(0.30 + index * 0.02), now + 80_000_000 + index * 10_000_000
            )
        self.assertTrue(arm.armed)
        self.assertEqual(1, arm.arm_count)
        # Duplicate handoff while armed is consumed but does not emit a false
        # disarm state.
        before = arm.armed
        arm.request_handoff()
        self.assertTrue(before)
        self.assertTrue(arm.armed)
        self.assertEqual(1, arm.handoff_ignored_count)
        # The live update path must also consume a duplicate token while armed
        # without returning a false ArmState.
        arm.listener._events.put_nowait("enter")
        state = arm.update(self._gameplay_frame(0.45), now + 200_000_000)
        self.assertIsNone(state)
        self.assertTrue(arm.armed)
        self.assertEqual(2, arm.handoff_ignored_count)

    def test_rearm_requires_new_token_and_fresh_play(self):
        arm = GameplayArm("both", evidence_frames=2, lost_after_ms=1000, scene_veto_frames=2, rearm_hold_ms=0)
        now = 1_000_000_000
        arm.request_handoff(now_ns=now)
        for index in range(4):
            arm.update(self._gameplay_frame(0.2 + index * 0.02), now + index * 10_000_000)
        self.assertTrue(arm.armed)
        lost = arm.update(SimpleNamespace(targets=[], notes=[], arcs=[]), now + 100_000_000)
        lost = arm.update(SimpleNamespace(targets=[], notes=[], arcs=[]), now + 110_000_000)
        self.assertFalse(arm.armed)
        self.assertIsNotNone(lost)
        # Evidence alone after loss cannot rearm.
        for index in range(4):
            arm.update(self._gameplay_frame(0.4 + index * 0.02), now + 200_000_000 + index * 10_000_000)
        self.assertFalse(arm.armed)
        arm.request_handoff(now_ns=now + 300_000_000)
        for index in range(4):
            arm.update(self._gameplay_frame(0.5 + index * 0.02), now + 310_000_000 + index * 10_000_000)
        self.assertTrue(arm.armed)

    def test_stale_result_cannot_arm(self):
        arm = GameplayArm("both", evidence_frames=1, lost_after_ms=1000)
        arm.request_handoff(now_ns=1_000_000_000)
        arm.update(
            self._gameplay_frame(0.3),
            2_000_000_000,
            recv_ns=1_000_000_000,  # one second stale
        )
        self.assertFalse(arm.armed)

    def test_static_arc_points_are_not_fresh_motion(self):
        arm = GameplayArm("both", evidence_frames=1, lost_after_ms=1000)
        arm.request_handoff(now_ns=1_000_000_000)
        for index in range(3):
            arm.update(self._static_arc_frame(), 1_000_000_000 + index * 10_000_000)
        self.assertFalse(arm.armed)

    def test_scene_veto_disarms_immediately(self):
        arm = GameplayArm("both", evidence_frames=1, lost_after_ms=1000)
        arm.request_handoff(now_ns=1_000_000_000)
        arm.update(self._gameplay_frame(0.2), 1_000_000_000)
        arm.update(self._gameplay_frame(0.22), 1_010_000_000)
        self.assertTrue(arm.armed)
        veto = arm.veto_scene(1_020_000_000, "scene_anchor_lost")
        self.assertFalse(veto.armed)
        self.assertFalse(arm.armed)
        self.assertFalse(arm.handoff_granted)

    def test_pregame_token_cannot_arm_when_scene_returns(self):
        arm = GameplayArm("both", evidence_frames=1, lost_after_ms=1000)
        arm.listener._events.put_nowait("enter")
        # Scene veto happens before token consumption, so the pregame Enter is
        # discarded rather than held until playfield evidence appears.
        state = arm.update(self._gameplay_frame(0.2), 1_000_000_000, scene_ok=False)
        self.assertFalse(state.armed)
        self.assertFalse(arm.handoff_granted)
        arm.update(self._gameplay_frame(0.3), 1_010_000_000, scene_ok=True)
        self.assertFalse(arm.armed)

    def test_stale_handoff_file_does_not_arm(self):
        from pathlib import Path

        path = Path(__file__).resolve().parent / "tmp-handoff-test"
        path.write_text("existing", encoding="utf-8")
        try:
            arm = GameplayArm("both", handoff_file=path, lost_after_ms=10_000)
            arm.update(SimpleNamespace(targets=[], notes=[], arcs=[]), 1_000_000_000)
            self.assertFalse(arm.armed)
        finally:
            path.unlink(missing_ok=True)

    def test_disarm_releases_injected_contacts(self):
        controller = GateQueueTests.Controller()
        session = GateQueueTests.Session()
        injector = TouchInjector(session, controller, enabled=True, lead_ms=0)
        injector.set_armed(True, 1_000_000_000)
        injector.active.add(2)
        session.touch.active.add(2)
        injector.set_armed(False, 1_100_000_000, "gameplay_lost")
        self.assertFalse(injector.armed)
        self.assertEqual(set(), session.touch.active)
        self.assertEqual(set(), injector.active)
        self.assertEqual(1, injector.counts.get("disarmed"))


class CliValidationTests(unittest.TestCase):
    def test_physical_inject_rejects_no_scene_anchors(self):
        import contextlib
        import io

        from flyarcaea.realtime.__main__ import _run

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                _run(["--inject", "--no-scene-anchors"])
        self.assertNotEqual(0, raised.exception.code)


class PipelineGuardTests(unittest.TestCase):
    def test_replay_vision_keeps_oldest_unapplied_receipt_through_coalescing(self):
        from collections import deque

        from flyarcaea.realtime.pipeline import RealtimeRunner

        runner = object.__new__(RealtimeRunner)
        runner._replay_pending_vision = deque([(3, 100), (4, 116), (5, 132)])
        runner._assert_flush_safe = mock.Mock()
        runner._physical_disarmed = mock.Mock(return_value=False)
        runner._record_sent = mock.Mock()
        runner.injector = mock.Mock()
        runner._order_replay_arc_downs(SimpleNamespace(sequence=4, recv_ns=116), now=125)
        runner.injector.flush.assert_called_once_with(
            125, shadow_arc_down_before_ns=100, shadow_arc_downs_only=True,
        )
        self.assertEqual([(5, 132)], list(runner._replay_pending_vision))

    def test_neural_reset_at_clears_runtime_and_fast_forwards(self):
        from flyarcaea.realtime.gate import NeuralGate

        class Runtime:
            n_channels = 8

            def __init__(self):
                self.reset_calls = 0
                self.advances = []

            def reset(self):
                self.reset_calls += 1

            def advance_to(self, time_ms):
                self.advances.append(float(time_ms))

        clock = _clock()
        runtime = Runtime()
        gate = NeuralGate(runtime, tuple(2.0 for _ in range(8)))
        gate.reset_at(clock, 1_050_000_000)
        self.assertEqual(1, runtime.reset_calls)
        self.assertEqual([48.0], runtime.advances)

    def test_physical_disarm_and_synthetic_send_time_helpers(self):
        from flyarcaea.realtime.pipeline import RealtimeRunner

        runner = object.__new__(RealtimeRunner)
        runner.injector = SimpleNamespace(armed=False)
        runner.args = SimpleNamespace(inject=True, dry_run=False)
        self.assertTrue(runner._physical_disarmed())
        runner.injector.armed = True
        runner.arm = SimpleNamespace(touch_ready=True)
        runner._captured_scene = (0, 0, SimpleNamespace(playfield=True))
        self.assertFalse(runner._physical_disarmed())
        runner.args.dry_run = True
        self.assertFalse(runner._physical_disarmed())
        self.assertEqual(42, runner._send_now(42))
        runner.args.dry_run = False
        with mock.patch("time.monotonic_ns", return_value=777):
            self.assertEqual(777, runner._send_now(42))

    def test_shutdown_fence_releases_before_any_join(self):
        from flyarcaea.realtime.pipeline import RealtimeRunner

        calls = []

        class Injector:
            enabled = True
            armed = True

            def set_armed(self, value, now, reason):
                calls.append(("set_armed", value))

            def release_all(self, reason):
                calls.append(("release_all", reason))

        class Touch:
            def release_all(self):
                calls.append(("touch_release",))

        class Session:
            touch = Touch()

        class Arm:
            def force_disarm(self, now, reason):
                calls.append(("arm_disarm", reason))

        runner = object.__new__(RealtimeRunner)
        runner._stopping = False
        runner.injector = Injector()
        runner.session = Session()
        runner.arm = Arm()
        runner._fence_and_release()
        self.assertEqual(
            ["set_armed", "release_all", "arm_disarm", "touch_release"],
            [call[0] for call in calls],
        )
        self.assertFalse(runner.injector.enabled)
        self.assertTrue(runner._stopping)

    def test_flush_guard_blocks_vision_and_graph_failures(self):
        from flyarcaea.realtime.pipeline import RealtimeRunner

        runner = object.__new__(RealtimeRunner)
        runner.worker = SimpleNamespace(errors=["vision failed"])
        with self.assertRaises(RuntimeError):
            runner._assert_flush_safe()
        runner.worker = None
        runner.gate = SimpleNamespace(errors=["runtime advance failed: cue too late"])
        with self.assertRaises(RuntimeError):
            runner._assert_flush_safe()


class JudgementHookTests(unittest.TestCase):
    def test_local_metrics_and_bias(self):
        from flyarcaea.realtime.judgement import load_judgement_hook

        hook = load_judgement_hook()
        action = SimpleNamespace(
            contact_id=1,
            track_key=("note", 1),
            kind="note",
            phase="down",
            target_media_ns=1_000_000_000,
            target_host_ns=1_002_000_000,
            send_host_ns=1_001_000_000,
            x=0.5,
            y=0.9,
            audio_used=True,
            audio_delta_ms=4.0,
            vision_media_ns=996_000_000,
            bias_ms=0.0,
        )
        hook.on_action(action)
        hook.on_injected(
            {"contact_id": 1, "phase": "down", "event_error_ms": -2.0, "shadow": False}
        )
        summary = hook.summary()
        self.assertEqual(1, summary["contacts"])
        self.assertEqual(1, summary["injected_timing_ms"]["n"])

    def test_controller_applies_provider_bias(self):
        clock = _clock()
        controller = ContactController(
            clock, channels=8, observe_lead_ms=40, bias_provider=lambda contact: 25.0
        )
        now = 1_010_000_000
        actions = controller.update(
            _frame(now, targets=[_target(1, "note", 0.5)]), AudioFusion(), now
        )
        down = [action for action in actions if action.phase == "down"][0]
        self.assertEqual(25.0, down.bias_ms)
        self.assertEqual(1_535_000_000, down.target_media_ns)


class ControllerTests(unittest.TestCase):
    def test_tap_is_scheduled_in_advance_with_own_contact(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=80)
        now = 1_010_000_000
        actions = controller.update(
            _frame(
                now,
                targets=[_target(1, "note", 0.5), _target(2, "note", 0.5, x=0.7)],
            ),
            AudioFusion(),
            now,
        )
        downs = [action for action in actions if action.phase == "down"]
        self.assertEqual(2, len(downs))
        self.assertEqual(2, len({action.contact_id for action in downs}))
        for action in downs:
            self.assertGreater(action.target_host_ns, now + 300_000_000)
        due = controller.observe_due(now + 430_000_000)
        self.assertEqual(2, len([action for action in due if action.phase == "down"]))

    def _hold_note(self, track_id, contact_xy, active=True, lane=1):
        return SimpleNamespace(
            track_id=track_id,
            kind="hold" if active else "note",
            xy=contact_xy,
            velocity=(0.0, 0.0),
            points=(),
            hits=4,
            approaching=False,
            confidence=0.8,
            color="pink",
            target_xy=contact_xy,
            eta_s=0.0,
            hold_active=active,
            hold_start_s=0.0,
            hold_duration_s=1.0 if active else None,
            contact_xy=contact_xy,
            lane=lane,
        )

    def _hold_target(self, track_id, contact_xy, active=True, eta=0.0, lane=1):
        return SimpleNamespace(
            track_id=track_id,
            kind="hold" if active else "note",
            target_xy=contact_xy,
            eta_s=eta,
            confidence=0.8,
            zone="floor",
            color="pink",
            lane=lane,
            hold_active=active,
            hold_start_s=0.0,
            hold_duration_s=1.0 if active else None,
        )

    def test_hold_tail_plan_retimes_until_one_up_is_frozen(self):
        controller = ContactController(_clock(), hold_tail_observe_lead_ms=40.0)
        fusion = AudioFusion()
        start = 1_000_000_000
        host = controller.clock.to_host_ns
        target = _target(9, "hold", 0.0, lane=1)
        [down] = controller.update(_frame(start, targets=[target]), fusion, host(start))
        self.assertEqual([down], controller.observe_due(host(start)))
        controller.confirm_down(down.contact_id, host(start))
        contact = controller.contacts[down.contact_id]
        for offset_ms, crossing_ms in ((40, 170), (60, 180), (110, 155)):
            pts = start + offset_ms * 1_000_000
            controller.update(_frame(pts, targets=[target]), fusion, host(pts),
                              hold_tail_crossings={9: start + crossing_ms * 1_000_000})
            self.assertIsNone(contact.up)
        self.assertEqual([], controller.observe_due(host(start + 159_000_000)))
        [up] = controller.observe_due(host(start + 160_000_000))
        self.assertEqual((down.contact_id, down.channel, "up", "hold_tail_forecast"),
                         (up.contact_id, up.channel, up.phase, up.reason))
        self.assertEqual(start + 200_000_000, up.target_media_ns)
        self.assertEqual(start + 110_000_000, up.hold_tail_source_pts_ns)
        ended = SimpleNamespace(track_id=9, kind="hold", reason="hold_released")
        pts = start + 170_000_000
        self.assertEqual([], controller.update(_frame(pts, vanished=[ended]), fusion, host(pts)))
        self.assertIs(contact.up, up)
        self.assertTrue(contact.active)

    def test_stale_hold_tail_plan_leaves_the_disappearance_release_armed(self):
        controller = ContactController(_clock(), hold_tail_observe_lead_ms=40.0)
        fusion = AudioFusion()
        start = 1_000_000_000
        host = controller.clock.to_host_ns
        target = _target(9, "hold", 0.0, lane=1)
        [down] = controller.update(_frame(start, targets=[target]), fusion, host(start))
        controller.observe_due(host(start))
        controller.confirm_down(down.contact_id, host(start))
        pts = start + 30_000_000
        controller.update(_frame(pts, targets=[target]), fusion, host(pts),
                          hold_tail_crossings={9: start + 180_000_000})
        self.assertEqual([], controller.observe_due(host(start + 185_000_000)))
        ended = SimpleNamespace(track_id=9, kind="hold", reason="hold_released")
        pts = start + 190_000_000
        [up] = controller.update(_frame(pts, vanished=[ended]), fusion, host(pts))
        self.assertEqual((down.contact_id, "up", "hold_released"), (up.contact_id, up.phase, up.reason))

    def test_fresh_hold_tail_correction_uses_the_earliest_gate_time(self):
        for previous_ms in (None, 60, 110):
            with self.subTest(previous_ms=previous_ms):
                controller = ContactController(_clock(), hold_tail_observe_lead_ms=40.0)
                fusion = AudioFusion()
                start = 1_000_000_000
                host = controller.clock.to_host_ns
                target = _target(9, "hold", 0.0, lane=1)
                [down] = controller.update(_frame(start, targets=[target]), fusion, host(start))
                controller.observe_due(host(start))
                controller.confirm_down(down.contact_id, host(start))
                if previous_ms is not None:
                    previous = start + previous_ms * 1_000_000
                    controller.update(_frame(previous, targets=[target]), fusion, host(previous),
                                      hold_tail_crossings={9: start + 200_000_000})
                pts = start + 130_000_000
                now = host(start + 160_000_000)
                crossing = start + 145_000_000
                controller.update(_frame(pts, targets=[target]), fusion, now, hold_tail_crossings={9: crossing})
                due = controller.observe_due(now)
                if previous_ms == 110:
                    [up] = due
                    self.assertEqual((down.contact_id, "hold_tail_forecast", start + 200_000_000),
                                     (up.contact_id, up.reason, up.target_media_ns))
                    self.assertEqual((crossing, pts), (up.vision_media_ns, up.hold_tail_source_pts_ns))
                    self.assertEqual([], controller.observe_due(now + 1))
                else:
                    self.assertEqual([], due)

    def test_note_to_hold_promotion_reuses_contact_and_one_up(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=80)
        now = 1_010_000_000
        fixed = (0.42, 0.88)
        actions = controller.update(
            _frame(
                now,
                targets=[_target(1, "note", 0.5, x=0.5, y=0.9)],
                notes=[self._hold_note(1, (0.5, 0.9), active=False)],
            ),
            AudioFusion(),
            now,
        )
        self.assertEqual(1, len(controller.contacts))
        contact = controller.contacts[1]
        tap_up = contact.up
        self.assertIsNotNone(tap_up)
        self.assertEqual(1, sum(1 for a in actions if a.contact_id == 1 and a.phase == "down"))

        # Same stable track_id is promoted to hold before the tap UP is observed.
        promoted = controller.update(
            _frame(
                now + 20_000_000,
                targets=[self._hold_target(1, fixed)],
                notes=[self._hold_note(1, fixed)],
            ),
            AudioFusion(),
            now + 20_000_000,
        )
        self.assertEqual(1, len(controller.contacts))
        self.assertTrue(contact.is_hold)
        self.assertEqual(1, contact.contact_id)
        self.assertIsNone(contact.up)
        self.assertEqual("canceled", tap_up.status)
        self.assertEqual("hold", contact.down.kind)
        self.assertEqual((0.42, 0.88), (contact.down.x, contact.down.y))
        self.assertFalse(any(a.phase == "down" for a in promoted if a.contact_id == 1))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == 1 and a.phase == "down"))

        # Simulate the gated DOWN reaching the device, then explicit visual end.
        contact.down_sent_host_ns = now + 30_000_000
        contact.state = "active"
        vanished = SimpleNamespace(
            track_id=1,
            kind="hold",
            last_xy=fixed,
            last_seen_s=1.0,
            misses=5,
            reason="hold_released",
            lane=1,
            hold_start_s=0.0,
            hold_duration_s=1.0,
        )
        end_actions = controller.update(
            _frame(now + 100_000_000, vanished=[vanished]),
            AudioFusion(),
            now + 100_000_000,
        )
        ups = [a for a in end_actions if a.contact_id == 1 and a.phase == "up"]
        self.assertEqual(1, len(ups))
        self.assertEqual("hold_released", ups[0].reason)
        self.assertEqual(fixed, (ups[0].x, ups[0].y))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == 1 and a.phase == "up"))

    def test_hold_promotion_updates_frozen_down_kind_without_timing(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        now = 1_010_000_000
        controller.update(
            _frame(now, targets=[_target(2, "note", 0.5, x=0.5, y=0.9)]),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        down = contact.down
        down.observed = True
        down.status = "frozen"
        target_media = down.target_media_ns
        target_host = down.target_host_ns
        xy = (down.x, down.y)
        fixed = (0.42, 0.88)
        controller.update(
            _frame(
                now + 20_000_000,
                targets=[self._hold_target(2, fixed)],
                notes=[self._hold_note(2, fixed)],
            ),
            AudioFusion(),
            now + 20_000_000,
        )
        self.assertEqual("hold", down.kind)
        self.assertEqual(target_media, down.target_media_ns)
        self.assertEqual(target_host, down.target_host_ns)
        self.assertEqual(xy, (down.x, down.y))
        self.assertTrue(contact.is_hold)
        self.assertIsNone(contact.up)

    def test_hold_concurrent_tap_and_arc_keeps_moves(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40, move_interval_ms=1)
        pts = 1_000_000_000
        fixed = (0.44, 0.88)
        actions = controller.update(
            _frame(
                pts,
                targets=[
                    self._hold_target(10, fixed),
                    _target(11, "note", 0.5, x=0.7),
                    _target(12, "arc", 0.3),
                ],
                notes=[self._hold_note(10, fixed), self._hold_note(11, (0.7, 0.9), active=False)],
                arcs=[_track(12, "arc")],
            ),
            AudioFusion(),
            pts,
        )
        self.assertEqual(3, len(controller.contacts))
        hold = controller.contacts[1]
        tap = controller.contacts[2]
        arc = controller.contacts[3]
        self.assertTrue(hold.is_hold)
        self.assertIsNone(hold.up)
        self.assertIsNotNone(tap.up)
        self.assertIsNotNone(arc.down)
        arc.down.observed = True
        arc.down.status = "frozen"
        arc.down_sent_host_ns = pts

        moves = controller.update(
            _frame(
                pts + 10_000_000,
                targets=[_target(12, "arc", 0.25)],
                notes=[self._hold_note(10, fixed)],
                arcs=[_track(12, "arc")],
            ),
            AudioFusion(),
            pts + 10_000_000,
        )
        self.assertEqual(3, len(controller.contacts))
        self.assertTrue(any(a.phase == "move" and a.contact_id == arc.contact_id for a in moves))
        self.assertIsNone(hold.up)

        hold.down_sent_host_ns = pts
        hold.state = "active"
        vanished = SimpleNamespace(
            track_id=10,
            kind="hold",
            last_xy=fixed,
            last_seen_s=1.0,
            misses=5,
            reason="hold_released",
            lane=1,
            hold_start_s=0.0,
            hold_duration_s=1.0,
        )
        end = controller.update(
            _frame(pts + 100_000_000, vanished=[vanished]),
            AudioFusion(),
            pts + 100_000_000,
        )
        self.assertTrue(any(a.phase == "up" and a.contact_id == hold.contact_id for a in end))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == hold.contact_id and a.phase == "down"))

    def test_genuine_tap_keeps_short_up(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=80, tap_hold_ms=32.0)
        now = 1_010_000_000
        actions = controller.update(
            _frame(now, targets=[_target(20, "note", 0.5)]),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        self.assertFalse(contact.is_hold)
        self.assertIsNotNone(contact.up)
        self.assertAlmostEqual(
            (contact.up.target_media_ns - contact.down.target_media_ns) / 1e6,
            32.0,
            places=3,
        )

    def test_late_down_clamp_keeps_tap_up_after_effective_down(self):
        clock = _clock()
        controller = ContactController(
            clock, channels=8, observe_lead_ms=80, schedule_lead_ms=20, tap_hold_ms=40.0
        )
        now = 1_200_000_000
        # The visual prediction is ~98 ms in the host past; _new_action shifts
        # the effective DOWN forward to now + lead.  The UP must follow that
        # effective DOWN, not the pre-clamp fused time.
        actions = controller.update(
            _frame(1_100_000_000, targets=[_target(40, "note", 0.0)]),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        down = contact.down
        up = contact.up
        self.assertIsNotNone(down)
        self.assertIsNotNone(up)
        self.assertEqual("late_detection", down.reason)
        self.assertGreater(down.target_media_ns, down.vision_media_ns)
        self.assertAlmostEqual(
            (up.target_media_ns - down.target_media_ns) / 1e6, 40.0, places=3
        )
        self.assertGreater(up.target_media_ns, down.target_media_ns)
        self.assertGreater(up.target_host_ns, down.target_host_ns)
        self.assertEqual(1, sum(1 for a in actions if a.contact_id == 1 and a.phase == "down"))
        self.assertEqual(1, sum(1 for a in actions if a.contact_id == 1 and a.phase == "up"))

        due = controller.observe_due(now - 10_000_000)
        phases = [(a.phase, a.target_media_ns) for a in due if a.contact_id == 1]
        self.assertEqual(["down", "up"], [phase for phase, _ in phases])
        self.assertLess(phases[0][1], phases[1][1])

    def test_tap_correction_retimes_pending_up_from_down(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=80, tap_hold_ms=40.0)
        now = 1_010_000_000
        controller.update(
            _frame(now, targets=[_target(41, "note", 0.6)]),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        old_up = contact.up.target_media_ns
        controller.update(
            _frame(now + 50_000_000, targets=[_target(41, "note", 0.8)]),
            AudioFusion(),
            now + 50_000_000,
        )
        self.assertAlmostEqual(
            (contact.up.target_media_ns - contact.down.target_media_ns) / 1e6,
            40.0,
            places=3,
        )
        self.assertGreater(contact.up.target_media_ns, old_up)
        self.assertGreater(contact.up.target_media_ns, contact.down.target_media_ns)

    def test_hold_positive_eta_retimes_before_freeze_and_releases_once(self):
        clock = _clock()
        controller = ContactController(
            clock,
            channels=8,
            observe_lead_ms=40,
            bias_provider=lambda contact: 12.0,
        )
        now = 1_010_000_000
        fixed = (0.46, 0.88)
        controller.update(
            _frame(
                now,
                targets=[self._hold_target(50, fixed, eta=0.60)],
                notes=[self._hold_note(50, fixed)],
            ),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        self.assertTrue(contact.is_hold)
        old_down = contact.down.target_media_ns
        self.assertIsNone(contact.up)
        # Positive approaching ETA corrects the pending DOWN in place, including
        # the provider bias and the exact floor contact.
        controller.update(
            _frame(
                now + 50_000_000,
                targets=[self._hold_target(50, fixed, eta=0.40)],
                notes=[self._hold_note(50, fixed)],
            ),
            AudioFusion(),
            now + 50_000_000,
        )
        self.assertLess(contact.down.target_media_ns, old_down)
        self.assertEqual(1_472_000_000, contact.down.target_media_ns)
        self.assertEqual((fixed[0], fixed[1]), (contact.down.x, contact.down.y))
        self.assertEqual(1, len(controller.contacts))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == 1 and a.phase == "down"))
        self.assertIsNone(contact.up)

        # A detail-only hold update has no fresh active Target/ETA and must not
        # retime or manufacture a release.
        stable_target = contact.down.target_media_ns
        controller.update(
            _frame(now + 70_000_000, notes=[self._hold_note(50, fixed)]),
            AudioFusion(),
            now + 70_000_000,
        )
        self.assertEqual(stable_target, contact.down.target_media_ns)
        self.assertIsNone(contact.up)

        # After freeze/observation the DOWN is immutable.
        contact.down.observed = True
        contact.down.status = "frozen"
        frozen_target = contact.down.target_media_ns
        controller.update(
            _frame(
                now + 100_000_000,
                targets=[self._hold_target(50, fixed, eta=0.20)],
                notes=[self._hold_note(50, fixed)],
            ),
            AudioFusion(),
            now + 100_000_000,
        )
        self.assertEqual(frozen_target, contact.down.target_media_ns)
        self.assertIsNone(contact.up)

        contact.down_sent_host_ns = now + 110_000_000
        contact.state = "active"
        vanished = SimpleNamespace(
            track_id=50,
            kind="hold",
            last_xy=fixed,
            last_seen_s=1.0,
            misses=5,
            reason="hold_released",
            lane=1,
            hold_start_s=0.0,
            hold_duration_s=1.0,
        )
        actions = controller.update(
            _frame(now + 200_000_000, vanished=[vanished]),
            AudioFusion(),
            now + 200_000_000,
        )
        ups = [a for a in actions if a.contact_id == 1 and a.phase == "up"]
        self.assertEqual(1, len(ups))
        self.assertEqual(fixed, (ups[0].x, ups[0].y))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == 1 and a.phase == "up"))
        controller.confirm_up(1, now + 210_000_000)
        self.assertIn(contact.channel, controller._free_channels)

    def test_hold_after_release_drop_is_terminal_once(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        now = 1_010_000_000
        fixed = (0.53, 0.88)
        controller.update(
            _frame(now, targets=[_target(60, "note", 0.5, x=0.53, y=0.9)]),
            AudioFusion(),
            now,
        )
        contact = controller.contacts[1]
        # Simulate the tap UP already emitted; a stable same-ID hold promotion
        # is terminal and must not fabricate a re-down or repeat drops.
        contact.up_sent_host_ns = now + 50_000_000
        contact.state = "closed"
        for index in range(20):
            controller.update(
                _frame(
                    now + 60_000_000 + index * 10_000_000,
                    targets=[self._hold_target(60, fixed)],
                    notes=[self._hold_note(60, fixed)],
                ),
                AudioFusion(),
                now + 60_000_000 + index * 10_000_000,
            )
        self.assertEqual(1, len(controller.contacts))
        self.assertEqual(1, controller.counts.get("drop_hold_after_release", 0))
        self.assertFalse(any(c.is_hold for c in controller.contacts.values()))
        self.assertEqual(1, sum(1 for a in controller.actions if a.contact_id == 1 and a.phase == "down"))

    def test_active_hold_blocks_same_lane_ghost_tap_only(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        now = 1_010_000_000
        fixed = (0.4, 0.88)
        controller.update(
            _frame(
                now,
                targets=[self._hold_target(70, fixed, lane=1)],
                notes=[self._hold_note(70, fixed, lane=1)],
            ),
            AudioFusion(),
            now,
        )
        hold = controller.contacts[1]
        controller.confirm_down(hold.contact_id, now + 10_000_000)
        self.assertTrue(hold.active and hold.is_hold)

        actions = controller.update(
            _frame(
                now + 20_000_000,
                targets=[
                    _target(71, "note", 0.2, lane=1),
                    _target(72, "note", 0.2, x=0.7, lane=2),
                ],
            ),
            AudioFusion(),
            now + 20_000_000,
        )
        ghost_track = controller.tracks[("note", 71)]
        self.assertIsNone(ghost_track.contact)
        self.assertFalse(any(a.contact_id == hold.contact_id for a in actions if a.phase == "down"))
        other = controller.tracks[("note", 72)].contact
        self.assertIsNotNone(other)
        self.assertEqual(2, other.lane)
        self.assertEqual(1, controller.counts.get("overlap_floor_tap_blocked"))

        # Repeated body detections do not repeat the block count or create a
        # contact, and the hold's genuine UP releases the lane.
        controller.update(
            _frame(now + 30_000_000, targets=[_target(71, "note", 0.15, lane=1)]),
            AudioFusion(),
            now + 30_000_000,
        )
        self.assertEqual(1, controller.counts.get("overlap_floor_tap_blocked"))
        self.assertIsNone(ghost_track.contact)
        controller.confirm_up(hold.contact_id, now + 40_000_000)
        self.assertFalse(hold.active)
        controller.update(
            _frame(now + 50_000_000, targets=[_target(71, "note", 0.2, lane=1)]),
            AudioFusion(),
            now + 50_000_000,
        )
        self.assertIsNotNone(ghost_track.contact)
        self.assertIsNotNone(ghost_track.contact.down)

    def test_confirm_hold_cancels_earlier_queued_same_lane_tap(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        now = 1_010_000_000
        controller.update(
            _frame(now, targets=[_target(80, "note", 0.5, lane=1)]),
            AudioFusion(),
            now,
        )
        tap = controller.contacts[1]
        down_action = tap.down
        fixed = (0.4, 0.88)
        controller.update(
            _frame(
                now + 10_000_000,
                targets=[self._hold_target(81, fixed, lane=1)],
                notes=[self._hold_note(81, fixed, lane=1)],
            ),
            AudioFusion(),
            now + 10_000_000,
        )
        hold = controller.contacts[2]
        controller.confirm_down(hold.contact_id, now + 20_000_000)
        self.assertTrue(tap.released)
        self.assertEqual("canceled", down_action.status)
        self.assertIsNone(controller.tracks[("note", 80)].contact)
        self.assertEqual(1, controller.counts.get("overlap_tap_canceled"))
        controller.confirm_up(hold.contact_id, now + 30_000_000)
        controller.update(
            _frame(now + 40_000_000, targets=[_target(80, "note", 0.3, lane=1)]),
            AudioFusion(),
            now + 40_000_000,
        )
        self.assertIsNotNone(controller.tracks[("note", 80)].contact)
        self.assertIsNotNone(controller.tracks[("note", 80)].contact.down)

    def test_hold_vanish_releases_channel_same_track_id(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        pts = 1_000_000_000
        fixed = (0.35, 0.88)
        controller.update(
            _frame(
                pts,
                targets=[self._hold_target(30, fixed)],
                notes=[self._hold_note(30, fixed)],
            ),
            AudioFusion(),
            pts,
        )
        contact = controller.contacts[1]
        self.assertTrue(contact.is_hold)
        self.assertNotIn(contact.channel, controller._free_channels)
        contact.down_sent_host_ns = pts
        contact.state = "active"
        vanished = SimpleNamespace(
            track_id=30,
            kind="hold",
            last_xy=fixed,
            last_seen_s=1.0,
            misses=5,
            reason="hold_released",
            lane=1,
            hold_start_s=0.0,
            hold_duration_s=1.0,
        )
        actions = controller.update(
            _frame(pts + 50_000_000, vanished=[vanished]),
            AudioFusion(),
            pts + 50_000_000,
        )
        ups = [a for a in actions if a.contact_id == contact.contact_id and a.phase == "up"]
        self.assertEqual(1, len(ups))
        self.assertEqual(fixed, (ups[0].x, ups[0].y))
        controller.confirm_up(contact.contact_id, pts + 60_000_000)
        self.assertIn(contact.channel, controller._free_channels)

    def test_hold_vanish_before_down_cancels_and_frees_channel(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40)
        pts = 1_000_000_000
        fixed = (0.35, 0.88)
        controller.update(
            _frame(
                pts,
                targets=[self._hold_target(31, fixed)],
                notes=[self._hold_note(31, fixed)],
            ),
            AudioFusion(),
            pts,
        )
        contact = controller.contacts[1]
        action = contact.down
        vanished = SimpleNamespace(
            track_id=31,
            kind="hold",
            last_xy=fixed,
            last_seen_s=1.0,
            misses=5,
            reason="hold_released",
            lane=1,
            hold_start_s=0.0,
            hold_duration_s=1.0,
        )
        actions = controller.update(
            _frame(pts + 10_000_000, vanished=[vanished]),
            AudioFusion(),
            pts + 10_000_000,
        )
        self.assertFalse(any(a.phase == "up" for a in actions))
        self.assertEqual("canceled", action.status)
        self.assertIn(contact.channel, controller._free_channels)

    def test_arc_complete_releases_after_observed_down(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40, arc_release_after_s=0.15)
        pts = 1_000_000_000
        actions = controller.update(
            _frame(pts, targets=[_target(4, "arc", 0.4)], arcs=[_track(4, "arc")]),
            AudioFusion(),
            pts,
        )
        self.assertTrue(any(action.phase == "down" for action in actions))
        contact = controller.contacts[1]
        contact.down.observed = True
        contact.down.status = "frozen"
        contact.down_sent_host_ns = pts
        up = None
        for index in range(6):
            frame_pts = pts + int((index + 1) * 33_000_000)
            up = controller.update(
                _frame(
                    frame_pts,
                    targets=[_target(4, "arc", -0.3)],
                    arcs=[_track(4, "arc", approaching=False)],
                ),
                AudioFusion(),
                frame_pts,
            )
            if any(action.phase == "up" for action in up):
                up = [action for action in up if action.phase == "up"][0]
                break
        self.assertIsNotNone(up)
        self.assertEqual("arc_complete", up.reason)

    def test_arc_follow_schedules_moves(self):
        clock = _clock()
        controller = ContactController(clock, channels=8, observe_lead_ms=40, move_interval_ms=1)
        pts = 1_000_000_000
        controller.update(
            _frame(pts, targets=[_target(6, "arc", 0.3)], arcs=[_track(6, "arc")]),
            AudioFusion(),
            pts,
        )
        contact = controller.contacts[1]
        contact.down.observed = True
        contact.down.status = "frozen"
        contact.down_sent_host_ns = pts
        moves = []
        for index in range(3):
            frame_pts = pts + (index + 1) * 5_000_000
            moves.extend(
                action
                for action in controller.update(
                    _frame(
                        frame_pts,
                        targets=[_target(6, "arc", 0.25)],
                        arcs=[_track(6, "arc")],
                    ),
                    AudioFusion(),
                    frame_pts,
                )
                if action.phase == "move"
            )
        self.assertGreaterEqual(len(moves), 2)
        self.assertTrue(all(action.contact_id == contact.contact_id for action in moves))

    def test_arc_rejects_color_change_while_same_color_keeps_pointer(self):
        controller = ContactController(_clock(), move_interval_ms=1)
        fusion = AudioFusion()
        pts = 1_000_000_000
        red = _target(6, "arc", 0.05, x=0.25)
        red.color = "red"
        [down] = controller.update(_frame(pts, targets=[red]), fusion, pts)
        controller.observe_due(pts)
        controller.confirm_down(down.contact_id, pts)

        green = _target(6, "arc", 0.05, x=0.75)
        green.color = "green"
        detail = _track(6, "arc")
        detail.color = "green"
        for targets, arcs in (([green], []), ([], [detail])):
            pts += 40_000_000
            updates = controller.update(_frame(pts, targets=targets, arcs=arcs), fusion, pts)
            self.assertEqual([], updates)

        pts += 40_000_000
        red.target_xy = (0.3, 0.4)
        green.track_id = 7
        updates = controller.update(_frame(pts, targets=[red, green]), fusion, pts)
        by_phase = {action.phase: action for action in updates}
        self.assertEqual(down.contact_id, by_phase["move"].contact_id)
        self.assertEqual("red", by_phase["move"].arc_color)
        self.assertEqual("green", by_phase["down"].arc_color)
        self.assertNotEqual(down.contact_id, by_phase["down"].contact_id)
        self.assertEqual(2, controller.counts["drop_arc_color_conflict"])

    def test_expired_arc_down_cannot_revive_after_replacement(self):
        controller = ContactController(_clock(), contact_expire_ms=150)
        fusion = AudioFusion()
        pts = 1_000_000_000
        arc = _target(6, "arc", 0.4)
        [first] = controller.update(_frame(pts, targets=[arc]), fusion, pts)
        waiting = pts + 200_000_000
        controller.update(_frame(waiting, targets=[arc]), fusion, waiting)
        self.assertEqual(1, len(controller.contacts))
        controller.observe_due(first.target_host_ns)
        expired = first.target_host_ns + 150_000_000
        arc.eta_s = 0.05
        [replacement] = controller.update(_frame(expired, targets=[arc]), fusion, expired)
        self.assertNotEqual(first.contact_id, replacement.contact_id)
        self.assertEqual("canceled", first.status)
        controller.note_gate_event(first.contact_id, "down", expired, first)
        self.assertEqual("canceled", first.status)

    def test_arc_down_stops_following_a_distant_retimed_estimate(self):
        controller = ContactController(_clock())
        fusion = AudioFusion()
        pts = 1_000_000_000
        arc = _target(6, "arc", 0.4)
        [first] = controller.update(_frame(pts, targets=[arc]), fusion, pts)
        pts += 40_000_000
        arc.eta_s = 4.0
        self.assertEqual([], controller.update(_frame(pts, targets=[arc]), fusion, pts))
        self.assertEqual("canceled", first.status)
        self.assertIsNone(controller.tracks[("arc", 6)].contact)

        pts += 40_000_000
        arc.eta_s = 0.07
        [replacement] = controller.update(_frame(pts, targets=[arc]), fusion, pts)
        self.assertNotEqual(first.contact_id, replacement.contact_id)

    def test_active_arc_waits_on_visual_gap_without_stale_moves(self):
        controller = ContactController(_clock(), move_interval_ms=1, lost_grace_ms=320)
        fusion = AudioFusion()
        pts = 1_000_000_000
        arc = _target(6, "arc", .02)
        detail = _track(6, "arc")
        [down] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
        controller.observe_due(pts)
        controller.confirm_down(down.contact_id, pts)
        next_pts = pts + 40_000_000
        [move] = controller.update(_frame(next_pts, targets=[arc], arcs=[detail]), fusion, next_pts)
        next_pts += 20_000_000
        [later_move] = controller.update(_frame(next_pts, targets=[arc], arcs=[detail]), fusion, next_pts)
        detail.misses = 1
        next_pts = pts + 90_000_000
        self.assertEqual([], controller.update(_frame(next_pts, targets=[arc], arcs=[detail]), fusion, next_pts))
        self.assertEqual("canceled", move.status)
        self.assertEqual("canceled", later_move.status)
        vanished = SimpleNamespace(track_id=6, kind="arc", reason="missed")
        next_pts = pts + 180_000_000
        self.assertEqual([], controller.update(_frame(next_pts, vanished=[vanished]), fusion, next_pts))

        next_pts = pts + 260_000_000
        detail.misses = 0
        [follow] = controller.update(_frame(next_pts, targets=[arc], arcs=[detail]), fusion, next_pts)
        self.assertEqual((down.contact_id, "move"), (follow.contact_id, follow.phase))
        next_pts += 321_000_000
        [up] = controller.update(_frame(next_pts), fusion, next_pts)
        self.assertEqual((down.contact_id, "up", "lost_arc"), (up.contact_id, up.phase, up.reason))

    def test_unverified_arc_recovery_has_a_deadline_despite_fresh_candidates(self):
        controller = ContactController(_clock(), move_interval_ms=1, lost_grace_ms=320)
        fusion = AudioFusion()
        start = 1_000_000_000
        arc = _target(6, "arc", .02)
        detail = _track(6, "arc")
        [down] = controller.update(_frame(start, targets=[arc], arcs=[detail]), fusion, start)
        controller.observe_due(start)
        controller.confirm_down(down.contact_id, start)
        contact = controller.contacts[down.contact_id]

        for elapsed_ms in range(80, 320, 40):
            pts = start + elapsed_ms * 1_000_000
            [move] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
            self.assertEqual((down.contact_id, "move"), (move.contact_id, move.phase))
            self.assertEqual(start, contact.arc_recovery_since_ns)

        pts = start + 320_000_000
        [release] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
        self.assertEqual((down.contact_id, "up", "arc_recovery_timeout"),
                         (release.contact_id, release.phase, release.reason))
        self.assertEqual("canceled", move.status)

    def test_unseen_arc_cancels_unemitted_start_and_late_reappearance_expires(self):
        controller = ContactController(_clock(), move_interval_ms=1, lost_grace_ms=320)
        fusion = AudioFusion()
        pts = 1_000_000_000
        arc = _target(6, "arc", .02)
        detail = _track(6, "arc")
        [unemitted] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
        controller.observe_due(pts)
        detail.misses = 1
        pts += 40_000_000
        self.assertEqual([], controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts))
        self.assertEqual("canceled", unemitted.status)

        detail.misses = 0
        pts += 40_000_000
        [down] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
        self.assertNotEqual(unemitted.contact_id, down.contact_id)
        controller.observe_due(pts)
        controller.confirm_down(down.contact_id, pts)
        pts += 321_000_000
        [up] = controller.update(_frame(pts, targets=[arc], arcs=[detail]), fusion, pts)
        self.assertEqual((down.contact_id, "up", "lost_arc"), (up.contact_id, up.phase, up.reason))


if __name__ == "__main__":
    unittest.main()
