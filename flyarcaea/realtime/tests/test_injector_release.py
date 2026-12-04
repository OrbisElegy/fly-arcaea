import io
import json
import struct
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flyarcaea.live.transport import ScrcpySession, SessionClosed, TouchController
from flyarcaea.realtime.clock import MediaClock
from flyarcaea.realtime.control import ContactController, ScheduledAction, TrackState
from flyarcaea.realtime.gate import GatedEvent, NeuralGate, TouchInjector


class _Socket:
    packet = struct.Struct("!BBQiiHHHII")

    def __init__(self):
        self.calls = []
        self.fail_next = False

    def sendall(self, payload):
        if self.fail_next:
            self.fail_next = False
            raise OSError("failed to send pointer UP")
        self.calls.extend((phase, pointer, x, y) for _, phase, pointer, x, y, *_ in self.packet.iter_unpack(payload))


class MissedReleaseTests(unittest.TestCase):
    def setUp(self):
        self.now = time.monotonic_ns()
        self.controller = ContactController(MediaClock(), channels=2)
        self.socket = _Socket()
        self.touch = TouchController(self.socket, (101, 101))
        self.injector = TouchInjector(
            SimpleNamespace(touch=self.touch), self.controller, enabled=True, lead_ms=0
        )
        self.injector.set_armed(True, self.now)
        self.overdue = self._new_contact(41)
        self.sibling = self._new_contact(42)
        self.injector.enqueue(
            [self._event(self.overdue, "down"), self._event(self.sibling, "down")], self.now
        )
        self.injector.flush(self.now)
        self.injector.enqueue([self._event(self.overdue, "move", point=(0.7, 0.8))], self.now)
        self.injector.flush(self.now)
        self.later = self.now + 300_000_000
        self.overdue.up = self._action(self.overdue, "up", self.now)
        self.overdue.pending_move = self._action(self.overdue, "move", self.later)
        self.sibling.pending_move = self._action(self.sibling, "move", self.later)
        self.injector.enqueue(
            [
                self._event(self.overdue, "move", self.later, self.overdue.pending_move),
                self._event(self.sibling, "move", self.later, self.sibling.pending_move),
            ],
            self.now,
        )

    def _new_contact(self, track_id):
        track = TrackState(("arc", track_id), track_id, "arc", self.now, self.now, 0)
        return self.controller._allocate_contact(track, self.now)

    def test_bulk_up_write_failure_fails_run_with_local_state_cleared(self):
        from flyarcaea.realtime.__main__ import parse_run_args
        from flyarcaea.realtime.pipeline import RealtimeRunner

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            checkpoint = folder / "timing.json"
            args = parse_run_args(["--out", str(folder), "--timing-state-out", str(checkpoint)])
            runner = RealtimeRunner(args)
            runner.controller = self.controller
            runner.injector = self.injector
            runner.session = self.injector.session
            runner.session.close = self.touch.close
            runner.session.stats = lambda: None
            runner.floor_timing_policy = True
            runner.judgement.configure_floor_timing(None, frozen=False)
            self.socket.fail_next = True
            with patch.object(runner, "setup"), patch.object(runner, "_loop", return_value=0):
                self.assertEqual(runner.run(), 1)

            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["injector"]["active_contacts"], [])
            self.assertEqual(self.touch.active_count, 0)
            self.assertIn("UP batch for 2 pointer(s)", summary["release_write_error"])
            self.assertEqual(summary["exit_code"], 1)
            self.assertEqual(summary["injector"]["counts"]["release_write_failures"], 1)
            self.assertEqual(summary["injector"]["counts"]["released"], 0)
            self.assertTrue(self.touch.closed)
            self.assertFalse(checkpoint.exists())

    def test_resolution_change_preserves_release_failure(self):
        self.socket.fail_next = True
        with self.assertRaisesRegex(SessionClosed, "UP batch"):
            self.touch.set_screen_size(1000, 720)
        self.assertEqual(self.touch.active_count, 0)
        self.assertEqual(self.touch.release_all(), 0)
        session = ScrcpySession("test-offline", Path("unused-server"))
        session.touch = self.touch
        session.close()
        self.assertIsNone(session.touch)
        self.assertEqual(session.release_write_error, self.touch.release_write_error)
        self.assertIn("UP batch", self.touch.release_write_error)

    def _action(self, contact, phase, host_ns):
        action = ScheduledAction(
            action_id=len(self.controller.actions) + 1,
            contact_id=contact.contact_id,
            channel=contact.channel,
            phase=phase,
            x=0.1,
            y=0.2,
            kind="arc",
            target_media_ns=0,
            target_host_ns=host_ns,
            send_host_ns=host_ns,
            created_host_ns=self.now,
            status="frozen",
            observed=True,
        )
        self.controller.actions.append(action)
        return action

    def _event(self, contact, phase, host_ns=None, action=None, point=(0.1, 0.2)):
        return GatedEvent(
            contact_id=contact.contact_id,
            phase=phase,
            x=point[0],
            y=point[1],
            event_sim_ms=0,
            event_host_ns=self.now if host_ns is None else host_ns,
            action=action,
            queued_host_ns=self.now,
        )

    def test_overdue_up_uses_last_point_and_preserves_other_pointer(self):
        overdue_id = self.overdue.contact_id
        sibling_id = self.sibling.contact_id
        old_move = self.overdue.pending_move
        self.assertTrue(self.injector.enforce_release_deadline(self.later, self.controller))

        self.assertEqual((1, overdue_id, 70, 80), self.socket.calls[-1])
        self.assertEqual({sibling_id}, self.injector.active)
        self.assertEqual({sibling_id}, set(self.touch.active))
        self.assertEqual("closed", self.overdue.state)
        self.assertEqual("active", self.sibling.state)
        self.assertEqual([self.overdue.channel], self.controller._free_channels)
        self.assertEqual("canceled", self.overdue.up.status)
        self.assertEqual("canceled", old_move.status)
        self.assertIsNone(self.overdue.pending_move)
        self.assertEqual("pointer", self.injector.safety_events[-1]["release_mode"])
        self.assertEqual(1, self.injector.counts["safety_release_contacts"])
        self.assertEqual(3, self.injector.counts["injected"])

        self.injector.enqueue(
            [self._event(self.overdue, "down", self.later), self._event(self.overdue, "up", self.later)],
            self.later,
        )
        self.injector.flush(self.later)
        self.assertEqual((2, sibling_id, 10, 20), self.socket.calls[-1])
        self.assertEqual(2, self.injector.counts["safety_released_event"])

        self.injector.set_armed(False, self.later, "video_loss")
        self.assertEqual((1, sibling_id, 10, 20), self.socket.calls[-1])
        self.assertFalse(self.touch.active)

    def test_shadow_deadline_closes_only_the_overdue_pointer_on_replay_clock(self):
        self.controller = ContactController(MediaClock(), channels=2)
        # An observe-only replay can have a real session attached for receiving
        # frames. A virtual release must never write to that session.
        injector = TouchInjector(SimpleNamespace(touch=self.touch), self.controller, enabled=False, lead_ms=0)
        overdue = self._new_contact(51)
        sibling = self._new_contact(52)
        before = list(self.socket.calls)
        injector.enqueue([self._event(overdue, "down", point=(.35, .8)),
                          self._event(sibling, "down")], self.now)
        injector.flush(self.now)
        overdue.up = self._action(overdue, "up", self.now)
        late = self.now + 160_000_001
        self.assertFalse(injector.enforce_release_deadline(late - 1, self.controller))
        self.assertTrue(injector.enforce_release_deadline(late, self.controller))
        record, = injector.safety_events
        self.assertEqual(("shadow_pointer", True, late, .35, .8),
                         (record["release_mode"], record["shadow"], record["sent_host_ns"],
                          record["x"], record["y"]))
        self.assertEqual({sibling.contact_id}, injector.active)
        self.assertEqual("closed", overdue.state)
        self.assertFalse(injector.enforce_release_deadline(late + 1, self.controller))
        injector.enqueue([self._event(overdue, "up", late+1)], late+1)
        self.assertEqual([], injector.flush(late+1))
        self.assertEqual(before, self.socket.calls)
        self.assertEqual(2, len(injector.sent))

    def test_failed_pointer_up_preserves_full_release_fallback(self):
        self.socket.fail_next = True
        self.assertTrue(self.injector.enforce_release_deadline(self.later, self.controller))

        self.assertEqual({self.overdue.contact_id, self.sibling.contact_id}, {c[1] for c in self.socket.calls[-2:]})
        self.assertTrue(all(c[0] == 1 for c in self.socket.calls[-2:]))
        self.assertFalse(self.touch.active)
        self.assertFalse(self.injector.active)
        self.assertTrue(self.overdue.released and self.sibling.released)
        self.assertFalse(self.injector._queue)
        self.assertEqual("release_all", self.injector.safety_events[-1]["release_mode"])
        self.assertEqual(2, self.injector.counts["safety_release_contacts"])

    def test_scene_recovery_preserves_selected_pointer_and_clears_old_queue(self):
        kept = self.sibling.contact_id
        released = self.overdue.contact_id
        before = self.injector.last_physical_point(kept)
        recovery = self.injector.recover_scene_contacts({kept, 999})

        self.assertEqual((kept,), recovery.kept_ids)
        self.assertEqual((released,), recovery.released_ids)
        self.assertEqual(1, recovery.released_count)
        self.assertFalse(recovery.fallback)
        self.assertEqual((1, released, 70, 80), self.socket.calls[-1])
        self.assertEqual({kept}, set(self.touch.active))
        self.assertEqual({kept}, self.injector.active)
        self.assertEqual(before, self.injector.last_physical_point(kept))
        self.assertIsNone(self.injector.last_physical_point(released))
        self.assertTrue(self.injector.armed)
        self.assertEqual("active", self.overdue.state)  # caller reconciles controller ownership
        self.assertEqual(2, self.injector.counts["scene_recovery_discarded"])
        self.injector.flush(self.later)
        self.assertEqual(4, len(self.socket.calls))

        next_move = self._event(self.sibling, "move", self.later, point=(0.15, 0.21))
        self.injector.enqueue([next_move], self.later)
        self.injector.flush(self.later)
        self.assertEqual((2, kept, 15, 21), self.socket.calls[-1])

    def test_scene_recovery_release_failure_falls_back_to_all_pointers(self):
        self.socket.fail_next = True
        recovery = self.injector.recover_scene_contacts({self.sibling.contact_id})

        self.assertTrue(recovery.fallback)
        self.assertEqual((), recovery.kept_ids)
        self.assertEqual((self.overdue.contact_id, self.sibling.contact_id), recovery.released_ids)
        self.assertEqual(2, recovery.released_count)
        self.assertFalse(self.touch.active)
        self.assertFalse(self.injector.active)
        self.assertIsNone(self.injector.last_physical_point(self.sibling.contact_id))
        self.assertEqual(0, self.injector.status()["queue"])

    def test_scene_recovery_unsupported_pointer_api_still_calls_bulk_release(self):
        self.injector.session.touch = SimpleNamespace(release_all=self.touch.release_all)
        recovery = self.injector.recover_scene_contacts({self.sibling.contact_id})

        self.assertTrue(recovery.fallback)
        self.assertEqual((), recovery.kept_ids)
        self.assertEqual((self.overdue.contact_id, self.sibling.contact_id), recovery.released_ids)
        self.assertEqual(2, recovery.released_count)
        self.assertFalse(self.touch.active)

    def test_scene_recovery_counts_partial_release_before_bulk_fallback(self):
        release_one = self.touch.up

        def fail_second(pointer):
            if pointer == self.sibling.contact_id:
                raise OSError("second UP failed")
            release_one(pointer)

        with patch.object(self.touch, "up", side_effect=fail_second):
            recovery = self.injector.recover_scene_contacts(set())

        self.assertTrue(recovery.fallback)
        self.assertEqual((self.overdue.contact_id, self.sibling.contact_id), recovery.released_ids)
        self.assertEqual(2, recovery.released_count)
        self.assertEqual([
            (1, self.overdue.contact_id, 70, 80),
            (1, self.sibling.contact_id, 10, 20),
        ], self.socket.calls[-2:])

    def test_gate_only_forwards_contacts_with_a_matching_action(self):
        clock = self.controller.clock
        clock.observe(0, self.now, "video")
        gate = NeuralGate(SimpleNamespace(n_channels=2, clock_ms=0), (2.0, 2.0), channels=2)
        unmatched = SimpleNamespace(contact_id=999, phase="down", t_ms=10.0, x=0.3, y=0.4)
        matched = SimpleNamespace(
            contact_id=self.overdue.contact_id, phase="up", t_ms=11.0, x=0.1, y=0.2
        )
        gate.gate = SimpleNamespace(advance_to=lambda _: [unmatched, matched], missed={})

        emitted = gate.advance(clock, self.now, self.controller, ahead_ms=15.0)

        self.assertEqual([self.overdue.up], [event.action for event in emitted])
        self.assertEqual(1, gate.counts["unmatched_down"])

    def test_arc_jump_preserves_last_sent_point_and_other_touch_kinds(self):
        jump_time = self.now + 45_000_000
        jump = self._action(self.overdue, "move", jump_time)
        hold_move = self._action(self.sibling, "move", jump_time)
        hold_move.kind = "hold"
        self.injector.enqueue(
            [
                self._event(self.overdue, "move", jump_time, jump, (0.35, 0.8)),
                self._event(self.sibling, "move", jump_time, hold_move, (0.8, 0.8)),
            ],
            jump_time,
        )
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=jump_time):
            self.injector.flush(jump_time)

        self.assertEqual("dropped_arc_jump", jump.status)
        self.assertEqual(1, self.controller.counts["drop_arc_jump"])
        self.assertEqual((70, 80), self.touch.active[self.overdue.contact_id])
        self.assertEqual((80, 80), self.touch.active[self.sibling.contact_id])

        continue_time = jump_time + 20_000_000
        follow = self._action(self.overdue, "move", continue_time)
        self.injector.enqueue(
            [self._event(self.overdue, "move", continue_time, follow, (0.75, 0.8))],
            continue_time,
        )
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=continue_time):
            self.injector.flush(continue_time)

        self.assertEqual("injected", follow.status)
        self.assertEqual((75, 80), self.touch.active[self.overdue.contact_id])

        up_time = continue_time + 20_000_000
        arc_up = self._action(self.overdue, "up", up_time)
        self.injector.enqueue(
            [self._event(self.overdue, "up", up_time, arc_up, (0.35, 0.8))], up_time
        )
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=up_time):
            self.injector.flush(up_time)

        self.assertEqual((1, self.overdue.contact_id, 75, 80), self.socket.calls[-1])
        self.assertEqual((0.75, 0.8), (self.injector.sent[-1]["x"], self.injector.sent[-1]["y"]))

    def test_arc_recovery_rejects_repeated_distant_moves_until_a_local_move_sends(self):
        self.overdue.arc_recovery_since_ns = self.now
        for elapsed_ms in (130, 200):
            now = self.now + elapsed_ms * 1_000_000
            jump = self._action(self.overdue, "move", now)
            self.injector.enqueue([self._event(self.overdue, "move", now, jump, (0.35, 0.8))], now)
            with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=now):
                self.assertEqual([], self.injector.flush(now))
            self.assertEqual("dropped_arc_jump", jump.status)
            self.assertEqual(self.now, self.overdue.arc_recovery_since_ns)
            self.assertEqual((70, 80), self.touch.active[self.overdue.contact_id])

        now = self.now + 240_000_000
        move = self._action(self.overdue, "move", now)
        self.injector.enqueue([self._event(self.overdue, "move", now, move, (0.75, 0.8))], now)
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=now):
            [sent] = self.injector.flush(now)

        self.assertTrue(sent["arc_recovery_resumed"])
        self.assertEqual(2, self.injector.counts["arc_recovery_jump_blocked"])
        self.assertIsNone(self.overdue.arc_recovery_since_ns)
        self.assertEqual((75, 80), self.touch.active[self.overdue.contact_id])
        self.assertIn(self.sibling.contact_id, self.touch.active)

    def test_shadow_arc_recovery_blocks_a_jump_and_reports_lift_at_the_held_point(self):
        shadow = TouchInjector(None, self.controller, enabled=False, lead_ms=0)
        down = self._action(self.overdue, "down", self.now)
        shadow.enqueue([self._event(self.overdue, "down", self.now, down, (0.7, 0.8))], self.now)
        shadow.flush(self.now)

        early = self.now + 20_000_000
        ordinary_jump = self._action(self.overdue, "move", early)
        shadow.enqueue([self._event(self.overdue, "move", early, ordinary_jump, (0.35, 0.8))], early)
        self.assertEqual([], shadow.flush(early))
        self.assertEqual("dropped_arc_jump", ordinary_jump.status)
        self.overdue.arc_recovery_since_ns = self.now

        now = self.now + 150_000_000
        move = self._action(self.overdue, "move", now)
        shadow.enqueue([self._event(self.overdue, "move", now, move, (0.35, 0.8))], now)
        self.assertEqual([], shadow.flush(now))
        self.assertEqual("dropped_arc_jump", move.status)

        now += 170_000_000
        late_move = self._action(self.overdue, "move", now)
        shadow.enqueue([self._event(self.overdue, "move", now, late_move, (0.75, 0.8))], now)
        self.assertEqual([], shadow.flush(now))
        self.assertEqual("dropped_arc_recovery_timeout", late_move.status)
        self.assertEqual(self.now, self.overdue.arc_recovery_since_ns)

        now += 20_000_000
        up = self._action(self.overdue, "up", now)
        shadow.enqueue([self._event(self.overdue, "up", now, up, (0.35, 0.8))], now)
        [lift] = shadow.flush(now)
        self.assertTrue(lift["shadow"])
        self.assertEqual((0.7, 0.8), (lift["x"], lift["y"]))
        self.assertNotIn(self.overdue.contact_id, shadow.active)


class TapDwellTests(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.late_flush = self.now + 140_000_000
        self.clock = MediaClock()
        self.clock.observe(0, self.now, "video")
        self.controller = ContactController(self.clock, channels=2)
        self.socket = _Socket()
        self.touch = TouchController(self.socket, (101, 101))
        self.injector = TouchInjector(
            SimpleNamespace(touch=self.touch), self.controller, enabled=True, lead_ms=20
        )
        self.injector.set_armed(True, self.now)

    def _enqueue_tap(self, track_id, offset_ns=0, readout_ready_ns=None):
        track = TrackState(("note", track_id), track_id, "note", self.now, self.now, 0)
        contact = self.controller._allocate_contact(track, self.now)
        down_pts = 80_000_000 + offset_ns
        up_pts = down_pts + int(self.controller.tap_hold_ms * 1e6)
        contact.down = self.controller._new_action(
            contact, "down", (0.2, 0.85), down_pts, self.now, True, reason="eta"
        )
        contact.up = self.controller._new_action(
            contact, "up", (0.2, 0.85), up_pts, self.now, True, reason="tap_hold"
        )
        self.injector.enqueue(
            [
                GatedEvent(
                    contact.contact_id, action.phase, action.x, action.y,
                    action.target_media_ns / 1e6, action.target_host_ns, action, self.late_flush,
                    advance_finished_host_ns=readout_ready_ns,
                )
                for action in (contact.down, contact.up)
            ],
            self.late_flush,
        )
        return contact

    def _flush_at(self, host_ns):
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=host_ns):
            self.injector.flush(host_ns)

    def test_readout_dispatch_sends_confirmed_chord_before_target_and_keeps_dwell(self):
        self.injector.dispatch_on_readout = True
        ready = self.now + 3_000_000
        self.late_flush = ready
        first = self._enqueue_tap(1, readout_ready_ns=ready)
        second = self._enqueue_tap(2, readout_ready_ns=ready)
        self.assertFalse(self.injector.due(ready - 1))
        self.assertTrue(self.injector.due(ready))
        self._flush_at(ready + 100_000)
        self.assertEqual({first.contact_id, second.contact_id}, self.injector.active)
        for record in self.injector.sent:
            self.assertEqual("down", record["phase"])
            self.assertEqual(0.1, record["readout_to_send_ms"])
            self.assertEqual(0, record["planned_wait_ms"])
            self.assertLess(record["sent_host_ns"], record["target_host_ns"])
        self._flush_at(ready + 16_766_667)
        self.assertFalse(self.touch.active)
        self.assertEqual(["down", "down", "up", "up"], [r["phase"] for r in self.injector.sent])

    def test_scheduled_readout_keeps_deadline(self):
        ready = self.now + 3_000_000
        self.late_flush = ready
        contact = self._enqueue_tap(1, readout_ready_ns=ready)
        self._flush_at(ready)
        self.assertFalse(self.socket.calls)
        due = contact.down.send_host_ns
        self._flush_at(due)
        self.assertEqual((due - ready) / 1e6, self.injector.sent[0]["planned_wait_ms"])

    def test_late_co_batched_taps_wait_from_each_physical_down(self):
        first = self._enqueue_tap(1)
        second = self._enqueue_tap(2, offset_ns=3_000_000)
        second_down_sent = self.late_flush + 2_000_000
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", side_effect=(
            self.late_flush, self.late_flush, second_down_sent, second_down_sent,
        )):
            self.injector.flush(self.late_flush)

        first_up = self.late_flush + 16_666_667
        second_up = second_down_sent + 16_666_667
        self.assertLess(second.up.target_host_ns, self.late_flush)
        self.assertEqual({first.contact_id, second.contact_id}, set(self.touch.active))
        self.assertEqual(2, self.injector.counts["tap_up_deferred_min_dwell"])
        self._flush_at(first_up - 1)
        self.assertEqual(2, len(self.socket.calls))
        self._flush_at(first_up)
        self.assertEqual({second.contact_id}, set(self.touch.active))
        self._flush_at(second_up)
        self.assertFalse(self.touch.active)

        releases = [event for event in self.injector.sent if event["phase"] == "up"]
        self.assertEqual([first.contact_id, second.contact_id], [event["contact_id"] for event in releases])
        for contact, event, sent_ns in zip((first, second), releases, (first_up, second_up)):
            self.assertEqual(sent_ns, event["sent_host_ns"])
            self.assertEqual(16.667, event["physical_dwell_ms"])
            self.assertEqual(contact.up.send_host_ns, event["send_deadline_host_ns"])
            self.assertEqual(round((sent_ns - contact.up.send_host_ns) / 1e6, 3), event["scheduled_error_ms"])

    def test_configured_short_tap_uses_the_shorter_dwell(self):
        self.controller.tap_hold_ms = 8.0
        contact = self._enqueue_tap(1)
        self._flush_at(self.late_flush)
        self._flush_at(self.late_flush + 7_999_999)
        self.assertEqual({contact.contact_id}, set(self.touch.active))
        self._flush_at(self.late_flush + 8_000_000)
        self.assertEqual(8.0, self.injector.sent[-1]["physical_dwell_ms"])
        self.assertFalse(self.touch.active)

    def test_flush_preserves_new_records_after_history_limit(self):
        self.injector.sent = [{"phase": "older"}] * 5000
        self._enqueue_tap(1)
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=self.late_flush):
            [record] = self.injector.flush(self.late_flush)
        self.assertEqual("down", record["phase"])
        self.assertEqual(5000, len(self.injector.sent))
        self.assertIs(record, self.injector.sent[-1])

    def test_disarm_releases_a_deferred_tap_immediately(self):
        contact = self._enqueue_tap(1)
        self._flush_at(self.late_flush)
        self.assertEqual(1, len(self.socket.calls))
        self.injector.set_armed(False, self.late_flush + 1, "video_loss")

        self.assertEqual((1, contact.contact_id, 20, 85), self.socket.calls[-1])
        self.assertFalse(self.touch.active)
        self.assertEqual(1, len(self.injector.sent))
        self.assertEqual(0, self.injector.status()["queue"])

    def test_safety_deadline_bypasses_deferred_tap_dwell(self):
        contact = self._enqueue_tap(1)
        self._flush_at(self.late_flush)
        release_at = self.late_flush + 1
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=release_at):
            released = self.injector.enforce_release_deadline(
                release_at, self.controller, grace_ms=0
            )

        self.assertTrue(released)
        self.assertEqual((1, contact.contact_id, 20, 85), self.socket.calls[-1])
        self.assertFalse(self.touch.active)
        self.assertEqual(1, len(self.injector.sent))
        self.assertEqual(0, self.injector.status()["queue"])
        self.assertEqual("pointer", self.injector.safety_events[-1]["release_mode"])
