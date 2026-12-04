from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from flyarcaea.realtime.clock import MediaClock
from flyarcaea.realtime.control import ContactController
from flyarcaea.realtime.fusion import AudioFusion
from flyarcaea.realtime.gate import GatedEvent, TouchInjector


class ArcTapTests(unittest.TestCase):
    pts = 1_000_000_000
    host = 4_000_000_000
    track_id = 7
    low_point = (.37, .81)

    def setUp(self):
        clock = MediaClock()
        clock.observe(self.pts, self.host, "video")
        self.controller = ContactController(clock, bias_provider=lambda contact: 25.0)
        self.fusion = AudioFusion()

    def target(self, kind, xy=None, **fields):
        values = dict(kind=kind, track_id=self.track_id, eta_s=.02,
                      target_xy=xy or self.low_point, confidence=.96, approaching=True)
        return SimpleNamespace(**(values | fields))

    def update(self, dt_ms, targets=(), **fields):
        delta_ns = dt_ms * 1_000_000
        frame = SimpleNamespace(pts_ns=self.pts + delta_ns, targets=targets, **fields)
        return self.controller.update(frame, self.fusion, self.host + delta_ns)

    def test_single_tap_stays_independent_of_overlapping_floor_hold_and_arc(self):
        hold = self.target("hold", lane=2)
        arc = self.target("arc", (.38, .75), color="arc_cyan")
        starts = self.update(0, (hold, arc))
        self.assertEqual({("hold", "down"), ("arc", "down")},
                         {(action.kind, action.phase) for action in starts})
        self.controller.observe_due(self.host)
        for action in starts:
            self.controller.confirm_down(action.contact_id, self.host)

        adjacent_floor_tap = self.target("note", lane=2, track_id=8)
        arc.target_xy = (.39, .83)
        sky = self.target("arctap", lane=2, hold_active=True, eta_s=.060)
        detail = self.target("arctap", lane=2, hold_active=True, misses=0)
        result = self.update(16, (hold, arc, adjacent_floor_tap, sky), notes=(detail,))
        down, up = [action for action in result if action.kind == "arctap"]
        self.assertEqual(["down", "up"], [down.phase, up.phase])
        self.assertEqual(("arctap", self.track_id), down.track_key)
        self.assertEqual(self.low_point, (down.x, down.y))
        self.assertEqual(self.low_point, (up.x, up.y))
        self.assertEqual(self.pts + 76_000_000, down.target_media_ns)
        self.assertEqual(32_000_000, up.target_media_ns - down.target_media_ns)
        self.assertEqual("tap_hold", up.reason)
        contact = self.controller.contacts[down.contact_id]
        self.assertFalse(contact.is_hold)
        self.assertIsNone(contact.lane)
        self.assertEqual(3, len(self.controller.contacts))
        self.assertTrue(any(a.kind == "arc" and a.phase == "move" for a in result))
        self.assertEqual(1, self.controller.counts["overlap_floor_tap_blocked"])

        # Additional vision frames may refine the same pair before freeze but
        # cannot allocate another DOWN/UP or move the tap after it starts.
        self.update(30, (sky,), notes=(detail,))
        self.controller.observe_due(self.host + 60_000_000)
        self.controller.confirm_down(contact.contact_id, self.host + 90_000_000)
        self.update(92, (sky,), notes=(detail,))
        self.controller.confirm_up(contact.contact_id, self.host + 122_000_000)
        self.update(130, (sky,), notes=(detail,))
        self.assertEqual([down, up], [a for a in self.controller.actions if a.kind == "arctap"])

    def test_transport_preserves_tap_point_and_minimum_dwell(self):
        fake_touch = Mock()
        injector = TouchInjector(SimpleNamespace(touch=fake_touch), self.controller, enabled=True, lead_ms=0)
        injector.set_armed(True, self.host)
        point = (.61, .21)
        down, up = self.update(0, (self.target("arctap", point),))
        immediately = self.host + 100_000_000
        # The release spike can arrive in the same stalled batch as DOWN. A
        # mismatched UP coordinate must not drag the single-tap pointer.
        injector.enqueue([
            GatedEvent(down.contact_id, "down", *point, 0, immediately, down, immediately),
            GatedEvent(up.contact_id, "up", .8, .5, 0, immediately, up, immediately),
        ], immediately)
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=immediately):
            [record] = injector.flush(immediately)
        self.assertEqual("down", record["phase"])
        self.assertEqual("arctap", record["target_kind"])
        fake_touch.down.assert_called_once_with(down.contact_id, *point, normalized=True)
        fake_touch.up.assert_not_called()
        self.assertEqual([], injector.flush(immediately + 16_000_000))

        finished = immediately + 17_000_000
        with patch("flyarcaea.realtime.gate.time.monotonic_ns", return_value=finished):
            [record] = injector.flush(finished)
        self.assertEqual("up", record["phase"])
        self.assertEqual(17.0, record["physical_dwell_ms"])
        fake_touch.up.assert_called_once_with(down.contact_id, *point, normalized=True)
        fake_touch.move.assert_not_called()
        self.assertEqual([], injector.flush(finished))
        self.assertEqual(set(), injector.active)

    def test_invalid_or_stale_coordinates_cannot_create_a_tap(self):
        targets = (
            self.target("arctap", (.5, 1.01)),
            self.target("arctap", (float("nan"), .5)),
            self.target("arctap", eta_s=float("inf")),
        )
        self.assertEqual([], self.update(0, targets))
        self.assertEqual([], self.update(16, (self.target("arctap"),),
                                         notes=(self.target("arctap", misses=1),)))
        self.assertEqual({}, self.controller.contacts)

    def test_disappearance_cancels_unstarted_tap_but_preserves_active_release(self):
        first, first_up = self.update(0, (self.target("arctap"),))
        upcoming = self.target("arctap", track_id=8)
        second, second_up = self.update(1, (upcoming,))
        self.controller.observe_due(self.host + 3_000_000)
        self.controller.confirm_down(second.contact_id, self.host + 4_000_000)
        self.update(5, vanished=(self.target("arctap"), upcoming))
        self.assertEqual("canceled", first.status)
        self.assertEqual("canceled", first_up.status)
        self.assertEqual("frozen", second_up.status)
        self.assertTrue(self.controller.contacts[second.contact_id].active)

    def test_scene_recovery_cannot_repeat_a_tap_already_sent(self):
        target = self.target("arctap")
        down, _ = self.update(0, (target,))
        self.controller.confirm_down(down.contact_id, self.host + 3_000_000)
        self.controller.recover_scene_lifecycle(())
        self.assertEqual([], self.update(5, (target,)))

        self.controller.reset_lifecycle()
        self.assertEqual(["down", "up"], [action.phase for action in self.update(6, (target,))])

    def test_later_experimental_freeze_only_applies_to_arctap_pair(self):
        self.controller = ContactController(self.controller.clock, observe_lead_ms=90,
                                            arctap_observe_lead_ms=42)
        floor = self.target("note", eta_s=.110)
        arc = self.target("arc", eta_s=.110, color="arc_cyan")
        sky = self.target("arctap", eta_s=.110)
        actions = self.update(0, (floor, arc, sky))
        down, up = [action for action in actions if action.kind == "arctap"]
        first_due = self.controller.observe_due(self.host + 20_000_000)
        self.assertEqual([("note", "down"), ("arc", "down")],
                         [(action.kind, action.phase) for action in first_due])

        revised_point = (.53, .73)
        self.update(30, (self.target("arctap", revised_point, eta_s=.095),))
        self.assertEqual(self.pts + 125_000_000, down.target_media_ns)
        self.assertEqual(down.target_media_ns + 32_000_000, up.target_media_ns)
        self.assertEqual(revised_point, (down.x, down.y))
        self.assertEqual(revised_point, (up.x, up.y))
        self.assertEqual([], self.arctaps_due_at(82))
        self.assertEqual([down], self.arctaps_due_at(83))

        self.update(96, (self.target("arctap", (.9, .3), eta_s=.011),))
        self.assertEqual(self.pts + 125_000_000, down.target_media_ns)
        self.assertEqual(revised_point, (down.x, down.y))
        self.assertEqual([], self.arctaps_due_at(114))
        self.assertEqual([up], self.arctaps_due_at(115))
        self.assertEqual([], self.arctaps_due_at(116))

    def arctaps_due_at(self, dt_ms):
        return [action for action in self.controller.observe_due(self.host + dt_ms * 1_000_000)
                if action.kind == "arctap"]

    def test_retreating_experimental_prediction_cannot_postpone_one_pair_forever(self):
        self.controller = ContactController(self.controller.clock, arctap_observe_lead_ms=42,
                                            contact_expire_ms=200)
        down, up = self.update(0, (self.target("arctap", eta_s=.100),))
        self.update(60, (self.target("arctap", eta_s=.140),))
        self.assertEqual(self.pts + 200_000_000, down.target_media_ns)

        self.update(100, (self.target("arctap", eta_s=.200),))
        self.update(140, (self.target("arctap", eta_s=.230),))
        self.assertEqual(self.pts + 200_000_000, down.target_media_ns)
        # The controller may observe both phases together after a long poll.
        # They still enter the gate in media order with the same tap duration.
        self.assertEqual([down, up], self.arctaps_due_at(196))
        self.assertEqual(32_000_000, up.target_media_ns - down.target_media_ns)
        self.assertEqual([down, up], self.controller.actions)

    def test_invalid_experimental_observation_leads_are_rejected(self):
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.subTest(lead_ms=invalid), self.assertRaises(ValueError):
                ContactController(self.controller.clock, arctap_observe_lead_ms=invalid)
