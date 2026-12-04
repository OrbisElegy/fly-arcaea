from types import SimpleNamespace
import unittest

from flyarcaea.realtime.blank_taps import BlankTapEvidence
from flyarcaea.realtime.clock import MediaClock


class BlankTapEvidenceTests(unittest.TestCase):
    tap_pts = 2_000_000_000
    offset = 100_000_000

    def setUp(self):
        self.evidence = BlankTapEvidence((0.1, 0.3, 0.5, 0.7, 0.9))
        self.clock = MediaClock()
        self.clock.observe(self.tap_pts, self.tap_pts + self.offset, "video")
        self.clock.observe(self.tap_pts, self.tap_pts + self.offset, "audio")
        self.tap = dict(
            contact_id=5, phase="down", target_kind="note", x=.2, y=.85,
            sent_host_ns=self.tap_pts + self.offset,
        )

    def frame(self, time_ms, *, lanes=(0, 1, 2, 3), notes=(), targets=(), vanished=()):
        return SimpleNamespace(
            pts_ns=self.tap_pts + int(time_ms * 1e6),
            clear_floor_lanes=lanes, notes=notes, targets=targets, vanished=vanished,
            judgement_line=((.1, .85), (.9, .85)),
        )

    def before(self):
        for ms in (-220, -170, -120, -70, -20):
            self.assertEqual([], self.evidence.observe(self.frame(ms)))

    def after(self, *, variant=None):
        confirmed = []
        for ms in (30, 80, 130, 180, 230):
            confirmed.extend(self.evidence.observe(variant if ms == 130 and variant else self.frame(ms)))
        return confirmed

    def test_confirms_once_after_two_sided_visible_gameplay(self):
        self.before()
        self.evidence.consider(self.tap, self.clock)
        self.evidence.consider(self.tap, self.clock)
        [result] = self.after()
        self.assertEqual((5, self.tap_pts, 0), (result.contact_id, result.pts_ns, result.lane))
        self.assertEqual([], self.evidence.observe(self.frame(280)))

    def test_near_timing_non_tap_and_shadow_are_exempt(self):
        self.before()
        for override in (
            {"shadow": True}, {"phase": "up"}, {"target_kind": "arc"}, {"target_kind": "hold"},
            {"vision_media_ns": self.tap_pts + 245_000_000},
            {"vision_media_ns": self.tap_pts - 245_000_000},
            {"x": .299}, {"y": .40},
        ):
            with self.subTest(override=override):
                self.evidence.consider(self.tap | override, self.clock)
        self.assertEqual([], self.after())

    def test_possible_note_hold_loss_and_uncertain_visibility_abort(self):
        for kwargs in (
            {"notes": (SimpleNamespace(kind="note", lane=0, eta_s=.05),)},
            {"notes": (SimpleNamespace(kind="hold", lane=0, hold_active=True, eta_s=.50),)},
            {"targets": (SimpleNamespace(kind="note", lane=0, eta_s=None),)},
            {"vanished": (SimpleNamespace(kind="note", lane=0),)},
            {"lanes": (1, 2, 3)}, {"lanes": None},
        ):
            with self.subTest(kwargs=kwargs):
                self.evidence.clear()
                self.before()
                self.evidence.consider(self.tap, self.clock)
                self.assertEqual([], self.after(variant=self.frame(130, **kwargs)))

    def test_missing_samples_or_scene_clear_do_not_renew_confirmation(self):
        self.before()
        self.evidence.consider(self.tap, self.clock)
        for ms in (30, 80, 80, 230):
            self.assertEqual([], self.evidence.observe(self.frame(ms)))
        self.evidence.clear()
        self.before()
        self.evidence.consider(self.tap, self.clock)
        self.evidence.clear()
        self.assertEqual([], self.after())
