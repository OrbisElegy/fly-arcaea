from types import SimpleNamespace
import unittest

from flyarcaea.realtime.arc_releases import ArcReleaseEvidence
from flyarcaea.realtime.clock import MediaClock
from flyarcaea.realtime.judgement import load_judgement_hook


class ArcReleaseEvidenceTests(unittest.TestCase):
    point = (.31, .4)
    color = "arc_cyan"
    track_id = 7
    lift_pts = 2_000_000_000
    offset = 100_000_000

    def setUp(self):
        self.evidence = ArcReleaseEvidence()
        self.clock = MediaClock()
        self.clock.observe(self.lift_pts, self.lift_pts + self.offset, "video")
        record = dict(
            contact_id=5, action_id=2, phase="up", target_kind="arc", track_key=("arc", self.track_id),
            sent_host_ns=self.lift_pts + self.offset, x=self.point[0], y=self.point[1], arc_color=self.color,
        )
        self.record = record

    def frame(self, time_ms, *, track_id=track_id, color=color, point=point, eta=0.0, misses=0):
        arc = SimpleNamespace(
            track_id=track_id, color=color, touch_path=((.2, .2), point), hits=5, misses=misses,
        )
        target = SimpleNamespace(track_id=track_id, color=color, kind="arc", target_xy=point, eta_s=eta)
        pts = self.lift_pts + int(time_ms * 1e6)
        return SimpleNamespace(pts_ns=pts, arcs=(arc,), targets=(target,))

    def before(self):
        self.evidence.observe(self.frame(-70))
        self.evidence.observe(self.frame(-20))
        self.assertEqual("awaiting_continuation", self.evidence.consider(self.record, self.clock))

    def test_actual_lift_during_same_arc_is_one_separate_reward(self):
        self.before()
        self.evidence.consider(self.record, self.clock)
        self.assertEqual([], self.evidence.observe(self.frame(40)))
        self.assertEqual([], self.evidence.observe(self.frame(90)))
        [release] = self.evidence.observe(self.frame(150))
        self.assertEqual([], self.evidence.observe(self.frame(200)))
        self.assertEqual((5, 7, self.color), (release.contact_id, release.track_id, release.color))

        hook = load_judgement_hook()
        hook.on_injected(self.record)
        self.assertTrue(hook.mark_early_arc_release(release.contact_id, release.sent_host_ns))
        self.assertFalse(hook.mark_early_arc_release(release.contact_id, release.sent_host_ns))
        result = hook.summary()["external"]["reward"]
        self.assertEqual(1, result["early_arc_release_count"])
        self.assertEqual(-0.2, result["early_arc_release_penalty_sum"])
        self.assertEqual(0, result["timing_updates"])

    def test_tail_different_identity_and_uncertain_or_far_followup_are_exempt(self):
        for override in ({"track_id": 8}, {"color": "arc_magenta"}, {"eta": None},
                         {"eta": .5}, {"misses": 1}, {"point": (.8, .4)}):
            with self.subTest(override=override):
                self.evidence.clear()
                self.before()
                self.assertEqual([], self.evidence.observe(self.frame(40, **override)))
                self.assertEqual([], self.evidence.observe(self.frame(90)))
                self.assertEqual([], self.evidence.observe(self.frame(150)))

    def test_scene_fence_or_frame_gap_discards_partial_confirmation(self):
        self.before()
        self.assertEqual([], self.evidence.observe(self.frame(125)))
        self.assertEqual([], self.evidence.observe(self.frame(180)))
        self.evidence.clear()
        self.before()
        self.evidence.clear()
        for ms in (40, 90, 150):
            self.assertEqual([], self.evidence.observe(self.frame(ms)))

    def test_shadow_or_global_release_never_make_a_candidate(self):
        self.evidence.observe(self.frame(-70))
        self.evidence.observe(self.frame(-20))
        self.evidence.consider(self.record | {"shadow": True}, self.clock)
        self.evidence.consider(self.record | {"release_mode": "release_all"}, self.clock)
        for ms in (40, 90, 150):
            self.assertEqual([], self.evidence.observe(self.frame(ms)))

    def test_fresh_frame_without_the_playable_arc_reports_the_lift_evidence_gap(self):
        self.evidence.observe(self.frame(-70))
        self.evidence.observe(self.frame(-20, misses=1))
        self.assertEqual("track_not_playable_before_lift", self.evidence.consider(self.record, self.clock))
        for ms in (40, 90, 150):
            self.assertEqual([], self.evidence.observe(self.frame(ms)))
