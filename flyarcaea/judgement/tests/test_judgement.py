"""Independent tests for detection, PTS grouping, and reward/timing bias.

Run from the repository root:

    python -m unittest flyarcaea.judgement.tests.test_judgement -v

The real-image/video tests are skipped when the collected reference files are
absent; they never touch ADB, the emulator, the APK, or the network.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flyarcaea.judgement import (  # noqa: E402
    Direction,
    FrameDetection,
    Grade,
    LabelCandidate,
    Position,
    RewardModel,
    RewardConfig,
    RealtimeJudgementHook,
    DetectorConfig,
    TrackerConfig,
    JudgementDetector,
    JudgementTracker,
    TimingCue,
    decode_image,
    detect_video,
)
from flyarcaea.judgement.types import JudgementEvent  # noqa: E402

REVIEW = ROOT / "output" / "emulator" / "review"
REFERENCE_VIDEO = ROOT / "output" / "emulator" / "first-live-reference.mkv"
LABELS = REVIEW / "judgement-labels.json"


def _event(
    event_id: int,
    grade: Grade,
    *,
    lane: int | None = 1,
    direction: Direction | None = None,
    confidence: float = 0.95,
    direction_confidence: float = 0.9,
    position: Position = Position.FLOOR,
    revision: int = 0,
    start_ns: int = 1_000_000_000,
) -> JudgementEvent:
    return JudgementEvent(
        event_id=event_id,
        grade=grade,
        position=position,
        confidence=confidence,
        start_pts_ns=start_ns,
        last_seen_pts_ns=start_ns + 16_000_000,
        frame_count=2,
        lane=lane,
        direction=direction,
        direction_confidence=direction_confidence,
        revision=revision,
    )


def _tap(model: RewardModel, *, contact_id: int, lane: int, sent_ns: int) -> None:
    model.note_tap(
        contact_id=contact_id,
        sent_host_ns=sent_ns,
        x_norm={1: 232, 2: 504, 3: 776, 4: 1048}[lane] / 1280.0,
    )


def _inject(
    model: RewardModel,
    *,
    contact_id: int,
    lane: int,
    sent_ns: int,
    target_kind: str | None = None,
    legacy_kind: str | None = None,
) -> None:
    """A physical on_injected record using the realtime action provenance."""

    record = {
        "contact_id": contact_id,
        "phase": "down",
        "shadow": False,
        "sent_host_ns": sent_ns,
        "x": {1: 232, 2: 504, 3: 776, 4: 1048}[lane] / 1280.0,
        "y": 0.9,
        "target_kind": target_kind,
    }
    if legacy_kind is not None:
        record["kind"] = legacy_kind
    model.note_injected(record)


def _blank_record(sent_ns: int, **overrides) -> dict:
    return {
        "phase": "down",
        "contact_id": 10,
        "sent_host_ns": sent_ns,
        "shadow": False,
        "action_id": 12,
        "track_key": ("note", 42),
        "target_kind": "note",
        "x": 232 / 1280,
        "y": 0.9,
        "blank_tap_candidate": True,
        **overrides,
    }


def _arc_release_record(sent_ns: int, **overrides) -> dict:
    return {
        "phase": "up",
        "contact_id": 10,
        "sent_host_ns": sent_ns,
        "shadow": False,
        "action_id": 12,
        "track_key": ("arc", 42),
        "target_kind": "arc",
        "arc_color": "arc_magenta",
        **overrides,
    }


class DetectorAbstentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = JudgementDetector()

    def test_blank_and_noise_abstain(self) -> None:
        frames = [
            np.zeros((720, 1280, 3), dtype=np.uint8),
            np.full((720, 1280, 3), 128, dtype=np.uint8),
            np.full((720, 1280, 3), (255, 0, 255), dtype=np.uint8),
            np.full((720, 1280, 3), (255, 255, 0), dtype=np.uint8),
            np.random.default_rng(7).integers(0, 256, (720, 1280, 3), dtype=np.uint8),
        ]
        for index, frame in enumerate(frames):
            result = self.detector.detect(frame, index * 16_000_000)
            self.assertFalse(result.labels, f"frame {index} produced {result.labels}")

    def test_uncertain_frame_produces_no_tracker_event(self) -> None:
        tracker = JudgementTracker()
        noise = np.random.default_rng(11).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        for index in range(3):
            tracker.update(self.detector.detect(noise, index * 16_000_000))
        self.assertEqual([], tracker.finish())


class DedupTests(unittest.TestCase):
    def test_repeated_frames_group_by_pts(self) -> None:
        tracker = JudgementTracker()
        start = 5_000_000_000
        for index in range(8):
            detection = FrameDetection(
                pts_ns=start + index * 16_000_000,
                labels=(
                    LabelCandidate(
                        grade=Grade.PURE,
                        confidence=0.9,
                        bbox=(472, 505, 64, 22),
                        position=Position.FLOOR,
                        lane=2,
                    ),
                ),
            )
            emitted = tracker.update(detection)
            if index == 0:
                self.assertEqual([], emitted)  # 2-frame confirmation
            if index == 1:
                self.assertEqual(1, len(emitted))
        events = tracker.finish()
        self.assertEqual(1, len(events))
        self.assertEqual(8, events[0].frame_count)
        self.assertEqual(start, events[0].start_pts_ns)
        self.assertEqual(start + 7 * 16_000_000, events[0].last_seen_pts_ns)

    def test_grade_change_after_gap_starts_new_event(self) -> None:
        tracker = JudgementTracker()
        for index in range(2):
            tracker.update(
                FrameDetection(
                    pts_ns=index * 16_000_000,
                    labels=(
                        LabelCandidate(
                            grade=Grade.PURE,
                            confidence=0.9,
                            bbox=(472, 505, 64, 22),
                            position=Position.FLOOR,
                            lane=2,
                        ),
                    ),
                )
            )
        for index in range(2):
            tracker.update(
                FrameDetection(
                    pts_ns=400_000_000 + index * 16_000_000,
                    labels=(
                        LabelCandidate(
                            grade=Grade.LOST,
                            confidence=0.8,
                            bbox=(472, 518, 64, 12),
                            position=Position.FLOOR,
                            lane=2,
                        ),
                    ),
                )
            )
        events = tracker.finish()
        self.assertEqual([Grade.PURE, Grade.LOST], [event.grade for event in events])

    def test_stale_early_cue_is_not_assigned_to_new_lost(self) -> None:
        tracker = JudgementTracker()
        # PURE with EARLY.
        for index in range(2):
            tracker.update(
                FrameDetection(
                    pts_ns=index * 16_000_000,
                    labels=(
                        LabelCandidate(
                            grade=Grade.PURE,
                            confidence=0.9,
                            bbox=(472, 505, 64, 22),
                            position=Position.FLOOR,
                            lane=2,
                        ),
                    ),
                    timing=(
                        None
                        if index == 1
                        else TimingCue(
                            direction=Direction.EARLY, confidence=0.9, bbox=(612, 316, 57, 16)
                        )
                    ),
                )
            )
        # Lingering EARLY plus a new LOST shortly afterwards.
        for index in range(2):
            tracker.update(
                FrameDetection(
                    pts_ns=80_000_000 + index * 16_000_000,
                    labels=(
                        LabelCandidate(
                            grade=Grade.PURE,
                            confidence=0.9,
                            bbox=(472, 505, 64, 22),
                            position=Position.FLOOR,
                            lane=2,
                        ),
                        LabelCandidate(
                            grade=Grade.LOST,
                            confidence=0.8,
                            bbox=(756, 518, 64, 12),
                            position=Position.FLOOR,
                            lane=3,
                        ),
                    ),
                    timing=TimingCue(
                        direction=Direction.EARLY, confidence=0.9, bbox=(612, 316, 57, 16)
                    ),
                )
            )
        events = tracker.finish()
        lost = [event for event in events if event.grade is Grade.LOST]
        self.assertEqual(1, len(lost))
        self.assertIsNone(lost[0].direction)


class RewardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RewardConfig()
        self.model = RewardModel(self.config)
        self.sent = 10_000_000_000
        self.judge = self.sent + 190_000_000

    def test_verified_arc_release_is_an_independent_charge_once_per_send(self) -> None:
        up = _arc_release_record(self.sent)
        self.assertFalse(self.model.mark_early_arc_release(10, self.sent))
        self.model.note_injected(up)
        self.model.note_injected(up)
        self.assertEqual(0.0, self.model.summary()["reward_sum"])
        self.assertFalse(self.model.mark_early_arc_release(10, self.sent + 1))
        self.assertTrue(self.model.mark_early_arc_release(10, self.sent))
        self.model.note_injected(up)
        self.assertFalse(self.model.mark_early_arc_release(10, self.sent))

        self.model.note_injected(_blank_record(self.sent + 1))
        self.model.expire_taps(self.sent + 2_000_000_000, blank_observed_since_ns=self.sent)
        summary = self.model.summary()
        self.assertEqual(1, summary["early_arc_release_count"])
        self.assertEqual(-0.20, summary["early_arc_release_penalty_sum"])
        self.assertEqual(1, summary["counts"]["early_arc_releases"])
        self.assertEqual(-0.25, summary["reward_sum"])
        self.assertEqual([], summary["recent"])
        self.assertNotIn("grade_LOST", summary["counts"])
        self.assertEqual(0.0, self.model.bias_ms())
        self.assertEqual(("arc", 42), summary["recent_early_arc_releases"][0]["track_key"])
        self.assertEqual("arc_magenta", summary["recent_early_arc_releases"][0]["arc_color"])

    def test_early_arc_release_requires_valid_physical_arc_up_provenance(self) -> None:
        for overrides in (
            {"shadow": True},
            {"phase": "down"},
            {"phase": "move"},
            {"target_kind": "hold"},
            {"track_key": ("note", 42)},
            {"track_key": ("arc", 0)},
            {"arc_color": ""},
            {"action_id": None},
            {"release_mode": "release_all"},
            {"release_mode": "pointer", "affected_contacts": [10, 11]},
            {"sent_host_ns": None},
        ):
            with self.subTest(overrides=overrides):
                self.model.note_injected(_arc_release_record(self.sent, **overrides))
                self.assertFalse(self.model.mark_early_arc_release(10, self.sent))
        self.assertEqual(0, self.model.summary()["early_arc_release_count"])

    def test_early_arc_release_accepts_tracked_pointer_safety_and_configured_scalar(self) -> None:
        config = RewardConfig.from_dict({"early_arc_release_penalty": -0.10, "max_log": 1})
        self.assertEqual(-0.10, config.to_dict()["early_arc_release_penalty"])
        for invalid in (0.10, float("nan"), True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    RewardConfig(early_arc_release_penalty=invalid)
        model = RewardModel(config)
        for sent in (self.sent, self.sent + 100_000_000):
            up = _arc_release_record(
                sent, action_id=None, release_mode="pointer", affected_contacts=[10]
            )
            model.note_injected(up)
            self.assertTrue(model.mark_early_arc_release(10, sent))
        summary = model.summary()
        self.assertEqual(2, summary["early_arc_release_count"])
        self.assertEqual(-0.20, summary["early_arc_release_penalty_sum"])
        self.assertEqual(-0.20, summary["reward_sum"])
        self.assertEqual(1, len(summary["recent_early_arc_releases"]))
        self.assertEqual("pointer", summary["recent_early_arc_releases"][0]["release_mode"])
        model.reset()
        self.assertFalse(model.mark_early_arc_release(10, self.sent))
        self.assertEqual(0, model.summary()["early_arc_release_count"])
        self.assertEqual([], model.summary()["recent_early_arc_releases"])

    def test_confirmed_blank_physical_tap_is_charged_once_after_attribution(self) -> None:
        record = _blank_record(self.sent)
        for _ in range(2):
            self.model.note_injected(record)
        self.model.expire_taps(self.judge, blank_observed_since_ns=self.sent)
        self.assertEqual(0, self.model.summary()["blank_tap_count"])

        expired = self.judge + 2_000_000_000
        self.model.expire_taps(expired, blank_observed_since_ns=self.sent)
        self.model.note_injected(record)
        self.model.expire_taps(expired + 1, blank_observed_since_ns=self.sent)
        summary = self.model.summary()
        self.assertEqual(1, summary["blank_tap_count"])
        self.assertEqual(-0.05, summary["blank_tap_penalty_sum"])
        self.assertEqual(-0.05, summary["reward_sum"])
        self.assertEqual(1, summary["counts"]["blank_taps"])
        self.assertEqual(10, summary["recent_blank_taps"][0]["contact_id"])
        self.assertEqual(1, summary["recent_blank_taps"][0]["lane"])
        self.assertEqual([], summary["recent"])
        self.assertNotIn("grade_LOST", summary["counts"])
        self.assertEqual(0.0, self.model.bias_ms())

    def test_real_grade_takes_precedence_over_confirmed_blank(self) -> None:
        for direction in (Direction.EARLY, Direction.LATE):
            with self.subTest(direction=direction):
                model = RewardModel(self.config)
                model.note_injected(_blank_record(self.sent))
                grade = model.observe_events(
                    [_event(1, Grade.PURE, lane=1, direction=direction)],
                    judge_host_ns=self.judge,
                )[0]
                model.expire_taps(self.judge + 2_000_000_000, blank_observed_since_ns=self.sent)
                self.assertTrue(grade.attributed)
                self.assertTrue(grade.timing_updated)
                self.assertEqual(0, model.summary()["blank_tap_count"])
                self.assertEqual(0.975, model.summary()["reward_sum"])

    def test_ineligible_inputs_and_unknown_evidence_are_not_charged(self) -> None:
        for overrides in (
            {"blank_tap_candidate": False},
            {"blank_tap_candidate": "true"},
            {"target_kind": "hold"},
            {"target_kind": "arc"},
            {"target_kind": "arctap"},
            {"target_kind": ""},
            {"shadow": True},
            {"phase": "up"},
            {"x": 0},
            {"x": float("nan")},
            {"y": 1.1},
            {"action_id": None},
            {"track_key": ("arc", 42)},
        ):
            with self.subTest(overrides=overrides):
                model = RewardModel(self.config)
                model.note_injected(_blank_record(self.sent, **overrides))
                model.expire_taps(self.judge + 2_000_000_000, blank_observed_since_ns=self.sent)
                self.assertEqual(0, model.summary()["blank_tap_count"])

        for observed_since in (None, self.sent + 1):
            with self.subTest(observed_since=observed_since):
                model = RewardModel(self.config)
                model.note_injected(_blank_record(self.sent))
                model.expire_taps(self.judge + 2_000_000_000, blank_observed_since_ns=observed_since)
                self.assertEqual(0, model.summary()["blank_tap_count"])

    def test_blank_candidate_can_be_marked_after_gameplay_confirmation(self) -> None:
        self.assertFalse(self.model.mark_blank_tap_candidate(10, self.sent))
        self.model.note_injected(_blank_record(self.sent, blank_tap_candidate=False))
        self.assertTrue(self.model.mark_blank_tap_candidate(10, self.sent))
        self.assertFalse(self.model.mark_blank_tap_candidate(10, self.sent))
        self.model.cancel_blank_tap_candidates()
        self.assertFalse(self.model.mark_blank_tap_candidate(10, self.sent))
        self.model.expire_taps(self.judge + 2_000_000_000, blank_observed_since_ns=self.sent)
        self.assertEqual(0, self.model.summary()["blank_tap_count"])

    def test_session_reward_sum_and_blank_configuration(self) -> None:
        config = RewardConfig.from_dict({"blank_tap_penalty": -0.10, "max_log": 1})
        self.assertEqual(-0.10, config.to_dict()["blank_tap_penalty"])
        with self.assertRaises(ValueError):
            RewardConfig(blank_tap_penalty=0.10)
        model = RewardModel(config)
        for index in range(2):
            model.observe_events([_event(index, Grade.PURE)], judge_host_ns=self.judge)
        model.note_injected(_blank_record(self.sent))
        model.expire_taps(self.judge + 2_000_000_000, blank_observed_since_ns=self.sent)
        self.assertEqual(1, len(model.summary()["recent"]))
        self.assertEqual(1.85, model.summary()["reward_sum"])
        model.reset()
        self.assertEqual(0.0, model.summary()["reward_sum"])
        self.assertEqual([], model.summary()["recent_blank_taps"])

    def test_early_delays_and_late_advances(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        early = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(early.timing_updated)
        self.assertAlmostEqual(0.975, early.scalar, places=6)
        self.assertAlmostEqual(0.475, early.timing_bias_delta_ms, places=6)
        self.assertGreater(early.timing_bias_delta_ms, 0)
        self.assertGreater(self.model.bias_ms(), 0)

        model = RewardModel(self.config)
        _tap(model, contact_id=2, lane=1, sent_ns=self.sent)
        late = model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.LATE)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(late.timing_updated)
        self.assertAlmostEqual(0.975, late.scalar, places=6)
        self.assertAlmostEqual(-0.475, late.timing_bias_delta_ms, places=6)
        self.assertLess(late.timing_bias_delta_ms, 0)
        self.assertLess(model.bias_ms(), 0)

    def test_bias_is_bounded(self) -> None:
        for index in range(500):
            _tap(self.model, contact_id=index + 1, lane=1, sent_ns=self.sent + index)
            self.model.observe_events(
                [
                    _event(
                        index + 1,
                        Grade.PURE,
                        lane=1,
                        direction=Direction.EARLY,
                        start_ns=self.sent + index,
                    )
                ],
                judge_host_ns=self.judge + index,
            )
        self.assertLessEqual(abs(self.model.bias_ms()), self.config.max_bias_ms + 1e-9)

    def test_lost_penalty_never_fabricates_direction(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        result = self.model.observe_events(
            [_event(1, Grade.LOST, lane=1, direction=None)],
            judge_host_ns=self.judge,
        )[0]
        self.assertLess(result.scalar, 0.0)
        self.assertAlmostEqual(-0.73125, result.scalar, places=6)
        self.assertFalse(result.timing_updated)
        self.assertEqual(0.0, self.model.bias_ms())

    def test_unassigned_miss_is_logged_not_timed(self) -> None:
        result = self.model.observe_events(
            [_event(1, Grade.LOST, lane=1, direction=None)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(result.unassigned)
        self.assertFalse(result.timing_updated)
        self.assertEqual(0.0, self.model.bias_ms())
        self.assertEqual(1, len(self.model.summary()["unassigned_misses"]))

    def test_unassigned_hit_does_not_train_timing(self) -> None:
        result = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(result.unassigned)
        self.assertFalse(result.timing_updated)
        self.assertEqual(0.0, self.model.bias_ms())

    def test_scheduled_only_tap_is_not_attributed(self) -> None:
        class Action:
            phase = "down"
            contact_id = 3
            send_host_ns = self.sent
            x = 232.0 / 1280.0
            y = 0.9
            kind = "note"
            action_id = 1
            bias_ms = 0.0

        self.model.note_action(Action())
        result = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
            judge_host_ns=self.judge,
        )[0]
        self.assertFalse(result.attributed)
        self.assertFalse(result.timing_updated)

    def test_chord_is_ambiguous_for_direction_but_rewarded(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        _tap(self.model, contact_id=2, lane=2, sent_ns=self.sent)
        results = self.model.observe_events(
            [
                _event(1, Grade.PURE, lane=1, direction=Direction.EARLY),
                _event(2, Grade.PURE, lane=2, direction=Direction.EARLY),
            ],
            judge_host_ns=self.judge,
        )
        self.assertEqual(2, len(results))
        self.assertTrue(all(result.attributed for result in results))
        self.assertTrue(all(result.scalar > 0 for result in results))
        self.assertTrue(all(not result.timing_updated for result in results))
        self.assertEqual(0.0, self.model.bias_ms())

    def test_late_direction_revision_reuses_attributed_tap(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        first = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=None)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(first.attributed)
        self.assertFalse(first.timing_updated)
        revised = self.model.observe_events(
            [
                _event(
                    1,
                    Grade.PURE,
                    lane=1,
                    direction=Direction.EARLY,
                    start_ns=self.judge,
                    revision=1,
                )
            ],
            judge_host_ns=self.judge + 16_000_000,
        )[0]
        self.assertTrue(revised.attributed)
        self.assertTrue(revised.timing_updated)
        self.assertEqual(0.0, revised.scalar)  # base reward already applied
        self.assertGreater(self.model.bias_ms(), 0.0)

    def test_arc_tick_does_not_consume_floor_tap(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        arc = _event(1, Grade.PURE, lane=None, position=Position.ARC, direction=Direction.EARLY)
        floor = _event(2, Grade.PURE, lane=1, direction=Direction.EARLY)
        results = self.model.observe_events([arc, floor], judge_host_ns=self.judge)
        self.assertFalse(results[0].attributed)
        self.assertFalse(results[0].timing_updated)
        self.assertTrue(results[1].attributed)
        self.assertTrue(results[1].timing_updated)
        self.assertGreater(self.model.bias_ms(), 0.0)

    def test_actual_injection_schema_note_updates_bias(self) -> None:
        # target_kind is the realtime schema; legacy kind must not override it.
        _inject(
            self.model,
            contact_id=1,
            lane=1,
            sent_ns=self.sent,
            target_kind="note",
            legacy_kind="hold",
        )
        result = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(result.attributed)
        self.assertTrue(result.timing_updated)
        self.assertGreater(self.model.bias_ms(), 0.0)

    def test_hold_target_kind_matches_scalar_without_bias(self) -> None:
        _inject(
            self.model,
            contact_id=1,
            lane=1,
            sent_ns=self.sent,
            target_kind="hold",
        )
        result = self.model.observe_events(
            [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(result.attributed)
        self.assertGreater(result.scalar, 0.0)
        self.assertFalse(result.timing_updated)
        self.assertEqual("hold_no_timing_update", result.reason)
        self.assertEqual(0.0, self.model.bias_ms())

    def test_floor_event_never_consumes_sky_inputs(self) -> None:
        for index, kind in enumerate(("arc", "arctap", "sustain-in-sky", "sky-lane"), start=1):
            model = RewardModel(self.config)
            _inject(
                model,
                contact_id=index,
                lane=1,
                sent_ns=self.sent,
                target_kind=kind,
            )
            result = model.observe_events(
                [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
                judge_host_ns=self.judge,
            )[0]
            self.assertFalse(result.attributed, kind)
            self.assertFalse(result.timing_updated, kind)
            self.assertEqual(0.0, model.bias_ms(), kind)
            model.expire_taps(self.judge + 2_000_000_000)
            unmatched = model.summary()["unmatched_taps"]
            self.assertTrue(any(item["kind"] == kind for item in unmatched), kind)

    def test_legacy_kind_fallback_hold_and_note(self) -> None:
        for legacy_kind, expected_timing in (("hold", False), ("note", True)):
            model = RewardModel(self.config)
            _inject(
                model,
                contact_id=1,
                lane=1,
                sent_ns=self.sent,
                legacy_kind=legacy_kind,
            )
            result = model.observe_events(
                [_event(1, Grade.PURE, lane=1, direction=Direction.EARLY)],
                judge_host_ns=self.judge,
            )[0]
            self.assertTrue(result.attributed, legacy_kind)
            self.assertEqual(expected_timing, result.timing_updated, legacy_kind)

    def test_low_confidence_grade_does_not_train_timing(self) -> None:
        _tap(self.model, contact_id=1, lane=1, sent_ns=self.sent)
        result = self.model.observe_events(
            [
                _event(
                    1,
                    Grade.PURE,
                    lane=1,
                    direction=Direction.EARLY,
                    confidence=0.55,
                )
            ],
            judge_host_ns=self.judge,
        )[0]
        self.assertTrue(result.attributed)
        self.assertFalse(result.timing_updated)
        self.assertEqual(0.0, self.model.bias_ms())


@unittest.skipUnless(LABELS.exists() and REVIEW.exists(), "reference review frames absent")
class RealGroundTruthTests(unittest.TestCase):
    def test_all_labelled_frames(self) -> None:
        detector = JudgementDetector()
        tracker = JudgementTracker()
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        for sample in labels["samples"]:
            pts = int(round(float(sample["pts_s"]) * 1e9))
            rgb = decode_image(REVIEW / sample["image"])
            for index in range(2):
                tracker.update(detector.detect(rgb, pts + index * 16_000_000))
        events = tracker.finish()
        actual = [
            (event.grade.value, event.position.value, event.lane, event.direction.value if event.direction else None)
            for event in events
        ]
        expected = [
            ("PURE", "arc", None, None),
            ("PURE", "arc", None, None),
            ("PURE", "arc", None, None),
            ("PURE", "arc", None, None),
            ("PURE", "floor", 1, "LATE"),
            ("FAR", "floor", 2, "EARLY"),
            ("LOST", "floor", 1, None),
            ("FAR", "floor", 3, "LATE"),
            ("PURE", "floor", 2, "EARLY"),
            ("LOST", "floor", 3, None),
        ]
        self.assertEqual(expected, actual)
        # The lingering 72.8 PURE must not become a second event.
        lane2_pure = [event for event in events if event.lane == 2 and event.grade is Grade.PURE]
        self.assertEqual(1, len(lane2_pure))
        self.assertEqual(4, lane2_pure[0].frame_count)
        # LOST is never given a timing direction.
        self.assertTrue(all(event.direction is None for event in events if event.grade is Grade.LOST))

    def test_lane4_pure_at_46_5(self) -> None:
        path = REVIEW / "game-46.5.png"
        if not path.exists():
            self.skipTest("lane-4 reference frame absent")
        detector = JudgementDetector()
        tracker = JudgementTracker()
        rgb = decode_image(path)
        for index in range(2):
            tracker.update(detector.detect(rgb, index * 16_000_000))
        events = tracker.finish()
        lane4 = [event for event in events if event.lane == 4 and event.grade is Grade.PURE]
        self.assertEqual(1, len(lane4))


@unittest.skipUnless(REFERENCE_VIDEO.exists(), "reference video absent")
class RealTimelineTests(unittest.TestCase):
    def test_double_tap_window_keeps_direction_on_lane2(self) -> None:
        result = detect_video(REFERENCE_VIDEO, start_s=72.35, end_s=73.2)
        self.assertEqual([], result.errors)
        summary = [
            (event.grade.value, event.direction.value if event.direction else None, event.lane)
            for event in result.events
        ]
        self.assertEqual(
            [("PURE", "EARLY", 2), ("LOST", None, 3)],
            summary,
        )
        self.assertFalse(
            any(event.lane == 3 and event.grade is Grade.PURE for event in result.events)
        )


class HookTests(unittest.TestCase):
    def test_arc_release_callback_uses_the_physical_injection_record(self) -> None:
        hook = RealtimeJudgementHook()
        sent = 10_000_000_000
        hook.on_gated(_arc_release_record(sent))
        self.assertFalse(hook.mark_early_arc_release(10, sent))
        hook.on_injected(_arc_release_record(sent))
        self.assertTrue(hook.mark_early_arc_release(10, sent))
        self.assertFalse(hook.mark_early_arc_release(10, sent))
        summary = hook.summary()
        self.assertEqual(0, summary["events"])
        self.assertEqual(-0.20, summary["reward"]["reward_sum"])
        self.assertEqual(0.0, hook.bias_ms())

    def test_blank_tap_expires_only_with_continuous_gameplay_frames(self) -> None:
        def no_hud(_rgb, pts_ns, _recv_ns):
            return FrameDetection(pts_ns=pts_ns, abstained=True, reason="uncertain")

        sent = 10_000_000_000
        for frame_gap in (False, True):
            with self.subTest(frame_gap=frame_gap):
                hook = RealtimeJudgementHook()
                with patch.object(hook.detector, "detect", side_effect=no_hud):
                    hook.on_frame(None, sent - 50_000_000, recv_ns=sent - 50_000_000)
                    hook.on_injected(_blank_record(sent, blank_tap_candidate=False))
                    self.assertTrue(hook.mark_blank_tap_candidate(10, sent))
                    for index in range(1, 12):
                        if frame_gap and 2 <= index <= 5:
                            continue
                        frame_time = sent + index * 180_000_000
                        hook.on_frame(None, frame_time, recv_ns=frame_time)
                self.assertEqual(0 if frame_gap else 1, hook.summary()["reward"]["blank_tap_count"])
                self.assertEqual([], hook.summary()["errors"])

    def test_hook_uses_injected_tap_and_real_frame(self) -> None:
        path = REVIEW / "game-72.72.png"
        if not path.exists():
            self.skipTest("reference frame absent")
        hook = RealtimeJudgementHook(
            detector_config=DetectorConfig(),
            tracker_config=TrackerConfig(),
            reward_config=RewardConfig(),
        )
        pts = 72_720_000_000
        hook.on_injected(
            {
                "contact_id": 9,
                "phase": "down",
                "shadow": False,
                "sent_host_ns": pts - 190_000_000,
                "x": 504.0 / 1280.0,
                "y": 0.9,
                "kind": "note",
            }
        )
        rgb = decode_image(path)
        hook.on_frame(rgb, pts, recv_ns=pts)
        hook.on_frame(rgb, pts + 16_000_000, recv_ns=pts + 16_000_000)
        summary = hook.summary()
        self.assertEqual([], summary["errors"])
        self.assertGreater(summary["reward"]["timing_bias_ms"], 0.0)
        self.assertEqual(1, summary["reward"]["timing_updates"])


if __name__ == "__main__":
    unittest.main()
