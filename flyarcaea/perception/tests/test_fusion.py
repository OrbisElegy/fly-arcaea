from __future__ import annotations

import unittest

import numpy as np

from flyarcaea.perception.audio import AudioPerceiver
from flyarcaea.perception.fusion import FusionController
from flyarcaea.perception.models import AudioFrame
from flyarcaea.perception.synthetic import (
    make_background,
    make_vision_fixture,
    synthetic_calibration,
)
from flyarcaea.perception.vision import VisionPerceiver


def _audio_for_target(vision_frame, lead_s: float = 0.02, confident: bool = True) -> AudioFrame:
    target = vision_frame.targets[0]
    assert target.eta_s is not None
    period = 0.5
    next_beat_s = max(0.01, target.eta_s - lead_s)
    next_beat_pts = vision_frame.pts_ns + int(round(next_beat_s * 1e9))
    phase = float((1.0 - next_beat_s / period) % 1.0)
    return AudioFrame(
        sequence=1,
        t_s=vision_frame.time_s,
        sample_rate=48000,
        pts_ns=vision_frame.pts_ns,
        next_beat_pts_ns=next_beat_pts,
        onset_strength=0.1,
        new_onsets_s=(),
        onsets_s=(),
        chroma=tuple([0.0] * 12),
        bpm=120.0,
        beat_phase=phase,
        next_beat_s=next_beat_s,
        beat_confidence=0.9 if confident else 0.1,
        confident=confident,
        rms_dbfs=-24.0,
        silent=False,
        updated=True,
    )


class FusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = make_vision_fixture(frames=50, include_arc=True)
        self.calibration = synthetic_calibration(self.fixture.frames[0])

    def _vision_frame(self, frames: int = 32):
        vision = VisionPerceiver(self.calibration)
        result = None
        for frame, pts in zip(self.fixture.frames[:frames], self.fixture.pts_ns[:frames]):
            result = vision.process(frame, pts)
        assert result is not None
        return result

    def test_audio_refines_visual_eta_in_absolute_pts(self) -> None:
        vision_frame = self._vision_frame()
        target = vision_frame.targets[0]
        assert target.eta_s is not None
        audio = _audio_for_target(vision_frame, lead_s=0.02)
        controller = FusionController(VisionPerceiver(self.calibration), AudioPerceiver())
        action = controller.fuse(vision_frame, audio)
        self.assertFalse(action.gated, action.reason)
        self.assertEqual(action.timing_source, "audio_refined")
        self.assertIsNotNone(action.eta_s)
        assert action.eta_s is not None
        self.assertLess(action.eta_s, target.eta_s)
        self.assertAlmostEqual(action.eta_s, target.eta_s - 0.0135, delta=0.004)
        self.assertEqual(action.track_id, target.track_id)
        self.assertEqual(action.target_state, "active")
        self.assertEqual(action.audio_pts_ns, vision_frame.pts_ns)

    def test_missing_or_unconfident_audio_gates_by_default(self) -> None:
        vision_frame = self._vision_frame()
        controller = FusionController(VisionPerceiver(self.calibration), AudioPerceiver())
        missing = controller.fuse(vision_frame, None)
        self.assertTrue(missing.gated)
        self.assertEqual(missing.reason, "audio_missing")
        unconfident = controller.fuse(
            vision_frame, _audio_for_target(vision_frame, confident=False)
        )
        self.assertTrue(unconfident.gated)
        self.assertEqual(unconfident.reason, "audio_unconfident")

    def test_visual_only_requires_explicit_opt_in(self) -> None:
        vision_frame = self._vision_frame()
        controller = FusionController(
            VisionPerceiver(self.calibration),
            AudioPerceiver(),
            config={"require_audio_confident": False},
        )
        action = controller.fuse(vision_frame, None)
        self.assertFalse(action.gated)
        self.assertEqual(action.timing_source, "vision")
        self.assertEqual(action.reason, "visual_only_audio_unavailable")

    def test_stale_audio_is_gated(self) -> None:
        vision_frame = self._vision_frame()
        audio = _audio_for_target(vision_frame)
        stale = AudioFrame(
            sequence=audio.sequence,
            t_s=audio.t_s,
            sample_rate=audio.sample_rate,
            pts_ns=vision_frame.pts_ns - 2_000_000_000,
            next_beat_pts_ns=audio.next_beat_pts_ns,
            onset_strength=audio.onset_strength,
            new_onsets_s=(),
            onsets_s=(),
            chroma=audio.chroma,
            bpm=audio.bpm,
            beat_phase=audio.beat_phase,
            next_beat_s=audio.next_beat_s,
            beat_confidence=audio.beat_confidence,
            confident=True,
            rms_dbfs=-24.0,
            silent=False,
            updated=True,
        )
        controller = FusionController(VisionPerceiver(self.calibration), AudioPerceiver())
        action = controller.fuse(vision_frame, stale)
        self.assertTrue(action.gated)
        self.assertEqual(action.reason, "audio_stale")

    def test_vanished_target_is_reported_and_cancelled(self) -> None:
        controller = FusionController(
            VisionPerceiver(self.calibration),
            AudioPerceiver(),
            config={"require_audio_confident": False},
        )
        last = None
        for frame, pts in zip(self.fixture.frames[:18], self.fixture.pts_ns[:18]):
            last = controller.step(frame, pts, None)
        assert last is not None and last.track_id is not None
        track_id = last.track_id
        pts = self.fixture.pts_ns[17]
        vanished_action = None
        for index in range(7):
            pts += int(1e9 / self.fixture.fps)
            action = controller.step(make_background(640, 360), pts, None)
            if action.reason == "target_vanished":
                vanished_action = action
        self.assertIsNotNone(vanished_action)
        assert vanished_action is not None
        self.assertTrue(vanished_action.gated)
        self.assertEqual(vanished_action.target_state, "vanished")
        self.assertIn(track_id, vanished_action.cancelled_track_ids)

    def test_arc_action_exposes_touch_path(self) -> None:
        calibration = synthetic_calibration(self.fixture.frames[0])
        vision = VisionPerceiver(
            calibration,
            config={
                "detector": {
                    "backend": "numpy",
                    "line_tolerance_frac": 0.30,
                    "min_target_confidence": 0.10,
                }
            },
        )
        result = None
        for frame, pts in zip(self.fixture.frames[:32], self.fixture.pts_ns[:32]):
            result = vision.process(frame, pts)
        assert result is not None
        arc_targets = [target for target in result.targets if target.kind == "arc"]
        self.assertTrue(arc_targets)
        controller = FusionController(
            vision,
            AudioPerceiver(),
            config={"require_audio_confident": False},
        )
        action = controller.fuse(result, None)
        self.assertEqual(action.kind, "arc")
        self.assertFalse(action.gated)
        self.assertGreaterEqual(len(action.touch_path), 3)
        self.assertEqual(action.touch_path, result.arcs[0].touch_path)

    def test_step_uses_audio_pts_for_shared_clock(self) -> None:
        audio = AudioPerceiver()
        controller = FusionController(
            VisionPerceiver(self.calibration),
            audio,
            config={"require_audio_confident": False},
        )
        frame = self.fixture.frames[20]
        vision_pts = self.fixture.pts_ns[20]
        audio_pts = vision_pts - 10_000_000
        pcm = np.zeros((1600, 2), dtype=np.float32)
        action = controller.step(frame, vision_pts, pcm, audio_pts_ns=audio_pts)
        assert controller._last_audio is not None
        self.assertEqual(
            controller._last_audio.pts_ns,
            audio_pts + int(round(1600 / 48000 * 1e9)),
        )
        self.assertEqual(action.pts_ns, vision_pts)


if __name__ == "__main__":
    unittest.main()
