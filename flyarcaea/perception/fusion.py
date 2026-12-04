"""Fusion of causal vision targets with causal audio beat timing.

The default policy is deliberately conservative: no action is un-gated unless a
fresh, confident audio beat grid is present.  Set ``require_audio_confident``
to ``False`` only when the controller intentionally wants visual-only fallback;
in that case the action reports ``timing_source="vision"`` and no audio-derived
touch correction is invented.

When both streams expose PTS, beat alignment is computed directly in absolute
nanoseconds, so scrcpy's shared video/audio clock is used without guessing a
frame or audio block rate.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .audio import AudioPerceiver
from .calibration import Calibration
from .models import Action, AudioFrame, Target, VisionFrame
from .vision import VisionPerceiver


_DEFAULT_CONFIG: dict[str, Any] = {
    "require_audio_confident": True,
    "min_target_confidence": 0.18,
    "max_action_eta_s": 4.0,
    "max_audio_age_s": 0.30,
    "min_audio_beat_confidence": 0.35,
    "max_snap_s": 0.085,
    "audio_timing_weight": 0.75,
    "audio_pts_offset_ns": 0,
    "audio_to_vision_offset_s": 0.0,
    "cancel_on_vanished": True,
    "min_line_confidence": 0.0,
}


def _validate_config(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    config = dict(_DEFAULT_CONFIG)
    if overrides:
        if not isinstance(overrides, Mapping):
            raise TypeError("fusion config must be a mapping")
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError(f"unknown fusion config keys: {sorted(unknown)}")
        config.update(overrides)
    for key in ("min_target_confidence", "min_audio_beat_confidence",
                "min_line_confidence"):
        value = float(config[key])
        if not 0 <= value <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
        config[key] = value
    for key in ("max_action_eta_s", "max_audio_age_s", "max_snap_s",
                "audio_timing_weight", "audio_to_vision_offset_s"):
        value = float(config[key])
        if not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
        config[key] = value
    if config["max_action_eta_s"] <= 0:
        raise ValueError("max_action_eta_s must be positive")
    if config["max_audio_age_s"] <= 0:
        raise ValueError("max_audio_age_s must be positive")
    if not 0 <= config["max_snap_s"] <= 0.5:
        raise ValueError("max_snap_s must be in [0, 0.5]")
    if not 0 <= config["audio_timing_weight"] <= 1:
        raise ValueError("audio_timing_weight must be in [0, 1]")
    config["audio_pts_offset_ns"] = int(config["audio_pts_offset_ns"])
    config["require_audio_confident"] = bool(config["require_audio_confident"])
    config["cancel_on_vanished"] = bool(config["cancel_on_vanished"])
    return config


class FusionController:
    """Owns a vision and audio perceiver and emits one gated action per frame."""

    def __init__(
        self,
        vision: VisionPerceiver | Calibration | None = None,
        audio: AudioPerceiver | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if vision is None:
            self.vision = VisionPerceiver()
        elif isinstance(vision, VisionPerceiver):
            self.vision = vision
        elif isinstance(vision, Calibration):
            self.vision = VisionPerceiver(vision)
        else:
            raise TypeError("vision must be a VisionPerceiver, Calibration, or None")
        if audio is None:
            self.audio = AudioPerceiver()
        elif isinstance(audio, AudioPerceiver):
            self.audio = audio
        else:
            raise TypeError("audio must be an AudioPerceiver or None")
        self.config = _validate_config(config)
        self._last_audio: AudioFrame | None = None
        self._last_track_id: int | None = None

    def reset(self) -> None:
        self.vision.reset()
        self.audio.reset()
        self._last_audio = None
        self._last_track_id = None

    def step(
        self,
        frame_rgb: np.ndarray,
        pts_ns: int,
        pcm_block: np.ndarray | None = None,
        audio_pts_ns: int | None = None,
    ) -> Action:
        """Process one video frame and, optionally, one audio block.

        ``pts_ns`` is the video frame PTS.  ``audio_pts_ns`` is the absolute PTS
        of the FIRST sample in ``pcm_block``; when omitted it defaults to the
        video PTS (convenient only when the caller already aligned block starts).
        If no PCM is supplied, the last audio frame is used only while it passes
        the freshness gate.
        """

        vision_frame = self.vision.process(frame_rgb, pts_ns)
        if pcm_block is not None:
            audio_pts = pts_ns if audio_pts_ns is None else audio_pts_ns
            self._last_audio = self.audio.process_block(pcm_block, pts_ns=audio_pts)
        return self.fuse(vision_frame, self._last_audio)

    def fuse(
        self, vision_frame: VisionFrame, audio_frame: AudioFrame | None = None
    ) -> Action:
        if not isinstance(vision_frame, VisionFrame):
            raise TypeError("vision_frame must be a VisionFrame")
        if audio_frame is not None and not isinstance(audio_frame, AudioFrame):
            raise TypeError("audio_frame must be an AudioFrame or None")
        config = self.config
        cancelled = tuple(event.track_id for event in vision_frame.vanished)
        target = self._select_target(vision_frame)
        audio_usable, audio_reason = self._audio_usable(vision_frame, audio_frame)
        audio_confident = bool(audio_frame is not None and audio_frame.confident)

        if target is None:
            vanished = bool(
                self._last_track_id is not None
                and self._last_track_id in cancelled
            )
            if vanished and config["cancel_on_vanished"]:
                state = "vanished"
                reason = "target_vanished"
            elif vision_frame.targets:
                state = "none"
                reason = "outside_action_horizon"
            else:
                state = "none"
                reason = "no_visual_target"
            return self._action(
                vision_frame=vision_frame,
                audio_frame=audio_frame,
                target=None,
                eta=None,
                confidence=0.0,
                gated=True,
                reason=reason,
                timing_source="none",
                target_state=state,
                cancelled=cancelled,
                audio_confident=audio_confident,
            )

        self._last_track_id = target.track_id
        eta = float(target.eta_s) if target.eta_s is not None else None
        confidence = float(target.confidence)
        timing_source = "vision"
        touch_path = ()

        if target.kind == "arc":
            for arc in vision_frame.arcs:
                if arc.track_id == target.track_id:
                    touch_path = arc.touch_path
                    break

        if (
            audio_usable
            and audio_frame is not None
            and audio_frame.confident
            and audio_frame.bpm is not None
            and eta is not None
            and target.kind != "hold"
            and config["min_audio_beat_confidence"] <= audio_frame.beat_confidence
        ):
            refined = self._refine_eta(vision_frame, audio_frame, eta)
            if refined is not None:
                eta, correction = refined
                if abs(correction) > 1e-4:
                    timing_source = "audio_refined"

        gated = False
        reason = "active_audio_refined" if timing_source == "audio_refined" else "active"
        if eta is None or eta < -0.05:
            gated = True
            reason = "no_visual_eta"
        elif eta > float(config["max_action_eta_s"]):
            gated = True
            reason = "outside_action_horizon"
        elif confidence < float(config["min_target_confidence"]):
            gated = True
            reason = "low_visual_confidence"
        elif config["require_audio_confident"] and not audio_usable:
            gated = True
            reason = audio_reason
        elif vision_frame.line_confidence < float(config["min_line_confidence"]):
            gated = True
            reason = "low_line_confidence"
        elif timing_source == "vision" and not audio_usable:
            reason = "visual_only_audio_unavailable"

        return self._action(
            vision_frame=vision_frame,
            audio_frame=audio_frame,
            target=target,
            eta=eta,
            confidence=confidence,
            gated=gated,
            reason=reason,
            timing_source=timing_source,  # type: ignore[arg-type]
            target_state="active",
            cancelled=cancelled,
            audio_confident=audio_confident,
            touch_path=touch_path,
        )

    # ------------------------------------------------------------------ internals
    def _select_target(self, vision_frame: VisionFrame) -> Target | None:
        candidates = [
            target
            for target in vision_frame.targets
            if target.eta_s is not None
            and target.eta_s >= -0.05
            and target.eta_s <= float(self.config["max_action_eta_s"])
            and target.confidence >= float(self.config["min_target_confidence"])
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item.eta_s, -item.confidence))
        return candidates[0]

    def _audio_usable(
        self, vision_frame: VisionFrame, audio_frame: AudioFrame | None
    ) -> tuple[bool, str]:
        if audio_frame is None:
            return False, "audio_missing"
        if not audio_frame.confident:
            return False, "audio_unconfident"
        if audio_frame.beat_confidence < float(self.config["min_audio_beat_confidence"]):
            return False, "audio_beat_unconfident"
        if audio_frame.pts_ns is not None and vision_frame.pts_ns is not None:
            adjusted = audio_frame.pts_ns + int(self.config["audio_pts_offset_ns"])
            age = abs(vision_frame.pts_ns - adjusted) / 1_000_000_000.0
        else:
            audio_s = audio_frame.t_s + float(self.config["audio_to_vision_offset_s"])
            age = abs(vision_frame.time_s - audio_s)
        if age > float(self.config["max_audio_age_s"]):
            return False, "audio_stale"
        return True, "audio"

    def _refine_eta(
        self, vision_frame: VisionFrame, audio_frame: AudioFrame, eta: float
    ) -> tuple[float, float] | None:
        if audio_frame.bpm is None or audio_frame.bpm <= 0 or eta is None:
            return None
        period_s = 60.0 / audio_frame.bpm
        if period_s <= 0:
            return None
        offset_ns = int(self.config["audio_pts_offset_ns"])
        if audio_frame.pts_ns is not None and audio_frame.next_beat_pts_ns is not None:
            touch_pts = float(vision_frame.pts_ns) + eta * 1_000_000_000.0
            beat_pts = float(audio_frame.next_beat_pts_ns + offset_ns)
            period_ns = period_s * 1_000_000_000.0
            beat_index = round((touch_pts - beat_pts) / period_ns)
            candidate_pts = beat_pts + beat_index * period_ns
            delta_s = (touch_pts - candidate_pts) / 1_000_000_000.0
            if candidate_pts < vision_frame.pts_ns - 0.03 * 1_000_000_000.0:
                return None
        elif audio_frame.next_beat_s is not None:
            audio_in_vision = audio_frame.t_s + float(
                self.config["audio_to_vision_offset_s"]
            )
            touch_s = vision_frame.time_s + eta
            beat_s = audio_in_vision + float(audio_frame.next_beat_s)
            beat_index = round((touch_s - beat_s) / period_s)
            candidate_s = beat_s + beat_index * period_s
            delta_s = touch_s - candidate_s
            if candidate_s < vision_frame.time_s - 0.03:
                return None
        else:
            return None
        if abs(delta_s) > float(self.config["max_snap_s"]):
            return None
        weight = float(self.config["audio_timing_weight"]) * float(
            audio_frame.beat_confidence
        )
        weight = min(max(weight, 0.0), 0.85)
        refined = eta - weight * delta_s
        if refined < 0.0:
            return None
        return float(refined), float(-weight * delta_s)

    def _action(
        self,
        *,
        vision_frame: VisionFrame,
        audio_frame: AudioFrame | None,
        target: Target | None,
        eta: float | None,
        confidence: float,
        gated: bool,
        reason: str,
        timing_source: str,
        target_state: str,
        cancelled: tuple[int, ...],
        audio_confident: bool,
        touch_path: tuple[tuple[float, float], ...] = (),
    ) -> Action:
        touch_pts: int | None = None
        touch_time: float | None = None
        if target is not None and eta is not None:
            touch_pts = int(round(vision_frame.pts_ns + eta * 1_000_000_000.0))
            touch_time = float(vision_frame.time_s + eta)
        return Action(
            pts_ns=vision_frame.pts_ns,
            time_s=vision_frame.time_s,
            target_xy=target.target_xy if target is not None else None,
            eta_s=eta,
            touch_pts_ns=touch_pts,
            touch_time_s=touch_time,
            confidence=confidence,
            gated=gated,
            reason=reason,
            timing_source=timing_source,  # type: ignore[arg-type]
            kind=target.kind if target is not None else None,
            track_id=target.track_id if target is not None else None,
            audio_confident=audio_confident,
            vision_targets=len(vision_frame.targets),
            audio_pts_ns=audio_frame.pts_ns if audio_frame is not None else None,
            target_state=target_state,  # type: ignore[arg-type]
            touch_path=touch_path,
            cancelled_track_ids=cancelled,
            lane=target.lane if target is not None else None,
            hold_active=target.hold_active if target is not None else False,
            hold_start_s=target.hold_start_s if target is not None else None,
            hold_duration_s=target.hold_duration_s if target is not None else None,
            line_confidence=vision_frame.line_confidence,
        )
