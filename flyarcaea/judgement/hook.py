"""Realtime adapter for the optional ``flyarcaea.judgement`` hook.

``flyarcaea.realtime`` loads this module and calls ``on_frame(rgb, pts_ns,
recv_ns)`` from its bounded frame feed, plus the existing action/gate/injection
callbacks.  All work is isolated: a bad frame or a detector bug must never stop
the touch loop.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

from .config import DetectorConfig, RewardConfig, TrackerConfig
from .detector import JudgementDetector
from .reward import RewardModel
from .tracker import JudgementTracker
from .types import FrameDetection, JudgementEvent, RewardResult


class RealtimeJudgementHook:
    """Observation-only hook: frames in, rewards/bias out, no touch."""

    name = "flyarcaea.judgement"

    def __init__(
        self,
        detector_config: DetectorConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.detector_config = detector_config or DetectorConfig()
        self.tracker_config = tracker_config or TrackerConfig()
        self.reward_config = reward_config or RewardConfig()
        self.detector = JudgementDetector(self.detector_config)
        self.tracker = JudgementTracker(self.tracker_config)
        self.reward = RewardModel(
            self.reward_config,
            lane_centres=self.detector_config.lanes,
            frame_width=self.detector_config.frame_width,
            frame_height=self.detector_config.frame_height,
        )
        self._lock = threading.RLock()
        self.frames = 0
        self.events = 0
        self.errors: list[str] = []
        self.last_detection: FrameDetection | None = None
        self.last_events: list[JudgementEvent] = []
        self.last_rewards: list[RewardResult] = []
        self._event_log: deque[dict[str, Any]] = deque(maxlen=100)
        self._reward_log: deque[dict[str, Any]] = deque(maxlen=100)
        self._last_frame_recv_ns: int | None = None
        self._blank_observed_since_ns: int | None = None

    # ----------------------------------------------------------------- frames
    def on_frame(self, rgb: Any, pts_ns: int, recv_ns: int | None = None) -> None:
        try:
            # Detection is the expensive part (~50-85 ms) and the detector is
            # stateless; keep it outside the lock so bias_ms() is never blocked
            # for a whole frame.
            detection = self.detector.detect(rgb, pts_ns, recv_ns)
            with self._lock:
                events = self.tracker.update(detection)
                results = self.reward.observe_events(
                    events,
                    judge_host_ns=int(recv_ns if recv_ns is not None else pts_ns),
                )
                if recv_ns is not None:
                    host_ns = int(recv_ns)
                    previous_host_ns = self._last_frame_recv_ns
                    if (
                        self._blank_observed_since_ns is None
                        or previous_host_ns is None
                        or not 0 < host_ns - previous_host_ns
                        <= int(self.tracker_config.max_frame_gap_ms * 1e6)
                        or (self.last_detection is not None and pts_ns < self.last_detection.pts_ns)
                    ):
                        self._blank_observed_since_ns = host_ns
                    self._last_frame_recv_ns = host_ns
                    self.reward.expire_taps(
                        host_ns, blank_observed_since_ns=self._blank_observed_since_ns
                    )
                else:
                    self._blank_observed_since_ns = None
                self.frames += 1
                self.events += len(events)
                self.last_detection = detection
                self.last_events = events
                self.last_rewards = results
                for event in events:
                    self._event_log.append(
                        {
                            "event_id": event.event_id,
                            "grade": event.grade.value,
                            "direction": event.direction.value if event.direction else None,
                            "position": event.position.value,
                            "lane": event.lane,
                            "confidence": round(event.confidence, 4),
                            "start_pts_ns": event.start_pts_ns,
                            "last_seen_pts_ns": event.last_seen_pts_ns,
                            "frames": event.frame_count,
                            "revision": event.revision,
                        }
                    )
                for result in results:
                    self._reward_log.append(result.to_dict())
        except Exception as error:  # noqa: BLE001 - must not stop the touch loop
            with self._lock:
                self._blank_observed_since_ns = None
                self.errors.append(f"{type(error).__name__}: {error}")
                if len(self.errors) > 50:
                    del self.errors[:-50]

    # -------------------------------------------------------------- callbacks
    def on_action(self, action: Any) -> None:
        try:
            with self._lock:
                self.reward.note_action(action)
        except Exception as error:  # noqa: BLE001
            self.errors.append(f"on_action {type(error).__name__}: {error}")

    def on_gated(self, event: Any) -> None:
        # The gate callback is intentionally a no-op: only actual injected
        # touches and actual visible judgements participate in the reward.
        return None

    def on_injected(self, record: dict[str, Any]) -> None:
        try:
            with self._lock:
                self.reward.note_injected(record)
        except Exception as error:  # noqa: BLE001
            self.errors.append(f"on_injected {type(error).__name__}: {error}")

    def mark_blank_tap_candidate(self, contact_id: int, sent_host_ns: int) -> bool:
        with self._lock:
            return self.reward.mark_blank_tap_candidate(contact_id, sent_host_ns)

    def mark_early_arc_release(self, contact_id: int, sent_host_ns: int) -> bool:
        with self._lock:
            return self.reward.mark_early_arc_release(contact_id, sent_host_ns)

    def cancel_blank_tap_candidates(self) -> None:
        with self._lock:
            self.reward.cancel_blank_tap_candidates()
            self._blank_observed_since_ns = None

    def bias_ms(self, contact: Any = None) -> float:
        with self._lock:
            return self.reward.bias_ms()

    def configure_floor_timing(self, state: dict[str, Any] | None, *, frozen: bool) -> None:
        with self._lock:
            self.reward.configure_floor_timing(state, frozen=frozen)

    def floor_timing_state(self) -> dict[str, Any]:
        with self._lock:
            return self.reward.floor_timing_state()

    # --------------------------------------------------------------- reporting
    def summary(self) -> dict[str, Any]:
        with self._lock:
            detection = self.last_detection
            tracker_events = self.tracker.events
            return {
                "name": self.name,
                "frames": self.frames,
                "events": self.events,
                "config": {
                    "detector": self.detector_config.calibration_name,
                    "frame": [self.detector_config.frame_width, self.detector_config.frame_height],
                    "lanes": list(self.detector_config.lanes),
                    "timing_roi": list(self.detector_config.timing_roi),
                    "arc_roi": list(self.detector_config.arc_roi),
                },
                "last_frame": {
                    "pts_ns": detection.pts_ns if detection else None,
                    "labels": [
                        {
                            "grade": label.grade.value,
                            "position": label.position.value,
                            "lane": label.lane,
                            "confidence": round(label.confidence, 4),
                            "bbox": list(label.bbox),
                        }
                        for label in (detection.labels if detection else ())
                    ],
                    "timing": (
                        None
                        if detection is None or detection.timing is None
                        else {
                            "direction": detection.timing.direction.value,
                            "confidence": round(detection.timing.confidence, 4),
                        }
                    ),
                    "abstained": bool(detection.abstained) if detection else None,
                    "reason": detection.reason if detection else None,
                },
                "tracker": {
                    "events": len(tracker_events),
                    "active": len(self.tracker.active_events()),
                    "rewinds": self.tracker.rewinds,
                },
                "recent_events": list(self._event_log),
                "recent_rewards": list(self._reward_log),
                "reward": self.reward.summary(),
                "errors": list(self.errors),
            }

    def reset(self) -> None:
        with self._lock:
            self.tracker = JudgementTracker(self.tracker_config)
            self.reward.reset()
            self.frames = 0
            self.events = 0
            self.errors.clear()
            self.last_detection = None
            self.last_events = []
            self.last_rewards = []
            self._event_log.clear()
            self._reward_log.clear()
            self._last_frame_recv_ns = None
            self._blank_observed_since_ns = None


def create_realtime_hook(**kwargs: Any) -> RealtimeJudgementHook:
    """Factory discovered by ``flyarcaea.realtime.judgement.load_judgement_hook``."""

    return RealtimeJudgementHook(**kwargs)


create_hook = create_realtime_hook
JudgementRuntime = RealtimeJudgementHook


__all__ = [
    "RealtimeJudgementHook",
    "JudgementRuntime",
    "create_realtime_hook",
    "create_hook",
]
