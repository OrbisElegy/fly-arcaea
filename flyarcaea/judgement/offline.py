"""Offline video/image runner for the standalone judgement observer.

This module only reads an already-recorded A/V file.  It never touches ADB, the
emulator, the APK, or the network.  Use ``start_s`` to skip menus/account frames
in the reference capture; the detector itself only asserts what a frame shows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import DetectorConfig, TrackerConfig
from .detector import JudgementDetector
from .tracker import JudgementTracker
from .types import FrameDetection, Grade, JudgementEvent, Position, TimingCue


@dataclass(slots=True)
class VideoDetection:
    """Result of scanning one video."""

    path: str
    start_s: float
    end_s: float | None
    frames: int = 0
    frames_with_labels: int = 0
    timing_frames: int = 0
    abstained_frames: int = 0
    events: list[JudgementEvent] = field(default_factory=list)
    last_detection: FrameDetection | None = None
    errors: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        output = {
            "PURE": 0,
            "FAR": 0,
            "LOST": 0,
            "floor": 0,
            "arc": 0,
            "EARLY": 0,
            "LATE": 0,
        }
        for event in self.events:
            output[event.grade.value] += 1
            output[event.position.value] += 1
            if event.direction is not None:
                output[event.direction.value] += 1
        return output

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "frames": self.frames,
            "frames_with_labels": self.frames_with_labels,
            "timing_frames": self.timing_frames,
            "abstained_frames": self.abstained_frames,
            "counts": self.counts(),
            "events": [
                {
                    "event_id": event.event_id,
                    "grade": event.grade.value,
                    "direction": event.direction.value if event.direction else None,
                    "position": event.position.value,
                    "lane": event.lane,
                    "confidence": round(event.confidence, 4),
                    "start_pts_ns": event.start_pts_ns,
                    "last_seen_pts_ns": event.last_seen_pts_ns,
                    "duration_ms": round(event.duration_ms, 3),
                    "frames": event.frame_count,
                    "bbox": list(event.bbox),
                }
                for event in self.events
            ],
            "errors": self.errors,
        }


def _av():
    try:
        import av  # noqa: F401
    except ImportError as error:  # pragma: no cover - documented dependency
        raise RuntimeError(
            "PyAV is required for offline video detection; install av==19.0.2"
        ) from error
    return av


def _pts_ns(frame: Any, stream: Any) -> int:
    if frame.pts is not None:
        return int(round(float(frame.pts) * float(stream.time_base) * 1e9))
    return int(round(float(frame.time or 0.0) * 1e9))


def iter_video_frames(
    path: str | Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield ``(rgb, pts_ns)`` from a recorded video without any device I/O."""

    av = _av()
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        if start_s > 0:
            try:
                container.seek(int(start_s * 1_000_000))
            except Exception:
                pass
        for frame in container.decode(stream):
            pts_ns = _pts_ns(frame, stream)
            pts_s = pts_ns / 1e9
            if pts_s + 1e-9 < start_s:
                continue
            if end_s is not None and pts_s > end_s + 1e-9:
                break
            yield frame.to_ndarray(format="rgb24"), pts_ns
    finally:
        container.close()


def decode_image(path: str | Path) -> np.ndarray:
    """Decode one PNG/JPEG/etc. to an RGB uint8 array using PyAV."""

    av = _av()
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        frame = next(container.decode(stream))
        return frame.to_ndarray(format="rgb24")
    finally:
        container.close()


def detect_video(
    path: str | Path,
    *,
    detector_config: DetectorConfig | None = None,
    tracker_config: TrackerConfig | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    progress: Any = None,
) -> VideoDetection:
    """Scan a video and return de-duplicated, PTS-grouped judgement events."""

    detector = JudgementDetector(detector_config)
    tracker = JudgementTracker(tracker_config)
    result = VideoDetection(path=str(path), start_s=start_s, end_s=end_s)
    try:
        for rgb, pts_ns in iter_video_frames(path, start_s=start_s, end_s=end_s):
            detection = detector.detect(rgb, pts_ns)
            tracker.update(detection)
            result.frames += 1
            result.last_detection = detection
            if detection.labels:
                result.frames_with_labels += 1
            if detection.timing is not None:
                result.timing_frames += 1
            if detection.abstained:
                result.abstained_frames += 1
            if progress is not None and result.frames % 300 == 0:
                progress(result.frames)
        result.events = tracker.finish()
    except Exception as error:  # noqa: BLE001 - report, never crash a caller
        result.errors.append(f"{type(error).__name__}: {error}")
        result.events = tracker.finish()
    return result


def summarize_events(events: list[JudgementEvent]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for event in events:
        counts[event.grade.value] = counts.get(event.grade.value, 0) + 1
        counts[event.position.value] = counts.get(event.position.value, 0) + 1
        if event.direction is not None:
            counts[event.direction.value] = counts.get(event.direction.value, 0) + 1
    return {
        "events": len(events),
        "counts": counts,
        "labels": [
            {
                "event_id": event.event_id,
                "grade": event.grade.value,
                "direction": event.direction.value if event.direction else None,
                "position": event.position.value,
                "lane": event.lane,
                "start_s": event.start_pts_ns / 1e9,
                "end_s": event.last_seen_pts_ns / 1e9,
                "frames": event.frame_count,
                "confidence": round(event.confidence, 4),
            }
            for event in events
        ],
    }


__all__ = [
    "VideoDetection",
    "detect_video",
    "decode_image",
    "iter_video_frames",
    "summarize_events",
]
