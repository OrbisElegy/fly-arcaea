"""Public value types for the standalone game-judgement observer.

Nothing in this module knows about the touch controller, the neural runtime, or
the chart.  A judgement exists here only because a frame showed one.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any


class Grade(str, Enum):
    PURE = "PURE"
    FAR = "FAR"
    LOST = "LOST"


class Direction(str, Enum):
    EARLY = "EARLY"
    LATE = "LATE"


class Position(str, Enum):
    FLOOR = "floor"
    ARC = "arc"


@dataclass(frozen=True, slots=True)
class HueRange:
    """One colour class expressed as hue bands plus saturation/value floors."""

    hue: tuple[tuple[float, float], ...]
    min_saturation: float
    min_value: float

    def contains(self, hue: Any, saturation: Any, value: Any) -> Any:
        """Return a boolean array for the HSV inputs (numpy or scalars)."""

        mask = None
        for low, high in self.hue:
            band = (hue >= low) & (hue <= high)
            mask = band if mask is None else (mask | band)
        if mask is None:  # pragma: no cover - configuration must supply a band
            raise ValueError("HueRange needs at least one hue band")
        return mask & (saturation >= self.min_saturation) & (value >= self.min_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hue": [list(band) for band in self.hue],
            "min_saturation": float(self.min_saturation),
            "min_value": float(self.min_value),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HueRange":
        return cls(
            hue=tuple((float(a), float(b)) for a, b in data["hue"]),
            min_saturation=float(data["min_saturation"]),
            min_value=float(data["min_value"]),
        )


@dataclass(frozen=True, slots=True)
class ColourProfile:
    """Floor/timing colours and the more permissive arc colours."""

    floor: dict[str, HueRange]
    arc: dict[str, HueRange]

    def to_dict(self) -> dict[str, Any]:
        return {
            "floor": {key: value.to_dict() for key, value in self.floor.items()},
            "arc": {key: value.to_dict() for key, value in self.arc.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColourProfile":
        return cls(
            floor={key: HueRange.from_dict(value) for key, value in data["floor"].items()},
            arc={key: HueRange.from_dict(value) for key, value in data["arc"].items()},
        )


@dataclass(frozen=True, slots=True)
class LabelCandidate:
    """A single visible PURE/FAR/LOST word candidate in one frame."""

    grade: Grade
    confidence: float
    bbox: tuple[int, int, int, int]
    position: Position
    lane: int | None = None
    metrics: dict[str, float] = field(default_factory=dict, compare=False)

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bbox
        return (x + width / 2.0, y + height / 2.0)

    def with_direction(self) -> "LabelCandidate":  # pragma: no cover - compatibility
        return replace(self)


@dataclass(frozen=True, slots=True)
class TimingCue:
    """The currently visible EARLY/LATE centre-screen text."""

    direction: Direction
    confidence: float
    bbox: tuple[int, int, int, int]
    metrics: dict[str, float] = field(default_factory=dict, compare=False)


@dataclass(frozen=True, slots=True)
class FrameDetection:
    """Detector result for exactly one frame, keyed by media PTS."""

    pts_ns: int
    labels: tuple[LabelCandidate, ...] = ()
    timing: TimingCue | None = None
    frame_size: tuple[int, int] = (0, 0)
    abstained: bool = False
    reason: str | None = None

    @property
    def has_labels(self) -> bool:
        return bool(self.labels)


@dataclass(frozen=True, slots=True)
class JudgementEvent:
    """A de-duplicated judgement assembled from one or more overlay frames."""

    event_id: int
    grade: Grade
    position: Position
    confidence: float
    start_pts_ns: int
    last_seen_pts_ns: int
    frame_count: int
    lane: int | None = None
    direction: Direction | None = None
    direction_confidence: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    revision: int = 0
    metrics: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def duration_ms(self) -> float:
        return (self.last_seen_pts_ns - self.start_pts_ns) / 1e6

    def revised(
        self,
        *,
        direction: Direction | None = None,
        direction_confidence: float | None = None,
        last_seen_pts_ns: int | None = None,
        frame_count: int | None = None,
        confidence: float | None = None,
        bbox: tuple[int, int, int, int] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> "JudgementEvent":
        merged = dict(self.metrics)
        if metrics:
            merged.update(metrics)
        return replace(
            self,
            direction=self.direction if direction is None else direction,
            direction_confidence=(
                self.direction_confidence if direction_confidence is None else direction_confidence
            ),
            last_seen_pts_ns=(
                self.last_seen_pts_ns if last_seen_pts_ns is None else int(last_seen_pts_ns)
            ),
            frame_count=self.frame_count if frame_count is None else int(frame_count),
            confidence=self.confidence if confidence is None else float(confidence),
            bbox=self.bbox if bbox is None else bbox,
            revision=self.revision + 1,
            metrics=merged,
        )


@dataclass(frozen=True, slots=True)
class TapRecord:
    """One touch actually emitted by the realtime controller."""

    contact_id: int
    sent_host_ns: int
    x_norm: float
    y_norm: float
    lane: int | None = None
    phase: str = "down"
    kind: str = ""
    action_id: int | None = None
    bias_ms: float = 0.0
    event_error_ms: float | None = None
    shadow: bool = False
    blank_tap_eligible: bool = False
    blank_tap_candidate: bool = False


@dataclass(frozen=True, slots=True)
class RewardResult:
    """Typed reward for one (possibly revised) judgement event."""

    event_id: int
    revision: int
    grade: Grade
    direction: Direction | None
    confidence: float
    scalar: float
    attributed: bool
    contact_id: int | None
    tap_age_ms: float | None
    timing_bias_delta_ms: float
    timing_bias_ms: float
    timing_updated: bool
    reason: str
    unassigned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "revision": self.revision,
            "grade": self.grade.value,
            "direction": self.direction.value if self.direction else None,
            "confidence": round(self.confidence, 4),
            "scalar": round(self.scalar, 4),
            "attributed": self.attributed,
            "contact_id": self.contact_id,
            "tap_age_ms": None if self.tap_age_ms is None else round(self.tap_age_ms, 3),
            "timing_bias_delta_ms": round(self.timing_bias_delta_ms, 4),
            "timing_bias_ms": round(self.timing_bias_ms, 4),
            "timing_updated": self.timing_updated,
            "reason": self.reason,
            "unassigned": self.unassigned,
        }
