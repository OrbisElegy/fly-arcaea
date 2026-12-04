"""Portable, dependency-free result types for the perception package.

All coordinates are normalized to the *full input image* unless a field name
explicitly says ``px``.  ``x`` grows to the right, ``y`` grows downward.
Velocities are normalized image units per second.  Times are seconds relative
to the first PTS (vision) or the first audio sample (audio).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal


Point = tuple[float, float]
BBox = tuple[float, float, float, float]  # normalized x0, y0, x1, y1 (x1/y1 exclusive)
Kind = Literal["note", "hold", "arc", "arctap"]
TimingSource = Literal["none", "vision", "audio_refined"]
TargetState = Literal["none", "active", "vanished"]


def _finite_point(point: Point, name: str) -> None:
    if len(point) != 2 or any(not isfinite(float(value)) for value in point):
        raise ValueError(f"{name} must be a finite (x, y) pair")


@dataclass(frozen=True, slots=True)
class NoteTrack:
    """A floor note/hold, or other compact note, tracked causally.

    ``hold_active`` is set once a floor overlay has persisted long enough and
    occupies a substantial vertical band.  The same ``track_id`` is retained
    through the note -> hold transition and until release.
    """

    track_id: int
    xy: Point
    bbox: BBox
    velocity: Point
    color: str
    zone: str
    eta_s: float | None
    target_xy: Point | None
    confidence: float
    detection_confidence: float
    age_s: float
    hits: int
    misses: int
    approaching: bool
    kind: Kind = "note"
    lane: int | None = None
    hold_active: bool = False
    hold_start_s: float | None = None
    hold_duration_s: float | None = None
    contact_xy: Point | None = None

    def __post_init__(self) -> None:
        _finite_point(self.xy, "xy")
        _finite_point(self.velocity, "velocity")
        if self.target_xy is not None:
            _finite_point(self.target_xy, "target_xy")
        if self.contact_xy is not None:
            _finite_point(self.contact_xy, "contact_xy")


@dataclass(frozen=True, slots=True)
class ArcTrack:
    """An elongated (arc/ribbon) detection tracked causally through time.

    ``points`` is a compact centerline estimate ordered along the component's
    major axis.  ``touch_path`` is ordered from the farther path end toward the
    judgement line and should be followed as a touch route, not treated as a
    single note.  Both are derived from the current frame only, not from a chart.
    """

    track_id: int
    xy: Point
    bbox: BBox
    velocity: Point
    color: str
    zone: str
    points: tuple[Point, ...]
    touch_path: tuple[Point, ...]
    eta_s: float | None
    target_xy: Point | None
    confidence: float
    detection_confidence: float
    age_s: float
    hits: int
    misses: int
    approaching: bool

    def __post_init__(self) -> None:
        _finite_point(self.xy, "xy")
        _finite_point(self.velocity, "velocity")
        if self.target_xy is not None:
            _finite_point(self.target_xy, "target_xy")
        for point in self.points:
            _finite_point(point, "arc point")
        for point in self.touch_path:
            _finite_point(point, "touch path point")


@dataclass(frozen=True, slots=True)
class VanishedTrack:
    """A stable track ID that disappeared from this frame's detections.

    Vision emits this once when a track exceeds the miss budget.  A controller
    should release any touch associated with ``track_id``.
    """

    track_id: int
    kind: Kind
    last_xy: Point
    last_seen_s: float
    misses: int
    reason: str = "missed"
    lane: int | None = None
    hold_start_s: float | None = None
    hold_duration_s: float | None = None

    def __post_init__(self) -> None:
        _finite_point(self.last_xy, "last_xy")


@dataclass(frozen=True, slots=True)
class Target:
    """Actionable spatial target plus its visual ETA to the judgement line."""

    track_id: int
    kind: Kind
    target_xy: Point
    eta_s: float | None
    confidence: float
    zone: str
    color: str
    lane: int | None = None
    hold_active: bool = False
    hold_start_s: float | None = None
    hold_duration_s: float | None = None

    def __post_init__(self) -> None:
        _finite_point(self.target_xy, "target_xy")


@dataclass(frozen=True, slots=True)
class VisionFrame:
    """One causal vision result.  No future frame was consulted."""

    pts_ns: int
    time_s: float
    notes: tuple[NoteTrack, ...]
    arcs: tuple[ArcTrack, ...]
    targets: tuple[Target, ...]
    detections: int
    dropped_detections: int
    processing_shape: tuple[int, int]  # (height, width) after downscale
    vanished: tuple[VanishedTrack, ...] = ()
    judgement_line: tuple[Point, Point] | None = None
    line_confidence: float = 0.0
    # Calibrated zero-based lanes with positive visual vacancy evidence.
    # None means the current frame could not support the check.
    clear_floor_lanes: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One causal audio result.

    ``beat_phase`` is in [0, 1): the fraction of the current beat period that
    has elapsed since the most recent estimated beat.  The next beat occurs in
    ``next_beat_s`` seconds (or is ``None`` when no confident grid exists).
    ``onsets_s``/``new_onsets_s`` are estimates of transient *centre* times in
    the audio stream clock.
    """

    sequence: int
    t_s: float
    sample_rate: int
    pts_ns: int | None
    next_beat_pts_ns: int | None
    onset_strength: float
    new_onsets_s: tuple[float, ...]
    onsets_s: tuple[float, ...]
    chroma: tuple[float, ...]
    bpm: float | None
    beat_phase: float
    next_beat_s: float | None
    beat_confidence: float
    confident: bool
    rms_dbfs: float
    silent: bool
    updated: bool
    clock_reset: bool = False
    new_onsets_pts_ns: tuple[int, ...] = ()
    onsets_pts_ns: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Action:
    """A gated touch intent.  The controller, not this package, sends input."""

    pts_ns: int
    time_s: float
    target_xy: Point | None
    eta_s: float | None
    touch_pts_ns: int | None
    touch_time_s: float | None
    confidence: float
    gated: bool
    reason: str
    timing_source: TimingSource
    kind: Kind | None
    track_id: int | None
    audio_confident: bool
    vision_targets: int
    audio_pts_ns: int | None = None
    target_state: TargetState = "none"
    touch_path: tuple[Point, ...] = ()
    cancelled_track_ids: tuple[int, ...] = ()
    lane: int | None = None
    hold_active: bool = False
    hold_start_s: float | None = None
    hold_duration_s: float | None = None
    line_confidence: float = 0.0

    def __post_init__(self) -> None:
        if self.target_xy is not None:
            _finite_point(self.target_xy, "target_xy")
        for point in self.touch_path:
            _finite_point(point, "action touch path point")


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Small immutable description attached to a calibration object."""

    version: int
    zone_names: tuple[str, ...]
    palette_names: tuple[str, ...]
    judgement_line: tuple[Point, Point]
    inferred_zones: bool
