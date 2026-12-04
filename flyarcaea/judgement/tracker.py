"""PTS-based grouping of repeated judgement overlay frames.

One displayed word is usually composited over many 60 Hz frames.  The tracker
collapses those frames into one :class:`JudgementEvent` using media PTS, matches
arc words by position, and attaches the centre-screen EARLY/LATE cue only to a
freshly started PURE/FAR.  LOST never receives a direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .config import TrackerConfig
from .types import (
    Direction,
    FrameDetection,
    Grade,
    JudgementEvent,
    LabelCandidate,
    Position,
    TimingCue,
)


@dataclass(slots=True)
class _Track:
    event_id: int
    grade: Grade
    position: Position
    lane: int | None
    start_pts_ns: int
    last_seen_pts_ns: int
    frame_count: int = 1
    hits: int = 1
    confirmed: bool = False
    confidence: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    direction: Direction | None = None
    direction_confidence: float = 0.0
    direction_emitted: bool = False
    direction_ambiguous: bool = False
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> tuple[Position, int | None, int]:
        return (self.position, self.lane, self.event_id)

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bbox
        return (x + width / 2.0, y + height / 2.0)


@dataclass(slots=True)
class _CueEpisode:
    direction: Direction
    start_pts_ns: int
    last_seen_pts_ns: int
    confidence: float
    frame_count: int = 1


class JudgementTracker:
    """Stateful event builder; call :meth:`update` once per decoded frame."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, _Track] = {}
        self._events: dict[int, JudgementEvent] = {}
        self._next_event_id = 1
        self._cue: _CueEpisode | None = None
        self._last_pts_ns: int | None = None
        self._frame_index = 0
        self._current_pts_ns = 0
        self.last_detection: FrameDetection | None = None
        self.rewinds = 0
        self.frames_without_labels = 0

    # ------------------------------------------------------------------ public
    def update(self, detection: FrameDetection) -> list[JudgementEvent]:
        """Consume one frame and return newly started or direction-revised events."""

        pts = int(detection.pts_ns)
        if self._last_pts_ns is not None and pts + 500_000_000 < self._last_pts_ns:
            self._reset_for_rewind(pts)
        self._last_pts_ns = pts
        self._frame_index += 1
        self._current_pts_ns = pts
        self.last_detection = detection
        if not detection.labels and detection.timing is None:
            self.frames_without_labels += 1

        self._observe_timing(detection.timing, pts)
        new_tracks: list[_Track] = []

        floor_candidates: dict[int, LabelCandidate] = {}
        for label in detection.labels:
            if label.position is Position.FLOOR and label.lane is not None:
                existing = floor_candidates.get(label.lane)
                if existing is None or label.confidence > existing.confidence:
                    floor_candidates[label.lane] = label
        arc_candidates = [label for label in detection.labels if label.position is Position.ARC]

        seen: set[int] = set()
        for lane in sorted(floor_candidates):
            candidate = floor_candidates[lane]
            track = self._find_floor(lane)
            if (
                track is not None
                and track.confirmed
                and track.grade is Grade.LOST
                and candidate.grade is not Grade.LOST
                and pts - track.last_seen_pts_ns
                <= int(self.config.lost_flip_guard_ms * 1e6)
            ):
                # The fading LOST word has a pink lower glow that can look like
                # PURE.  Keep the LOST visible until its hold expires instead of
                # inventing a fresh grade from the same overlay.
                seen.add(track.event_id)
                continue
            if track is None:
                track = self._start_track(candidate, Position.FLOOR, lane)
                if track.confirmed:
                    new_tracks.append(track)
            elif track.grade != candidate.grade:
                self._close_track(track)
                track = self._start_track(candidate, Position.FLOOR, lane)
                if track.confirmed:
                    new_tracks.append(track)
            else:
                if self._update_track(track, candidate, pts):
                    new_tracks.append(track)
            seen.add(track.event_id)

        for track in list(self._tracks.values()):
            if track.position is Position.FLOOR and track.event_id not in seen:
                if pts - track.last_seen_pts_ns > int(self.config.floor_hold_ms * 1e6):
                    self._close_track(track)

        matched_arc = self._update_arc_tracks(arc_candidates, pts, new_tracks)

        for track in list(self._tracks.values()):
            if track.position is Position.ARC and track.event_id not in matched_arc:
                if pts - track.last_seen_pts_ns > int(self.config.arc_hold_ms * 1e6):
                    self._close_track(track)
            elif track.position is Position.ARC and track.event_id in matched_arc:
                # `_update_arc_tracks` already refreshed the track; this branch is
                # only here to keep the close condition above explicit.
                pass

        emitted: list[JudgementEvent] = []
        for track in new_tracks:
            if track.grade is not Grade.LOST:
                assigned = self._maybe_assign_direction(track, pts)
                if assigned is not None:
                    track.direction = assigned.direction
                    track.direction_confidence = assigned.confidence
                    track.direction_emitted = True
            emitted.append(self._emit(track))

        # A timing cue can be composited one or two frames after the word (or
        # become legible later).  Revise a still-fresh PURE/FAR once.
        emitted.extend(self._revise_late_directions(pts))
        emitted.sort(key=lambda item: (item.event_id, item.revision))
        return emitted

    def finish(self, pts_ns: int | None = None) -> list[JudgementEvent]:
        """Close all active tracks and return every grouped event."""

        for track in list(self._tracks.values()):
            self._close_track(track)
        self._cue = None
        return sorted(self._events.values(), key=lambda item: (item.start_pts_ns, item.event_id))

    @property
    def events(self) -> list[JudgementEvent]:
        return sorted(self._events.values(), key=lambda item: (item.start_pts_ns, item.event_id))

    def active_events(self) -> list[JudgementEvent]:
        return [
            self._events[track.event_id]
            for track in sorted(self._tracks.values(), key=lambda item: item.start_pts_ns)
            if track.event_id in self._events
        ]

    # ------------------------------------------------------------------- floor
    def _find_floor(self, lane: int) -> _Track | None:
        for track in self._tracks.values():
            if track.position is Position.FLOOR and track.lane == lane:
                return track
        return None

    # --------------------------------------------------------------------- arc
    def _update_arc_tracks(
        self,
        candidates: list[LabelCandidate],
        pts: int,
        new_tracks: list[_Track],
    ) -> set[int]:
        matched: set[int] = set()
        available = [
            track
            for track in self._tracks.values()
            if track.position is Position.ARC and pts - track.last_seen_pts_ns <= int(self.config.arc_hold_ms * 1e6)
        ]
        for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
            best: _Track | None = None
            best_distance = float("inf")
            for track in available:
                if track.event_id in matched or track.grade != candidate.grade:
                    continue
                dx = track.center[0] - candidate.center[0]
                dy = track.center[1] - candidate.center[1]
                distance = (dx * dx + dy * dy) ** 0.5
                if distance <= self.config.arc_match_px and distance < best_distance:
                    best = track
                    best_distance = distance
            if best is not None:
                if self._update_track(best, candidate, pts):
                    new_tracks.append(best)
                matched.add(best.event_id)
            else:
                track = self._start_track(candidate, Position.ARC, None)
                if track.confirmed:
                    new_tracks.append(track)
                matched.add(track.event_id)
        return matched

    # ------------------------------------------------------------------- timing
    def _observe_timing(self, timing: TimingCue | None, pts: int) -> None:
        if timing is None:
            if self._cue is not None:
                if pts - self._cue.last_seen_pts_ns > int(self.config.direction_hold_ms * 1e6):
                    self._cue = None
            return
        confidence = float(timing.confidence)
        if self._cue is not None and self._cue.direction is timing.direction:
            self._cue.last_seen_pts_ns = pts
            self._cue.confidence = max(self._cue.confidence, confidence)
            self._cue.frame_count += 1
            return
        self._cue = _CueEpisode(
            direction=timing.direction,
            start_pts_ns=pts,
            last_seen_pts_ns=pts,
            confidence=confidence,
        )

    def _cue_is_fresh_for(self, track: _Track, pts: int) -> bool:
        cue = self._cue
        if cue is None:
            return False
        if cue.frame_count < int(self.config.timing_confirm_frames):
            return False
        if pts - cue.last_seen_pts_ns > int(self.config.direction_hold_ms * 1e6):
            return False
        early_limit = track.start_pts_ns - int(self.config.direction_pre_ms * 1e6)
        late_limit = track.start_pts_ns + int(self.config.direction_post_ms * 1e6)
        return early_limit <= cue.start_pts_ns <= late_limit

    def _maybe_assign_direction(self, track: _Track, pts: int) -> _CueEpisode | None:
        if track.grade is Grade.LOST or track.direction is not None:
            return None
        if not self._cue_is_fresh_for(track, pts):
            return None
        # More than one fresh word shares one global timing cue: the direction is
        # not attributable to either word, so leave both without a direction.
        # Floor words take precedence over arc ticks: a sky/arc word must not
        # steal the timing cue from an attributable floor judgement.
        competitors = [
            other
            for other in self._tracks.values()
            if other is not track
            and other.position is track.position
            and other.confirmed
            and other.grade is not Grade.LOST
            and other.direction is None
            and not other.direction_ambiguous
            and self._cue_is_fresh_for(other, pts)
        ]
        if track.position is Position.ARC and any(
            other.position is Position.FLOOR
            and other.confirmed
            and other.grade is not Grade.LOST
            and other.direction is None
            and not other.direction_ambiguous
            and self._cue_is_fresh_for(other, pts)
            for other in self._tracks.values()
        ):
            return None
        if competitors:
            track.direction_ambiguous = True
            for other in competitors:
                other.direction_ambiguous = True
            return None
        return self._cue

    def _revise_late_directions(self, pts: int) -> list[JudgementEvent]:
        revised: list[JudgementEvent] = []
        if self._cue is None:
            return revised
        candidates: list[_Track] = []
        for track in self._tracks.values():
            if (
                track.confirmed
                and track.grade is not Grade.LOST
                and track.direction is None
                and not track.direction_ambiguous
                and track.direction_emitted is False
                and self._cue_is_fresh_for(track, pts)
            ):
                candidates.append(track)
        if len(candidates) > 1:
            floor_candidates = [item for item in candidates if item.position is Position.FLOOR]
            if floor_candidates:
                candidates = floor_candidates
        if len(candidates) != 1:
            if len(candidates) > 1:
                for track in candidates:
                    track.direction_ambiguous = True
            return revised
        track = candidates[0]
        track.direction = self._cue.direction
        track.direction_confidence = self._cue.confidence
        track.direction_emitted = True
        revised.append(self._emit(track, revision=True))
        return revised

    # ------------------------------------------------------------------- tracks
    def _start_track(
        self,
        candidate: LabelCandidate,
        position: Position,
        lane: int | None,
    ) -> _Track:
        event_id = self._next_event_id
        self._next_event_id += 1
        track = _Track(
            event_id=event_id,
            grade=candidate.grade,
            position=position,
            lane=lane,
            start_pts_ns=int(self._current_pts_ns),
            last_seen_pts_ns=int(self._current_pts_ns),
            confidence=float(candidate.confidence),
            bbox=candidate.bbox,
            metrics=dict(candidate.metrics),
        )
        self._tracks[event_id] = track
        if int(self.config.confirm_frames) <= 1:
            track.confirmed = True
            self._events[event_id] = self._snapshot(track, revision=0)
        return track

    def _update_track(self, track: _Track, candidate: LabelCandidate, pts: int) -> bool:
        track.last_seen_pts_ns = int(pts)
        track.frame_count += 1
        track.hits += 1
        track.confidence = max(track.confidence, float(candidate.confidence))
        track.bbox = candidate.bbox
        track.metrics.update(candidate.metrics)
        newly_confirmed = False
        if not track.confirmed and track.hits >= int(self.config.confirm_frames):
            track.confirmed = True
            newly_confirmed = True
        if track.confirmed:
            prior = self._events.get(track.event_id)
            self._events[track.event_id] = self._snapshot(
                track, revision=0 if prior is None else prior.revision
            )
        return newly_confirmed

    def _close_track(self, track: _Track) -> None:
        if track.confirmed:
            prior = self._events.get(track.event_id)
            self._events[track.event_id] = self._snapshot(
                track, revision=0 if prior is None else prior.revision
            )
        self._tracks.pop(track.event_id, None)

    def _snapshot(self, track: _Track, *, revision: int) -> JudgementEvent:
        return JudgementEvent(
            event_id=track.event_id,
            grade=track.grade,
            position=track.position,
            confidence=float(track.confidence),
            start_pts_ns=int(track.start_pts_ns),
            last_seen_pts_ns=int(track.last_seen_pts_ns),
            frame_count=int(track.frame_count),
            lane=track.lane,
            direction=track.direction,
            direction_confidence=float(track.direction_confidence),
            bbox=track.bbox,
            revision=int(revision),
            metrics=dict(track.metrics),
        )

    def _emit(self, track: _Track, *, revision: bool = False) -> JudgementEvent:
        prior = self._events.get(track.event_id)
        next_revision = 0 if prior is None else prior.revision + (1 if revision else 0)
        event = self._snapshot(track, revision=next_revision)
        self._events[track.event_id] = event
        return event

    def _reset_for_rewind(self, pts: int) -> None:
        self.rewinds += 1
        for track in list(self._tracks.values()):
            self._close_track(track)
        self._cue = None
