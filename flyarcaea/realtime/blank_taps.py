"""Evidence for a small penalty on physical empty-floor taps."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from typing import Any

from .clock import MediaClock


WINDOW_NS = 220_000_000
NEAR_NOTE_NS = 250_000_000
MAX_SAMPLE_GAP_NS = 110_000_000


@dataclass(frozen=True, slots=True)
class BlankTap:
    contact_id: int
    sent_host_ns: int
    pts_ns: int
    lane: int


class BlankTapEvidence:
    """Confirm an empty lane using clear frames on both sides of the tap."""

    def __init__(self, lane_edges: Any) -> None:
        self.lane_edges = tuple(float(edge) for edge in lane_edges)
        self.frames: deque[Any] = deque(maxlen=36)
        self.pending: deque[BlankTap] = deque(maxlen=32)

    def clear(self) -> None:
        self.frames.clear()
        self.pending.clear()

    def consider(self, record: dict[str, Any], clock: MediaClock) -> None:
        if (
            record.get("shadow")
            or record.get("phase") != "down"
            or record.get("target_kind") not in ("note", "tap")
            or not self.frames
        ):
            return
        sent = record.get("sent_host_ns")
        x, y = record.get("x"), record.get("y")
        if not isinstance(sent, int) or not all(isinstance(v, (int, float)) for v in (x, y)):
            return
        pts = clock.to_media_ns(sent)
        latest = self.frames[-1]
        if pts is None or not 0 <= pts - latest.pts_ns <= MAX_SAMPLE_GAP_NS:
            return
        expected = record.get("vision_media_ns")
        if isinstance(expected, int) and abs(pts - expected) <= NEAR_NOTE_NS:
            return
        lane = self._lane_for_x(x)
        if lane is None or not self._at_line(latest.judgement_line, x, y):
            return
        contact_id = record.get("contact_id")
        if not isinstance(contact_id, int) or contact_id < 0:
            return
        tap = BlankTap(contact_id, sent, pts, lane)
        if tap not in self.pending:
            self.pending.append(tap)

    def observe(self, frame: Any) -> list[BlankTap]:
        if getattr(frame, "clear_floor_lanes", None) is None:
            self.clear()
            return []
        pts = int(frame.pts_ns)
        if self.frames and pts <= self.frames[-1].pts_ns:
            return []
        self.frames.append(frame)
        confirmed = []
        while self.pending and self.pending[0].pts_ns + WINDOW_NS <= pts:
            tap = self.pending.popleft()
            if self._clear_through_tap(tap):
                confirmed.append(tap)
        return confirmed

    def _clear_through_tap(self, tap: BlankTap) -> bool:
        start, end = tap.pts_ns - WINDOW_NS, tap.pts_ns + WINDOW_NS
        frames = [frame for frame in self.frames if frame.pts_ns >= start]
        if (
            not frames
            or frames[0].pts_ns > start + MAX_SAMPLE_GAP_NS
            or frames[-1].pts_ns > end + MAX_SAMPLE_GAP_NS
            or sum(frame.pts_ns < tap.pts_ns for frame in frames) < 2
            or sum(frame.pts_ns >= tap.pts_ns for frame in frames) < 2
        ):
            return False
        if any(right.pts_ns - left.pts_ns > MAX_SAMPLE_GAP_NS for left, right in zip(frames, frames[1:])):
            return False
        return all(
            tap.lane in frame.clear_floor_lanes and not self._near_note(frame, tap)
            for frame in frames
        )

    def _near_note(self, frame: Any, tap: BlankTap) -> bool:
        for note in (*frame.notes, *frame.targets):
            if getattr(note, "kind", "note") not in ("note", "hold", "tap"):
                continue
            lane = getattr(note, "lane", None)
            if lane is None:
                point = getattr(note, "target_xy", None)
                lane = None if point is None else self._lane_for_x(point[0])
            if lane is not None and lane != tap.lane:
                continue
            eta = getattr(note, "eta_s", None)
            if (
                getattr(note, "hold_active", False)
                or eta is None
                or not math.isfinite(eta)
                or abs(frame.pts_ns + eta * 1e9 - tap.pts_ns) <= NEAR_NOTE_NS
            ):
                return True
        return any(
            getattr(vanished, "kind", None) in ("note", "hold", "tap")
            and getattr(vanished, "lane", None) in (None, tap.lane)
            for vanished in getattr(frame, "vanished", ())
        )

    def _lane_for_x(self, x: float) -> int | None:
        lane = bisect_right(self.lane_edges, x) - 1
        if 0 <= lane < len(self.lane_edges) - 1:
            if self.lane_edges[lane] + 0.01 <= x <= self.lane_edges[lane + 1] - 0.01:
                return lane
        return None

    @staticmethod
    def _at_line(line: Any, x: float, y: float) -> bool:
        if line is None:
            return False
        (x0, y0), (x1, y1) = line
        if x1 <= x0 or not x0 <= x <= x1:
            return False
        line_y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return abs(y - line_y) <= 0.04
