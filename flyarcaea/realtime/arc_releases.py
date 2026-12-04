"""Identify a physical lift followed by the same still-playable sky arc."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from .clock import MediaClock


MIN_CONTINUATION_NS = 150_000_000
MAX_FRAME_GAP_NS = 110_000_000


@dataclass(frozen=True, slots=True)
class ArcRelease:
    contact_id: int
    sent_host_ns: int
    pts_ns: int
    track_id: int
    color: str


class ArcReleaseEvidence:
    """Require fresh, continuous geometric evidence on both sides of the lift."""

    def __init__(self) -> None:
        self.frames: deque[tuple[int, dict[tuple[int, str], tuple[float, float]]]] = deque(maxlen=24)
        self.pending: dict[tuple[int, int], ArcRelease] = {}

    def clear(self) -> None:
        self.frames.clear()
        self.pending.clear()

    def consider(self, record: dict[str, Any], clock: MediaClock) -> str:
        if (
            record.get("shadow")
            or record.get("phase") != "up"
            or record.get("target_kind") != "arc"
            or record.get("release_mode") not in (None, "pointer")
        ):
            return "not_physical_arc_lift"
        if len(self.frames) < 2:
            return "insufficient_history"
        track_key = record.get("track_key")
        color = record.get("arc_color")
        sent, contact = record.get("sent_host_ns"), record.get("contact_id")
        if (
            not isinstance(track_key, (tuple, list)) or len(track_key) != 2
            or track_key[0] != "arc" or not isinstance(track_key[1], int)
            or not isinstance(color, str) or not color
            or not isinstance(sent, int) or not isinstance(contact, int)
        ):
            return "missing_lift_provenance"
        pts = clock.to_media_ns(sent)
        previous, latest = self.frames[-2], self.frames[-1]
        if pts is None:
            return "no_media_clock"
        if (
            not 0 <= pts - latest[0] <= MAX_FRAME_GAP_NS
            or latest[0] - previous[0] > MAX_FRAME_GAP_NS
        ):
            return "stale_pre_lift_frames"
        key = track_key[1], color
        a, b = previous[1].get(key), latest[1].get(key)
        if a is None or b is None:
            return "track_not_playable_before_lift"
        x, y = record.get("x"), record.get("y")
        if (
            not isinstance(x, (float, int)) or not isinstance(y, (float, int))
            or not self._plausible(a, b, latest[0] - previous[0])
            or not math.dist((x, y), b) <= 0.14
        ):
            return "pre_lift_path_mismatch"
        if len(self.pending) >= 16:
            return "pending_limit"
        self.pending[(contact, sent)] = ArcRelease(contact, sent, pts, key[0], color)
        return "awaiting_continuation"

    def observe(self, frame: Any) -> list[ArcRelease]:
        pts = int(frame.pts_ns)
        if self.frames and pts <= self.frames[-1][0]:
            return []
        tracked = {
            (arc.track_id, arc.color) for arc in getattr(frame, "arcs", ())
            if arc.misses == 0 and arc.hits >= 3 and len(arc.touch_path) >= 2
        }
        playable = {
            (target.track_id, target.color): target.target_xy for target in getattr(frame, "targets", ())
            if target.kind == "arc" and target.eta_s is not None and 0.0 <= target.eta_s <= 0.060
            and (target.track_id, target.color) in tracked
        }
        self.frames.append((pts, playable))
        confirmed = []
        for key, release in list(self.pending.items()):
            if pts - release.pts_ns >= MIN_CONTINUATION_NS:
                del self.pending[key]
                if self._continued(release):
                    confirmed.append(release)
        return confirmed

    def _continued(self, release: ArcRelease) -> bool:
        key = release.track_id, release.color
        before = next((sample for sample in reversed(self.frames) if sample[0] <= release.pts_ns), None)
        after = [sample for sample in self.frames if sample[0] > release.pts_ns]
        if before is None or key not in before[1] or len(after) < 2:
            return False
        if any(key not in sample[1] for sample in after):
            return False
        return all(
            0 < right[0] - left[0] <= MAX_FRAME_GAP_NS
            and self._plausible(left[1][key], right[1][key], right[0] - left[0])
            for left, right in zip((before, *after), after)
        )

    @staticmethod
    def _plausible(start: tuple[float, float], end: tuple[float, float], elapsed_ns: int) -> bool:
        return math.dist(start, end) <= 0.08 + 2.5 * elapsed_ns / 1e9
