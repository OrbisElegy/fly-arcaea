"""Causal RGB track observations for discrete light-blue arc-tap cuboids."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import hypot
from numbers import Integral

import numpy as np

from .models import Point

try:
    import cv2 as _cv2
except ImportError:  # This opt-in detector uses the realtime extra.
    _cv2 = None


PixelBox = tuple[int, int, int, int]
_HISTORY_SIZE = 5
_MAX_GAP_NS = 67_000_000
_MAX_BRIDGED_GAP_NS = 120_000_000
_MAX_BRIDGE_SAMPLES = 2
_SECONDS_NS = 1_000_000_000
_CLOSE_KERNEL = np.ones((5, 7), dtype=np.uint8)
# 5 * (B - G) >= 2 * (G - R), using an unsigned comparison without overflow.
_MIN_BLUE_DIFFERENCE = ((2 * np.arange(256, dtype=np.uint16) + 4) // 5).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class ArcTapSample:
    """One RGB measurement in native pixels; bounding-box right/bottom are exclusive."""

    source_pts_ns: int
    xy_px: Point
    bbox_xyxy_px: PixelBox

    @property
    def pts_ns(self) -> int:
        return self.source_pts_ns

    @property
    def width_px(self) -> float:
        return float(self.bbox_xyxy_px[2] - self.bbox_xyxy_px[0])

    @property
    def height_px(self) -> float:
        return float(self.bbox_xyxy_px[3] - self.bbox_xyxy_px[1])


@dataclass(frozen=True, slots=True)
class ArcTapObservation(ArcTapSample):
    """Latest measured geometry and an ordered, immutable snapshot of recent samples.

    Fresh means the current frame supplied the sample. Confirmed means the
    measured history passes the short movement and expansion check.
    """

    track_id: int
    history: tuple[ArcTapSample, ...]
    fresh: bool
    confirmed: bool


def _detect(
    image_rgb: np.ndarray, pts_ns: int, edge_rejections: list[ArcTapSample] | None = None
) -> list[ArcTapSample]:
    red, green, blue = _cv2.split(image_rgb)
    # Saturated subtraction is safe because both differences have positive minima.
    green_over_red = _cv2.subtract(green, red)
    blue_over_green = _cv2.subtract(blue, green)
    min_blue = _cv2.LUT(green_over_red, _MIN_BLUE_DIFFERENCE)
    body = ((blue >= 110) & (green_over_red >= 12) & (blue_over_green >= 14)
            & (blue_over_green >= min_blue))
    closed = _cv2.morphologyEx(body.astype(np.uint8), _cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    _, labels, stats, _ = _cv2.connectedComponentsWithStats(closed, connectivity=8)
    samples = []
    for index, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if not (width >= 20 and height >= 4 and 2.45 * height <= width <= 10 * height
                and area >= 0.58 * width * height):
            continue
        # Use the middle face so beveled corners do not bias the edge fit.
        inset = width // 7
        patch = labels[top:top + height, left + inset:left + width - inset] == index
        columns = np.flatnonzero(patch.any(axis=0))
        if len(columns) < patch.shape[1] * 0.9:
            continue
        stripe = patch[:, columns]
        upper = np.argmax(stripe, axis=0)
        lower = height - 1 - np.argmax(stripe[::-1], axis=0)
        if np.median(lower - upper) < max(2, 0.55 * height):
            continue
        x = columns - columns.mean()
        rows = np.stack((upper, lower))
        offsets = rows.mean(axis=1)
        slopes = (rows @ x) / (x @ x)
        steepness = np.max(np.abs(slopes))
        divergence = abs(slopes[1] - slopes[0])
        accepted_edges = steepness <= 0.12 and divergence <= 0.07
        if not accepted_edges and (edge_rejections is None or steepness > 0.15 or divergence > 0.10):
            continue
        residuals = np.abs(rows - offsets[:, None] - slopes[:, None] * x)
        if np.max(np.quantile(residuals, 0.90, axis=1)) > max(1.5, 0.17 * height):
            continue
        center = (float(left + (width - 1) / 2), float(top + offsets.mean()))
        box = (int(left), int(top), int(left + width), int(top + height))
        sample = ArcTapSample(pts_ns, center, box)
        if accepted_edges:
            samples.append(sample)
        elif edge_rejections is not None:
            edge_rejections.append(sample)
    return samples


def _distance(first: Point, second: Point) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


@dataclass(slots=True)
class _Track:
    history: deque[ArcTapSample]
    bridge: ArcTapSample | None = None
    bridged_frames: int = 0

    def position_for_association(self, pts_ns: int) -> Point:
        first, last = self.history[0], self.history[-1]
        if first.source_pts_ns == last.source_pts_ns:
            return last.xy_px
        scale = (pts_ns - last.source_pts_ns) / (last.source_pts_ns - first.source_pts_ns)
        x, y = last.xy_px
        return x + scale * (x - first.xy_px[0]), y + scale * (y - first.xy_px[1])

    def confirmed(self) -> bool:
        first, last = self.history[0], self.history[-1]
        return (len(self.history) >= 3 and _distance(first.xy_px, last.xy_px) >= 8
                and last.width_px >= 1.02 * first.width_px)

    def can_associate(self, pts_ns: int) -> bool:
        age = pts_ns - self.history[-1].source_pts_ns
        return age <= _MAX_GAP_NS or (self.bridge is not None and age <= _MAX_BRIDGED_GAP_NS
                                     and pts_ns - self.bridge.source_pts_ns <= _MAX_GAP_NS)

    def fits_continuity(self, sample: ArcTapSample) -> bool:
        previous, last = self.history[-2], self.history[-1]
        elapsed = (sample.source_pts_ns - last.source_pts_ns) / (last.source_pts_ns - previous.source_pts_ns)
        expected = (last.xy_px[0] + elapsed * (last.xy_px[0] - previous.xy_px[0]),
                    last.xy_px[1] + elapsed * (last.xy_px[1] - previous.xy_px[1]))
        # Weak components bound the observed scale, while the motion estimate
        # remains anchored to verified measurements.
        recent = self.bridge or last
        return (_distance(expected, sample.xy_px) <= max(10.0, min(24.0, 0.30 * last.width_px))
                and 0.92 <= sample.width_px / recent.width_px <= 1.35
                and 0.65 <= sample.height_px / recent.height_px <= 1.60)

    def observation(self, track_id: int, pts_ns: int) -> ArcTapObservation:
        last = self.history[-1]
        return ArcTapObservation(
            source_pts_ns=last.source_pts_ns,
            xy_px=last.xy_px,
            bbox_xyxy_px=last.bbox_xyxy_px,
            track_id=track_id,
            history=tuple(self.history),
            fresh=last.source_pts_ns == pts_ns,
            confirmed=self.confirmed(),
        )


class ArcTapTracker:
    """Find cuboids at any image height and associate only past/current RGB measurements."""

    def __init__(self, *, bridge_edge_rejections: bool = False) -> None:
        if _cv2 is None:
            raise RuntimeError("Arc-tap tracking requires OpenCV from the realtime extra")
        self._bridge_edge_rejections = bridge_edge_rejections
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._last_pts_ns: int | None = None
        self._frame_size: tuple[int, int] | None = None

    def reset(self) -> None:
        """Clear the recording epoch without reusing track IDs."""
        self._tracks.clear()
        self._last_pts_ns = None
        self._frame_size = None

    def observe(self, image_rgb: np.ndarray, pts_ns: int) -> tuple[ArcTapObservation, ...]:
        """Return observations through a strictly increasing native frame timestamp.

        A brief miss returns the previous measurement with fresh=False. No
        observation receives the newer timestamp until the image supplies a match.
        With edge continuity enabled, weak evidence can keep an existing
        confirmed ID associable without updating the returned measurement.
        """
        if (not isinstance(pts_ns, Integral) or isinstance(pts_ns, bool) or pts_ns < 0
                or (self._last_pts_ns is not None and pts_ns <= self._last_pts_ns)
                or not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8
                or image_rgb.ndim != 3 or image_rgb.shape[2] != 3
                or min(image_rgb.shape[:2]) < 4):
            return ()
        pts_ns = int(pts_ns)
        frame_size = image_rgb.shape[:2]
        if self._frame_size is not None and self._frame_size != frame_size:
            self._tracks.clear()
        self._frame_size = frame_size
        self._last_pts_ns = pts_ns
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if track.can_associate(pts_ns)
        }
        edge_rejections = [] if self._bridge_edge_rejections else None
        samples = _detect(image_rgb, pts_ns, edge_rejections)
        assignments = self._associate(samples, pts_ns)
        if edge_rejections is not None:
            self._extend_continuity(samples, edge_rejections, assignments, pts_ns)
        for index, sample in enumerate(samples):
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._tracks[track_id] = _Track(deque(maxlen=_HISTORY_SIZE))
            track = self._tracks[track_id]
            track.history.append(sample)
            track.bridge = None
            track.bridged_frames = 0
        return tuple(track.observation(track_id, pts_ns) for track_id, track in self._tracks.items())

    def _associate(self, samples: list[ArcTapSample], pts_ns: int) -> dict[int, int]:
        pairings = []
        for track_id, track in self._tracks.items():
            last = track.history[-1]
            if pts_ns - last.source_pts_ns > _MAX_GAP_NS:
                continue
            limit = 13 + 1800 * (pts_ns - last.source_pts_ns) / _SECONDS_NS
            estimate = track.position_for_association(pts_ns)
            for index, sample in enumerate(samples):
                distance = _distance(estimate, sample.xy_px)
                ratio = sample.width_px / last.width_px
                if distance <= limit and 0.72 <= ratio <= 1.42:
                    cost = distance + 0.12 * abs(sample.width_px - last.width_px)
                    pairings.append((cost, track_id, index))
        used_tracks = set()
        assignments = {}
        for _, track_id, index in sorted(pairings):
            if track_id not in used_tracks and index not in assignments:
                assignments[index] = track_id
                used_tracks.add(track_id)
        return assignments

    def _extend_continuity(
        self, samples: list[ArcTapSample], edge_rejections: list[ArcTapSample], assignments: dict[int, int], pts_ns: int
    ) -> None:
        if len(assignments) == len(self._tracks):
            return
        if not edge_rejections and not any(track.bridge is not None for track in self._tracks.values()):
            return
        confirmed_tracks = [(track_id, track) for track_id, track in self._tracks.items() if track.confirmed()]
        candidates = samples + edge_rejections
        possible = [tuple(track_id for track_id, track in confirmed_tracks if track.fits_continuity(sample))
                    for sample in candidates]
        counts = Counter(track_id for ids in possible for track_id in ids)
        verified_ids = set(assignments.values())
        bridged_ids = set()
        for index, ids in enumerate(possible):
            if len(ids) != 1:
                continue
            (track_id,) = ids
            if counts[track_id] != 1 or track_id in verified_ids:
                continue
            track = self._tracks[track_id]
            if index < len(samples):
                if index not in assignments and track.bridge is not None:
                    assignments[index] = track_id
                    verified_ids.add(track_id)
            elif track.bridged_frames < _MAX_BRIDGE_SAMPLES:
                track.bridge = candidates[index]
                track.bridged_frames += 1
                bridged_ids.add(track_id)

        # Once ordinary grace has elapsed, an absent or ambiguous frame cannot
        # retain an ID solely on the strength of earlier weak evidence.
        for track_id, track in list(self._tracks.items()):
            if track_id in verified_ids or track_id in bridged_ids:
                continue
            track.bridge = None
            if pts_ns - track.history[-1].source_pts_ns > _MAX_GAP_NS:
                del self._tracks[track_id]
