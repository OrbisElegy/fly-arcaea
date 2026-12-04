"""Causal RGB screen perception for Arcaea-like falling-note scenes.

Pipeline per frame (all operations use only the current and previous frames):

1. optional block-mean downscale;
2. configurable RGB-prototype colour segmentation;
3. small binary open/close clean-up;
4. pure-NumPy run-length connected components;
5. compact-vs-elongated classification (note vs arc);
6. greedy constant-velocity track association and causal ETA projection.

There is no chart lookup and no game asset in this module.  The detector is a
heuristic tuned through calibration; see ``README.md`` for its limits.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from math import ceil, cos, exp, hypot, log, sin
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .calibration import Calibration, _deep_merge, _zone_mask_scanline, prepare_rgb
from .models import (
    ArcTrack,
    BBox,
    NoteTrack,
    Point,
    Target,
    VanishedTrack,
    VisionFrame,
)

try:  # Optional ABI3 acceleration; NumPy remains the required dependency.
    import cv2 as _cv2
except Exception:  # pragma: no cover - exercised by the fallback test matrix
    _cv2 = None


def opencv_available() -> bool:
    """Whether the optional OpenCV acceleration path can be imported."""

    return _cv2 is not None


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self) -> None:
        self.parent: list[int] = []

    def add(self) -> int:
        node = len(self.parent)
        self.parent.append(node)
        return node

    def find(self, node: int) -> int:
        parent = self.parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != node:
            parent[node], node = root, parent[node]
        return root

    def union(self, first: int, second: int) -> None:
        root_a = self.find(first)
        root_b = self.find(second)
        if root_a != root_b:
            self.parent[root_b] = root_a


@dataclass(slots=True)
class _Detection:
    kind: str
    xy: Point
    bbox: BBox  # normalized
    area: int
    color: str
    color_index: int
    zone: str
    elongation: float
    fill: float
    confidence: float
    component_index: int
    points: tuple[Point, ...] = ()
    lane: int | None = None
    contact_xy: Point | None = None
    hold_tail_of: int | None = None
    clipped_hold_of: int | None = None


@dataclass(slots=True)
class _TrackState:
    track_id: int
    kind: str
    color: str
    zone: str
    history: deque[tuple[float, float, float]]
    bbox: BBox
    xy: Point
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    first_t: float = 0.0
    last_seen: float = 0.0
    detection_confidence: float = 0.0
    points: tuple[Point, ...] = field(default_factory=tuple)
    fallback_arc_path: tuple[Point, ...] = ()
    arc_reappeared: bool = False
    lane: int | None = None
    contact_xy: Point | None = None
    hold_active: bool = False
    hold_start_s: float | None = None
    hold_candidate_since: float | None = None
    hold_head_since: float | None = None
    hold_head_y: float | None = None
    head_history: deque[tuple[float, float]] = field(default_factory=deque)


def _erode(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] &= mask[:-1, :]
    out[:-1, :] &= mask[1:, :]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    out[0, :] = False
    out[-1, :] = False
    out[:, 0] = False
    out[:, -1] = False
    return out


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _morph(mask: np.ndarray, open_iterations: int, close_iterations: int) -> np.ndarray:
    result = mask
    for _ in range(open_iterations):
        result = _dilate(_erode(result))
    for _ in range(close_iterations):
        result = _erode(_dilate(result))
    return result


def _downscale(image: np.ndarray, max_width: int, use_opencv: bool) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    if use_opencv and _cv2 is not None:
        new_width = int(max_width)
        new_height = max(2, int(round(height * new_width / width)))
        return _cv2.resize(
            image, (new_width, new_height), interpolation=_cv2.INTER_AREA
        )
    # Pure NumPy: repeated anti-aliased 2x2 averages.  This preserves note/arc
    # signal and is the fallback validated against the real fixture.
    current = image
    while current.shape[1] > max_width:
        h, w = current.shape[:2]
        if w // 2 < 2 or h // 2 < 2:
            break
        even = current[: h - (h % 2), : w - (w % 2)]
        current = (
            even[0::2, 0::2]
            + even[1::2, 0::2]
            + even[0::2, 1::2]
            + even[1::2, 1::2]
        ) * 0.25
    return current


def _palette_arrays(
    calibration: Calibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    palette = calibration.palette
    prototypes = np.asarray([entry["rgb"] for entry in palette], dtype=np.float32)
    tolerances = np.asarray([entry["tolerance"] for entry in palette], dtype=np.float32)
    minimum_saturation = np.asarray(
        [entry["min_saturation"] for entry in palette], dtype=np.float32
    )
    minimum_value = np.asarray(
        [entry["min_value"] for entry in palette], dtype=np.float32
    )
    return prototypes, tolerances, minimum_saturation, minimum_value


def _filter_morphology(
    labels: np.ndarray,
    color_confidence: np.ndarray,
    calibration: Calibration,
    *,
    use_opencv: bool,
) -> np.ndarray:
    open_iterations = int(calibration.detector["morph_open"])
    close_iterations = int(calibration.detector["morph_close"])
    if not open_iterations and not close_iterations:
        return labels
    palette_count = len(calibration.palette)
    min_conf = float(calibration.detector["min_color_confidence"])
    cleaned = np.zeros_like(labels)
    kernel = np.ones((3, 3), dtype=np.uint8) if use_opencv else None
    for index in range(1, palette_count + 1):
        mask = labels == index
        if not mask.any():
            continue
        # Morphological clean-up must not promote a barely-in-tolerance
        # background pixel into a note.
        mask &= color_confidence >= min(min_conf, 0.5)
        if use_opencv:
            mask_u8 = mask.astype(np.uint8)
            if open_iterations:
                mask_u8 = _cv2.morphologyEx(
                    mask_u8, _cv2.MORPH_OPEN, kernel, iterations=open_iterations
                )
            if close_iterations:
                mask_u8 = _cv2.morphologyEx(
                    mask_u8, _cv2.MORPH_CLOSE, kernel, iterations=close_iterations
                )
            mask = mask_u8.astype(bool)
        else:
            mask = _morph(mask, open_iterations, close_iterations)
        cleaned[mask] = index
    return cleaned


def _segment_numpy(
    image: np.ndarray, calibration: Calibration
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    labels = np.zeros((height, width), dtype=np.uint8)
    best_distance_sq = np.full((height, width), np.inf, dtype=np.float32)
    prototypes, tolerances, minimum_saturation, minimum_value = _palette_arrays(
        calibration
    )
    for index, prototype in enumerate(prototypes, start=1):
        difference = image - prototype
        distance_sq = np.einsum("ijk,ijk->ij", difference, difference)
        better = distance_sq < best_distance_sq
        labels[better] = index
        best_distance_sq[better] = distance_sq[better]

    valid = calibration.valid_mask(height, width)
    selected = np.maximum(labels.astype(np.intp) - 1, 0)
    tolerance = tolerances[selected]
    matched = (
        valid
        & (labels > 0)
        & (best_distance_sq <= tolerance * tolerance)
    )
    labels[~matched] = 0
    color_confidence = np.zeros((height, width), dtype=np.float32)
    rows, columns = np.nonzero(matched)
    if rows.size:
        pixels = image[rows, columns]
        maximum = pixels.max(axis=1)
        minimum = pixels.min(axis=1)
        saturation = (maximum - minimum) / np.maximum(maximum, 1e-3)
        value = maximum / 255.0
        palette_index = selected[rows, columns]
        keep = (
            (saturation >= minimum_saturation[palette_index])
            & (value >= minimum_value[palette_index])
            & (best_distance_sq[rows, columns] <= tolerance[rows, columns] ** 2)
        )
        rows, columns = rows[keep], columns[keep]
        labels[~matched] = 0
        keep_mask = np.zeros_like(labels, dtype=bool)
        keep_mask[rows, columns] = True
        labels[~keep_mask] = 0
        palette_index = selected[rows, columns]
        color_confidence[rows, columns] = np.clip(
            1.0
            - np.sqrt(best_distance_sq[rows, columns])
            / np.maximum(tolerances[palette_index], 1e-3),
            0.0,
            1.0,
        )
    labels = _filter_morphology(
        labels, color_confidence, calibration, use_opencv=False
    )
    labels[~valid] = 0
    return labels, color_confidence


def _segment_opencv(
    image: np.ndarray, calibration: Calibration
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    prototypes, tolerances, minimum_saturation, minimum_value = _palette_arrays(
        calibration
    )
    valid = calibration.valid_mask(height, width)
    coarse = np.zeros((height, width), dtype=np.uint8)
    for prototype, tolerance in zip(prototypes, tolerances):
        lower = np.clip(prototype - tolerance, 0.0, 255.0).astype(np.float32)
        upper = np.clip(prototype + tolerance, 0.0, 255.0).astype(np.float32)
        coarse |= _cv2.inRange(image, lower, upper)
    rows, columns = np.nonzero((coarse > 0) & valid)
    labels = np.zeros((height, width), dtype=np.uint8)
    color_confidence = np.zeros((height, width), dtype=np.float32)
    if rows.size == 0:
        return labels, color_confidence
    pixels = image[rows, columns]
    difference = pixels[:, None, :] - prototypes[None, :, :]
    distance_sq = np.einsum("nkl,nkl->nk", difference, difference)
    palette_index = np.argmin(distance_sq, axis=1)
    best_distance_sq = distance_sq[np.arange(rows.size), palette_index]
    best_tolerance = tolerances[palette_index]
    maximum = pixels.max(axis=1)
    minimum = pixels.min(axis=1)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-3)
    value = maximum / 255.0
    keep = (
        (best_distance_sq <= best_tolerance * best_tolerance)
        & (saturation >= minimum_saturation[palette_index])
        & (value >= minimum_value[palette_index])
    )
    rows, columns = rows[keep], columns[keep]
    palette_index = palette_index[keep]
    best_distance_sq = best_distance_sq[keep]
    best_tolerance = best_tolerance[keep]
    labels[rows, columns] = (palette_index + 1).astype(np.uint8)
    color_confidence[rows, columns] = np.clip(
        1.0 - np.sqrt(best_distance_sq) / np.maximum(best_tolerance, 1e-3),
        0.0,
        1.0,
    )
    labels = _filter_morphology(
        labels, color_confidence, calibration, use_opencv=True
    )
    labels[~valid] = 0
    return labels, color_confidence


def _segment(
    image: np.ndarray, calibration: Calibration, use_opencv: bool
) -> tuple[np.ndarray, np.ndarray]:
    if use_opencv and _cv2 is not None:
        return _segment_opencv(image, calibration)
    return _segment_numpy(image, calibration)


def _cross(first: tuple[float, float], second: tuple[float, float]) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _line_target(
    xy: Point,
    velocity: Point,
    line: tuple[Point, Point],
    tolerance: float,
    eta_max: float,
) -> tuple[Point | None, float | None, float, bool]:
    """Project a moving point to a judgement-line segment.

    Returns ``(target_xy, eta_s, geometry_confidence, approaching)``.
    """

    start, end = line
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    line_length_sq = dx * dx + dy * dy
    if line_length_sq <= 1e-12:
        return None, None, 0.0, False
    rel_x = xy[0] - start[0]
    rel_y = xy[1] - start[1]
    fraction = (rel_x * dx + rel_y * dy) / line_length_sq
    projection = (start[0] + np.clip(fraction, 0.0, 1.0) * dx,
                  start[1] + np.clip(fraction, 0.0, 1.0) * dy)
    distance = hypot(xy[0] - projection[0], xy[1] - projection[1])
    speed = hypot(velocity[0], velocity[1])
    geometry = 1.0 if 0.0 <= fraction <= 1.0 else 0.72
    if fraction < -0.08 or fraction > 1.08:
        geometry *= 0.45

    if distance <= tolerance and speed < 0.02:
        return projection, 0.0, geometry, True

    denominator = _cross(velocity, (dx, dy))
    if abs(denominator) > 1e-10:
        offset = (start[0] - xy[0], start[1] - xy[1])
        t = _cross(offset, (dx, dy)) / denominator
        s = _cross(offset, velocity) / denominator
        if t >= 0.0 and -0.08 <= s <= 1.08:
            target = (start[0] + np.clip(s, 0.0, 1.0) * dx,
                      start[1] + np.clip(s, 0.0, 1.0) * dy)
            if t <= eta_max:
                return target, float(t), geometry, True
    if distance <= tolerance and speed >= 0.0:
        return projection, 0.0, geometry, True
    return projection if 0.0 <= fraction <= 1.0 else None, None, geometry, False


def _distance_to_line(point: Point, line: tuple[Point, Point]) -> tuple[float, float]:
    start, end = line
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    line_length_sq = max(dx * dx + dy * dy, 1e-12)
    fraction = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / line_length_sq
    clamped = float(np.clip(fraction, 0.0, 1.0))
    projection = (start[0] + clamped * dx, start[1] + clamped * dy)
    return hypot(point[0] - projection[0], point[1] - projection[1]), float(fraction)


def _order_touch_path(points: tuple[Point, ...], line: tuple[Point, Point]) -> tuple[Point, ...]:
    """Orient an arc centerline so its last point is the judgement-line head."""

    if len(points) < 2:
        return points
    first_distance, _ = _distance_to_line(points[0], line)
    last_distance, _ = _distance_to_line(points[-1], line)
    if first_distance < last_distance:
        return tuple(reversed(points))
    return points


def _arc_curve_samples(points: tuple[Point, ...]) -> np.ndarray:
    xy = np.asarray(points, dtype=np.float64)
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    positions = np.linspace(0.0, distances[-1], 32)
    return np.column_stack((
        np.interp(positions, distances, xy[:, 0]),
        np.interp(positions, distances, xy[:, 1]),
    ))


def _arc_curves_overlap(previous: tuple[Point, ...], detected: tuple[Point, ...]) -> bool:
    old_samples = _arc_curve_samples(previous)
    new_samples = _arc_curve_samples(detected)
    offsets = old_samples[:, None, :] - new_samples[None, :, :]
    near = np.sum(offsets * offsets, axis=2) <= 0.02 ** 2
    # Bidirectional coverage rejects crossings and short fragments of another curve.
    return np.count_nonzero(near.any(axis=1)) >= 24 and np.count_nonzero(near.any(axis=0)) >= 24


def _preserve_arc_head(path: tuple[Point, ...], previous: tuple[Point, ...]) -> tuple[Point, ...]:
    """Preserve a nearby endpoint when depth ordering flips on the same ribbon."""
    if len(path) < 3 or len(previous) < 3:
        return path
    tip_x, tip_y = previous[-1]
    # Match the injector's base spatial allowance for the nearby endpoint.
    if (hypot(path[-1][0] - tip_x, path[-1][1] - tip_y) <= 0.18
            or hypot(path[0][0] - tip_x, path[0][1] - tip_y) > 0.08):
        return path
    return path[::-1] if _arc_curves_overlap(previous, path) else path


def _arc_curves_agree(
    previous: tuple[Point, ...],
    detected: tuple[Point, ...],
    line: tuple[Point, Point],
    *,
    earlier_sky_path: tuple[Point, ...] = (),
) -> bool:
    if len(previous) < 3 or len(detected) < 3:
        return False
    old_tip = earlier_sky_path[-1] if earlier_sky_path else _order_touch_path(previous, line)[-1]
    new_path = _order_touch_path(detected, line)
    new_tip = new_path[-1]
    if hypot(old_tip[0] - new_tip[0], old_tip[1] - new_tip[1]) <= 0.05:
        return _arc_curves_overlap(previous, detected)
    if not earlier_sky_path or hypot(old_tip[0] - new_path[0][0], old_tip[1] - new_path[0][1]) > 0.05:
        return False
    # Only a previously tracked sky endpoint can outvote depth ordering.
    return _preserve_arc_head(new_path, earlier_sky_path) != new_path


def _recover_arc_matches(
    tracks: list[_TrackState],
    detections: list[_Detection],
    used_detections: set[int],
    line: tuple[Point, Point],
) -> dict[int, int]:
    available = [
        (index, detection)
        for index, detection in enumerate(detections)
        if index not in used_detections and detection.kind == "arc"
    ]
    candidates: dict[int, list[int]] = {}
    matches_per_detection: Counter[int] = Counter()
    for state in tracks:
        for index, detection in available:
            if (
                state.color == detection.color
                and _arc_curves_agree(
                    state.points, detection.points, line, earlier_sky_path=state.fallback_arc_path
                )
            ):
                candidates.setdefault(state.track_id, []).append(index)
                matches_per_detection[index] += 1
    return {
        track_id: indices[0]
        for track_id, indices in candidates.items()
        if len(indices) == 1 and matches_per_detection[indices[0]] == 1
    }


def _arc_target(
    points: tuple[Point, ...],
    velocity: Point,
    line: tuple[Point, Point],
    tolerance: float,
    eta_max: float,
) -> tuple[Point | None, float | None, float, bool]:
    if not points:
        return None, None, 0.0, False
    best = points[0]
    best_distance = np.inf
    best_fraction = 0.0
    for point in points:
        distance, fraction = _distance_to_line(point, line)
        if distance < best_distance:
            best, best_distance, best_fraction = point, distance, fraction
    geometry = 1.0 if 0.0 <= best_fraction <= 1.0 else 0.7
    if best_distance <= tolerance:
        return best, 0.0, geometry, True
    start, end = line
    line_y = 0.5 * (start[1] + end[1])
    if velocity[1] > 1e-4:
        eta = (line_y - best[1]) / velocity[1]
        if 0.0 <= eta <= eta_max:
            return best, float(eta), geometry * 0.8, True
    return best, None, geometry * 0.7, False


def _fit_velocity(
    history: deque[tuple[float, float, float]],
    fallback: tuple[float, float],
    min_speed: float,
    max_speed: float,
) -> tuple[float, float]:
    if len(history) < 2:
        return fallback
    samples = np.asarray(history, dtype=np.float64)
    times = samples[:, 0] - samples[:, 0].mean()
    denominator = float(np.dot(times, times))
    if denominator < 1e-9:
        return fallback
    vx = float(np.dot(times, samples[:, 1] - samples[:, 1].mean()) / denominator)
    vy = float(np.dot(times, samples[:, 2] - samples[:, 2].mean()) / denominator)
    speed = hypot(vx, vy)
    if speed < min_speed:
        return (0.0, 0.0)
    if speed > max_speed:
        scale = max_speed / speed
        return (vx * scale, vy * scale)
    return (vx, vy)


def _sum_squares_last(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    return np.where(
        values >= 0,
        values * (values + 1.0) * (2.0 * values + 1.0) / 6.0,
        0.0,
    )


class VisionPerceiver:
    """Stateful, causal RGB frame perceiver.

    ``calibration`` may be a :class:`~.calibration.Calibration`, a calibration
    JSON path, or a mapping.  ``config`` optionally deep-merges detector,
    palette, zone, or line overrides on top.
    """

    def __init__(
        self,
        calibration: Calibration | str | Path | Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(calibration, Calibration):
            payload = calibration.to_dict()
        elif isinstance(calibration, (str, Path)):
            payload = Calibration.load(calibration).to_dict()
        elif calibration is None:
            payload = {}
        elif isinstance(calibration, Mapping):
            payload = dict(calibration)
        else:
            raise TypeError("calibration must be a Calibration, path, mapping, or None")
        if config is not None:
            if not isinstance(config, Mapping):
                raise TypeError("config must be a mapping")
            payload = _deep_merge(payload, config)
        self.calibration = Calibration.from_dict(payload)
        self._use_opencv = self._resolve_backend(self.calibration.detector["backend"])
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 1
        self._first_pts_ns: int | None = None
        self._last_pts_ns: int | None = None
        self._vanished_events: list[VanishedTrack] = []
        self._lane_mask_cache: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
        self._line_slope: float | None = None
        self._line_intercept: float | None = None
        self._line_cache: tuple[tuple[Point, Point], float] | None = None
        self._line_frame_count = 0

    @staticmethod
    def _resolve_backend(backend: str) -> bool:
        if backend == "numpy":
            return False
        if backend == "opencv" and _cv2 is None:
            raise RuntimeError(
                "detector.backend='opencv' was requested but OpenCV is not importable"
            )
        return _cv2 is not None

    @property
    def backend(self) -> str:
        return "opencv" if self._use_opencv else "numpy"

    @property
    def detector(self) -> dict[str, Any]:
        return self.calibration.detector

    def reset(self) -> None:
        """Forget all causal track state and the timestamp origin."""

        self._tracks.clear()
        self._next_track_id = 1
        self._first_pts_ns = None
        self._last_pts_ns = None
        self._vanished_events.clear()
        self._lane_mask_cache.clear()
        self._line_slope = None
        self._line_intercept = None
        self._line_cache = None
        self._line_frame_count = 0

    def set_calibration(self, calibration: Calibration) -> None:
        if not isinstance(calibration, Calibration):
            raise TypeError("calibration must be a Calibration")
        self.calibration = calibration
        self._use_opencv = self._resolve_backend(calibration.detector["backend"])
        self.reset()

    def process(self, frame_rgb: np.ndarray, pts_ns: int) -> VisionFrame:
        """Process one RGB frame causally.

        ``pts_ns`` is a strictly non-decreasing integer presentation timestamp
        in nanoseconds.  Raising on a backwards PTS prevents fabricated motion.
        """

        if isinstance(pts_ns, (bool, np.bool_)) or not isinstance(
            pts_ns, (int, np.integer)
        ):
            raise TypeError("pts_ns must be an integer number of nanoseconds")
        pts_ns = int(pts_ns)
        if self._first_pts_ns is None:
            self._first_pts_ns = pts_ns
        if self._last_pts_ns is not None and pts_ns < self._last_pts_ns:
            raise ValueError(
                f"pts_ns went backwards: {pts_ns} < {self._last_pts_ns}"
            )
        image = prepare_rgb(frame_rgb)
        time_s = (pts_ns - self._first_pts_ns) / 1_000_000_000.0
        processing = _downscale(
            image,
            int(self.calibration.detector["processing_max_width"]),
            self._use_opencv,
        )
        height, width = processing.shape[:2]

        line, line_confidence = self._estimate_judgement_line(
            processing, self.calibration
        )
        labels, color_confidence = _segment(
            processing, self.calibration, self._use_opencv
        )
        if self._use_opencv:
            detections, dropped = self._components_opencv(
                labels, color_confidence, (height, width)
            )
        else:
            detections, dropped = self._components(
                labels, color_confidence, (height, width)
            )
        clear_floor_lanes = None
        if self.calibration.detector["floor_mode"] == "lanes":
            # Palette matching is only for sky arcs in lane mode.  Compact
            # magenta/cyan floor background fragments must not become notes.
            detections = [
                detection
                for detection in detections
                if detection.zone == "sky" and detection.kind == "arc"
            ]
            lane_detections, lane_dropped, clear_floor_lanes = self._lane_detections(
                processing, line, line_confidence, now=time_s
            )
            detections.extend(lane_detections)
            dropped += lane_dropped
            detections.sort(key=lambda item: item.confidence, reverse=True)
            maximum = int(self.calibration.detector["max_detections"])
            if len(detections) > maximum:
                dropped += len(detections) - maximum
                detections = detections[:maximum]
        self._update_tracks(detections, time_s, line)
        notes, arcs, targets = self._tracks_to_results(
            time_s, line, line_confidence
        )
        vanished = tuple(self._vanished_events)
        self._vanished_events.clear()
        self._last_pts_ns = pts_ns

        return VisionFrame(
            pts_ns=pts_ns,
            time_s=time_s,
            notes=notes,
            arcs=arcs,
            targets=targets,
            detections=len(detections),
            dropped_detections=dropped,
            processing_shape=(height, width),
            vanished=vanished,
            judgement_line=line,
            line_confidence=line_confidence,
            clear_floor_lanes=clear_floor_lanes,
        )

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _line_y_at(line: tuple[Point, Point], x: float) -> float:
        first, second = line
        dx = second[0] - first[0]
        if abs(dx) < 1e-9:
            return 0.5 * (first[1] + second[1])
        fraction = (x - first[0]) / dx
        return float(first[1] + fraction * (second[1] - first[1]))

    def _estimate_judgement_line(
        self, image: np.ndarray, calibration: Calibration
    ) -> tuple[tuple[Point, Point], float]:
        detector = calibration.detector
        static = calibration.judgement_line
        if not bool(detector["dynamic_judgement_line"]):
            return static, 1.0
        interval = max(1, int(detector["line_update_interval"]))
        self._line_frame_count += 1
        if self._line_cache is not None and interval > 1:
            if (
                self._line_frame_count % interval != 0
                and self._line_cache[1] >= float(detector["line_min_confidence"])
            ):
                return self._line_cache
        height, width = image.shape[:2]
        band_low, band_high = (float(value) for value in detector["line_search_band"])
        y0 = max(0, int(band_low * height))
        y1 = min(height, int(band_high * height))
        if y1 - y0 < 4:
            self._line_cache = (static, 0.0)
            return self._line_cache
        band = image[y0:y1]
        red, green, blue = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        mask = (
            (blue - green > 8.0)
            & (red - green > -4.0)
            & (blue > 40.0)
            & (blue < 195.0)
            & (red < 180.0)
            & (green < 160.0)
        )
        ys, xs = np.nonzero(mask)
        if ys.size < 120:
            self._line_cache = (static, 0.0)
            return self._line_cache
        x_norm = xs.astype(np.float64) / max(width - 1, 1)
        y_norm = (ys.astype(np.float64) + y0) / max(height - 1, 1)
        maximum_slope = float(detector["line_slope_max"])
        slopes = np.linspace(-maximum_slope, maximum_slope, 25)
        best_score = -1.0
        best_slope = 0.0
        best_intercept = 0.5 * (band_low + band_high)
        for slope in slopes:
            intercepts = y_norm - slope * x_norm
            histogram, edges = np.histogram(
                intercepts, bins=72, range=(0.72, 0.93)
            )
            if histogram.size >= 3:
                smoothed = (
                    np.roll(histogram, 1)
                    + 2.0 * histogram
                    + np.roll(histogram, -1)
                )
            else:
                smoothed = histogram
            index = int(np.argmax(smoothed))
            score = float(smoothed[index])
            if score > best_score:
                best_score = score
                best_slope = float(slope)
                best_intercept = float(
                    0.5 * (edges[index] + edges[index + 1])
                )
        thickness = float(detector["line_thickness_frac"])
        inliers = np.abs(y_norm - (best_slope * x_norm + best_intercept)) <= thickness
        inlier_count = int(inliers.sum())
        if inlier_count < 100:
            self._line_cache = (static, 0.0)
            return self._line_cache
        if self._line_slope is not None and abs(best_slope - self._line_slope) <= 0.06:
            best_slope = 0.55 * best_slope + 0.45 * self._line_slope
        # Re-fit the centre line after slope smoothing.
        chosen_x = x_norm[inliers]
        chosen_y = y_norm[inliers]
        best_intercept = float(np.median(chosen_y - best_slope * chosen_x))
        bins = np.clip((chosen_x * 24).astype(np.int64), 0, 23)
        coverage = float(np.count_nonzero(np.bincount(bins, minlength=24)) / 24.0)
        density = min(1.0, inlier_count / max(250.0, 0.20 * x_norm.size))
        confidence = float(np.clip(coverage * (0.55 + 0.45 * density), 0.0, 1.0))
        if confidence < float(detector["line_min_confidence"]):
            self._line_cache = (static, confidence)
            return self._line_cache
        self._line_slope = best_slope
        self._line_intercept = best_intercept
        left_x, right_x = sorted((static[0][0], static[1][0]))
        left_y = float(np.clip(best_intercept + best_slope * left_x, 0.0, 1.0))
        right_y = float(np.clip(best_intercept + best_slope * right_x, 0.0, 1.0))
        self._line_cache = (((left_x, left_y), (right_x, right_y)), confidence)
        return self._line_cache

    def _lane_masks(
        self, calibration: Calibration, shape: tuple[int, int]
    ) -> tuple[np.ndarray, ...]:
        key = (int(shape[0]), int(shape[1]))
        if key in self._lane_mask_cache:
            return self._lane_mask_cache[key]
        height, width = key
        detector = calibration.detector
        edges = [float(value) for value in detector["lane_edges_at_line"]]
        if len(edges) < 2:
            self._lane_mask_cache[key] = ()
            return ()
        vanishing_x, vanishing_y = (
            float(value) for value in detector["lane_vanishing"]
        )
        top_y = float(detector["lane_top_y"])
        bottom_y = min(
            0.99,
            max(static_y for _, static_y in calibration.judgement_line) + 0.018,
        )
        masks: list[np.ndarray] = []
        for index in range(len(edges) - 1):
            left_bottom, right_bottom = edges[index], edges[index + 1]
            denominator = max(bottom_y - vanishing_y, 1e-6)
            left_top = vanishing_x + (left_bottom - vanishing_x) * (
                (top_y - vanishing_y) / denominator
            )
            right_top = vanishing_x + (right_bottom - vanishing_x) * (
                (top_y - vanishing_y) / denominator
            )
            polygon = (
                (float(np.clip(left_top, 0.0, 1.0)), top_y),
                (float(np.clip(right_top, 0.0, 1.0)), top_y),
                (right_bottom, bottom_y),
                (left_bottom, bottom_y),
            )
            masks.append(_zone_mask_scanline(polygon, height, width))
        self._lane_mask_cache[key] = tuple(masks)
        return self._lane_mask_cache[key]

    def _lane_contact(
        self, calibration: Calibration, lane: int, line: tuple[Point, Point]
    ) -> Point:
        edges = [float(value) for value in calibration.detector["lane_edges_at_line"]]
        lane = max(0, min(lane, len(edges) - 2))
        x = 0.5 * (edges[lane] + edges[lane + 1])
        return float(x), self._line_y_at(line, float(x))

    @staticmethod
    def _lane_run_rows(
        supported: list[tuple[int, np.ndarray]], gap: int
    ) -> list[list[tuple[int, np.ndarray]]]:
        """Group supported rows into contiguous runs with a small row gap."""

        if not supported:
            return []
        runs: list[list[tuple[int, np.ndarray]]] = []
        current: list[tuple[int, np.ndarray]] = [supported[0]]
        for item in supported[1:]:
            if item[0] <= current[-1][0] + 1 + gap:
                current.append(item)
            else:
                runs.append(current)
                current = [item]
        runs.append(current)
        return runs

    def _lane_core_rows(
        self,
        mask: np.ndarray,
        calibration: Calibration,
        lane: int,
        shape: tuple[int, int],
        top_y: int,
        bottom_y: int,
        inset: float,
        core_frac: float,
    ) -> list[tuple[int, np.ndarray]]:
        """Rows whose central lane-core column has enough ``mask`` support."""

        detector = calibration.detector
        height, width = shape
        edges = [float(value) for value in detector["lane_edges_at_line"]]
        if lane + 1 >= len(edges):
            return []
        vanishing_x = float(detector["lane_vanishing"][0])
        vanishing_y = float(detector["lane_vanishing"][1])
        static_y = 0.5 * (
            float(calibration.judgement_line[0][1])
            + float(calibration.judgement_line[1][1])
        )
        denominator = max(static_y - vanishing_y, 1e-6)
        supported: list[tuple[int, np.ndarray]] = []
        for y in range(max(0, top_y), min(height - 1, bottom_y) + 1):
            t = (y / height - vanishing_y) / denominator
            if t <= 0.0:
                continue
            left = vanishing_x + (edges[lane] - vanishing_x) * t
            right = vanishing_x + (edges[lane + 1] - vanishing_x) * t
            x0 = max(0, int(round((left + inset * (right - left)) * width)))
            x1 = min(width, int(round((right - inset * (right - left)) * width)))
            if x1 - x0 < 2:
                continue
            if int(mask[y, x0:x1].sum()) >= core_frac * (x1 - x0):
                supported.append((y, np.flatnonzero(mask[y, x0:x1]) + x0))
        return supported

    def _lane_hold_body(
        self,
        core: np.ndarray,
        calibration: Calibration,
        lane: int,
        shape: tuple[int, int],
    ) -> np.ndarray | None:
        body, _ = self._lane_hold_body_candidate(core, calibration, lane, shape, now=None)
        return body

    def _lane_hold_body_candidate(
        self,
        core: np.ndarray,
        calibration: Calibration,
        lane: int,
        shape: tuple[int, int],
        *,
        now: float | None,
    ) -> tuple[np.ndarray | None, int | None]:
        """Return the coherent cyan/blue body of an approaching hold.

        The body is sampled in the central part of the calibrated lane, projected
        from the vanishing point to the static judgement line.  Requiring a
        contiguous run rejects the short, wide head of an ordinary tap while the
        colour test rejects the magenta judgement stripe.
        """

        detector = calibration.detector
        min_run_frac = float(detector["hold_body_min_run_frac"])
        if min_run_frac <= 0.0:
            return None, None
        height, width = shape
        if lane + 1 >= len(detector["lane_edges_at_line"]):
            return None, None
        top_y = int(round(float(detector["hold_body_top_y"]) * height))
        bottom_y = int(round(float(detector["hold_body_bottom_y"]) * height))
        gap = max(0, int(round(float(detector["hold_body_gap_frac"]) * height)))
        supported = self._lane_core_rows(
            core,
            calibration,
            lane,
            shape,
            top_y,
            bottom_y,
            float(detector["hold_body_inset_frac"]),
            float(detector["hold_body_core_frac"]),
        )
        if not supported:
            return None, None
        runs = self._lane_run_rows(supported, gap)
        best = max(
            runs,
            key=lambda run: (
                run[-1][0] - run[0][0] + 1,
                sum(int(row[1].size) for row in run),
            ),
        )
        top, bottom = best[0][0], best[-1][0]
        if (bottom - top + 1 < min_run_frac * height
                or bottom < float(detector["hold_body_min_bottom_frac"]) * height):
            return None, None
        owner = None
        minimum_top = float(detector["hold_body_min_top_frac"]) * height
        if top < minimum_top:
            if now is None:
                return None, None
            # A long hold can enter through the distant edge of the scan.
            # Its supported rows inside the usual floor region and a moving
            # head on an existing track must corroborate the clipped run.
            best = [(y, cols) for y, cols in best if y >= minimum_top]
            if len(best) < min_run_frac * height:
                return None, None
            static_line_y = sum(point[1] for point in calibration.judgement_line) * 0.5
            owner = self._clipped_hold_owner(lane, now, bottom / height, static_line_y)
            if owner is None:
                return None, None
        body = np.zeros_like(core)
        for y, xs in best:
            body[y, xs] = True
        return body, owner

    def _clipped_hold_owner(self, lane: int, now: float, head_y: float, line_y: float) -> int | None:
        owners = []
        for state in self._tracks.values():
            if (state.lane != lane or state.kind not in ("note", "hold") or state.misses
                    or len(state.head_history) < 3):
                continue
            last_s, last_y = state.head_history[-1]
            if not 0.0 < now - last_s <= 0.050 or not -0.03 <= head_y - last_y <= 0.12:
                continue
            if state.hold_active or state.hold_candidate_since is not None:
                owners.append(state.track_id)
                continue
            if head_y >= line_y - 0.025:
                continue
            recent = [(at, y) for at, y in state.head_history if now - at <= 0.100]
            if (len(recent) >= 3 and now - recent[0][0] >= 0.045
                    and head_y - recent[0][1] >= 0.025
                    and all(b[1] >= a[1] - 0.010 for a, b in zip(recent, recent[1:]))):
                owners.append(state.track_id)
        return owners[0] if len(owners) == 1 else None

    def _lane_hold_tail(
        self,
        relaxed: np.ndarray,
        calibration: Calibration,
        lane: int,
        shape: tuple[int, int],
        incumbent: _TrackState,
        line: tuple[Point, Point],
    ) -> np.ndarray | None:
        """Continuation support for a confirmed hold whose strict cyan faded.

        This is deliberately only called for a lane that already has an active
        floor hold.  It may use the relaxed blue/lavender mask, but a run is
        accepted only when it is attached to the incumbent's near-line tail.
        Upper separated runs are left for distinct note detection.
        """

        detector = calibration.detector
        height, width = shape
        if lane + 1 >= len(detector["lane_edges_at_line"]):
            return None
        supported = self._lane_core_rows(
            relaxed,
            calibration,
            lane,
            shape,
            int(round(0.12 * height)),
            min(height - 1, int(round(0.95 * height))),
            float(detector["hold_body_inset_frac"]),
            float(detector["hold_body_core_frac"]),
        )
        if not supported:
            return None
        runs = self._lane_run_rows(supported, 1)  # one missing processing row
        contact = self._lane_contact(calibration, lane, line)
        line_y = self._line_y_at(line, contact[0]) * height
        candidates = [
            run
            for run in runs
            if run[-1][0] >= line_y - 0.07 * height
            and run[0][0] <= line_y + 0.03 * height
        ]
        if not candidates:
            return None
        best = max(
            candidates,
            key=lambda run: (
                run[-1][0],
                -abs(run[0][0] - float(incumbent.bbox[1]) * height),
            ),
        )
        tail = np.zeros_like(relaxed)
        for y, xs in best:
            tail[y, xs] = True
        return tail

    def _lane_cyan_head(
        self,
        core: np.ndarray,
        calibration: Calibration,
        lane: int,
        shape: tuple[int, int],
    ) -> int | None:
        """Bottom of the lowest coherent cyan lane-core run.

        Used only to repair an ordinary cyan tap head when a disconnected
        overlay below it corrupts the aggregate bbox.  It never changes the
        detection kind or confidence.
        """

        detector = calibration.detector
        min_run_frac = float(detector["tap_cyan_head_min_run_frac"])
        if min_run_frac <= 0.0:
            return None
        height, width = shape
        if lane + 1 >= len(detector["lane_edges_at_line"]):
            return None
        supported = self._lane_core_rows(
            core,
            calibration,
            lane,
            shape,
            int(round(0.12 * height)),
            int(round(0.95 * height)),
            float(detector["hold_body_inset_frac"]),
            float(detector["hold_body_core_frac"]),
        )
        if not supported:
            return None
        runs = self._lane_run_rows(supported, 1)
        min_rows = max(1, int(round(min_run_frac * height)))
        candidates = [run for run in runs if run[-1][0] - run[0][0] + 1 >= min_rows]
        if not candidates:
            return None
        return max(run[-1][0] for run in candidates)

    def _inverse_depth_eta(
        self,
        state: _TrackState,
        line_y: float,
        detector: dict,
    ) -> float | None:
        """Causal constant-world-speed ETA using inverse projected depth.

        Screen ``y`` is a perspective projection, so ``1 / (y - vanishing_y)``
        is approximately linear in time for a note moving at constant world
        speed.  Fitting the recent head samples avoids the large timing error of
        a linear-``y`` extrapolation near the judgement line.
        """

        samples = int(detector["eta_inverse_depth_samples"])
        if samples < 3 or len(state.head_history) < 3:
            return None
        history = list(state.head_history)[-samples:]
        eta_vanishing_y = detector.get("eta_vanishing_y")
        vanishing_y = float(detector["lane_vanishing"][1]) if eta_vanishing_y is None else eta_vanishing_y
        if line_y <= vanishing_y + 1e-3:
            return None
        times = np.asarray([sample[0] for sample in history], dtype=np.float64)
        depths = np.empty(len(history), dtype=np.float64)
        for index, (_, head_y) in enumerate(history):
            denominator = head_y - vanishing_y
            if denominator <= 1e-3:
                return None
            depths[index] = 1.0 / denominator
        times -= times.mean()
        denominator = float(np.dot(times, times))
        if denominator <= 1e-9:
            return None
        slope = float(np.dot(times, depths - depths.mean()) / denominator)
        if slope >= -1e-5:
            return None
        target_depth = 1.0 / (line_y - vanishing_y)
        eta = (target_depth - depths[-1]) / slope
        if not np.isfinite(eta) or eta < 0.0:
            return None
        return float(min(eta, float(detector["eta_max_s"])))

    @staticmethod
    def _floor_color(red: float, green: float, blue: float) -> str:
        if green >= red + 12.0 and blue >= green + 4.0:
            return "cyan"
        if blue >= red and red >= green + 12.0:
            return "magenta" if red >= 180.0 else "violet"
        if red >= green + 20.0 and blue >= green + 8.0:
            return "magenta" if red >= 200.0 else "violet"
        if blue >= green + 12.0 and green >= red + 8.0:
            return "blue"
        return "violet"

    def _lane_detections(
        self,
        image: np.ndarray,
        line: tuple[Point, Point],
        line_confidence: float,
        *,
        now: float | None = None,
    ) -> tuple[list[_Detection], int, tuple[int, ...] | None]:
        calibration = self.calibration
        detector = calibration.detector
        height, width = image.shape[:2]
        lanes = self._lane_masks(calibration, (height, width))
        if not lanes:
            return [], 0, None
        clear_band = None
        clear_lanes: list[int] = []
        assessed_floor_area = False
        above_line = 0.065
        below_line = 0.012
        if (
            not calibration.inferred_zones
            and detector["dynamic_judgement_line"]
            and int(detector["line_update_interval"]) == 1
            and line_confidence >= max(0.65, float(detector["line_min_confidence"]))
        ):
            line_y = np.linspace(
                self._line_y_at(line, 0.0),
                self._line_y_at(line, (width - 1) / width),
                width,
            )
            offset = np.arange(height)[:, None] / height - line_y
            clear_band = (offset >= -above_line) & (offset <= below_line)
        maximum = image.max(axis=2)
        minimum = image.min(axis=2)
        saturation = (maximum - minimum) / np.maximum(maximum, 1e-3)
        value = maximum / 255.0
        color_mask = (
            (saturation >= float(detector["floor_overlay_min_saturation"]))
            & (value >= float(detector["floor_overlay_min_value"]))
        )
        close_iterations = int(detector["morph_close"])
        detections: list[_Detection] = []
        dropped = 0
        min_coverage = float(detector["floor_overlay_min_coverage"])
        min_height = float(detector["floor_overlay_min_height_frac"])
        hold_min_coverage = float(detector["hold_min_coverage"])
        hold_min_height = float(detector["hold_min_height_frac"])
        hold_body_enabled = float(detector["hold_body_min_run_frac"]) > 0.0
        red_channel = image[:, :, 0].astype(np.int16)
        green_channel = image[:, :, 1].astype(np.int16)
        blue_channel = image[:, :, 2].astype(np.int16)
        core = (
            (green_channel - red_channel >= 8)
            & (blue_channel - red_channel >= 18)
            & (blue_channel - green_channel >= 3)
        )
        magenta = (
            (red_channel - green_channel >= 12)
            & (blue_channel - green_channel >= 8)
        )
        static_line_y = 0.5 * (
            float(calibration.judgement_line[0][1])
            + float(calibration.judgement_line[1][1])
        )
        relaxed_chroma = (
            core
            | (
                (blue_channel - red_channel >= 12)
                & (blue_channel - green_channel >= 6)
            )
        )
        relaxed = color_mask & relaxed_chroma
        active_holds: dict[int, _TrackState] = {}
        active_hold_bounds: dict[int, list[tuple[float, float, float, float]]] = {}
        for state in self._tracks.values():
            if state.hold_active and state.lane is not None:
                previous = active_holds.get(state.lane)
                if previous is None or state.last_seen >= previous.last_seen:
                    active_holds[state.lane] = state
                if clear_band is not None:
                    active_hold_bounds.setdefault(state.lane, []).append(state.bbox)
        for lane, lane_mask in enumerate(lanes):
            first_detection = len(detections)
            mask = color_mask & lane_mask
            if close_iterations:
                mask = _morph(mask, 0, close_iterations) & lane_mask
            lane_area = int(lane_mask.sum())
            if lane_area == 0:
                continue
            row_width = np.count_nonzero(lane_mask, axis=1)
            # The magenta judgement stripe is a thin, lane-wide horizontal
            # band.  Remove its magenta pixels before measuring a note/hold
            # extent; otherwise its bottom row becomes the visible "head".
            contact = self._lane_contact(calibration, lane, line)
            line_y_here = self._line_y_at(line, contact[0])
            band_low = int(round((min(line_y_here, static_line_y) - 0.045) * height))
            band_high = int(round((max(line_y_here, static_line_y) + 0.045) * height))
            row_pink = np.count_nonzero(magenta & lane_mask, axis=1)
            stripe_rows = np.zeros(height, dtype=bool)
            for y in range(max(0, band_low), min(height, band_high + 1)):
                if row_width[y] >= 8 and row_pink[y] >= 0.60 * row_width[y]:
                    stripe_rows[y] = True
            visible_mask = mask & ~(magenta & stripe_rows[:, None] & lane_mask)
            coverage = int(visible_mask.sum()) / lane_area
            body_mask, clipped_hold_of = (
                self._lane_hold_body_candidate(core, calibration, lane, (height, width), now=now)
                if hold_body_enabled
                else (None, None)
            )
            incumbent = active_holds.get(lane)
            tail_mask = None
            separate_body = None
            separate_body_owner = None
            connected_tail_top = None
            if hold_body_enabled and body_mask is None and incumbent is not None:
                tail_mask = self._lane_hold_tail(
                    relaxed, calibration, lane, (height, width), incumbent, line
                )
            elif (body_mask is not None and incumbent is not None
                  and incumbent.bbox[1] >= line_y_here - 0.05
                  and incumbent.bbox[3] >= line_y_here):
                body_bottom = int(np.nonzero(body_mask)[0].max())
                if body_bottom / height < line_y_here - float(detector["hold_head_recede_frac"]):
                    possible_tail = self._lane_hold_tail(
                        relaxed, calibration, lane, (height, width), incumbent, line
                    )
                    if possible_tail is not None:
                        tail_rows = np.nonzero(possible_tail)[0]
                        tail_top, tail_bottom = int(tail_rows.min()), int(tail_rows.max())
                        if body_bottom + 1 < tail_top < line_y_here * height <= tail_bottom:
                            # A strictly upper run cannot displace a confirmed
                            # owner while a distinct relaxed run straddles the line.
                            supported = self._lane_core_rows(
                                relaxed_chroma, calibration, lane, (height, width),
                                int(round(0.12 * height)), tail_top,
                                float(detector["hold_body_inset_frac"]),
                                float(detector["hold_body_core_frac"]),
                            )
                            connected_tail_top = next(
                                (run[0][0] for run in self._lane_run_rows(supported, 1)
                                 if run[0][0] <= body_bottom and run[-1][0] == tail_top), None
                            )
                            if connected_tail_top is None and clipped_hold_of != incumbent.track_id:
                                separate_body, separate_body_owner = body_mask, clipped_hold_of
                            body_mask, clipped_hold_of = None, None
                            tail_mask = possible_tail
            hold_mask = body_mask if body_mask is not None else tail_mask
            note_mask = visible_mask
            if tail_mask is not None:
                tail_y = np.nonzero(tail_mask)[0]
                if tail_y.size:
                    split = max(0, (connected_tail_top if connected_tail_top is not None else int(tail_y.min())) - 1)
                    note_mask = visible_mask.copy()
                    note_mask[split:, :] = False
            tap_cyan_head = (
                self._lane_cyan_head(core, calibration, lane, (height, width))
                if float(detector["tap_cyan_head_min_run_frac"]) > 0.0
                else None
            )
            tap_cyan_jump = float(detector["tap_cyan_head_jump_frac"])

            def add_detection(
                pixel_mask: np.ndarray,
                is_hold: bool,
                coverage_value: float,
                exact_bounds: bool,
                require_coverage: bool,
                *,
                hold_tail_of: int | None = None,
                clipped_hold_of: int | None = None,
            ) -> bool:
                ys, xs = np.nonzero(pixel_mask)
                if ys.size < 20:
                    return False
                if require_coverage and coverage_value < min_coverage:
                    return False
                if exact_bounds:
                    y_low = float(ys.min())
                    y_high = float(ys.max())
                else:
                    y_low, y_high = np.percentile(ys, [2.0, 98.0])
                x_low, x_high = np.percentile(xs, [2.0, 98.0])
                height_frac = float((y_high - y_low) / height)
                if not exact_bounds and height_frac < min_height:
                    return False
                pixels = image[ys, xs]
                median_color = np.median(pixels, axis=0)
                red, green, blue = (float(v) for v in median_color)
                color = self._floor_color(red, green, blue)
                if (
                    not is_hold
                    and not exact_bounds
                    and tap_cyan_head is not None
                    and (y_high - tap_cyan_head) / height > tap_cyan_jump
                    and (green - red >= 8.0)
                    and (blue - red >= 18.0)
                    and (blue - green >= 3.0)
                ):
                    # A disconnected magenta/other overlay below a cyan tap
                    # head must not move the ETA head toward the line.
                    y_high = float(tap_cyan_head)
                    height_frac = float((y_high - y_low) / height)
                center = (
                    float(np.clip(xs.mean() / width, 0.0, 1.0)),
                    float(np.clip(ys.mean() / height, 0.0, 1.0)),
                )
                median_saturation = float(np.median(saturation[ys, xs]))
                saturation_score = float(np.clip(
                    (median_saturation - float(detector["floor_overlay_min_saturation"]))
                    / 0.45,
                    0.0,
                    1.0,
                ))
                coverage_score = float(np.clip(coverage_value / 0.55, 0.0, 1.0))
                height_score = float(np.clip(height_frac / 0.42, 0.0, 1.0))
                confidence = float(np.clip(
                    0.45 * coverage_score
                    + 0.30 * saturation_score
                    + 0.25 * height_score,
                    0.0,
                    1.0,
                )) * (0.65 + 0.35 * line_confidence)
                detections.append(
                    _Detection(
                        kind="hold" if is_hold else "note",
                        xy=center,
                        bbox=(
                            float(x_low / width),
                            float(y_low / height),
                            float(x_high / width),
                            float(y_high / height),
                        ),
                        area=int(ys.size),
                        color=color,
                        color_index=0,
                        zone="floor",
                        elongation=1.0 + max(0.0, height_frac / max(x_high - x_low, 1e-3) - 1.0),
                        fill=coverage_value,
                        confidence=confidence,
                        component_index=-1,
                        lane=lane,
                        contact_xy=contact,
                        hold_tail_of=hold_tail_of,
                        clipped_hold_of=clipped_hold_of,
                    )
                )
                return True

            emitted = False
            if hold_mask is not None:
                emitted = add_detection(
                    hold_mask,
                    True,
                    max(coverage, int(hold_mask.sum()) / lane_area),
                    True,
                    False,
                    hold_tail_of=incumbent.track_id if tail_mask is not None and incumbent is not None else None,
                    clipped_hold_of=clipped_hold_of,
                )
            elif not hold_body_enabled:
                visible_ys = np.nonzero(visible_mask)[0]
                if visible_ys.size:
                    visible_low, visible_high = np.percentile(
                        visible_ys, [2.0, 98.0]
                    )
                    visible_height = float(
                        (visible_high - visible_low) / height
                    )
                else:
                    visible_height = 0.0
                legacy_hold = (
                    coverage >= hold_min_coverage
                    and visible_height >= hold_min_height
                )
                emitted = add_detection(
                    visible_mask, legacy_hold, coverage, False, True
                )
            if separate_body is not None:
                emitted = add_detection(
                    separate_body, True, max(coverage, int(separate_body.sum()) / lane_area),
                    True, False, clipped_hold_of=separate_body_owner,
                ) or emitted
            elif tail_mask is not None:
                emitted = add_detection(
                    note_mask,
                    False,
                    int(note_mask.sum()) / lane_area,
                    False,
                    True,
                ) or emitted
            elif hold_mask is None:
                emitted = add_detection(
                    visible_mask,
                    False,
                    coverage,
                    False,
                    True,
                ) or emitted
            if not emitted:
                dropped += 1
            if clear_band is None:
                continue
            near_line = clear_band & lane_mask
            # Stripe rows hide part of the floor. Their non-magenta pixels
            # still count against vacancy, but the rows supply no empty area.
            near_line_width = np.count_nonzero(near_line, axis=1)
            visible_width = near_line_width[~stripe_rows]
            visible_area = int(visible_width.sum())
            if (
                np.count_nonzero(visible_width >= 8) < 4
                or visible_area < max(48, 0.45 * near_line_width.sum())
            ):
                continue
            assessed_floor_area = True
            occupants = [detection.bbox for detection in detections[first_detection:]]
            occupants.extend(active_hold_bounds.get(lane, ()))
            if any(
                bottom >= line_y_here - above_line and top <= line_y_here + below_line
                for _, top, _, bottom in occupants
            ):
                continue
            colored_per_row = np.count_nonzero(visible_mask & near_line, axis=1)
            if colored_per_row.sum() <= 0.005 * visible_area and not np.any(
                colored_per_row >= np.maximum(4, 0.12 * row_width)
            ):
                clear_lanes.append(lane)
        return detections, dropped, tuple(clear_lanes) if assessed_floor_area else None

    def _components(
        self,
        labels: np.ndarray,
        color_confidence: np.ndarray,
        shape: tuple[int, int],
    ) -> tuple[list[_Detection], int]:
        detector = self.calibration.detector
        height, width = shape
        if not labels.any():
            return [], 0

        # Run-length connected components.  Runs are extracted per row and
        # unioned with overlapping runs of the SAME palette label in the
        # previous row.  This avoids a pixel-sized Python loop.
        union_find = _UnionFind()
        run_starts: list[int] = []
        run_ends: list[int] = []
        run_rows: list[int] = []
        run_nodes: list[int] = []
        run_colors: list[int] = []
        previous: list[tuple[int, int, int, int]] = []

        for row_index in range(height):
            row = labels[row_index]
            if not row.any():
                previous = []
                continue
            changes = np.flatnonzero(row[1:] != row[:-1]) + 1
            starts = np.concatenate(([0], changes))
            ends = np.concatenate((changes, [row.size]))
            current: list[tuple[int, int, int, int]] = []
            for start, end in zip(starts, ends):
                color = int(row[start])
                if color == 0:
                    continue
                node = union_find.add()
                current.append((int(start), int(end), color, node))
            overlap = 0
            for start, end, color, node in current:
                while overlap < len(previous) and previous[overlap][1] <= start:
                    overlap += 1
                other = overlap
                while other < len(previous) and previous[other][0] < end:
                    if previous[other][2] == color:
                        union_find.union(node, previous[other][3])
                    other += 1
            previous = current
            for start, end, color, node in current:
                run_starts.append(start)
                run_ends.append(end)
                run_rows.append(row_index)
                run_nodes.append(node)
                run_colors.append(color)

        if not run_starts:
            return [], 0

        starts = np.asarray(run_starts, dtype=np.int64)
        ends = np.asarray(run_ends, dtype=np.int64)
        rows = np.asarray(run_rows, dtype=np.int64)
        colors = np.asarray(run_colors, dtype=np.int64)
        roots = np.asarray([union_find.find(node) for node in run_nodes], dtype=np.int64)
        unique_roots, component_index = np.unique(roots, return_inverse=True)
        component_count = int(unique_roots.size)

        area = (ends - starts).astype(np.float64)
        sum_x = (starts + ends - 1).astype(np.float64) * area / 2.0
        sum_x2 = _sum_squares_last(ends - 1) - _sum_squares_last(starts - 1)
        sum_y = rows.astype(np.float64) * area
        sum_y2 = rows.astype(np.float64) ** 2 * area
        sum_xy = rows.astype(np.float64) * sum_x

        counts = np.bincount(component_index, minlength=component_count).astype(np.float64)
        areas = np.bincount(component_index, weights=area, minlength=component_count)
        sum_xs = np.bincount(component_index, weights=sum_x, minlength=component_count)
        sum_x2s = np.bincount(component_index, weights=sum_x2, minlength=component_count)
        sum_ys = np.bincount(component_index, weights=sum_y, minlength=component_count)
        sum_y2s = np.bincount(component_index, weights=sum_y2, minlength=component_count)
        sum_xys = np.bincount(component_index, weights=sum_xy, minlength=component_count)

        cx = sum_xs / np.maximum(areas, 1.0)
        cy = sum_ys / np.maximum(areas, 1.0)
        var_x = np.maximum(sum_x2s / np.maximum(areas, 1.0) - cx * cx, 0.0)
        var_y = np.maximum(sum_y2s / np.maximum(areas, 1.0) - cy * cy, 0.0)
        covariance = sum_xys / np.maximum(areas, 1.0) - cx * cy
        trace = var_x + var_y
        discriminant = np.sqrt(np.maximum((var_x - var_y) ** 2 + 4.0 * covariance ** 2, 0.0))
        major = 0.5 * (trace + discriminant)
        minor = np.maximum(0.5 * (trace - discriminant), 1e-6)
        elongation = np.sqrt(np.maximum(major, 0.0) / minor)
        orientation = 0.5 * np.arctan2(2.0 * covariance, var_x - var_y)

        min_x = np.full(component_count, width, dtype=np.int64)
        max_x = np.zeros(component_count, dtype=np.int64)
        min_y = np.full(component_count, height, dtype=np.int64)
        max_y = np.zeros(component_count, dtype=np.int64)
        np.minimum.at(min_x, component_index, starts)
        np.maximum.at(max_x, component_index, ends)
        np.minimum.at(min_y, component_index, rows)
        np.maximum.at(max_y, component_index, rows + 1)

        component_colors = np.zeros(component_count, dtype=np.int64)
        component_colors[component_index] = colors
        # Colour confidence is approximately uniform for pixels of one palette
        # label, so this per-label average is sufficient for detection scoring.
        palette_count = len(self.calibration.palette) + 1
        confidence_sum = np.bincount(
            labels.reshape(-1), weights=color_confidence.reshape(-1), minlength=palette_count
        )
        confidence_count = np.bincount(
            labels.reshape(-1), minlength=palette_count
        ).astype(np.float64)
        palette_confidence = confidence_sum / np.maximum(confidence_count, 1.0)

        frame_area = float(height * width)
        min_area = float(detector["min_area_frac"]) * frame_area
        max_area = float(detector["max_area_frac"]) * frame_area
        diagonal = hypot(float(width), float(height))
        arc_min_length = float(detector["arc_min_length_frac"]) * diagonal
        note_max_elongation = float(detector["note_max_elongation"])
        arc_min_elongation = float(detector["arc_min_elongation"])
        min_color_confidence = float(detector["min_color_confidence"])
        min_detection_confidence = float(detector["min_detection_confidence"])

        candidates: list[tuple[float, _Detection]] = []
        dropped = 0
        for index in range(component_count):
            component_area = float(areas[index])
            if component_area < min_area or component_area > max_area:
                dropped += 1
                continue
            center = (float(cx[index]) / width, float(cy[index]) / height)
            zone = self.calibration.zone_at(center)
            if zone is None:
                dropped += 1
                continue
            zone_config = self.calibration.zone(zone)
            color_index = int(component_colors[index])
            if color_index <= 0:
                dropped += 1
                continue
            entry = self.calibration.palette[color_index - 1]
            color_conf = float(palette_confidence[color_index])
            if color_conf < min_color_confidence:
                dropped += 1
                continue
            component_elongation = float(elongation[index])
            if entry["kind"] == "arc" and component_elongation >= note_max_elongation:
                kind = "arc"
            elif entry["kind"] == "note" and component_elongation < arc_min_elongation:
                kind = "note"
            else:
                kind = "arc" if component_elongation >= arc_min_elongation else "note"
            if kind not in zone_config.accepts:
                dropped += 1
                continue
            box_width = float(max_x[index] - min_x[index]) / width
            box_height = float(max_y[index] - min_y[index]) / height
            if kind == "arc":
                extent = hypot(
                    float(max_x[index] - min_x[index]),
                    float(max_y[index] - min_y[index]),
                )
                if extent < arc_min_length:
                    dropped += 1
                    continue
                if (
                    float(max_y[index] - min_y[index]) / height
                    < float(detector["arc_min_bbox_height_frac"])
                ):
                    dropped += 1
                    continue
                shape_score = float(np.clip((component_elongation - 1.0) / 5.0, 0.0, 1.0))
            else:
                shape_score = 1.0 / (1.0 + max(0.0, component_elongation - 1.0))
            area_score = float(np.clip(log(max(component_area, 1.0) / max(min_area, 1.0))
                                       / log(25.0), 0.0, 1.0))
            confidence = float(
                np.clip(
                    0.45 * color_conf + 0.25 * area_score + 0.30 * shape_score,
                    0.0,
                    1.0,
                )
            )
            if confidence < min_detection_confidence:
                dropped += 1
                continue
            fill = component_area / max(
                float(max_x[index] - min_x[index]) * float(max_y[index] - min_y[index]),
                1.0,
            )
            detection = _Detection(
                kind=kind,
                xy=center,
                bbox=(
                    float(min_x[index]) / width,
                    float(min_y[index]) / height,
                    float(max_x[index]) / width,
                    float(max_y[index]) / height,
                ),
                area=int(component_area),
                color=str(entry["name"]),
                color_index=color_index,
                zone=zone,
                elongation=component_elongation,
                fill=float(fill),
                confidence=confidence,
                component_index=index,
            )
            candidates.append((confidence, detection))

        candidates.sort(key=lambda item: item[0], reverse=True)
        max_detections = int(detector["max_detections"])
        if len(candidates) > max_detections:
            dropped += len(candidates) - max_detections
            candidates = candidates[:max_detections]
        detections = [item[1] for item in candidates]

        # Only elongated components need the extra pixel sampling for a
        # centerline.  This keeps the common compact-note path cheap.
        for detection in detections:
            if detection.kind != "arc":
                continue
            index = detection.component_index
            detection.points = self._arc_centerline(
                index,
                component_index,
                starts,
                ends,
                rows,
                float(cx[index]),
                float(cy[index]),
                float(orientation[index]),
                width,
                height,
            )
        return detections, dropped

    def _components_opencv(
        self,
        labels: np.ndarray,
        color_confidence: np.ndarray,
        shape: tuple[int, int],
    ) -> tuple[list[_Detection], int]:
        detector = self.calibration.detector
        height, width = shape
        if not labels.any():
            return [], 0
        count, components, stats, centroids = _cv2.connectedComponentsWithStats(
            labels, connectivity=8
        )
        if count <= 1:
            return [], 0
        palette_count = len(self.calibration.palette) + 1
        confidence_sum = np.bincount(
            labels.reshape(-1), weights=color_confidence.reshape(-1),
            minlength=palette_count,
        )
        confidence_count = np.bincount(
            labels.reshape(-1), minlength=palette_count
        ).astype(np.float64)
        palette_confidence = confidence_sum / np.maximum(confidence_count, 1.0)

        frame_area = float(height * width)
        min_area = float(detector["min_area_frac"]) * frame_area
        max_area = float(detector["max_area_frac"]) * frame_area
        diagonal = hypot(float(width), float(height))
        arc_min_length = float(detector["arc_min_length_frac"]) * diagonal
        note_max_elongation = float(detector["note_max_elongation"])
        arc_min_elongation = float(detector["arc_min_elongation"])
        min_color_confidence = float(detector["min_color_confidence"])
        min_detection_confidence = float(detector["min_detection_confidence"])
        bins = int(detector["arc_centerline_bins"])

        candidates: list[tuple[float, _Detection]] = []
        dropped = 0
        for component_label in range(1, count):
            left, top, box_w, box_h, area = (
                int(value) for value in stats[component_label]
            )
            if area < min_area or area > max_area or box_w <= 0 or box_h <= 0:
                dropped += 1
                continue
            roi_components = components[top:top + box_h, left:left + box_w] == component_label
            roi_labels = labels[top:top + box_h, left:left + box_w]
            color_pixels = roi_labels[roi_components]
            if color_pixels.size == 0:
                dropped += 1
                continue
            color_index = int(color_pixels[0])
            if color_index <= 0:
                dropped += 1
                continue
            entry = self.calibration.palette[color_index - 1]
            color_conf = float(palette_confidence[color_index])
            if color_conf < min_color_confidence:
                dropped += 1
                continue
            center_x, center_y = centroids[component_label]
            center = (float(center_x) / width, float(center_y) / height)
            zone = self.calibration.zone_at(center)
            if zone is None:
                dropped += 1
                continue
            zone_config = self.calibration.zone(zone)
            moments = _cv2.moments(roi_components.astype(np.uint8), binaryImage=True)
            m00 = float(moments["m00"])
            if m00 <= 1e-6:
                dropped += 1
                continue
            var_x = max(float(moments["mu20"]) / m00, 0.0)
            var_y = max(float(moments["mu02"]) / m00, 0.0)
            covariance = float(moments["mu11"]) / m00
            trace = var_x + var_y
            discriminant = np.sqrt(max((var_x - var_y) ** 2 + 4.0 * covariance ** 2, 0.0))
            major = 0.5 * (trace + discriminant)
            minor = max(0.5 * (trace - discriminant), 1e-6)
            component_elongation = float(np.sqrt(max(major, 0.0) / minor))
            orientation = 0.5 * float(np.arctan2(2.0 * covariance, var_x - var_y))
            if entry["kind"] == "arc" and component_elongation >= note_max_elongation:
                kind = "arc"
            elif entry["kind"] == "note" and component_elongation < arc_min_elongation:
                kind = "note"
            else:
                kind = "arc" if component_elongation >= arc_min_elongation else "note"
            if kind not in zone_config.accepts:
                dropped += 1
                continue
            if kind == "arc":
                extent = hypot(float(box_w), float(box_h))
                if extent < arc_min_length:
                    dropped += 1
                    continue
                if box_h / height < float(detector["arc_min_bbox_height_frac"]):
                    dropped += 1
                    continue
                shape_score = float(np.clip((component_elongation - 1.0) / 5.0, 0.0, 1.0))
            else:
                shape_score = 1.0 / (1.0 + max(0.0, component_elongation - 1.0))
            area_score = float(np.clip(
                log(max(area, 1.0) / max(min_area, 1.0)) / log(25.0), 0.0, 1.0
            ))
            confidence = float(np.clip(
                0.45 * color_conf + 0.25 * area_score + 0.30 * shape_score,
                0.0, 1.0,
            ))
            if confidence < min_detection_confidence:
                dropped += 1
                continue
            points: tuple[Point, ...] = ()
            if kind == "arc":
                local_rows, local_columns = np.nonzero(roi_components)
                points = self._centerline_from_pixels(
                    local_columns.astype(np.float64) + left + 0.5,
                    local_rows.astype(np.float64) + top + 0.5,
                    float(center_x),
                    float(center_y),
                    orientation,
                    width,
                    height,
                    bins,
                )
            detection = _Detection(
                kind=kind,
                xy=center,
                bbox=(
                    left / width,
                    top / height,
                    (left + box_w) / width,
                    (top + box_h) / height,
                ),
                area=area,
                color=str(entry["name"]),
                color_index=color_index,
                zone=zone,
                elongation=component_elongation,
                fill=area / max(float(box_w * box_h), 1.0),
                confidence=confidence,
                component_index=component_label,
                points=points,
            )
            candidates.append((confidence, detection))

        candidates.sort(key=lambda item: item[0], reverse=True)
        max_detections = int(detector["max_detections"])
        if len(candidates) > max_detections:
            dropped += len(candidates) - max_detections
            candidates = candidates[:max_detections]
        return [item[1] for item in candidates], dropped

    def _centerline_from_pixels(
        self,
        x_values: np.ndarray,
        y_values: np.ndarray,
        center_x: float,
        center_y: float,
        orientation: float,
        width: int,
        height: int,
        bins: int,
    ) -> tuple[Point, ...]:
        if x_values.size == 0:
            return ()
        ux, uy = cos(orientation), sin(orientation)
        projection = (x_values - center_x) * ux + (y_values - center_y) * uy
        order = np.argsort(projection)
        chunks = np.array_split(order, min(bins, order.size))
        points: list[Point] = []
        for chunk in chunks:
            if chunk.size == 0:
                continue
            point = (
                float(np.clip(x_values[chunk].mean() / width, 0.0, 1.0)),
                float(np.clip(y_values[chunk].mean() / height, 0.0, 1.0)),
            )
            if not points or hypot(
                point[0] - points[-1][0], point[1] - points[-1][1]
            ) > 1e-4:
                points.append(point)
        return tuple(points)

    def _arc_centerline(
        self,
        index: int,
        component_index: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        rows: np.ndarray,
        cx: float,
        cy: float,
        orientation: float,
        width: int,
        height: int,
    ) -> tuple[Point, ...]:
        selected = component_index == index
        if not bool(selected.any()):
            return ()
        run_starts = starts[selected]
        run_ends = ends[selected]
        run_rows = rows[selected].astype(np.float64) + 0.5
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for start, end, row in zip(run_starts, run_ends, run_rows):
            length = int(end - start)
            if length <= 2:
                sample = np.asarray([start + (length - 1) / 2.0])
            else:
                sample = np.asarray([float(start), (start + end - 1) / 2.0, float(end - 1)])
            xs.append(sample)
            ys.append(np.full(sample.shape, row))
        x_values = np.concatenate(xs)
        y_values = np.concatenate(ys)
        ux, uy = cos(orientation), sin(orientation)
        projection = (x_values - cx) * ux + (y_values - cy) * uy
        order = np.argsort(projection)
        bins = int(self.calibration.detector["arc_centerline_bins"])
        chunks = np.array_split(order, min(bins, order.size))
        points: list[Point] = []
        for chunk in chunks:
            if chunk.size == 0:
                continue
            point = (
                float(np.clip(x_values[chunk].mean() / width, 0.0, 1.0)),
                float(np.clip(y_values[chunk].mean() / height, 0.0, 1.0)),
            )
            if not points or hypot(point[0] - points[-1][0], point[1] - points[-1][1]) > 1e-4:
                points.append(point)
        return tuple(points)

    def _update_tracks(
        self, detections: list[_Detection], now: float, line: tuple[Point, Point]
    ) -> None:
        detector = self.calibration.detector
        base_gate = float(detector["max_track_distance_frac"])
        max_misses = int(detector["max_track_misses"])
        arc_reacquire_s = float(detector["arc_reacquire_s"])
        min_hits = int(detector["min_track_hits"])
        history_len = int(detector["history_len"])
        smoothing = float(detector["velocity_smoothing"])
        min_speed = float(detector["min_speed_frac_s"])
        max_speed = float(detector["max_speed_frac_s"])
        hold_body_enabled = float(detector["hold_body_min_run_frac"]) > 0.0
        recede = float(detector["hold_head_recede_frac"])
        eta_samples = int(detector["eta_inverse_depth_samples"])

        def can_reacquire(state: _TrackState) -> bool:
            return (
                arc_reacquire_s > 0.0
                and state.kind == "arc"
                and state.hits >= min_hits
            )

        candidates: list[tuple[float, int, int]] = []
        recoverable_arcs: list[_TrackState] = []
        expired_arcs: set[int] = set()
        # The center of a shrinking tail or newly visible long body can jump
        # away from the ordinary motion gate. Only its proved owner may use it.
        matches: dict[int, int] = {}
        for detection_index, detection in enumerate(detections):
            owner = detection.hold_tail_of if detection.hold_tail_of is not None else detection.clipped_hold_of
            if owner is not None:
                track = self._tracks.get(owner)
                if (track is not None and track.lane == detection.lane
                        and (detection.hold_tail_of is None or track.hold_active)):
                    matches[owner] = detection_index
        for track_id, state in self._tracks.items():
            if track_id in matches:
                continue
            elapsed = max(0.0, now - state.last_seen)
            if (
                arc_reacquire_s > 0.0
                and state.kind == "arc"
                and round(elapsed, 9) > arc_reacquire_s
            ):
                # A capture gap can exceed the time window before the miss count does.
                expired_arcs.add(track_id)
                continue
            if state.misses > max_misses:
                if can_reacquire(state):
                    recoverable_arcs.append(state)
                continue
            predicted = (
                float(np.clip(state.xy[0] + state.velocity[0] * elapsed, 0.0, 1.0)),
                float(np.clip(state.xy[1] + state.velocity[1] * elapsed, 0.0, 1.0)),
            )
            size = max(
                state.bbox[2] - state.bbox[0],
                state.bbox[3] - state.bbox[1],
                0.01,
            )
            gate = min(
                0.30,
                base_gate
                + 0.25 * size
                + 0.45 * hypot(*state.velocity) * elapsed,
            )
            for detection_index, detection in enumerate(detections):
                if detection.hold_tail_of is not None or detection.clipped_hold_of is not None:
                    continue
                note_like = {"note", "hold"}
                if detection.kind != state.kind and not (
                    detection.kind in note_like and state.kind in note_like
                ):
                    continue
                same_color = detection.color == state.color
                if state.kind == "arc" and not same_color:
                    # A crossing can make the other color the nearest arc.
                    continue
                if (
                    state.hold_active
                    and detection.kind != "hold"
                    and detection.bbox[3] < state.bbox[3] - 0.04
                ):
                    # A separated upper run is a later head, not the incumbent
                    # hold's near-line tail.
                    continue
                distance = hypot(
                    detection.xy[0] - predicted[0], detection.xy[1] - predicted[1]
                )
                if distance > gate:
                    continue
                color_penalty = 0.0 if same_color else 0.25
                lane_penalty = (
                    0.35
                    if (
                        detection.lane is not None
                        and state.lane is not None
                        and detection.lane != state.lane
                    )
                    else 0.0
                )
                cost = distance / max(gate, 1e-6) + color_penalty + lane_penalty
                candidates.append((cost, track_id, detection_index))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        used_tracks = set(matches)
        used_detections = set(matches.values())
        for _, track_id, detection_index in candidates:
            if track_id in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(detection_index)
            matches[track_id] = detection_index
        if recoverable_arcs:
            recovered = _recover_arc_matches(recoverable_arcs, detections, used_detections, line)
            matches.update(recovered)
            used_detections.update(recovered.values())

        for track_id, state in list(self._tracks.items()):
            if track_id not in matches:
                state.misses += 1
                if not state.hold_active:
                    state.hold_candidate_since = None
                    state.hold_head_since = None
                    state.hold_head_y = None
                if track_id in expired_arcs or (state.misses > max_misses and not can_reacquire(state)):
                    self._vanished_events.append(
                        VanishedTrack(
                            track_id=state.track_id,
                            kind=state.kind,  # type: ignore[arg-type]
                            last_xy=state.xy,
                            last_seen_s=state.last_seen,
                            misses=state.misses,
                            reason=(
                                "hold_released"
                                if state.hold_active
                                else "missed"
                            ),
                            lane=state.lane,
                            hold_start_s=state.hold_start_s,
                            hold_duration_s=(
                                max(0.0, state.last_seen - state.hold_start_s)
                                if state.hold_start_s is not None
                                else None
                            ),
                        )
                    )
                    del self._tracks[track_id]
                continue
            detection = detections[matches[track_id]]
            history = state.history
            history.append((now, detection.xy[0], detection.xy[1]))
            fit = _fit_velocity(history, state.velocity, min_speed, max_speed)
            if state.hits <= 1:
                velocity = fit
            else:
                velocity = (
                    (1.0 - smoothing) * state.velocity[0] + smoothing * fit[0],
                    (1.0 - smoothing) * state.velocity[1] + smoothing * fit[1],
                )
            speed = hypot(*velocity)
            if speed > max_speed:
                velocity = (velocity[0] * max_speed / speed, velocity[1] * max_speed / speed)
            state.xy = detection.xy
            state.bbox = detection.bbox
            state.velocity = velocity
            state.zone = detection.zone
            state.color = detection.color
            state.points = detection.points
            state.lane = detection.lane if detection.lane is not None else state.lane
            state.contact_xy = (
                detection.contact_xy
                if detection.contact_xy is not None
                else state.contact_xy
            )
            if state.kind in ("note", "hold"):
                state.head_history.append((now, float(detection.bbox[3])))
                sample_limit = max(3, eta_samples if eta_samples > 1 else 3)
                while len(state.head_history) > sample_limit:
                    state.head_history.popleft()
            if state.hold_active:
                state.kind = "hold"
                state.hold_head_since = None
                state.hold_head_y = None
            elif detection.kind == "hold":
                head_y = float(detection.bbox[3])
                if (
                    state.hold_candidate_since is None
                    or (
                        state.hold_head_y is not None
                        and head_y < state.hold_head_y - recede
                    )
                ):
                    state.hold_candidate_since = now
                    state.hold_head_since = now
                    state.hold_head_y = head_y
                else:
                    state.hold_head_y = max(state.hold_head_y or head_y, head_y)
                if (
                    now - state.hold_candidate_since
                    >= float(detector["hold_confirm_s"])
                ):
                    state.hold_active = True
                    state.hold_start_s = state.hold_candidate_since
                    state.kind = "hold"
            else:
                state.hold_candidate_since = None
                state.hold_head_since = None
                state.hold_head_y = None
            state.hits += 1
            state.arc_reappeared = state.kind == "arc" and state.misses > 0
            state.misses = 0
            state.last_seen = now
            state.detection_confidence = (
                0.7 * detection.confidence + 0.3 * state.detection_confidence
            )

        for detection_index, detection in enumerate(detections):
            if (detection_index in used_detections or detection.hold_tail_of is not None
                    or detection.clipped_hold_of is not None):
                continue
            history: deque[tuple[float, float, float]] = deque(maxlen=history_len)
            history.append((now, detection.xy[0], detection.xy[1]))
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = _TrackState(
                track_id=track_id,
                kind="note" if detection.kind == "hold" else detection.kind,
                color=detection.color,
                zone=detection.zone,
                history=history,
                bbox=detection.bbox,
                xy=detection.xy,
                velocity=(0.0, 0.0),
                hits=1,
                misses=0,
                first_t=now,
                last_seen=now,
                detection_confidence=detection.confidence,
                points=detection.points,
                lane=detection.lane,
                contact_xy=detection.contact_xy,
                hold_active=False,
                hold_start_s=None,
                hold_candidate_since=now if detection.kind == "hold" else None,
                hold_head_since=now if detection.kind == "hold" else None,
                hold_head_y=float(detection.bbox[3]) if detection.kind == "hold" else None,
                head_history=deque([(now, float(detection.bbox[3]))], maxlen=max(3, eta_samples if eta_samples > 1 else 3)),
            )

    def _track_confidence(self, state: _TrackState) -> float:
        hit_factor = 1.0 - exp(-state.hits / 3.0)
        miss_factor = 1.0 / (1.0 + 0.45 * state.misses)
        return float(
            np.clip(state.detection_confidence * (0.5 + 0.5 * hit_factor) * miss_factor, 0.0, 1.0)
        )

    def _tracks_to_results(
        self,
        now: float,
        line: tuple[Point, Point],
        line_confidence: float,
    ) -> tuple[tuple[NoteTrack, ...], tuple[ArcTrack, ...], tuple[Target, ...]]:
        detector = self.calibration.detector
        min_hits = int(detector["min_track_hits"])
        max_misses = int(detector["max_track_misses"])
        min_speed = float(detector["min_speed_frac_s"])
        eta_max = float(detector["eta_max_s"])
        horizon = float(detector["target_horizon_s"])
        min_target_conf = float(detector["min_target_confidence"])
        tolerance = float(detector["line_tolerance_frac"])
        arc_reacquire_s = float(detector["arc_reacquire_s"])
        line_factor = 0.55 + 0.45 * float(np.clip(line_confidence, 0.0, 1.0))
        hold_body_enabled = float(detector["hold_body_min_run_frac"]) > 0.0
        hold_head_confirm = float(detector["hold_head_confirm_s"])
        active_hold_lanes = {
            state.lane
            for state in self._tracks.values()
            if state.hold_active and state.lane is not None
        }

        notes: list[NoteTrack] = []
        arcs: list[ArcTrack] = []
        targets: list[Target] = []
        for state in self._tracks.values():
            track_confidence = self._track_confidence(state)
            age = max(0.0, now - state.first_t)
            speed = hypot(*state.velocity)
            motion_factor = float(
                np.clip(speed / max(min_speed * 3.0, 1e-6), 0.0, 1.0)
            )
            lane = state.lane
            arc_min_speed = float(detector["arc_min_speed_frac_s"])
            static_arc = (
                state.kind == "arc"
                and arc_min_speed > 0.0
                and age > float(detector["arc_static_age_s"])
                and speed < arc_min_speed
            )
            contact = (
                self._lane_contact(self.calibration, lane, line)
                if lane is not None
                else state.contact_xy
            )
            is_hold = False
            if state.kind in ("note", "hold"):
                hold_pending = bool(
                    hold_body_enabled
                    and state.misses == 0
                    and state.hold_head_since is not None
                    and now - state.hold_head_since >= hold_head_confirm
                )
                is_hold = bool(
                    state.hold_active or state.kind == "hold" or hold_pending
                )
                if is_hold:
                    if contact is None or not hold_body_enabled:
                        target_xy = contact if contact is not None else state.xy
                        eta = 0.0
                    else:
                        target_xy = contact
                        line_y = self._line_y_at(line, contact[0])
                        head_y = float(state.bbox[3])
                        eta = self._inverse_depth_eta(state, line_y, detector)
                        if eta is None:
                            if head_y < line_y - tolerance:
                                speed_y = max(
                                    float(state.velocity[1]),
                                    float(detector["min_speed_frac_s"]) * 3.0,
                                )
                                eta = float(
                                    min(eta_max, max(0.0, (line_y - head_y) / speed_y))
                                )
                            else:
                                eta = 0.0
                    geometry = 1.0
                    approaching = True
                    confidence = float(np.clip(track_confidence * line_factor, 0.0, 1.0))
                else:
                    target_xy, eta, geometry, approaching = _line_target(
                        state.xy, state.velocity, line, tolerance, eta_max
                    )
                    if lane is not None and contact is not None:
                        line_y = self._line_y_at(line, contact[0])
                        near_margin = (
                            0.0
                            if hold_body_enabled and lane in active_hold_lanes
                            else tolerance
                        )
                        if state.bbox[3] >= line_y - near_margin:
                            eta = 0.0
                            approaching = True
                        target_xy = contact
                        inverse_eta = self._inverse_depth_eta(state, line_y, detector)
                        if inverse_eta is not None:
                            eta = inverse_eta
                    confidence = float(
                        np.clip(
                            track_confidence
                            * (0.55 + 0.45 * motion_factor)
                            * (0.55 + 0.45 * geometry)
                            * line_factor,
                            0.0,
                            1.0,
                        )
                    )
                hold_start = state.hold_start_s if state.hold_active else None
                hold_duration = (
                    max(0.0, now - hold_start)
                    if hold_start is not None
                    else None
                )
                notes.append(
                    NoteTrack(
                        track_id=state.track_id,
                        xy=state.xy,
                        bbox=state.bbox,
                        velocity=state.velocity,
                        color=state.color,
                        zone=state.zone,
                        eta_s=eta,
                        target_xy=target_xy,
                        confidence=confidence,
                        detection_confidence=state.detection_confidence,
                        age_s=age,
                        hits=state.hits,
                        misses=state.misses,
                        approaching=approaching,
                        kind="hold" if is_hold else "note",
                        lane=lane,
                        hold_active=state.hold_active,
                        hold_start_s=hold_start,
                        hold_duration_s=hold_duration,
                        contact_xy=contact,
                    )
                )
            else:
                touch_path = _order_touch_path(state.points or (state.xy,), line)
                target_xy, eta, geometry, approaching = _arc_target(
                    touch_path, state.velocity, line, tolerance, eta_max
                )
                use_sky_endpoint = (
                    bool(detector["arc_active_target"])
                    and eta is None
                    and not static_arc
                    and bool(touch_path)
                    and state.bbox[1] <= float(detector["arc_target_top_frac"])
                )
                if use_sky_endpoint:
                    # Sky arcs are active touch routes.  Use the head of the
                    # ordered path as the immediate contact target when the
                    # ribbon is not visibly approaching the judgement line.
                    head_history_s = max(0.06, arc_reacquire_s) if state.arc_reappeared else 0.06
                    if (not state.misses and len(state.history) >= 2
                            and now - state.history[-2][0] <= head_history_s):
                        touch_path = _preserve_arc_head(touch_path, state.fallback_arc_path)
                    eta = 0.0
                    target_xy = touch_path[-1]
                    approaching = True
                    geometry = max(geometry, 0.7)
                if not state.misses:
                    state.fallback_arc_path = touch_path if use_sky_endpoint else ()
                confidence = float(
                    np.clip(
                        track_confidence
                        * (0.55 + 0.45 * motion_factor)
                        * (0.50 + 0.50 * geometry)
                        * 0.92
                        * line_factor
                        * (0.35 if static_arc else 1.0),
                        0.0,
                        1.0,
                    )
                )
                arcs.append(
                    ArcTrack(
                        track_id=state.track_id,
                        xy=state.xy,
                        bbox=state.bbox,
                        velocity=state.velocity,
                        color=state.color,
                        zone=state.zone,
                        points=state.points,
                        touch_path=touch_path,
                        eta_s=eta,
                        target_xy=target_xy,
                        confidence=confidence,
                        detection_confidence=state.detection_confidence,
                        age_s=age,
                        hits=state.hits,
                        misses=state.misses,
                        approaching=approaching,
                    )
                )
            if (
                state.hits >= min_hits
                and eta is not None
                and 0.0 <= eta <= horizon
                and target_xy is not None
                and confidence >= min_target_conf
                and not static_arc
                and (
                    state.kind != "arc"
                    or not bool(detector["arc_active_target"])
                    or state.bbox[1] <= float(detector["arc_target_top_frac"])
                )
                and not (state.hold_active and state.misses > 0)
                and not (state.kind == "arc" and state.misses > max_misses)
            ):
                targets.append(
                    Target(
                        track_id=state.track_id,
                        kind=(
                            "hold"
                            if is_hold
                            else ("note" if state.kind in ("note", "hold") else "arc")
                        ),
                        target_xy=target_xy,
                        eta_s=eta,
                        confidence=confidence,
                        zone=state.zone,
                        color=state.color,
                        lane=lane if state.kind in ("note", "hold") else None,
                        hold_active=state.hold_active,
                        hold_start_s=state.hold_start_s,
                        hold_duration_s=(
                            max(0.0, now - state.hold_start_s)
                            if state.hold_active and state.hold_start_s is not None
                            else None
                        ),
                    )
                )

        notes.sort(
            key=lambda note: (
                note.eta_s is None,
                note.eta_s if note.eta_s is not None else 0.0,
                -note.confidence,
            )
        )
        arcs.sort(
            key=lambda arc: (
                arc.eta_s is None,
                arc.eta_s if arc.eta_s is not None else 0.0,
                -arc.confidence,
            )
        )
        targets.sort(key=lambda target: (target.eta_s if target.eta_s is not None else 0.0, -target.confidence))
        return tuple(notes), tuple(arcs), tuple(targets)
