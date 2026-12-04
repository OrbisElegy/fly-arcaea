"""Estimate when a measured arc-tap floor shadow crosses a calibrated line."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np

from .arctap import ArcTapObservation
from .models import Point

try:
    import cv2 as _cv2
except ImportError:  # This opt-in detector uses the realtime extra.
    _cv2 = None


_FRAME_WIDTH, _FRAME_HEIGHT = 1280, 720
_FRAME_SHAPE = (_FRAME_HEIGHT, _FRAME_WIDTH, 3)
_FLOOR_TOP, _FLOOR_BOTTOM = 320, 711
_VANISHING_Y = 53.0
_KERNEL = np.ones((3, 7), dtype=np.uint8)
_NS = 1_000_000_000
_HISTORY_SIZE = 6
_HISTORY_GAP_NS = 60_000_000
_AMBIGUITY_GAP = 0.11
_MIN_HISTORY_NS = 45_000_000
_MAX_FORECAST_S = 0.36


@dataclass(frozen=True, slots=True)
class _Shadow:
    center_xy_px: Point
    far_edge_xy_px: tuple[Point, Point]
    near_edge_xy_px: tuple[Point, Point]
    width_px: float
    mask_pixels: int


@dataclass(frozen=True, slots=True)
class ArcTapShadowEvidence:
    """An observed trapezoid on one exact source frame, in native pixels."""

    source_pts_ns: int
    center_xy_px: Point
    far_edge_xy_px: tuple[Point, Point]
    near_edge_xy_px: tuple[Point, Point]
    width_px: float
    mask_pixels: int
    association_cost: float


@dataclass(frozen=True, slots=True)
class ArcTapShadowEstimate:
    """A geometric crossing extrapolated from measured shadow evidence."""

    track_id: int
    crossing_pts_ns: int
    shadow: ArcTapShadowEvidence
    history: tuple[ArcTapShadowEvidence, ...]
    floor_y_px: float

    @property
    def source_pts_ns(self) -> int:
        return self.shadow.source_pts_ns


def _valid_image(rgb: np.ndarray) -> bool:
    return isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == _FRAME_SHAPE


def _fit_edge(rows: np.ndarray, xs: np.ndarray, lo: int, hi: int) -> tuple[float, float] | None:
    slope, intercept = np.polyfit(rows, xs, 1)
    error = np.abs(xs - (slope * rows + intercept))
    good = error <= max(3, np.quantile(error, 0.90))
    slope, intercept = np.polyfit(rows[good], xs[good], 1)
    error = np.abs(xs - (slope * rows + intercept))
    if np.quantile(error, 0.90) > 7:
        return None
    return float(slope * lo + intercept), float(slope * hi + intercept)


def _shadows(rgb: np.ndarray, background: np.ndarray) -> list[_Shadow]:
    # A negative channel difference cannot satisfy the positive minimum.
    delta = _cv2.subtract(rgb[_FLOOR_TOP:_FLOOR_BOTTOM], background)
    r, g, b = _cv2.split(delta)
    low = np.minimum(np.minimum(r, g), b)
    high = np.maximum(np.maximum(r, g), b)
    neutral = (low >= 6) & (high - low <= 26)
    opened = _cv2.morphologyEx(neutral.astype(np.uint8), _cv2.MORPH_OPEN, _KERNEL)
    _, labels, stats, _ = _cv2.connectedComponentsWithStats(opened, connectivity=8)
    found = []
    for index, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if (width < 100 or height < 15 or area < 1350 or left < 2 or left + width >= _FRAME_WIDTH - 2
                or top < 2 or top + height >= opened.shape[0] - 2):
            continue
        shape = labels[top:top + height, left:left + width] == index
        counts = shape.sum(axis=1)
        rows = np.flatnonzero(counts >= max(30, 0.60 * counts.max()))
        if len(rows) < 15:
            continue
        lo, hi = int(rows[0]), int(rows[-1])
        inner = rows[2:-2]
        starts = np.argmax(shape[inner], axis=1)
        stops = width - 1 - np.argmax(shape[inner, ::-1], axis=1)
        left_edge = _fit_edge(inner, starts, lo, hi)
        right_edge = _fit_edge(inner, stops, lo, hi)
        if left_edge is None or right_edge is None:
            continue
        far_width = right_edge[0] - left_edge[0]
        near_width = right_edge[1] - left_edge[1]
        mean_width = (far_width + near_width) * 0.5
        y = (lo + hi) * 0.5 + top + _FLOOR_TOP
        if (not 1.02 * far_width <= near_width <= 1.23 * far_width
                or abs(mean_width - (0.428 * y + 9)) > 19
                or not 0.000115 <= (hi - lo) / (y - _VANISHING_Y) ** 2 <= 0.000260
                or area < 0.53 * mean_width * (hi - lo + 1)):
            continue
        far_y = int(top + lo + _FLOOR_TOP)
        near_y = int(top + hi + _FLOOR_TOP)
        left = int(left)
        far = ((left + left_edge[0], far_y), (left + right_edge[0], far_y))
        near = ((left + left_edge[1], near_y), (left + right_edge[1], near_y))
        x = sum(px for px, _ in far + near) / 4
        found.append(_Shadow((float(x), float(y)), far, near, mean_width, int(area)))
    return found


def _valid_track_id(track_id: int) -> bool:
    return isinstance(track_id, Integral) and not isinstance(track_id, bool) and track_id > 0


def _valid_cuboid(cube: ArcTapObservation, pts_ns: int) -> bool:
    if not (cube.fresh and cube.confirmed and isinstance(cube.source_pts_ns, Integral)
            and not isinstance(cube.source_pts_ns, bool) and cube.source_pts_ns == pts_ns):
        return False
    try:
        x, y = cube.xy_px
        left, top, right, bottom = cube.bbox_xyxy_px
        return (0 <= left <= x < right <= _FRAME_WIDTH
                and 0 <= top <= y < bottom <= _FRAME_HEIGHT)
    except (TypeError, ValueError):
        return False


def _association_cost(
    cube: ArcTapObservation, shadow: _Shadow, previous: ArcTapShadowEvidence | None, pts_ns: int
) -> float | None:
    cube_x, cube_y = cube.xy_px
    width = cube.width_px
    x, y = shadow.center_xy_px
    expected_x = 640 + 0.81 * (cube_x - 640)
    expected_y = 135 + 1.21 * width
    x_limit = 19 + 0.082 * shadow.width_px
    y_limit = 54
    width_error = abs(shadow.width_px - 0.74 * width)
    if (abs(x - expected_x) > x_limit or abs(y - expected_y) > y_limit
            or y - cube_y < 75 or width_error > 0.17 * width):
        return None
    cost = abs(x - expected_x) / x_limit + abs(y - expected_y) / y_limit
    cost += width_error / (0.28 * width)
    if previous is not None:
        dt = (pts_ns - previous.source_pts_ns) / _NS
        dx = x - previous.center_xy_px[0]
        dy = y - previous.center_xy_px[1]
        if not (-5 <= dy <= 7 + dt * 2400 and abs(dx) <= 10 + dt * 970):
            return None
        cost += 0.22 * abs(dy - dt * 1150) / max(15, 1400 * dt)
    return cost


def _crossing(history: deque[ArcTapShadowEvidence], floor_y_px: float) -> int | None:
    if len(history) < 4 or history[-1].source_pts_ns - history[0].source_pts_ns < _MIN_HISTORY_NS:
        return None
    ys = np.array([sample.center_xy_px[1] for sample in history])
    if ys[-1] >= floor_y_px or ys[-1] - ys[0] < 18:
        return None
    latest = history[-1].source_pts_ns
    seconds = np.array([(sample.source_pts_ns - latest) / _NS for sample in history])
    inverse = 1 / (ys - _VANISHING_Y)
    slope, intercept = np.polyfit(seconds, inverse, 1)
    if slope >= 0:
        return None
    reconstructed = slope * seconds + intercept
    if np.any(reconstructed <= 0) or np.max(np.abs(_VANISHING_Y + 1 / reconstructed - ys)) > 5:
        return None
    ahead = (1 / (floor_y_px - _VANISHING_Y) - intercept) / slope
    if not 0 < ahead <= _MAX_FORECAST_S:
        return None
    advance_ns = round(ahead * _NS)
    return latest + advance_ns if advance_ns > 0 else None


class ArcTapShadowTracker:
    """Pair measured floor shapes with fresh cuboids on a pinned 1280x720 RGB view.

    The caller supplies a clear earlier picture of the same playfield. The
    normalized floor_y sets a geometry reference, independent of judgment timing.
    Call observe and reset sequentially for each video stream.
    """

    def __init__(self, reference_rgb: np.ndarray, *, floor_y: float = 613 / 720) -> None:
        if _cv2 is None:
            raise RuntimeError("Arc-tap shadow tracking requires OpenCV from the realtime extra")
        if not _valid_image(reference_rgb):
            raise ValueError("Arc-tap shadow reference must be native 1280x720 uint8 RGB")
        if (not isinstance(floor_y, Real) or not isfinite(floor_y)
                or not _FLOOR_TOP / _FRAME_HEIGHT < floor_y < _FLOOR_BOTTOM / _FRAME_HEIGHT):
            raise ValueError("Arc-tap floor_y must be a normalized value inside the measured floor ROI")
        self._floor_y_px = float(floor_y) * _FRAME_HEIGHT
        self._background = reference_rgb[_FLOOR_TOP:_FLOOR_BOTTOM].copy()
        self._history: dict[int, deque[ArcTapShadowEvidence]] = {}
        self._last_pts_ns: int | None = None

    def reset(self) -> None:
        """Forget prior measurements while keeping the supplied reference and floor calibration."""
        self._history.clear()
        self._last_pts_ns = None

    def observe(
        self, rgb: np.ndarray, pts_ns: int, cuboid_obs: tuple[ArcTapObservation, ...]
    ) -> dict[int, ArcTapShadowEstimate]:
        """Return fresh geometric crossing estimates keyed by the cuboid tracker ID."""
        if (not isinstance(pts_ns, Integral) or isinstance(pts_ns, bool) or pts_ns < 0
                or (self._last_pts_ns is not None and pts_ns <= self._last_pts_ns)):
            return {}
        if not _valid_image(rgb):
            self._history.clear()
            return {}
        pts_ns = int(pts_ns)
        self._last_pts_ns = pts_ns
        observed = defaultdict(list)
        for cube in cuboid_obs:
            if isinstance(cube, ArcTapObservation) and _valid_track_id(cube.track_id):
                observed[int(cube.track_id)].append(cube)
        self._history = {
            track_id: history for track_id, history in self._history.items()
            if len(observed.get(track_id, ())) == 1 and pts_ns - history[-1].source_pts_ns <= _HISTORY_GAP_NS
        }
        cuboids = {
            track_id: items[0] for track_id, items in observed.items()
            if len(items) == 1 and _valid_cuboid(items[0], pts_ns)
        }
        if not cuboids:
            return {}
        shadows = _shadows(rgb, self._background)
        estimates = {}
        for track_id, shadow, cost in self._associate(cuboids, shadows, pts_ns):
            evidence = ArcTapShadowEvidence(
                pts_ns, shadow.center_xy_px, shadow.far_edge_xy_px, shadow.near_edge_xy_px,
                shadow.width_px, shadow.mask_pixels, cost,
            )
            if track_id not in self._history:
                self._history[track_id] = deque(maxlen=_HISTORY_SIZE)
            history = self._history[track_id]
            history.append(evidence)
            crossing = _crossing(history, self._floor_y_px)
            if crossing is not None:
                estimates[track_id] = ArcTapShadowEstimate(track_id, crossing, evidence, tuple(history), self._floor_y_px)
        return estimates

    def _associate(
        self, cuboids: dict[int, ArcTapObservation], shadows: list[_Shadow], pts_ns: int
    ) -> list[tuple[int, _Shadow, float]]:
        by_shadow = defaultdict(list)
        for track_id, cuboid in cuboids.items():
            history = self._history.get(track_id)
            previous = history[-1] if history else None
            choices = []
            for index, shadow in enumerate(shadows):
                cost = _association_cost(cuboid, shadow, previous, pts_ns)
                if cost is not None:
                    choices.append((cost, index))
            choices.sort()
            if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] >= _AMBIGUITY_GAP):
                cost, index = choices[0]
                by_shadow[index].append((cost, track_id))

        matches = []
        for index, contenders in by_shadow.items():
            contenders.sort()
            if len(contenders) == 1 or contenders[1][0] - contenders[0][0] >= _AMBIGUITY_GAP:
                cost, track = contenders[0]
                matches.append((track, shadows[index], cost))
        return matches
