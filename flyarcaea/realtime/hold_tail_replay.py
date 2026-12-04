"""Forecast the visible far edge of a confirmed floor hold in native replay."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from numbers import Integral

import numpy as np

from ..perception.calibration import Calibration
from .hold_tail_motion import HoldTailMotion, center_columns


_FRAME_SIZE = (1280, 720)
_ROWS = np.arange(290, 586)
_LANE_SAMPLE_FRACTIONS = np.array((.21, .27, .33, .39, .61, .67, .73, .79))
_MAX_INTERIOR_BRIDGE_ROWS = 18
_MIN_EDGE_RUN_ROWS = 25
_MAX_COMPETING_RUN_DISTANCE_ROWS = 3 * _MAX_INTERIOR_BRIDGE_ROWS
_HISTORY_NS = 100_000_000
_MIN_HISTORY_SPAN_NS = 45_000_000
_MAX_SAMPLE_GAP_NS = 50_000_000
_MAX_ETA_MS = 450.0
_MOTION_DISAGREEMENT_NS = 28_000_000


class HoldTailReplay:
    """Observe only supplied confirmed hold IDs and return raw crossing PTS.

    The lookup is calibrated for the native four-lane 1280x720 board. A hold
    can have a narrow relaxed association box near the judgement line after
    its main body fades. Its upper edge is measured separately on both sides
    of the lane seam. Lane-center motion can resolve a displaced edge. No
    cached forecast is returned without a current edge.
    """

    def __init__(self, calibration: Calibration, *, use_motion: bool = True) -> None:
        self._columns, self._stripe_y, self._vanishing_y = _lane_columns(calibration)
        self._motion_columns = ()
        if use_motion and self._columns:
            detector = calibration.detector
            width = _FRAME_SIZE[0]
            self._motion_columns = center_columns(
                np.asarray(detector["lane_edges_at_line"], dtype=np.float64) * width,
                float(detector["lane_vanishing"][0]) * width, self._vanishing_y, self._stripe_y,
            )
        self._history: dict[int, tuple[int, list[tuple[int, int]]]] = {}
        self._motion: dict[int, HoldTailMotion] = {}
        self._last_pts_ns: int | None = None

    def reset(self) -> None:
        self._history.clear()
        self._motion.clear()
        self._last_pts_ns = None

    def update(
        self, rgb: np.ndarray, pts_ns: int, lanes_by_track: dict[int, int]
    ) -> dict[int, int]:
        if (not self._columns or not isinstance(rgb, np.ndarray)
                or rgb.shape != (_FRAME_SIZE[1], _FRAME_SIZE[0], 3) or rgb.dtype != np.uint8
                or not _is_index(pts_ns)):
            self.reset()
            return {}
        pts_ns = int(pts_ns)
        if self._last_pts_ns is not None:
            elapsed = pts_ns - self._last_pts_ns
            if elapsed <= 0:
                self.reset()
                return {}
            if elapsed > _MAX_SAMPLE_GAP_NS:
                self.reset()
        self._last_pts_ns = pts_ns

        owners = {int(track): int(lane) for track, lane in lanes_by_track.items()
                  if _is_index(track) and _is_index(lane) and lane < len(self._columns)}
        counts = Counter(owners.values())
        histories = {}
        motion = {}
        forecasts = {}
        for track, lane in owners.items():
            if counts[lane] != 1:
                continue
            previous_lane, history = self._history.get(track, (lane, []))
            if previous_lane != lane:
                history = []
            history = [sample for sample in history if pts_ns - sample[0] <= _HISTORY_NS]
            if history and pts_ns - history[-1][0] > _MAX_SAMPLE_GAP_NS:
                history = []

            upper_y, ambiguous = _upper_edge(rgb, self._columns[lane])
            if ambiguous:
                # The lower run may start at an occlusion inside a longer hold.
                # A later clean edge must rebuild this track's history.
                history = []
            elif upper_y is not None:
                if history:
                    last_pts, last_y = history[-1]
                    # A jump to unrelated geometry must rebuild the fit.
                    elapsed_ms = (pts_ns - last_pts) / 1_000_000
                    if not -5 <= upper_y - last_y <= 4 + 2.4 * elapsed_ms:
                        history = []
                history.append((pts_ns, upper_y))
                crossing = _crossing_pts(history, self._stripe_y, self._vanishing_y)
                if crossing is not None:
                    forecasts[track] = crossing
            if history:
                histories[track] = lane, history
            if self._motion_columns:
                tracker = self._motion.get(track)
                if tracker is None or tracker.lane != lane:
                    tracker = HoldTailMotion(lane)
                motion[track] = tracker
                measured = tracker.update(rgb, pts_ns, self._motion_columns[lane], self._stripe_y, self._vanishing_y)
                original = forecasts.get(track)
                if measured is not None and (original is None or abs(original - measured) > _MOTION_DISAGREEMENT_NS):
                    forecasts[track] = measured
        self._history = histories
        self._motion = motion
        return forecasts


def _is_index(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _lane_columns(calibration: Calibration) -> tuple[tuple[np.ndarray, ...], float, float]:
    detector = calibration.detector
    width, height = _FRAME_SIZE
    if detector.get("floor_mode") != "lanes":
        return (), 0.0, 0.0
    try:
        edges = np.asarray(detector.get("lane_edges_at_line", ()), dtype=np.float64) * width
        vanishing = np.asarray(detector.get("lane_vanishing", ()), dtype=np.float64)
        line = np.asarray(calibration.judgement_line, dtype=np.float64)
    except (TypeError, ValueError):
        return (), 0.0, 0.0
    if (edges.shape != (5,) or vanishing.shape != (2,) or line.shape != (2, 2)
            or not np.isfinite(edges).all() or not np.isfinite(vanishing).all() or not np.isfinite(line).all()):
        return (), 0.0, 0.0
    vanishing = vanishing * (width, height)
    line = line * (width, height)
    vanishing_x, vanishing_y = map(float, vanishing)
    stripe_y = float(line[:, 1].mean())
    if (edges[0] < 0 or edges[-1] > width or np.any(np.diff(edges) < 16)
            or not edges[0] < vanishing_x < edges[-1] or not 0 <= vanishing_y < _ROWS[0]
            or not 600 <= stripe_y <= 630 or abs(line[0, 1] - line[1, 1]) > 4):
        return (), 0.0, 0.0

    scale = (_ROWS[:, None] - vanishing_y) / (stripe_y - vanishing_y)
    lanes = []
    for left, right in zip(edges[:-1], edges[1:]):
        interior = left + (right - left) * _LANE_SAMPLE_FRACTIONS
        columns = np.rint(vanishing_x + (interior - vanishing_x) * scale).astype(np.intp)
        if (np.any(columns < 0) or np.any(columns >= width)
                or np.any(np.diff(columns, axis=1) <= 0)):
            return (), 0.0, 0.0
        lanes.append(columns)
    return tuple(lanes), stripe_y, vanishing_y


def _upper_edge(rgb: np.ndarray, columns: np.ndarray) -> tuple[int | None, bool]:
    """Return the near-line run's upper edge and whether another run competes."""
    red, green, blue = rgb[_ROWS[:, None], columns].astype(np.int16).transpose(2, 0, 1)
    core = (green - red >= 8) & (blue - red >= 18) & (blue - green >= 3)
    relaxed = core | ((blue - red >= 12) & (blue - green >= 6))
    supported = (relaxed[:, :4].sum(axis=1) >= 3) & (relaxed[:, 4:].sum(axis=1) >= 3)
    # The original one-row raster allowance precedes the evidence bridge.
    supported[1:-1] |= supported[:-2] & supported[2:]
    supported = _bridge_interior_lane_support(supported, relaxed[:, 2:6].all(axis=1))
    previous_run_end = None
    for present, section in groupby(range(len(_ROWS)), key=supported.__getitem__):
        if not present:
            continue
        rows = list(section)
        if len(rows) < _MIN_EDGE_RUN_ROWS:
            continue
        if _ROWS[rows[-1]] >= 570:
            if (previous_run_end is not None
                    and rows[0] - previous_run_end <= _MAX_COMPETING_RUN_DISTANCE_ROWS):
                return None, True
            return (int(_ROWS[rows[0]]) if rows[0] > 0 else None), False
        previous_run_end = rows[-1]
    return None, False


def _bridge_interior_lane_support(supported: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Join a short loss of outer-wing samples when both inner sides persist."""
    # Judge every gap against the original support. A filled gap cannot act
    # as an anchor, and a gap without full support on both ends stays open.
    closed = supported.copy()
    for present, section in groupby(range(len(supported)), key=supported.__getitem__):
        if present:
            continue
        rows = list(section)
        start, stop = rows[0], rows[-1] + 1
        if (2 <= stop - start <= _MAX_INTERIOR_BRIDGE_ROWS
                and start >= 2 and stop + 2 <= len(supported)
                and supported[start - 2:start].all() and supported[stop:stop + 2].all()
                and interior[start:stop].all()):
            closed[start:stop] = True
    return closed


def _crossing_pts(history: list[tuple[int, int]], stripe_y: float, vanishing_y: float) -> int | None:
    if (len(history) < 4 or history[-1][0] - history[0][0] < _MIN_HISTORY_SPAN_NS
            or history[-1][1] - history[0][1] < 18):
        return None
    source_pts = history[-1][0]
    times = np.array([(pts - source_pts) / 1_000_000 for pts, _ in history])
    depths = 1.0 / (np.array([y for _, y in history]) - vanishing_y)
    slope, intercept = np.polyfit(times, depths, 1)
    if slope >= 0:
        return None
    eta_ms = (1.0 / (stripe_y - vanishing_y) - intercept) / slope
    if not 0 < eta_ms <= _MAX_ETA_MS:
        return None
    return source_pts + round(eta_ms * 1_000_000)
