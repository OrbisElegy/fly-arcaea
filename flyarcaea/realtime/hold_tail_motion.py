"""Measure receding hold edges from native lane-center chroma and motion."""

from dataclasses import dataclass, field

import numpy as np


_ROWS = np.arange(270, 651)
_CENTER_OFFSETS = np.array([-.07, -.055, -.040, -.025, -.010, .010, .025, .040, .055, .07])
_EDGE_ROWS = np.arange(10, np.searchsorted(_ROWS, 593))
_PROFILE_LAG_NS = 44_000_000
_PROFILE_RETENTION_NS = 80_000_000
_PATH_FRAME_GAP_NS = 24_000_000
_MIN_FORECAST_Y = 540
_MAX_FORECAST_NS = 110_000_000

_Path = tuple[tuple[int, int], ...]


@dataclass(slots=True)
class HoldTailMotion:
    """Fresh samples for one already-owned hold in one known lane."""

    lane: int
    profiles: list[tuple[int, np.ndarray]] = field(default_factory=list)
    paths: list[tuple[float, _Path]] = field(default_factory=list)

    def update(self, rgb: np.ndarray, pts_ns: int, columns: np.ndarray,
               stripe_y: float, vanishing_y: float) -> int | None:
        samples = rgb[_ROWS[:, None], columns].astype(np.int16)
        chroma = np.median(samples[:, :, 2] - samples[:, :, 0], axis=1)
        self.profiles = [(at, profile) for at, profile in self.profiles if pts_ns - at <= _PROFILE_RETENTION_NS]
        lagged = next((profile for at, profile in reversed(self.profiles) if pts_ns - at >= _PROFILE_LAG_NS), None)
        self.profiles.append((pts_ns, chroma))
        edges = _edge_peaks(chroma, lagged) if lagged is not None else []
        self.paths = _continue_paths(edges, self.paths, pts_ns, vanishing_y)
        if not self.paths:
            return None
        _, best = max(self.paths, key=lambda item: item[0])
        if len(best) < 4 or best[-1][1] < _MIN_FORECAST_Y:
            return None
        times = np.array([(at - pts_ns) / 1_000_000 for at, _ in best])
        depths = 1.0 / (np.array([y for _, y in best]) - vanishing_y)
        slope, offset = np.polyfit(times, depths, 1)
        eta_ns = round((1.0 / (stripe_y - vanishing_y) - offset) / slope * 1_000_000)
        return pts_ns + eta_ns if 0 < eta_ns <= _MAX_FORECAST_NS else None


def center_columns(edges: np.ndarray, vanishing_x: float, vanishing_y: float,
                   stripe_y: float) -> tuple[np.ndarray, ...]:
    scale = (_ROWS[:, None] - vanishing_y) / (stripe_y - vanishing_y)
    lanes = []
    for left, right in zip(edges[:-1], edges[1:]):
        at_line = (left + right) * 0.5 + _CENTER_OFFSETS * (right - left)
        columns = np.rint(vanishing_x + (at_line - vanishing_x) * scale).astype(np.intp)
        if np.any((columns < 0) | (columns >= 1280)):
            return ()
        lanes.append(columns)
    return tuple(lanes)


def _edge_peaks(chroma: np.ndarray, lagged: np.ndarray) -> list[tuple[int, float]]:
    """Look for a visible edge with recently cleared pixels above it."""
    windows = np.lib.stride_tricks.sliding_window_view
    before = np.median(windows(chroma, 5)[_EDGE_ROWS - 6], axis=1)
    after = np.median(windows(chroma, 6)[_EDGE_ROWS + 1], axis=1)
    cleared = np.median(windows(lagged - chroma, 10)[_EDGE_ROWS - 10], axis=1)
    edge = after - before
    strong = (after >= 14) & (edge >= 5) & (cleared >= 2)
    scores = edge + 0.35 * np.minimum(cleared, 25.0)
    remaining = [(int(y), float(score)) for y, score in zip(_ROWS[_EDGE_ROWS[strong]], scores[strong])]
    peaks = []
    while remaining and len(peaks) < 20:
        peak = max(remaining, key=lambda item: item[1])
        peaks.append(peak)
        remaining = [item for item in remaining if abs(item[0] - peak[0]) > 5]
    return peaks


def _continue_paths(edges: list[tuple[int, float]], previous: list[tuple[float, _Path]],
                    pts_ns: int, vanishing_y: float) -> list[tuple[float, _Path]]:
    paths = []
    for y, score in edges:
        best = score + 5.0, ((pts_ns, y),)
        for _, history in previous:
            previous_ns, previous_y = history[-1]
            elapsed_ns = pts_ns - previous_ns
            if not 0 < elapsed_ns <= _PATH_FRAME_GAP_NS:
                continue
            speed = (y - previous_y) * 1_000_000 / elapsed_ns
            if not 0.25 <= speed <= 2.4:
                continue
            recent = history[-5:]
            deviation = 0.0
            if len(recent) > 1:
                first_ns, first_y = recent[0]
                previous_depth = 1.0 / (previous_y - vanishing_y)
                mean_speed = (1.0 / (first_y - vanishing_y) - previous_depth) / (previous_ns - first_ns)
                next_speed = (previous_depth - 1.0 / (y - vanishing_y)) / elapsed_ns
                deviation = max(next_speed / mean_speed, mean_speed / next_speed)
                if deviation > 2.0:
                    continue
            rank = score + 5.0 * (len(recent) + 1) - deviation
            if rank > best[0]:
                best = rank, (*recent, (pts_ns, y))
        paths.append(best)
    return paths
