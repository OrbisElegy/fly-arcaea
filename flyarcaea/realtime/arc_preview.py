"""Associate upstream ribbon observations with fresh controller track IDs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from ..perception.arc_preview import ArcPreview, ArcPreviewCandidate


Point = tuple[float, float]
_MAX_ASSOCIATION_ERROR = 0.032
_AMBIGUITY_MARGIN = 0.012
_MIN_OVERLAP_Y = 0.024


@dataclass(frozen=True, slots=True)
class ArcPreviewMatch:
    candidate: ArcPreviewCandidate | None
    error: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class ArcPreviewFrame:
    source_pts_ns: int
    candidates: tuple[ArcPreviewCandidate, ...]
    predict: Callable[[ArcPreviewCandidate, float], Point | None]

    def describe(
        self, match: ArcPreviewMatch | None, track_id: int, color: str,
        current_xy: Point, target_pts_ns: int,
    ) -> dict[str, Any]:
        lead_ms = (target_pts_ns - self.source_pts_ns) / 1e6
        reason = match.reason if match is not None else "no_fresh_track"
        prediction = None
        if match is not None and match.candidate is not None:
            point = self.predict(match.candidate, lead_ms) if lead_ms > 0 else None
            if point is not None and all(isfinite(value) and 0 <= value <= 1 for value in point):
                prediction = tuple(map(float, point))
                reason = "predicted"
            else:
                reason = "no_calibrated_position" if point is None else "invalid_prediction"
        return {
            "source_pts_ns": self.source_pts_ns, "target_pts_ns": target_pts_ns, "lead_ms": lead_ms,
            "track_id": track_id, "color": color, "current_xy": current_xy, "predicted_xy": prediction,
            "association_error_norm": None if match is None else match.error, "reason": reason,
        }


def make_arc_preview_frame(preview: ArcPreview, rgb: np.ndarray, pts_ns: int) -> ArcPreviewFrame:
    return ArcPreviewFrame(pts_ns, tuple(preview.observe(rgb, pts_ns)), preview.predict)


def _geometry_error(candidate: ArcPreviewCandidate, path: tuple[Point, ...]) -> float | None:
    comparisons = []
    for x, y in candidate.centerline:
        intersections = []
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            if y0 != y1 and min(y0, y1) <= y <= max(y0, y1):
                intersections.append(x0 + (x1 - x0) * (y - y0) / (y1 - y0))
        if intersections and max(intersections) - min(intersections) < _MAX_ASSOCIATION_ERROR:
            comparisons.append((y, abs(x - median(intersections))))
    if len(comparisons) < 4 or max(y for y, _ in comparisons) - min(y for y, _ in comparisons) < _MIN_OVERLAP_Y:
        return None
    errors = [error for _, error in comparisons]
    residual = median(errors)
    if residual > _MAX_ASSOCIATION_ERROR or sum(error <= 2 * _MAX_ASSOCIATION_ERROR for error in errors) < 0.8 * len(errors):
        return None
    return residual


def associate_arc_preview(frame: ArcPreviewFrame, tracks: Iterable[Any]) -> dict[int, ArcPreviewMatch]:
    """Require same-color, overlapping geometry and an unambiguous mutual match."""
    matches: dict[int, ArcPreviewMatch] = {}
    track_choices: dict[int, list[tuple[float, int]]] = {}
    candidate_choices: dict[int, list[tuple[float, int]]] = {}
    for track in tracks:
        if track.misses or track.hits < 2:
            continue
        track_id = track.track_id
        color = track.color.removeprefix("arc_")
        same_color = [(index, candidate) for index, candidate in enumerate(frame.candidates) if candidate.color == color]
        matches[track_id] = ArcPreviewMatch(None, None, "geometry_unconfirmed" if same_color else "no_same_color")
        for index, candidate in same_color:
            error = _geometry_error(candidate, track.touch_path)
            if error is not None:
                track_choices.setdefault(track_id, []).append((error, index))
                candidate_choices.setdefault(index, []).append((error, track_id))

    for track_id, options in track_choices.items():
        options.sort()
        error, index = options[0]
        competitors = sorted(candidate_choices[index])
        if ((len(options) > 1 and options[1][0] - error <= _AMBIGUITY_MARGIN)
                or competitors[0][1] != track_id
                or (len(competitors) > 1 and competitors[1][0] - error <= _AMBIGUITY_MARGIN)):
            matches[track_id] = ArcPreviewMatch(None, error, "ambiguous_geometry")
        else:
            matches[track_id] = ArcPreviewMatch(frame.candidates[index], error, "matched")
    return matches
