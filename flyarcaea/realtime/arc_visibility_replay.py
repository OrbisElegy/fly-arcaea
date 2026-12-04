"""Native cyan ribbon support for an existing dry-run arc owner."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..perception.arc_preview import ArcPreviewCandidate, ArcPreviewExtractor
from ..perception.models import Point
from .arc_preview import _geometry_error


_MAX_SAMPLE_GAP_NS = 50_000_000
_MAX_WITHOUT_ANCHOR_NS = 700_000_000
_MIN_COMPONENT_AREA_PX = 1500
_MAX_GEOMETRY_ERROR = 0.028
_NEAR_END_DEPTH_DELTA = 0.04
_SHALLOW_FRAGMENT_GAP = 0.075
_NEAR_END_X_DELTA = 0.05
_NATIVE_SKY_ROI = (150, 50, 1100, 300)


@dataclass(frozen=True, slots=True)
class OwnedArc:
    """A caller-verified existing owner, optionally fresh in the stock detector."""

    color: str
    fresh_path: tuple[Point, ...] = ()


@dataclass(frozen=True, slots=True)
class _Ribbon:
    candidate: ArcPreviewCandidate
    pts_ns: int
    anchored_pts_ns: int


class ArcVisibilityReplay:
    """Return which supplied owners have unique, current raw RGB support.

    Use the full original 1280×720 replay frame. A stock detector path first
    anchors an existing cyan contact. Follow that raw centerline in small
    timestamp steps, for at most 700 ms without another stock anchor. Every
    supported frame needs its own coherent component. Results are visibility
    evidence only and carry no target coordinates or new contact requests.
    """

    def __init__(self) -> None:
        self._extractor = ArcPreviewExtractor(roi=_NATIVE_SKY_ROI)
        self._ribbons: dict[int, _Ribbon] = {}
        self._current_candidates: tuple[ArcPreviewCandidate, ...] = ()
        self._last_pts_ns: int | None = None

    def reset(self) -> None:
        self._ribbons.clear()
        self._current_candidates = ()
        self._last_pts_ns = None

    def update(
        self, rgb: np.ndarray, pts_ns: int, owners: Mapping[int, OwnedArc],
    ) -> frozenset[int]:
        if self._last_pts_ns is not None:
            elapsed = pts_ns - self._last_pts_ns
            if elapsed <= 0:
                self.reset()
                return frozenset()
            if elapsed > _MAX_SAMPLE_GAP_NS:
                self.reset()
        self._last_pts_ns = pts_ns
        if not owners:
            self._ribbons.clear()
            self._current_candidates = ()
            return frozenset()

        self._current_candidates = candidates = tuple(
            candidate for candidate in self._extractor.extract(rgb, frame_pts_ns=pts_ns)
            if candidate.color == "cyan" and candidate.area_px >= _MIN_COMPONENT_AREA_PX
        )
        matches: dict[int, tuple[list[int], _Ribbon | None, bool]] = {}
        owners_per_candidate: Counter[int] = Counter()
        retained: dict[int, _Ribbon] = {}
        for track_id, own in owners.items():
            if own.color != "arc_cyan":
                continue
            previous = self._ribbons.get(track_id)
            if previous is not None and pts_ns - previous.pts_ns > _MAX_SAMPLE_GAP_NS:
                previous = None
            fresh = len(own.fresh_path) >= 3
            if not fresh and (previous is None or pts_ns - previous.anchored_pts_ns > _MAX_WITHOUT_ANCHOR_NS):
                continue
            choices = []
            for index, candidate in enumerate(candidates):
                if fresh and not _agrees(candidate, own.fresh_path):
                    continue
                if previous is not None and not _agrees(candidate, previous.candidate.centerline):
                    continue
                choices.append(index)
            if len(choices) > 1 and previous is not None:
                choices = _exclude_shallow_fragments(candidates, choices, previous.candidate)
            if not choices and previous is not None:
                # A missing frame supplies no support. Its predecessor may
                # still associate to the next frame within the same hard gap.
                retained[track_id] = previous
            matches[track_id] = choices, previous, fresh
            owners_per_candidate.update(choices)

        supported = set()
        for track_id, (choices, previous, fresh) in matches.items():
            if len(choices) != 1 or owners_per_candidate[choices[0]] != 1:
                continue
            if fresh:
                anchored = pts_ns
            else:
                assert previous is not None
                anchored = previous.anchored_pts_ns
            retained[track_id] = _Ribbon(candidates[choices[0]], pts_ns, anchored)
            supported.add(track_id)
        self._ribbons = retained
        return frozenset(supported)

    def claim(self, pts_ns: int, color: str, path: tuple[Point, ...]) -> int | None:
        """Find a current owner of the only raw component matching a tentative DOWN path."""
        if pts_ns != self._last_pts_ns or color != "arc_cyan" or len(path) < 3:
            return None
        matching = [candidate for candidate in self._current_candidates if _agrees(candidate, path)]
        if len(matching) != 1:
            return None
        owners = [track_id for track_id, ribbon in self._ribbons.items()
                  if ribbon.pts_ns == pts_ns and ribbon.candidate is matching[0]]
        return owners[0] if len(owners) == 1 else None


def _agrees(candidate: ArcPreviewCandidate, path: tuple[Point, ...]) -> bool:
    residual = _geometry_error(candidate, path)
    return residual is not None and residual <= _MAX_GEOMETRY_ERROR


def _exclude_shallow_fragments(
    candidates: tuple[ArcPreviewCandidate, ...], choices: list[int], previous: ArcPreviewCandidate,
) -> list[int]:
    """Keep a matching near tip when a component has split along its length."""
    near = [index for index in choices if abs(candidates[index].y - previous.y) <= _NEAR_END_DEPTH_DELTA
            and abs(candidates[index].x - previous.x) <= _NEAR_END_X_DELTA]
    if len(near) == 1 and all(index == near[0] or candidates[index].y < previous.y - _SHALLOW_FRAGMENT_GAP
                              for index in choices):
        return near
    return choices
