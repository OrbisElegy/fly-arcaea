"""Confidence-gated per-frame PURE/FAR/LOST and EARLY/LATE detector.

The detector intentionally does not reconstruct Arcaea's UI.  It uses calibrated
ROIs plus colour/label-shape evidence from real gameplay frames:

* three floor-lane strips where the judgement word is rendered at a stable
  height and near the lane centre;
* a centre-screen timing ROI for EARLY/LATE;
* a playfield scan for the same words at sky/arc positions.

A candidate must pass a text-shape confidence gate.  Anything else abstains;
the tracker then emits no event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import DEFAULT_LANES, DetectorConfig
from .types import Direction, FrameDetection, Grade, LabelCandidate, Position, TimingCue
from .vision import (
    as_rgb,
    bbox_overlap,
    connected_components,
    group_components,
    group_metrics,
    rgb_to_hsv,
    text_score,
)

_GRADE_ORDER = (Grade.PURE, Grade.FAR, Grade.LOST)


@dataclass(slots=True)
class _Candidate:
    grade: Grade
    confidence: float
    bbox: tuple[int, int, int, int]
    metrics: dict[str, float]


class JudgementDetector:
    """Detect visible judgement overlays in one RGB frame."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()

    # ------------------------------------------------------------------ public
    def detect(
        self,
        rgb: Any,
        pts_ns: int,
        recv_ns: int | None = None,
    ) -> FrameDetection:
        image = as_rgb(rgb)
        height, width = image.shape[:2]
        if width != self.config.frame_width or height != self.config.frame_height:
            config = self.config.scaled(width, height)
        else:
            config = self.config

        labels: list[LabelCandidate] = []
        low_confidence = False

        for lane_index, centre in enumerate(config.lanes, start=1):
            candidate, uncertain = self._floor_candidate(image, config, lane_index, int(centre))
            if candidate is not None:
                labels.append(
                    LabelCandidate(
                        grade=candidate.grade,
                        confidence=candidate.confidence,
                        bbox=candidate.bbox,
                        position=Position.FLOOR,
                        lane=lane_index,
                        metrics=candidate.metrics,
                    )
                )
            low_confidence = low_confidence or uncertain

        arc_labels, arc_uncertain = self._arc_candidates(image, config)
        labels.extend(arc_labels)
        low_confidence = low_confidence or arc_uncertain

        timing, timing_uncertain = self._timing_cue(image, config)
        low_confidence = low_confidence or timing_uncertain

        # A floor word and an arc word never describe the same judgement; they
        # can co-exist (a floor note and a sky note hit together).
        abstained = not labels and timing is None
        reason = None
        if abstained:
            reason = "uncertain" if low_confidence else "no_judgement_visible"
        return FrameDetection(
            pts_ns=int(pts_ns),
            labels=tuple(labels),
            timing=timing,
            frame_size=(int(width), int(height)),
            abstained=abstained,
            reason=reason,
        )

    # ------------------------------------------------------------------ floor
    def _floor_candidate(
        self,
        image: np.ndarray,
        config: DetectorConfig,
        lane: int,
        lane_centre: int,
    ) -> tuple[_Candidate | None, bool]:
        height = image.shape[0]
        x0 = max(0, lane_centre - config.lane_half_width)
        x1 = min(image.shape[1], lane_centre + config.lane_half_width)
        if x1 - x0 < 12:
            return None, False
        bands = [
            (max(0, y0), min(height, y1))
            for y0, y1 in config.floor_bands
            if min(height, y1) - max(0, y0) >= 8
        ]
        if not bands:
            return None, False
        union_y0 = min(band[0] for band in bands)
        union_y1 = max(band[1] for band in bands)
        # The two floor bands overlap; convert this lane's full-height strip to
        # HSV once and slice it for both bands.  HSV is pixel-wise, so this is
        # bit-identical to converting each band separately.
        hue, saturation, value = rgb_to_hsv(image[union_y0:union_y1, x0:x1])

        best: _Candidate | None = None
        uncertain = False
        for y0, y1 in bands:
            local = slice(y0 - union_y0, y1 - union_y0)
            candidate, band_uncertain = self._floor_band_candidate(
                hue[local],
                saturation[local],
                value[local],
                config,
                lane_centre,
                x0,
                y0,
                y1,
            )
            uncertain = uncertain or band_uncertain
            if candidate is not None and (
                best is None or candidate.confidence > best.confidence
            ):
                best = candidate
        return best, uncertain

    def _floor_band_candidate(
        self,
        hue: np.ndarray,
        saturation: np.ndarray,
        value: np.ndarray,
        config: DetectorConfig,
        lane_centre: int,
        x0: int,
        y0: int,
        y1: int,
    ) -> tuple[_Candidate | None, bool]:
        found: dict[Grade, _Candidate] = {}
        uncertain = False
        for grade in _GRADE_ORDER:
            profile = config.colours.floor[grade.value]
            mask = profile.contains(hue, saturation, value)
            pixels = int(np.count_nonzero(mask))
            if pixels == 0:
                continue
            if pixels > config.max_floor_colour_pixels:
                uncertain = True
                continue
            group = self._best_group(
                mask,
                x_offset=x0,
                y_offset=y0,
                max_gap=config.floor_group_gap,
                max_width=config.floor_width[1] + 24,
                expected_width=config.floor_width,
                expected_height=config.floor_height,
                centre=(lane_centre, (y0 + y1) / 2.0),
                centre_tolerance=config.floor_centre_tolerance,
                require_runs=2,
                require_components=2,
                max_components=config.floor_max_components,
                min_fill=config.floor_min_fill,
            )
            if group is None:
                if pixels >= 25:
                    uncertain = True
                continue
            score, bbox, metrics = group
            if score < config.min_floor_confidence:
                uncertain = True
                continue
            found[grade] = _Candidate(grade=grade, confidence=score, bbox=bbox, metrics=metrics)

        pure = found.get(Grade.PURE)
        far = found.get(Grade.FAR)
        lost = found.get(Grade.LOST)

        # A FAR word is yellow/orange and is unambiguous when present.  A LOST
        # word has a red crown and a pink lower glow, so the pink group alone can
        # look like PURE; a strong red crown wins.  PURE is the fallback.
        if far is not None and far.confidence >= 0.55:
            if lost is None or far.confidence >= lost.confidence - 0.08:
                if pure is None or far.confidence >= pure.confidence - 0.06:
                    return far, uncertain
        if lost is not None and lost.metrics.get("pixels", 0.0) >= 70.0:
            if lost.metrics.get("width", 0.0) >= 38.0:
                return lost, uncertain
        if pure is not None:
            return pure, uncertain
        if lost is not None:
            return lost, uncertain
        return None, uncertain

    # -------------------------------------------------------------------- arc
    def _arc_candidates(
        self, image: np.ndarray, config: DetectorConfig
    ) -> tuple[list[LabelCandidate], bool]:
        x, y, width, height = config.arc_roi
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(image.shape[1], x + width)
        y1 = min(image.shape[0], y + height)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return [], False
        crop = image[y0:y1, x0:x1]
        hue, saturation, value = rgb_to_hsv(crop)
        candidates: list[_Candidate] = []
        uncertain = False
        exclusions = tuple(config.hud_exclusions) + (tuple(config.timing_roi),)

        for grade in _GRADE_ORDER:
            profile = config.colours.arc[grade.value]
            base_mask = profile.contains(hue, saturation, value)
            if not base_mask.any():
                continue
            passes = (
                (
                    base_mask,
                    config.arc_group_gap,
                    config.arc_min_components,
                    config.arc_min_runs,
                    config.arc_min_fill,
                ),
                (
                    base_mask & (saturation >= config.arc_high_saturation),
                    config.arc_high_group_gap,
                    config.arc_high_min_components,
                    config.arc_high_min_runs,
                    config.arc_high_min_fill,
                ),
            )
            seen_boxes: set[tuple[int, int, int, int]] = set()
            for mask, gap, min_components, min_runs, min_fill in passes:
                pixels = int(np.count_nonzero(mask))
                if pixels == 0:
                    continue
                if pixels > config.max_arc_colour_pixels:
                    uncertain = True
                    continue
                components = connected_components(mask, min_size=3)
                if not components:
                    continue
                if len(components) > config.max_arc_components:
                    uncertain = True
                    continue
                groups = group_components(
                    components,
                    max_gap=gap,
                    max_width=config.arc_width[1] + 28,
                )
                for group in groups[:_MAX_ARC_GROUPS]:
                    if group.components < min_components:
                        continue
                    if group.components > config.arc_max_components:
                        continue
                    metrics = group_metrics(mask, group)
                    if metrics["runs"] < min_runs:
                        continue
                    if metrics["fill"] < min_fill:
                        continue
                    bbox = (x0 + group.x0, y0 + group.y0, group.width, group.height)
                    if bbox in seen_boxes:
                        continue
                    if _overlaps_hud(bbox, exclusions):
                        continue
                    score = text_score(
                        metrics,
                        expected_width=config.arc_width,
                        expected_height=config.arc_height,
                        centre_offset=None,
                    )
                    if score < config.min_arc_confidence:
                        if metrics["pixels"] >= 40:
                            uncertain = True
                        continue
                    seen_boxes.add(bbox)
                    candidates.append(
                        _Candidate(
                            grade=grade,
                            confidence=score,
                            bbox=bbox,
                            metrics=metrics,
                        )
                    )

        # Non-max suppression: one visible word must not be reported by two
        # overlapping colour classes.  Different, separated sky notes are kept.
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        kept: list[_Candidate] = []
        for candidate in candidates:
            if any(bbox_overlap(candidate.bbox, other.bbox) > 0.35 for other in kept):
                continue
            if any(
                other.grade == candidate.grade
                and abs(other.bbox[0] - candidate.bbox[0]) < 8
                and abs(other.bbox[1] - candidate.bbox[1]) < 8
                for other in kept
            ):
                continue
            kept.append(candidate)

        labels = [
            LabelCandidate(
                grade=item.grade,
                confidence=item.confidence,
                bbox=item.bbox,
                position=Position.ARC,
                lane=None,
                metrics=item.metrics,
            )
            for item in kept
        ]
        return labels, uncertain

    # ----------------------------------------------------------------- timing
    def _timing_cue(
        self, image: np.ndarray, config: DetectorConfig
    ) -> tuple[TimingCue | None, bool]:
        x, y, width, height = config.timing_roi
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(image.shape[1], x + width)
        y1 = min(image.shape[0], y + height)
        if x1 - x0 < 12 or y1 - y0 < 8:
            return None, False
        crop = image[y0:y1, x0:x1]
        hue, saturation, value = rgb_to_hsv(crop)
        centre = (x0 + (x1 - x0) / 2.0, y0 + (y1 - y0) / 2.0)

        found: list[tuple[Direction, _Candidate]] = []
        uncertain = False
        for direction in (Direction.EARLY, Direction.LATE):
            profile = config.colours.floor[direction.value]
            mask = profile.contains(hue, saturation, value)
            pixels = int(np.count_nonzero(mask))
            if pixels == 0:
                continue
            if pixels > config.max_timing_colour_pixels:
                uncertain = True
                continue
            group = self._best_group(
                mask,
                x_offset=x0,
                y_offset=y0,
                max_gap=5,
                max_width=config.timing_width[1] + 10,
                expected_width=config.timing_width,
                expected_height=config.timing_height,
                centre=centre,
                centre_tolerance=16.0,
                require_runs=2,
                require_components=2,
            )
            if group is None:
                if pixels >= 20:
                    uncertain = True
                continue
            score, bbox, metrics = group
            if score >= config.min_timing_confidence:
                found.append(
                    (direction, _Candidate(direction, score, bbox, metrics))  # type: ignore[arg-type]
                )
            else:
                uncertain = True

        if not found:
            return None, uncertain
        found.sort(key=lambda item: item[1].confidence, reverse=True)
        best_direction, best = found[0]
        if len(found) > 1:
            second = found[1][1]
            if best.confidence - second.confidence < config.timing_ambiguity_margin:
                return None, True
        return (
            TimingCue(
                direction=best_direction,
                confidence=best.confidence,
                bbox=best.bbox,
                metrics=best.metrics,
            ),
            uncertain,
        )

    # ------------------------------------------------------------------ groups
    def _best_group(
        self,
        mask: np.ndarray,
        *,
        x_offset: int,
        y_offset: int,
        max_gap: int,
        max_width: int,
        expected_width: tuple[int, int],
        expected_height: tuple[int, int],
        centre: tuple[float, float] | None,
        centre_tolerance: float,
        require_runs: int,
        require_components: int,
        max_components: int | None = None,
        min_fill: float | None = None,
    ) -> tuple[float, tuple[int, int, int, int], dict[str, float]] | None:
        components = connected_components(mask, min_size=3)
        groups = group_components(
            components, max_gap=max_gap, max_width=max_width
        )
        best: tuple[float, tuple[int, int, int, int], dict[str, float]] | None = None
        for group in groups[: _MAX_GROUPS]:
            if group.components < require_components:
                continue
            if max_components is not None and group.components > max_components:
                continue
            metrics = group_metrics(mask, group)
            if metrics["runs"] < require_runs:
                continue
            if min_fill is not None and metrics["fill"] < min_fill:
                continue
            offset = None
            if centre is not None:
                group_centre = (x_offset + group.center[0], y_offset + group.center[1])
                offset = (group_centre[0] - centre[0], group_centre[1] - centre[1])
            score = text_score(
                metrics,
                expected_width=expected_width,
                expected_height=expected_height,
                centre_offset=offset,
                centre_tolerance=centre_tolerance,
            )
            if score <= 0.0:
                continue
            bbox = (x_offset + group.x0, y_offset + group.y0, group.width, group.height)
            if best is None or score > best[0]:
                best = (score, bbox, metrics)
        return best


_MAX_GROUPS = 8
_MAX_ARC_GROUPS = 12


def _overlaps_hud(
    bbox: tuple[int, int, int, int],
    exclusions: tuple[tuple[int, int, int, int], ...],
    *,
    fraction: float = 0.18,
) -> bool:
    """True when a candidate word lies mostly inside a known static HUD block."""

    x, y, width, height = bbox
    area = max(1, width * height)
    for ex, ey, ew, eh in exclusions:
        left = max(x, ex)
        top = max(y, ey)
        right = min(x + width, ex + ew)
        bottom = min(y + height, ey + eh)
        if right <= left or bottom <= top:
            continue
        intersection = (right - left) * (bottom - top)
        if intersection / area >= fraction:
            return True
    return False


__all__ = ["JudgementDetector", "DEFAULT_LANES"]
