"""Attach causal sky-tap observations and experimental targets during local replay."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from ..perception.arctap import ArcTapObservation, ArcTapTracker
from ..perception.arctap_timing import ArcTapEstimate, project_arctap, project_arctap_from_shadow
from ..perception.models import NoteTrack, Target, VanishedTrack, VisionFrame
from .scene import SceneAnchors

if TYPE_CHECKING:
    from ..perception.arctap_shadow import ArcTapShadowTracker


class ArcTapReplayFeed:
    def __init__(self, width_at_1280_px: float | None, min_gate_lead_ms: float, *,
                 shadow_tracker: ArcTapShadowTracker | None = None,
                 bridge_edge_rejections: bool = False) -> None:
        if width_at_1280_px is not None and (not isfinite(width_at_1280_px) or not 0 < width_at_1280_px <= 1280):
            raise ValueError("Sky-tap contact width must be in (0, 1280]")
        if width_at_1280_px is None and shadow_tracker is None:
            raise ValueError("Sky-tap replay needs a width or a floor-shadow reference")
        if not isfinite(min_gate_lead_ms) or min_gate_lead_ms < 0:
            raise ValueError("Minimum sky-tap gate lead must be finite and nonnegative")
        self._tracker = ArcTapTracker(bridge_edge_rejections=bridge_edge_rejections)
        self._shadow_tracker = shadow_tracker
        self._scene = SceneAnchors()
        self._width_fraction = None if width_at_1280_px is None else width_at_1280_px / 1280.0
        self._min_gate_lead_ns = round(min_gate_lead_ms * 1e6)
        self._seen: dict[int, ArcTapObservation] = {}
        self._shadow_eligible: set[int] = set()
        self.latest_projections: tuple[dict, ...] = ()

    def _can_admit(self, estimate: ArcTapEstimate | None, media_now_ns: int | None) -> bool:
        return (estimate is not None and media_now_ns is not None
                and estimate.hit_pts_ns >= media_now_ns + self._min_gate_lead_ns)

    def update(self, frame: VisionFrame, rgb: np.ndarray, media_now_ns: int | None) -> VisionFrame:
        height, width = rgb.shape[:2]
        scene = self._scene.analyze(rgb)
        shadows = {}
        if scene.playfield:
            observations = self._tracker.observe(rgb, frame.pts_ns)
            if self._shadow_tracker is not None:
                shadows = self._shadow_tracker.observe(rgb, frame.pts_ns, observations)
        else:
            self._tracker.reset()
            if self._shadow_tracker is not None:
                self._shadow_tracker.reset()
            observations = ()

        previous = self._seen
        self._seen = {item.track_id: item for item in observations
                      if item.confirmed or item.track_id in previous}
        self._shadow_eligible.intersection_update(self._seen)
        origin_ns = frame.pts_ns - round(frame.time_s * 1e9)
        vanished = tuple(
            VanishedTrack(track_id, "arctap", (item.xy_px[0] / width, item.xy_px[1] / height),
                          (item.source_pts_ns - origin_ns) / 1e9, 1, "sky_tap_no_longer_visible")
            for track_id, item in previous.items() if track_id not in self._seen
        )
        notes = []
        targets = []
        projections = []
        for item in self._seen.values():
            xy = (item.xy_px[0] / width, item.xy_px[1] / height)
            x0, y0, x1, y1 = item.bbox_xyxy_px
            bbox = (x0 / width, y0 / height, x1 / width, y1 / height)
            first = item.history[0]
            last_s = (item.source_pts_ns - first.source_pts_ns) / 1e9
            velocity = ((item.xy_px[0] - first.xy_px[0]) / (last_s * width),
                        (item.xy_px[1] - first.xy_px[1]) / (last_s * height)) if last_s > 0 else (0.0, 0.0)
            shadow = shadows.get(item.track_id)
            shadow_prediction = project_arctap_from_shadow(item, (width, height), shadow) if shadow else None
            width_prediction = (project_arctap(item, (width, height), self._width_fraction)
                                if self._width_fraction is not None else None)
            width_deferred = (width_prediction is not None and shadow_prediction is None
                              and item.track_id in self._shadow_eligible)
            prediction = shadow_prediction or (None if width_deferred else width_prediction)
            admitted = self._can_admit(prediction, media_now_ns)
            if admitted and shadow_prediction is not None:
                self._shadow_eligible.add(item.track_id)
            if shadow is not None or width_prediction is not None:
                projections.append({
                    "track_id": item.track_id,
                    "width_crossing_pts_ns": None if width_prediction is None else width_prediction.hit_pts_ns,
                    "shadow_crossing_pts_ns": None if shadow is None else shadow.crossing_pts_ns,
                    "shadow_source_pts_ns": None if shadow is None else shadow.source_pts_ns,
                    "prediction_source": (None if prediction is None else
                                          "floor_shadow" if prediction is shadow_prediction else "apparent_width"),
                    "target_pts_ns": None if prediction is None else prediction.hit_pts_ns,
                    "admitted": admitted,
                    "width_deferred": width_deferred,
                })
            eta = (prediction.hit_pts_ns - frame.pts_ns) / 1e9 if prediction is not None else None
            confidence = 0.8 if item.fresh and item.confirmed else 0.0
            color = "arctap_blue"
            notes.append(NoteTrack(
                item.track_id, xy, bbox, velocity, color, "sky", eta,
                None if prediction is None else prediction.xy, confidence, confidence,
                last_s, len(item.history), int(not item.fresh), item.confirmed, kind="arctap",
            ))
            if prediction is not None and admitted:
                targets.append(Target(item.track_id, "arctap", prediction.xy, eta, confidence, "sky", color))

        self.latest_projections = tuple(projections)
        return replace(frame, notes=frame.notes + tuple(notes), targets=frame.targets + tuple(targets),
                       vanished=frame.vanished + vanished, detections=frame.detections + sum(n.misses == 0 for n in notes))
