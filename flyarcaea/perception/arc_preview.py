"""Extract visible upcoming arc ribbons and project calibrated touch positions."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np

from .models import Point

try:
    import cv2 as _cv2
except ImportError:  # Only an enabled arc preview needs the realtime extra.
    _cv2 = None


FrameSize = tuple[int, int]
PreviewROI = tuple[int, int, int, int]
ArcColor = Literal["cyan", "magenta"]
Features = tuple[float, float, float]

DEFAULT_FRAME_SIZE: FrameSize = (1280, 720)
DEFAULT_ROI: PreviewROI = (365, 42, 910, 145)
_BACKGROUND_KERNEL = np.ones((9, 11), dtype=np.uint8)
_CLOSE_KERNEL = np.ones((5, 5), dtype=np.uint8)
_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _validate_geometry(frame_size: FrameSize, roi: PreviewROI) -> None:
    if (len(frame_size) != 2 or len(roi) != 4
            or any(type(value) is not int for value in (*frame_size, *roi))):
        raise ValueError("Arc preview expects an integer frame size and ROI")
    width, height = frame_size
    left, top, right, bottom = roi
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Arc preview ROI is outside its calibrated frame")


def _valid_frame(frame: np.ndarray, size: FrameSize) -> bool:
    width, height = size
    return (isinstance(frame, np.ndarray) and frame.dtype == np.uint8
            and frame.shape == (height, width, 3))


def _valid_pts(pts: int) -> bool:
    return isinstance(pts, Integral) and not isinstance(pts, bool) and pts >= 0


@dataclass(frozen=True, slots=True)
class ArcPreviewCandidate:
    """One image component, with centerline samples in normalized frame coordinates.

    The samples run from smaller to larger y. The normalized (x, y) anchor
    and dx/dy describe the local fit at the last measured row.
    """

    color: ArcColor
    x: float
    y: float
    slope_dx_dy: float
    centerline: tuple[Point, ...]
    area_px: int
    frame_size: FrameSize = DEFAULT_FRAME_SIZE
    roi: PreviewROI = DEFAULT_ROI
    frame_pts_ns: int | None = None

    def __post_init__(self) -> None:
        _validate_geometry(self.frame_size, self.roi)
        if self.color not in ("cyan", "magenta") or self.area_px <= 0:
            raise ValueError("Invalid arc preview component")
        if self.frame_pts_ns is not None and not _valid_pts(self.frame_pts_ns):
            raise ValueError("Invalid arc preview frame timestamp")
        if (not 0.0 <= self.x < 1.0 or not 0.0 <= self.y < 1.0
                or not isfinite(self.slope_dx_dy) or len(self.centerline) < 2):
            raise ValueError("Invalid arc preview centerline geometry")
        last_y = -1.0
        for x, y in self.centerline:
            if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and last_y < y):
                raise ValueError("Arc preview centerline must be finite and ordered by y")
            last_y = y

    def x_at(self, y: float) -> float | None:
        """Interpolate the measured centerline for association at the same y."""
        if not isfinite(y) or not self.centerline[0][1] <= y <= self.centerline[-1][1]:
            return None
        index = bisect_left(self.centerline, y, key=lambda point: point[1])
        next_x, next_y = self.centerline[index]
        if next_y == y:
            return next_x
        prev_x, prev_y = self.centerline[index - 1]
        if (next_y - prev_y) * self.frame_size[1] > 8.01:
            return None
        fraction = (y - prev_y) / (next_y - prev_y)
        return prev_x + fraction * (next_x - prev_x)

    def calibration_features(self) -> Features:
        """Return the native-pixel features used by the affine fit."""
        width, height = self.frame_size
        return (
            (self.x - 0.5) * width,
            self.slope_dx_dy * width / height * 50.0,
            self.y * height - self.roi[3],
        )


class ArcPreviewExtractor:
    """Find all qualifying cyan/magenta components in an explicitly calibrated ROI."""

    def __init__(
        self,
        *,
        frame_size: FrameSize = DEFAULT_FRAME_SIZE,
        roi: PreviewROI = DEFAULT_ROI,
        background_rgb: np.ndarray | None = None,
        background_path: str | Path | None = None,
        background_sha256: str | None = None,
    ) -> None:
        if _cv2 is None:
            raise RuntimeError("Arc preview requires OpenCV from the realtime extra")
        _validate_geometry(frame_size, roi)
        if background_rgb is not None and background_path is not None:
            raise ValueError("Supply either an RGB background or a background file")
        if background_sha256 is not None and background_path is None:
            raise ValueError("An encoded background SHA-256 requires its original file")
        if background_path is not None:
            data = Path(background_path).read_bytes()
            if background_sha256 is not None and sha256(data).hexdigest() != background_sha256:
                raise ValueError("Arc preview background SHA-256 mismatch")
            bgr = _cv2.imdecode(np.frombuffer(data, dtype=np.uint8), _cv2.IMREAD_COLOR) if data else None
            if bgr is None:
                raise ValueError("Arc preview background is not a decodable image")
            background_rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
        self.frame_size = tuple(frame_size)
        self.roi = tuple(roi)
        self._background = None
        if background_rgb is not None:
            if not _valid_frame(background_rgb, self.frame_size):
                raise ValueError("Arc preview background must match the calibrated uint8 RGB frame")
            red, green, blue = self._channels(background_rgb)
            cyan = np.clip(np.minimum(green, blue) - red, 0, 255).astype(np.uint8)
            low_red = _cv2.erode(red.astype(np.uint8), _BACKGROUND_KERNEL).astype(np.int16)
            high_cyan = _cv2.dilate(cyan, _BACKGROUND_KERNEL).astype(np.int16)
            self._background = low_red, high_cyan

    def _channels(self, frame: np.ndarray) -> np.ndarray:
        left, top, right, bottom = self.roi
        return np.moveaxis(frame[top:bottom, left:right], -1, 0).astype(np.int16)

    def extract(
        self, frame_rgb: np.ndarray, *, frame_pts_ns: int | None = None
    ) -> tuple[ArcPreviewCandidate, ...]:
        """Return all components, ordered by near depth and area, from this frame only."""
        if (not _valid_frame(frame_rgb, self.frame_size)
                or (frame_pts_ns is not None and not _valid_pts(frame_pts_ns))):
            return ()
        red, green, blue = self._channels(frame_rgb)
        cyan_chroma = np.minimum(green, blue) - red
        cyan = (cyan_chroma >= 60) & (red <= 130) & (green >= 95) & (blue >= 110)
        if self._background is not None:
            low_red, high_cyan = self._background
            cyan &= (red + 15 < low_red) | (cyan_chroma >= high_cyan + 12)
        magenta = ((np.minimum(red, blue) - green >= 28) & (red >= 95)
                   & (blue >= 110) & (red >= blue - 23))
        candidates = [
            candidate
            for color, mask in (("cyan", cyan), ("magenta", magenta))
            for candidate in self._components(color, mask, frame_pts_ns)
        ]
        height = self.frame_size[1]
        return tuple(sorted(
            candidates, key=lambda item: item.y * height + 0.004 * item.area_px, reverse=True
        ))

    def _components(
        self, color: ArcColor, mask: np.ndarray, frame_pts_ns: int | None
    ) -> list[ArcPreviewCandidate]:
        cleaned = _cv2.morphologyEx(mask.astype(np.uint8), _cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        cleaned = _cv2.morphologyEx(cleaned, _cv2.MORPH_OPEN, _OPEN_KERNEL)
        _, labels, stats, _ = _cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        roi_left, roi_top, _, _ = self.roi
        frame_width, frame_height = self.frame_size
        candidates = []
        for index, (left, top, width, height, area) in enumerate(stats[1:], 1):
            if width < 13 or height < 28 or area < 270:
                continue
            rows = []
            last_row = top + height - 1
            for y in range(top, last_row + 1):
                cols = np.flatnonzero(labels[y, left:left + width] == index)
                if len(cols) >= 6:
                    center = (cols[(len(cols) - 1) // 2] + cols[len(cols) // 2]) * 0.5
                    rows.append((y, float(center) + left + roi_left))
            fit_rows = [(y, x) for y, x in rows if y >= last_row - 40]
            if len(fit_rows) < 12:
                continue
            y, x = np.asarray(fit_rows).T
            slope, x_low = np.polyfit(y - y[-1], x, 1)
            if not 0 <= x_low < frame_width or not isfinite(slope):
                continue
            candidates.append(ArcPreviewCandidate(
                color=color,
                x=float(x_low / frame_width),
                y=float((y[-1] + roi_top) / frame_height),
                slope_dx_dy=float(slope * frame_height / frame_width),
                centerline=tuple((x / frame_width, (y + roi_top) / frame_height) for y, x in rows),
                area_px=int(area),
                frame_size=self.frame_size,
                roi=self.roi,
                frame_pts_ns=frame_pts_ns,
            ))
        return candidates


def _triplet(values: Features, name: str) -> Features:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"Arc preview {name} must have three finite values")
    result = tuple(float(value) for value in values)
    if not all(isfinite(value) for value in result):
        raise ValueError(f"Arc preview {name} must have three finite values")
    return result


@dataclass(frozen=True, slots=True)
class ArcPreviewModel:
    """Standardized affine position predictor for one calibrated lead."""

    lead_ms: float
    offset: Features
    scale: Features
    weights: Features
    center_x_px: float
    y_px: float
    y_weights: Features | None = None

    def __post_init__(self) -> None:
        for name in ("offset", "scale", "weights"):
            object.__setattr__(self, name, _triplet(getattr(self, name), name))
        if self.y_weights is not None:
            object.__setattr__(self, "y_weights", _triplet(self.y_weights, "y_weights"))
        if (not all(isfinite(value) for value in (self.lead_ms, self.center_x_px, self.y_px))
                or self.lead_ms < 0 or min(self.scale) <= 0):
            raise ValueError("Invalid arc preview lead, scale, or target position")

    def to_dict(self) -> dict:
        payload = {
            "lead_ms": self.lead_ms,
            "offset": list(self.offset),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "center_x_px": self.center_x_px,
            "y_px": self.y_px,
        }
        if self.y_weights is not None:
            payload["y_weights"] = list(self.y_weights)
        return payload

    def _pixel_position(self, features: Features) -> Point:
        normalized = tuple((value - offset) / scale
                           for value, offset, scale in zip(features, self.offset, self.scale, strict=True))
        x = self.center_x_px + sum(weight * value for weight, value in zip(self.weights, normalized, strict=True))
        y = self.y_px
        if self.y_weights is not None:
            y += sum(weight * value for weight, value in zip(self.y_weights, normalized, strict=True))
        return x, y


@dataclass(frozen=True, slots=True)
class ArcPreviewProfile:
    """A versioned, explicit calibration shared by the extractor and predictor."""

    models: tuple[ArcPreviewModel, ...]
    frame_size: FrameSize = DEFAULT_FRAME_SIZE
    roi: PreviewROI = DEFAULT_ROI
    requires_background: bool = False
    background_sha256: str | None = None

    def __post_init__(self) -> None:
        _validate_geometry(self.frame_size, self.roi)
        object.__setattr__(self, "frame_size", tuple(self.frame_size))
        object.__setattr__(self, "roi", tuple(self.roi))
        models = tuple(sorted(self.models, key=lambda model: model.lead_ms))
        if not models or len({model.lead_ms for model in models}) != len(models):
            raise ValueError("Arc preview needs at least one model with a unique lead")
        width, height = self.frame_size
        if any(not (0 <= model.center_x_px < width and 0 <= model.y_px < height) for model in models):
            raise ValueError("Arc preview model origin is outside the calibrated frame")
        if type(self.requires_background) is not bool:
            raise ValueError("Arc preview requires_background must be a boolean")
        if self.background_sha256 is not None and (
            not isinstance(self.background_sha256, str) or len(self.background_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.background_sha256)
        ):
            raise ValueError("Arc preview background SHA-256 must be 64 lowercase hex digits")
        object.__setattr__(self, "models", models)

    @classmethod
    def from_dict(cls, data: Mapping) -> ArcPreviewProfile:
        if not isinstance(data, Mapping):
            raise ValueError("Unsupported arc preview profile")
        version = data.get("schema_version", 1)
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported arc preview profile")
        try:
            models = tuple(ArcPreviewModel(
                lead_ms=float(model["lead_ms"]),
                offset=model["offset"],
                scale=model["scale"],
                weights=model["weights"],
                center_x_px=float(model["center_x_px"]),
                y_px=float(model["y_px"]),
                y_weights=model.get("y_weights"),
            ) for model in data["models"])
            return cls(
                models=models,
                frame_size=tuple(data["frame_size"]),
                roi=tuple(data["roi"]),
                requires_background=data.get("requires_background", False),
                background_sha256=data.get("background_sha256"),
            )
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("Invalid arc preview profile fields") from error

    @classmethod
    def load(cls, path: str | Path) -> ArcPreviewProfile:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def to_dict(self) -> dict:
        payload = {
            "schema_version": 1, "frame_size": list(self.frame_size), "roi": list(self.roi),
            "requires_background": self.requires_background,
            "models": [model.to_dict() for model in self.models],
        }
        if self.background_sha256 is not None:
            payload["background_sha256"] = self.background_sha256
        return payload

    def predict(self, candidate: ArcPreviewCandidate, lead_ms: float) -> Point | None:
        """Predict within the calibrated lead range, without spatial or temporal extrapolation."""
        if (candidate.frame_size != self.frame_size or candidate.roi != self.roi
                or not isfinite(lead_ms) or not self.models[0].lead_ms <= lead_ms <= self.models[-1].lead_ms):
            return None
        upper_index = bisect_left(self.models, lead_ms, key=lambda model: model.lead_ms)
        upper = self.models[upper_index]
        features = candidate.calibration_features()
        x, y = upper._pixel_position(features)
        if upper.lead_ms != lead_ms:
            lower = self.models[upper_index - 1]
            fraction = (lead_ms - lower.lead_ms) / (upper.lead_ms - lower.lead_ms)
            lower_x, lower_y = lower._pixel_position(features)
            x = lower_x + fraction * (x - lower_x)
            y = lower_y + fraction * (y - lower_y)
        width, height = self.frame_size
        if not (0 <= x < width and 0 <= y < height):
            return None
        return x / width, y / height


class ArcPreview:
    """Opt-in stateless inference with the caller's calibration and background."""

    def __init__(
        self,
        profile: ArcPreviewProfile,
        background_path: str | Path | None = None,
        *,
        background_rgb: np.ndarray | None = None,
    ) -> None:
        if profile.requires_background and background_path is None and background_rgb is None:
            raise ValueError("This arc preview profile needs an explicit background reference")
        self.profile = profile
        self.extractor = ArcPreviewExtractor(
            frame_size=profile.frame_size, roi=profile.roi,
            background_rgb=background_rgb, background_path=background_path,
            background_sha256=profile.background_sha256,
        )

    @classmethod
    def from_files(
        cls, profile_path: str | Path, background_path: str | Path | None = None
    ) -> ArcPreview:
        return cls(ArcPreviewProfile.load(profile_path), background_path)

    def observe(self, frame_rgb: np.ndarray, frame_pts_ns: int) -> tuple[ArcPreviewCandidate, ...]:
        if not _valid_pts(frame_pts_ns):
            return ()
        return self.extractor.extract(frame_rgb, frame_pts_ns=frame_pts_ns)

    def predict(self, candidate: ArcPreviewCandidate, lead_ms: float) -> Point | None:
        return self.profile.predict(candidate, lead_ms)
