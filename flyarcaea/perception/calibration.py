"""JSON calibration for the causal Arcaea-like screen perceiver.

The calibration deliberately contains no chart data and no game assets.  It
describes only *where* the controller may look (floor/sky receptive polygons),
*what colours* to segment, and generic detector/tracker thresholds.  Real
emulator screenshots should be used to adjust these values; the default values
are a starting point, not a claim of universal game-screen support.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .models import CalibrationSummary, Point


ZONE_NAMES = ("floor", "sky")
KINDS = ("note", "hold", "arc", "any")

_DEFAULT_PALETTE: list[dict[str, Any]] = [
    {"name": "pink", "rgb": [242, 70, 130], "tolerance": 70.0, "kind": "any",
     "min_saturation": 0.28, "min_value": 0.15},
    {"name": "blue", "rgb": [65, 175, 255], "tolerance": 70.0, "kind": "any",
     "min_saturation": 0.28, "min_value": 0.15},
    {"name": "green", "rgb": [90, 235, 140], "tolerance": 65.0, "kind": "any",
     "min_saturation": 0.25, "min_value": 0.15},
    {"name": "violet", "rgb": [170, 110, 245], "tolerance": 65.0, "kind": "any",
     "min_saturation": 0.25, "min_value": 0.15},
    {"name": "amber", "rgb": [255, 185, 60], "tolerance": 65.0, "kind": "any",
     "min_saturation": 0.30, "min_value": 0.18},
]

_DEFAULT_ZONES: dict[str, dict[str, Any]] = {
    "sky": {
        "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.55], [0.0, 0.55]],
        "accepts": ["note", "arc"],
    },
    "floor": {
        "polygon": [[0.0, 0.55], [1.0, 0.55], [1.0, 1.0], [0.0, 1.0]],
        "accepts": ["note", "arc"],
    },
}

_DEFAULT_DETECTOR: dict[str, Any] = {
    "processing_max_width": 384,
    "backend": "auto",
    "floor_mode": "palette",
    "lane_edges_at_line": [],
    "lane_top_y": 0.40,
    "lane_vanishing": [0.50, 0.074],
    "floor_overlay_min_saturation": 0.16,
    "floor_overlay_min_value": 0.55,
    "floor_overlay_min_coverage": 0.055,
    "floor_overlay_min_height_frac": 0.015,
    "hold_min_coverage": 0.18,
    "hold_min_height_frac": 0.18,
    "hold_confirm_s": 0.25,
    "hold_body_min_run_frac": 0.0,
    "hold_body_core_frac": 0.60,
    "hold_body_inset_frac": 0.20,
    "hold_body_top_y": 0.12,
    "hold_body_bottom_y": 0.85,
    "hold_body_gap_frac": 0.017,
    "hold_body_min_top_frac": 0.0,
    "hold_body_min_bottom_frac": 0.0,
    "hold_head_confirm_s": 0.10,
    "hold_head_recede_frac": 0.015,
    "tap_cyan_head_min_run_frac": 0.0,
    "tap_cyan_head_jump_frac": 0.04,
    "eta_inverse_depth_samples": 0,
    "eta_vanishing_y": None,
    "dynamic_judgement_line": False,
    "line_search_band": [0.80, 0.88],
    "line_min_confidence": 0.35,
    "line_slope_max": 0.10,
    "line_thickness_frac": 0.012,
    "line_update_interval": 1,
    "min_area_frac": 0.00008,
    "max_area_frac": 0.10,
    "max_detections": 64,
    "morph_open": 0,
    "morph_close": 1,
    "min_color_confidence": 0.10,
    "min_detection_confidence": 0.16,
    "note_max_elongation": 2.4,
    "arc_min_elongation": 2.8,
    "arc_min_length_frac": 0.035,
    "arc_min_bbox_height_frac": 0.0,
    "arc_min_speed_frac_s": 0.0,
    "arc_static_age_s": 0.5,
    "arc_reacquire_s": 0.0,
    "arc_active_target": False,
    "arc_target_top_frac": 1.0,
    "arc_centerline_bins": 12,
    "max_track_distance_frac": 0.075,
    "max_track_misses": 4,
    "min_track_hits": 2,
    "history_len": 10,
    "velocity_smoothing": 0.55,
    "min_speed_frac_s": 0.004,
    "max_speed_frac_s": 2.5,
    "eta_max_s": 8.0,
    "target_horizon_s": 6.0,
    "min_target_confidence": 0.18,
    "line_tolerance_frac": 0.05,
    "min_zone_fill": 0.0,
}

_DEFAULT_JUDGEMENT_LINE = [[0.0, 0.90], [1.0, 0.90]]


def _as_mapping(config: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, Calibration):
        return config.to_dict()
    if isinstance(config, (str, Path)):
        with open(config, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Calibration JSON must contain an object.")
        return payload
    if isinstance(config, Mapping):
        return deepcopy(dict(config))
    raise TypeError("config must be a mapping, JSON path, Calibration, or None")


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = deepcopy(value)
    return merged


def prepare_rgb(image: np.ndarray) -> np.ndarray:
    """Validate an RGB image and return float32 values in [0, 255].

    Accepted inputs are uint8 HxWx3, or finite float HxWx3 in [0, 1] or
    [0, 255].  No BGR conversion is performed because silent channel swapping
    would be worse than an explicit validation error.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape HxWx3, got {image.shape}")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("image must be at least 2x2")
    if image.dtype == np.uint8:
        return image.astype(np.float32, copy=False)
    if np.issubdtype(image.dtype, np.floating):
        finite = bool(np.isfinite(image).all())
        if not finite:
            raise ValueError("image contains non-finite values")
        high = float(image.max(initial=0.0))
        low = float(image.min(initial=0.0))
        if high <= 1.0 + 1e-6 and low >= 0.0:
            return image.astype(np.float32) * 255.0
        if high <= 255.0 + 1e-3 and low >= 0.0:
            return image.astype(np.float32)
        raise ValueError("float image values must be in [0, 1] or [0, 255]")
    raise TypeError(f"image dtype must be uint8 or floating, got {image.dtype}")


def _polygon(raw: Any, name: str) -> tuple[Point, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        raise ValueError(f"zone {name!r} polygon needs at least 3 points")
    points: list[Point] = []
    for index, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"zone {name!r} point {index} must be [x, y]")
        x, y = float(item[0]), float(item[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"zone {name!r} point {index} is outside [0, 1]")
        points.append((x, y))
    return tuple(points)


def _line(raw: Any) -> tuple[Point, Point]:
    if isinstance(raw, Mapping):
        raw = [raw.get("a"), raw.get("b")]
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("judgement_line must be two [x, y] points")
    endpoints: list[Point] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("judgement_line endpoints must be [x, y]")
        x, y = float(item[0]), float(item[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("judgement_line endpoints must be inside [0, 1]")
        endpoints.append((x, y))
    endpoints.sort(key=lambda p: p[0])
    return endpoints[0], endpoints[1]


@dataclass(frozen=True, slots=True)
class Zone:
    name: str
    polygon: tuple[Point, ...]
    accepts: tuple[str, ...]

    def contains(self, point: Point) -> bool:
        """Normalized point-in-polygon test using the even-odd rule."""

        x, y = point
        inside = False
        points = self.polygon
        for first, second in zip(points, points[1:] + points[:1]):
            x1, y1 = first
            x2, y2 = second
            if (y1 > y) != (y2 > y):
                cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < cross_x:
                    inside = not inside
        return inside


def _zone_mask_scanline(polygon: tuple[Point, ...], height: int, width: int) -> np.ndarray:
    """Rasterize a normalized polygon.  Cached by the Calibration object."""

    mask = np.zeros((height, width), dtype=bool)
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    for row in range(height):
        y = (row + 0.5) / height
        crossings: list[float] = []
        for (x1, y1), (x2, y2) in edges:
            if (y1 <= y < y2) or (y2 <= y < y1):
                crossings.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        crossings.sort()
        for left, right in zip(crossings[0::2], crossings[1::2]):
            start = int(np.ceil(left * width - 0.5))
            end = int(np.ceil(right * width - 0.5))
            start = max(0, min(width, start))
            end = max(0, min(width, end))
            if end > start:
                mask[row, start:end] = True
    return mask


def _validate_detector(detector: Mapping[str, Any]) -> dict[str, Any]:
    merged = _deep_merge(_DEFAULT_DETECTOR, detector)
    backend = str(merged.get("backend", "auto")).lower()
    if backend not in ("auto", "numpy", "opencv"):
        raise ValueError("detector.backend must be auto, numpy, or opencv")
    merged["backend"] = backend
    floor_mode = str(merged.get("floor_mode", "palette")).lower()
    if floor_mode not in ("palette", "lanes"):
        raise ValueError("detector.floor_mode must be palette or lanes")
    merged["floor_mode"] = floor_mode
    for key in ("dynamic_judgement_line", "arc_active_target"):
        merged[key] = bool(merged[key])
    integer_keys = {
        "processing_max_width", "max_detections", "morph_open", "morph_close",
        "max_track_misses", "min_track_hits", "history_len", "arc_centerline_bins",
        "line_update_interval", "eta_inverse_depth_samples",
    }
    for key in integer_keys:
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"detector.{key} must be an integer")
        merged[key] = int(value)

    numeric_ranges = {
        "min_area_frac": (0.0, 0.5),
        "max_area_frac": (0.0, 1.0),
        "min_color_confidence": (0.0, 1.0),
        "min_detection_confidence": (0.0, 1.0),
        "note_max_elongation": (1.0, 100.0),
        "arc_min_elongation": (1.0, 100.0),
        "arc_min_length_frac": (0.0, 10.0),
        "arc_min_bbox_height_frac": (0.0, 1.0),
        "arc_min_speed_frac_s": (0.0, 10.0),
        "arc_static_age_s": (0.0, 60.0),
        "arc_reacquire_s": (0.0, 0.30),
        "arc_target_top_frac": (0.0, 1.0),
        "max_track_distance_frac": (0.0001, 2.0),
        "velocity_smoothing": (0.0, 1.0),
        "min_speed_frac_s": (0.0, 10.0),
        "max_speed_frac_s": (0.0001, 20.0),
        "eta_max_s": (0.01, 60.0),
        "target_horizon_s": (0.0, 60.0),
        "min_target_confidence": (0.0, 1.0),
        "line_tolerance_frac": (0.0, 0.5),
        "min_zone_fill": (0.0, 1.0),
        "lane_top_y": (0.0, 1.0),
        "floor_overlay_min_saturation": (0.0, 1.0),
        "floor_overlay_min_value": (0.0, 1.0),
        "floor_overlay_min_coverage": (0.0, 1.0),
        "floor_overlay_min_height_frac": (0.0, 1.0),
        "hold_min_coverage": (0.0, 1.0),
        "hold_min_height_frac": (0.0, 1.0),
        "hold_confirm_s": (0.0, 10.0),
        "hold_body_min_run_frac": (0.0, 1.0),
        "hold_body_core_frac": (0.0, 1.0),
        "hold_body_inset_frac": (0.0, 0.45),
        "hold_body_top_y": (0.0, 1.0),
        "hold_body_bottom_y": (0.0, 1.0),
        "hold_body_gap_frac": (0.0, 0.2),
        "hold_body_min_top_frac": (0.0, 1.0),
        "hold_body_min_bottom_frac": (0.0, 1.0),
        "hold_head_confirm_s": (0.0, 10.0),
        "hold_head_recede_frac": (0.0, 1.0),
        "tap_cyan_head_min_run_frac": (0.0, 1.0),
        "tap_cyan_head_jump_frac": (0.0, 1.0),
        "line_min_confidence": (0.0, 1.0),
        "line_slope_max": (0.0, 0.5),
        "line_thickness_frac": (0.0, 0.2),
    }
    for key, (low, high) in numeric_ranges.items():
        try:
            value = float(merged[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"detector.{key} must be numeric") from exc
        if not np.isfinite(value) or not (low <= value <= high):
            raise ValueError(f"detector.{key} must be in [{low}, {high}]")
        merged[key] = value

    if merged["processing_max_width"] < 64:
        raise ValueError("detector.processing_max_width must be >= 64")
    if merged["max_detections"] < 1:
        raise ValueError("detector.max_detections must be >= 1")
    if merged["max_track_misses"] < 1:
        raise ValueError("detector.max_track_misses must be >= 1")
    if merged["min_track_hits"] < 1:
        raise ValueError("detector.min_track_hits must be >= 1")
    if merged["history_len"] < 2:
        raise ValueError("detector.history_len must be >= 2")
    if merged["arc_centerline_bins"] < 3:
        raise ValueError("detector.arc_centerline_bins must be >= 3")
    if merged["line_update_interval"] < 1:
        raise ValueError("detector.line_update_interval must be >= 1")
    if merged["max_area_frac"] <= merged["min_area_frac"]:
        raise ValueError("detector.max_area_frac must exceed min_area_frac")
    if merged["arc_min_elongation"] < merged["note_max_elongation"]:
        raise ValueError("detector.arc_min_elongation must be >= note_max_elongation")
    if merged["max_speed_frac_s"] <= merged["min_speed_frac_s"]:
        raise ValueError("detector.max_speed_frac_s must exceed min_speed_frac_s")

    def pair(key: str, low: float, high: float) -> tuple[float, float]:
        value = merged[key]
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
            raise ValueError(f"detector.{key} must be two numbers")
        first, second = float(value[0]), float(value[1])
        if not (np.isfinite(first) and np.isfinite(second)):
            raise ValueError(f"detector.{key} must be finite")
        if not (low <= first < second <= high):
            raise ValueError(f"detector.{key} must satisfy {low} <= a < b <= {high}")
        merged[key] = [first, second]
        return first, second

    pair("line_search_band", 0.0, 1.0)
    vanishing = merged["lane_vanishing"]
    if not isinstance(vanishing, (list, tuple, np.ndarray)) or len(vanishing) != 2:
        raise ValueError("detector.lane_vanishing must be an [x, y] point")
    vanishing = [float(value) for value in vanishing]
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in vanishing):
        raise ValueError("detector.lane_vanishing values must be in [0, 1]")
    merged["lane_vanishing"] = vanishing
    eta_vanishing_y = merged["eta_vanishing_y"]
    if eta_vanishing_y is not None:
        eta_vanishing_y = float(eta_vanishing_y)
        if not np.isfinite(eta_vanishing_y):
            raise ValueError("detector.eta_vanishing_y must be finite or null")
        merged["eta_vanishing_y"] = eta_vanishing_y
    lane_edges = merged["lane_edges_at_line"]
    if not isinstance(lane_edges, (list, tuple, np.ndarray)):
        raise ValueError("detector.lane_edges_at_line must be a list")
    lane_edges = [float(value) for value in lane_edges]
    if lane_edges and (
        len(lane_edges) < 2
        or any(not (0.0 <= value <= 1.0) for value in lane_edges)
        or any(b <= a for a, b in zip(lane_edges, lane_edges[1:]))
    ):
        raise ValueError("detector.lane_edges_at_line must be increasing values in [0, 1]")
    if floor_mode == "lanes" and len(lane_edges) < 2:
        raise ValueError("detector.floor_mode='lanes' requires lane_edges_at_line")
    merged["lane_edges_at_line"] = lane_edges
    return merged


def _validate_palette(raw: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("palette must be a non-empty list")
    palette: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(f"palette[{index}] must be an object")
        name = str(entry.get("name", f"color{index}"))
        if not name or name in names:
            raise ValueError(f"palette name {name!r} is empty or duplicated")
        names.add(name)
        rgb = entry.get("rgb")
        if not isinstance(rgb, (list, tuple, np.ndarray)) or len(rgb) != 3:
            raise ValueError(f"palette[{name}].rgb must have 3 values")
        values = [float(value) for value in rgb]
        if any(not np.isfinite(value) or not 0 <= value <= 255 for value in values):
            raise ValueError(f"palette[{name}].rgb values must be in [0, 255]")
        tolerance = float(entry.get("tolerance", 65.0))
        if not np.isfinite(tolerance) or not 0 < tolerance <= 441.7:
            raise ValueError(f"palette[{name}].tolerance must be in (0, 441.7]")
        kind = str(entry.get("kind", "any")).lower()
        if kind not in KINDS:
            raise ValueError(f"palette[{name}].kind must be one of {KINDS}")
        saturation = float(entry.get("min_saturation", 0.22))
        value = float(entry.get("min_value", 0.10))
        for label, item in (("min_saturation", saturation), ("min_value", value)):
            if not np.isfinite(item) or not 0 <= item <= 1:
                raise ValueError(f"palette[{name}].{label} must be in [0, 1]")
        palette.append({
            "name": name,
            "rgb": tuple(values),
            "tolerance": tolerance,
            "kind": kind,
            "min_saturation": saturation,
            "min_value": value,
        })
    return tuple(palette)


def _validate_zones(raw: Any) -> tuple[Zone, ...]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("zones must be a non-empty object")
    zones: list[Zone] = []
    for name, entry in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError("zone names must be non-empty strings")
        if isinstance(entry, Mapping):
            polygon_raw = entry.get("polygon", entry.get("polygon_norm"))
            accepts_raw = entry.get("accepts", ["note", "arc"])
        else:
            polygon_raw = entry
            accepts_raw = ["note", "arc"]
        polygon = _polygon(polygon_raw, name)
        if not isinstance(accepts_raw, (list, tuple)) or not accepts_raw:
            raise ValueError(f"zone {name!r}.accepts must be a non-empty list")
        accepts: list[str] = []
        for value in accepts_raw:
            kind = str(value).lower()
            if kind not in ("note", "hold", "arc"):
                raise ValueError(f"zone {name!r}.accepts has invalid kind {value!r}")
            if kind not in accepts:
                accepts.append(kind)
        zones.append(Zone(name=name, polygon=polygon, accepts=tuple(accepts)))
    return tuple(zones)


class Calibration:
    """Validated screen/colour calibration with cached rasterized zone masks."""

    def __init__(
        self,
        *,
        zones: tuple[Zone, ...],
        palette: tuple[dict[str, Any], ...],
        detector: dict[str, Any],
        judgement_line: tuple[Point, Point],
        source: dict[str, Any] | None = None,
        version: int = 1,
        inferred_zones: bool = False,
    ) -> None:
        if not zones:
            raise ValueError("at least one receptive zone is required")
        for zone in zones:
            if not zone.accepts:
                raise ValueError(f"zone {zone.name!r} accepts no kinds")
        self.zones = zones
        self.palette = palette
        self.detector = detector
        self.judgement_line = judgement_line
        self.source = source or {}
        self.version = version
        self.inferred_zones = inferred_zones
        self._mask_cache: dict[tuple[str, int, int], np.ndarray] = {}
        self._valid_cache: dict[tuple[int, int], np.ndarray] = {}

    @property
    def zone_names(self) -> tuple[str, ...]:
        return tuple(zone.name for zone in self.zones)

    @property
    def palette_names(self) -> tuple[str, ...]:
        return tuple(entry["name"] for entry in self.palette)

    @property
    def summary(self) -> CalibrationSummary:
        return CalibrationSummary(
            version=self.version,
            zone_names=self.zone_names,
            palette_names=self.palette_names,
            judgement_line=self.judgement_line,
            inferred_zones=self.inferred_zones,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Calibration":
        if not isinstance(payload, Mapping):
            raise ValueError("calibration JSON must be an object")
        version = int(payload.get("version", 1))
        if version != 1:
            raise ValueError(f"unsupported calibration version {version}")
        zones_raw = payload.get("zones", _DEFAULT_ZONES)
        zones = _validate_zones(zones_raw)
        zone_order = payload.get("zone_order")
        if isinstance(zone_order, (list, tuple)):
            rank = {str(name): index for index, name in enumerate(zone_order)}
            zones = tuple(
                sorted(zones, key=lambda zone: rank.get(zone.name, len(rank)))
            )
        palette = _validate_palette(payload.get("palette", _DEFAULT_PALETTE))
        detector = _validate_detector(payload.get("detector", {}))
        judgement = _line(payload.get("judgement_line", _DEFAULT_JUDGEMENT_LINE))
        inferred = bool(payload.get("inferred_zones", False))
        source = deepcopy(dict(payload))
        return cls(
            zones=zones,
            palette=palette,
            detector=detector,
            judgement_line=judgement,
            source=source,
            version=version,
            inferred_zones=inferred,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "inferred_zones": self.inferred_zones,
            "zone_order": list(self.zone_names),
            "zones": {
                zone.name: {
                    "polygon": [[float(x), float(y)] for x, y in zone.polygon],
                    "accepts": list(zone.accepts),
                }
                for zone in self.zones
            },
            "judgement_line": [[float(x), float(y)] for x, y in self.judgement_line],
            "palette": [
                {
                    "name": entry["name"],
                    "rgb": [float(v) for v in entry["rgb"]],
                    "tolerance": float(entry["tolerance"]),
                    "kind": entry["kind"],
                    "min_saturation": float(entry["min_saturation"]),
                    "min_value": float(entry["min_value"]),
                }
                for entry in self.palette
            ],
            "detector": {str(k): float(v) if isinstance(v, float) else v
                         for k, v in self.detector.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")

    def zone(self, name: str) -> Zone:
        for zone in self.zones:
            if zone.name == name:
                return zone
        raise KeyError(f"unknown zone {name!r}")

    def zone_mask(self, name: str, height: int, width: int) -> np.ndarray:
        key = (name, int(height), int(width))
        if key not in self._mask_cache:
            self._mask_cache[key] = _zone_mask_scanline(
                self.zone(name).polygon, int(height), int(width)
            )
        return self._mask_cache[key]

    def valid_mask(self, height: int, width: int) -> np.ndarray:
        key = (int(height), int(width))
        if key not in self._valid_cache:
            mask = np.zeros((int(height), int(width)), dtype=bool)
            for zone in self.zones:
                mask |= self.zone_mask(zone.name, height, width)
            self._valid_cache[key] = mask
        return self._valid_cache[key]

    def zone_at(self, point: Point) -> str | None:
        for zone in self.zones:
            if zone.contains(point):
                return zone.name
        return None


def infer_horizon_fraction(
    image_rgb: np.ndarray, search: tuple[float, float] = (0.15, 0.80)
) -> float:
    """Heuristically locate the strongest smoothed row-colour boundary.

    This is intentionally a *suggestion* for bootstrapping a calibration from a
    screenshot.  Inspect the JSON and replace zone polygons with hand-checked
    playfield boundaries before relying on it.
    """

    image = prepare_rgb(image_rgb)
    height, width = image.shape[:2]
    stride = max(1, width // 240)
    sampled = image[::stride, ::stride]
    row_colors = np.median(sampled, axis=1)
    window = max(3, (row_colors.shape[0] // 24) | 1)
    if window > 1 and row_colors.shape[0] > window:
        kernel = np.ones(window, dtype=np.float32) / window
        smooth = np.stack(
            [np.convolve(row_colors[:, c], kernel, mode="same") for c in range(3)],
            axis=1,
        )
    else:
        smooth = row_colors
    gradient = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
    if gradient.size < 3:
        return 0.55
    if gradient.size >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5
        gradient = np.convolve(gradient, kernel, mode="same")
    low = max(1, int(search[0] * gradient.size))
    high = min(gradient.size - 1, int(search[1] * gradient.size))
    if high <= low:
        low, high = 0, gradient.size
    index = low + int(np.argmax(gradient[low:high]))
    sampled_height = gradient.size + 1
    return float(np.clip((index + 1) / sampled_height, 0.18, 0.82))


def _auto_zones(horizon: float) -> dict[str, Any]:
    return {
        "sky": {
            "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, horizon], [0.0, horizon]],
            "accepts": ["note", "arc"],
        },
        "floor": {
            "polygon": [[0.0, horizon], [1.0, horizon], [1.0, 1.0], [0.0, 1.0]],
            "accepts": ["note", "arc"],
        },
    }


def calibrate(
    image_rgb: np.ndarray,
    pts_ns: int | None = None,
    config: Mapping[str, Any] | str | Path | Calibration | None = None,
) -> Calibration:
    """Build a calibration from a screenshot plus optional JSON overrides.

    If zones are absent (or ``"auto_zones": true``), the horizon is estimated
    from the screenshot and full-width sky/floor polygons are produced.  Palette
    and judgement-line values are not inferred from pixels yet; set them from
    screenshots and hand-tuned JSON.
    """

    image = prepare_rgb(image_rgb)
    payload = _as_mapping(config)
    if isinstance(config, Calibration):
        return config
    merged = _deep_merge(
        {
            "version": 1,
            "zones": _DEFAULT_ZONES,
            "judgement_line": _DEFAULT_JUDGEMENT_LINE,
            "palette": _DEFAULT_PALETTE,
            "detector": {},
        },
        payload,
    )
    auto = bool(merged.pop("auto_zones", False))
    explicit_zones = "zones" in payload and payload.get("zones") is not None
    if auto or not explicit_zones:
        horizon = infer_horizon_fraction(image)
        merged["zones"] = _auto_zones(horizon)
        merged["inferred_zones"] = True
    else:
        merged["inferred_zones"] = bool(merged.get("inferred_zones", False))
    height, width = image.shape[:2]
    merged["image_size_px"] = [int(width), int(height)]
    if pts_ns is not None:
        merged["created_from_pts_ns"] = int(pts_ns)
    return Calibration.from_dict(merged)


def load_calibration(path: str | Path) -> Calibration:
    return Calibration.load(path)


def save_calibration(calibration: Calibration, path: str | Path) -> None:
    if not isinstance(calibration, Calibration):
        raise TypeError("calibration must be a Calibration instance")
    calibration.save(path)
