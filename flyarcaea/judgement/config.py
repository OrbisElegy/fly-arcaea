"""Deterministic calibration for the frame judgement observer.

All coordinates are pixels in the 1280x720 encoded frame used by the reference
capture.  If a live frame has a different encoded size the detector scales the
ROIs; colour thresholds do not depend on resolution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Any

from .types import ColourProfile, HueRange

REFERENCE_FRAME = (1280, 720)

# The three floor lanes in the reference.  They are only used to choose a local
# search strip and to attach a judgement to a recent emitted touch; the detector
# never reads a chart lane.
DEFAULT_LANES = (232, 504, 776, 1048)


def _default_colours() -> ColourProfile:
    floor = {
        "PURE": HueRange(((266.0, 331.0),), 0.22, 0.45),
        "FAR": HueRange(((22.0, 78.0),), 0.24, 0.45),
        "LOST": HueRange(((331.0, 360.0), (0.0, 18.0)), 0.32, 0.35),
        "EARLY": HueRange(((175.0, 255.0),), 0.22, 0.45),
        "LATE": HueRange(((331.0, 360.0), (0.0, 18.0)), 0.32, 0.35),
    }
    arc = {
        # Arc labels can be much more transparent than floor labels.  A lower
        # saturation floor plus text-shape scoring keeps faint real labels while
        # still rejecting long solid arcs (which fail the four-letter run test).
        "PURE": HueRange(((255.0, 335.0),), 0.10, 0.40),
        "FAR": HueRange(((22.0, 80.0),), 0.12, 0.40),
        "LOST": HueRange(((331.0, 360.0), (0.0, 18.0)), 0.18, 0.35),
    }
    return ColourProfile(floor=floor, arc=arc)


@dataclass
class DetectorConfig:
    """ROIs, colour classes, and confidence gates for one frame."""

    frame_width: int = REFERENCE_FRAME[0]
    frame_height: int = REFERENCE_FRAME[1]

    lanes: tuple[int, ...] = DEFAULT_LANES
    lane_half_width: int = 46
    # Floor judgement text is drawn near the judged note position, so the
    # reference contains words around y=472 and y=518.  Two overlapping bands
    # keep a high word from merging with a lower/upper note while still covering
    # all four lanes (including lane 4 at x≈1048).
    floor_bands: tuple[tuple[int, int], ...] = ((458, 505), (498, 555))
    floor_y: tuple[int, int] = (458, 555)
    floor_centre_tolerance: float = 24.0

    # Centre-screen EARLY/LATE text.  This is the only global timing source.
    timing_roi: tuple[int, int, int, int] = (600, 303, 80, 42)

    # Playfield area above the floor band, excluding score/PAUSE HUD.
    arc_roi: tuple[int, int, int, int] = (70, 90, 1140, 360)

    # Static HUD rectangles in the reference: top-left PAUSE and the top-right
    # SCORE / song / partner block.  Background text there is not a judgement.
    hud_exclusions: tuple[tuple[int, int, int, int], ...] = (
        (0, 0, 190, 125),
        (910, 70, 370, 150),
        # Static right-edge decoration seen across the reference gameplay.  It
        # repeatedly looks like a pink PURE/LATE word; it is not a judgement.
        (1100, 230, 180, 100),
    )

    colours: ColourProfile = field(default_factory=_default_colours)

    floor_width: tuple[int, int] = (38, 100)
    floor_height: tuple[int, int] = (8, 32)
    arc_width: tuple[int, int] = (40, 112)
    arc_height: tuple[int, int] = (14, 32)
    timing_width: tuple[int, int] = (34, 70)
    timing_height: tuple[int, int] = (10, 22)

    floor_group_gap: int = 7
    floor_max_components: int = 12
    floor_min_fill: float = 0.12
    arc_group_gap: int = 6
    arc_min_components: int = 4
    arc_max_components: int = 8
    arc_min_runs: int = 3
    arc_min_fill: float = 0.20

    # Some arc labels sit on top of a large saturated arc.  A second, stricter
    # pass isolates the brighter word glyphs; wide letter gaps are allowed there.
    arc_high_saturation: float = 0.35
    arc_high_group_gap: int = 15
    arc_high_min_components: int = 4
    arc_high_min_runs: int = 3
    arc_high_min_fill: float = 0.20

    min_floor_confidence: float = 0.58
    min_arc_confidence: float = 0.56
    min_timing_confidence: float = 0.52
    timing_ambiguity_margin: float = 0.08

    # Guard against pathological/uncertain frames (noise, menu, full-screen art).
    max_arc_colour_pixels: int = 90_000
    max_arc_components: int = 400
    max_floor_colour_pixels: int = 9_000
    max_timing_colour_pixels: int = 9_000

    # Optional calibration file provenance, useful in summaries.
    calibration_name: str = "arcaea-reference-1280x720"

    def scaled(self, width: int, height: int) -> "DetectorConfig":
        """Return a copy with pixel geometry scaled to the actual frame size."""

        if width <= 0 or height <= 0:
            raise ValueError("frame dimensions must be positive")
        sx = width / float(self.frame_width)
        sy = height / float(self.frame_height)

        def rect(value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            x, y, w, h = value
            return (
                int(round(x * sx)),
                int(round(y * sy)),
                max(1, int(round(w * sx))),
                max(1, int(round(h * sy))),
            )

        return DetectorConfig(
            frame_width=width,
            frame_height=height,
            lanes=tuple(int(round(value * sx)) for value in self.lanes),
            lane_half_width=max(1, int(round(self.lane_half_width * sx))),
            floor_bands=tuple(
                (max(0, int(round(a * sy))), max(0, int(round(b * sy))))
                for a, b in self.floor_bands
            ),
            floor_y=(int(round(self.floor_y[0] * sy)), int(round(self.floor_y[1] * sy))),
            floor_centre_tolerance=float(self.floor_centre_tolerance * sy),
            timing_roi=rect(self.timing_roi),
            arc_roi=rect(self.arc_roi),
            hud_exclusions=tuple(rect(value) for value in self.hud_exclusions),
            colours=self.colours,
            floor_width=(max(1, int(round(self.floor_width[0] * sx))), max(1, int(round(self.floor_width[1] * sx)))),
            floor_height=(max(1, int(round(self.floor_height[0] * sy))), max(1, int(round(self.floor_height[1] * sy)))),
            arc_width=(max(1, int(round(self.arc_width[0] * sx))), max(1, int(round(self.arc_width[1] * sx)))),
            arc_height=(max(1, int(round(self.arc_height[0] * sy))), max(1, int(round(self.arc_height[1] * sy)))),
            timing_width=(max(1, int(round(self.timing_width[0] * sx))), max(1, int(round(self.timing_width[1] * sx)))),
            timing_height=(max(1, int(round(self.timing_height[0] * sy))), max(1, int(round(self.timing_height[1] * sy)))),
            floor_group_gap=max(1, int(round(self.floor_group_gap * sx))),
            floor_max_components=self.floor_max_components,
            floor_min_fill=self.floor_min_fill,
            arc_group_gap=max(1, int(round(self.arc_group_gap * sx))),
            arc_min_components=self.arc_min_components,
            arc_max_components=self.arc_max_components,
            arc_min_runs=self.arc_min_runs,
            arc_min_fill=self.arc_min_fill,
            arc_high_saturation=self.arc_high_saturation,
            arc_high_group_gap=max(1, int(round(self.arc_high_group_gap * sx))),
            arc_high_min_components=self.arc_high_min_components,
            arc_high_min_runs=self.arc_high_min_runs,
            arc_high_min_fill=self.arc_high_min_fill,
            min_floor_confidence=self.min_floor_confidence,
            min_arc_confidence=self.min_arc_confidence,
            min_timing_confidence=self.min_timing_confidence,
            timing_ambiguity_margin=self.timing_ambiguity_margin,
            max_arc_colour_pixels=self.max_arc_colour_pixels,
            max_arc_components=self.max_arc_components,
            max_floor_colour_pixels=self.max_floor_colour_pixels,
            max_timing_colour_pixels=self.max_timing_colour_pixels,
            calibration_name=self.calibration_name,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "colours":
                data[item.name] = value.to_dict()
            elif isinstance(value, tuple):
                data[item.name] = list(value)
            else:
                data[item.name] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectorConfig":
        allowed = {item.name for item in fields(cls)}
        values = {key: value for key, value in data.items() if key in allowed}
        for key in ("lanes", "floor_y", "timing_roi", "arc_roi", "floor_width", "floor_height", "arc_width", "arc_height", "timing_width", "timing_height", "hud_exclusions", "floor_bands"):
            if key in values and values[key] is not None:
                if key in ("hud_exclusions", "floor_bands"):
                    values[key] = tuple(tuple(int(v) for v in rect) for rect in values[key])
                else:
                    values[key] = tuple(values[key])
        if "colours" in values:
            values["colours"] = ColourProfile.from_dict(values["colours"])
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> "DetectorConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


@dataclass
class TrackerConfig:
    """Temporal grouping and direction-attribution rules."""

    # A real overlay persists for several 60 Hz frames.  Requiring two sightings
    # removes one-frame colour/grade flickers without changing true events.
    confirm_frames: int = 2
    floor_hold_ms: float = 180.0
    arc_hold_ms: float = 220.0
    arc_match_px: float = 36.0
    direction_hold_ms: float = 300.0
    timing_confirm_frames: int = 2
    # The timing text can appear before the grade word (render/fade order), so
    # allow a wider pre-window while still rejecting a stale previous cue.
    direction_pre_ms: float = 120.0
    direction_post_ms: float = 260.0
    # Once a LOST word is visible, its pink glow must not be re-read as a fresh
    # PURE/FAR while the same word is still fading.
    lost_flip_guard_ms: float = 220.0
    max_frame_gap_ms: float = 250.0

    def to_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrackerConfig":
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in allowed})


@dataclass
class RewardConfig:
    """Reward magnitudes and the independently bounded timing bias."""

    grade_reward: dict[str, float] = field(
        default_factory=lambda: {"PURE": 1.0, "FAR": 0.35, "LOST": -0.75}
    )
    arc_reward_scale: float = 0.25
    pure_step_ms: float = 0.5
    far_step_ms: float = 1.0
    max_bias_ms: float = 60.0
    max_update_ms: float = 2.0
    attribution_window_ms: float = 900.0
    expected_latency_ms: float = 180.0
    min_direction_confidence: float = 0.65
    min_event_confidence: float = 0.70
    max_taps: int = 64
    max_log: int = 200
    blank_tap_penalty: float = -0.05
    early_arc_release_penalty: float = -0.20

    def __post_init__(self) -> None:
        for name in ("blank_tap_penalty", "early_arc_release_penalty"):
            penalty = getattr(self, name)
            if isinstance(penalty, bool) or not isfinite(penalty) or penalty > 0.0:
                raise ValueError(f"{name} must be finite and nonpositive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_reward": dict(self.grade_reward),
            "arc_reward_scale": self.arc_reward_scale,
            "pure_step_ms": self.pure_step_ms,
            "far_step_ms": self.far_step_ms,
            "max_bias_ms": self.max_bias_ms,
            "max_update_ms": self.max_update_ms,
            "attribution_window_ms": self.attribution_window_ms,
            "expected_latency_ms": self.expected_latency_ms,
            "min_direction_confidence": self.min_direction_confidence,
            "min_event_confidence": self.min_event_confidence,
            "max_taps": self.max_taps,
            "max_log": self.max_log,
            "blank_tap_penalty": self.blank_tap_penalty,
            "early_arc_release_penalty": self.early_arc_release_penalty,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardConfig":
        allowed = {item.name for item in fields(cls)}
        values = {key: value for key, value in data.items() if key in allowed}
        if "grade_reward" in values:
            values["grade_reward"] = {str(k): float(v) for k, v in values["grade_reward"].items()}
        return cls(**values)


def load_calibration(path: str | Path) -> DetectorConfig:
    """Load a detector calibration JSON file."""

    return DetectorConfig.from_json(path)
