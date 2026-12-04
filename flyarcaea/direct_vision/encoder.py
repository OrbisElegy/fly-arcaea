"""Map fixed screen positions to simple brightness-change inputs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from math import ceil
from numbers import Real
from operator import index
from pathlib import Path

import numpy as np


_SECOND_NS = 1_000_000_000
_MAX_RELATIVE_NS = int(np.iinfo(np.int64).max)


def _normalized(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be a number in [0, 1]")
    return float(value)


def _rate_interval_ns(rate_hz: float | None, label: str) -> int:
    if rate_hz is None:
        return 0
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, Real) or not 0 < rate_hz <= _SECOND_NS:
        raise ValueError(f"{label} must be positive, at most 1 GHz, or None")
    interval = _SECOND_NS / float(rate_hz)
    if interval >= _MAX_RELATIVE_NS:
        raise ValueError(f"{label} interval exceeds the supported timestamp range")
    return ceil(interval)


@dataclass(frozen=True, slots=True)
class RetinalInput:
    """One engineered screen coordinate and polarity mapped to a graph neuron."""

    root_id: int
    x: float
    y: float
    polarity: str

    def __post_init__(self) -> None:
        if isinstance(self.root_id, bool):
            raise ValueError("root_id must be a positive integer")
        root_id = index(self.root_id)
        if root_id <= 0:
            raise ValueError("root_id must be a positive integer")
        if self.polarity not in ("on", "off"):
            raise ValueError("polarity must be 'on' or 'off'")
        object.__setattr__(self, "root_id", root_id)
        object.__setattr__(self, "x", _normalized(self.x, "x"))
        object.__setattr__(self, "y", _normalized(self.y, "y"))


def _validate_inputs(inputs: Iterable[RetinalInput]) -> tuple[RetinalInput, ...]:
    values = tuple(inputs)
    if not values or not all(isinstance(item, RetinalInput) for item in values):
        raise ValueError("inputs must contain at least one RetinalInput")
    if len({item.root_id for item in values}) != len(values):
        raise ValueError("each input root_id must be unique")
    return values


def load_retinal_inputs(path: str | Path) -> tuple[RetinalInput, ...]:
    """Load [{root_id, x, y, polarity}, ...], optionally under an inputs key."""

    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("inputs")
    if not isinstance(data, list):
        raise ValueError("retinal mapping must contain an inputs array")
    inputs = []
    for position, record in enumerate(data):
        try:
            root_id = record["root_id"]
            if isinstance(root_id, str) and root_id.isascii() and root_id.isdecimal():
                root_id = int(root_id)
            inputs.append(RetinalInput(root_id, record["x"], record["y"], record["polarity"]))
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"invalid retinal mapping entry {position}: {error}") from error
    return _validate_inputs(inputs)


@dataclass(frozen=True, slots=True)
class RetinalEncoderConfig:
    """Brightness deadband, optional sampling cadence, and per-neuron rate cap."""

    threshold: float = 0.05
    sample_hz: float | None = None
    max_rate_hz: float | None = 60.0
    receptive_radius: float = 0.0
    center_surround_weight: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "threshold", _normalized(self.threshold, "threshold"))
        object.__setattr__(self, "receptive_radius", _normalized(self.receptive_radius, "receptive_radius"))
        if self.receptive_radius > 0.5:
            raise ValueError("receptive_radius must be at most half the aperture")
        weight = _normalized(self.center_surround_weight, "center_surround_weight")
        if weight and not self.receptive_radius:
            raise ValueError("center_surround_weight requires a nonzero receptive_radius")
        object.__setattr__(self, "center_surround_weight", weight)
        _rate_interval_ns(self.sample_hz, "sample_hz")
        _rate_interval_ns(self.max_rate_hz, "max_rate_hz")


@dataclass(frozen=True, slots=True)
class RetinalStimulus:
    root_id: int
    strength: float


@dataclass(frozen=True, slots=True)
class StimulationBatch:
    pts_ns: int
    time_ms: float
    stimuli: tuple[RetinalStimulus, ...]


class RetinalEncoder:
    """Bilinear screen-luma sampling and causal ON/OFF contrast responses.

    Positions refer to the frame or the explicit pixel crop (left, top, width,
    height). The first sampled frame is the reference. A response is emitted
    at the current frame PTS when the signed change exceeds the threshold.
    Rate limits act independently per root. Skipped samples preserve the
    previous reference. Strength equals the normalized contrast magnitude.
    """

    def __init__(
        self,
        inputs: Iterable[RetinalInput],
        config: RetinalEncoderConfig | None = None,
        *,
        crop: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.inputs = _validate_inputs(inputs)
        self.config = config if config is not None else RetinalEncoderConfig()
        self._sample_interval_ns = _rate_interval_ns(self.config.sample_hz, "sample_hz")
        self._spike_interval_ns = _rate_interval_ns(self.config.max_rate_hz, "max_rate_hz")
        self._crop = None
        if crop is not None:
            if any(isinstance(value, bool) for value in crop):
                raise ValueError("crop must have integer pixel bounds")
            left, top, width, height = (index(value) for value in crop)
            if left < 0 or top < 0 or width <= 0 or height <= 0:
                raise ValueError("crop must have a nonnegative origin and positive size")
            self._crop = (left, top, width, height)
        radius = self.config.receptive_radius
        offsets = np.array([-radius, 0.0, radius]) if radius else np.zeros(1)
        dx, dy = np.meshgrid(offsets, offsets)
        x = np.array([item.x for item in self.inputs])[:, None]
        y = np.array([item.y for item in self.inputs])[:, None]
        self._x = np.clip(x + dx.ravel(), 0.0, 1.0)
        self._y = np.clip(y + dy.ravel(), 0.0, 1.0)
        self._polarity = np.asarray(
            [1 if item.polarity == "on" else -1 for item in self.inputs], dtype=np.int8
        )
        self._sample_shape: tuple[int, int] | None = None
        self.reset()

    def reset(self) -> None:
        """Clear the temporal reference and per-neuron rate limits."""

        self._origin_pts_ns: int | None = None
        self._last_pts_ns: int | None = None
        self._last_sample_ns: int | None = None
        self._previous: np.ndarray | None = None
        self._next_pulse_ns = np.zeros(len(self.inputs), dtype=np.int64)

    def _prepare(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError("RGB frame must have a nonempty H×W×3 shape")
        if self._crop is not None:
            left, top, width, height = self._crop
            if left + width > image.shape[1] or top + height > image.shape[0]:
                raise ValueError("crop lies outside the RGB frame")
            image = image[top:top + height, left:left + width]
        if image.dtype == np.uint8:
            return image, 1.0 / 255.0
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError("RGB frame must use uint8 or floating point")
        if not (0.0 <= float(image.min()) <= float(image.max()) <= 1.0):
            raise ValueError("floating-point RGB values must be finite and within [0, 1]")
        return image, 1.0

    def _sample_luma(self, image: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
        height, width = image.shape[:2]
        if self._sample_shape != (height, width):
            x = self._x * (width - 1)
            y = self._y * (height - 1)
            left = x.astype(np.intp)
            top = y.astype(np.intp)
            right = np.minimum(left + 1, width - 1)
            bottom = np.minimum(top + 1, height - 1)
            dx = (x - left).astype(np.float32)
            dy = (y - top).astype(np.float32)
            self._columns = np.stack((left, right, left, right), axis=-1)
            self._rows = np.stack((top, top, bottom, bottom), axis=-1)
            self._weights = np.stack((
                (1.0 - dx) * (1.0 - dy),
                dx * (1.0 - dy),
                (1.0 - dx) * dy,
                dx * dy,
            ), axis=-1)
            self._sample_shape = (height, width)

        pixels = image[self._rows, self._columns].astype(np.float32, copy=False)
        luma = 0.2126 * pixels[..., 0] + 0.7152 * pixels[..., 1] + 0.0722 * pixels[..., 2]
        samples = np.sum(luma * self._weights, axis=-1, dtype=np.float32) * scale
        average = samples.mean(axis=-1)
        return average, samples[:, samples.shape[1] // 2] - average

    def encode(self, rgb: np.ndarray, pts_ns: int) -> StimulationBatch:
        """Consume one frame and return its zero or more neural stimuli."""

        if isinstance(pts_ns, bool):
            raise TypeError("frame PTS must be an integer number of nanoseconds")
        pts = index(pts_ns)
        if self._last_pts_ns is not None and pts <= self._last_pts_ns:
            raise ValueError("frame PTS must strictly increase")
        origin = pts if self._origin_pts_ns is None else self._origin_pts_ns
        relative_ns = pts - origin
        if relative_ns > _MAX_RELATIVE_NS - self._spike_interval_ns:
            raise ValueError("frame PTS is outside the supported range")
        image, scale = self._prepare(rgb)
        stimuli: tuple[RetinalStimulus, ...] = ()
        if self._last_sample_ns is None or relative_ns - self._last_sample_ns >= self._sample_interval_ns:
            luma, local_contrast = self._sample_luma(image, scale)
            if self._previous is not None:
                contrast = (luma - self._previous + self.config.center_surround_weight * local_contrast) * self._polarity
                ready = self._next_pulse_ns <= relative_ns
                fired = np.flatnonzero(ready & (contrast > self.config.threshold))
                self._next_pulse_ns[fired] = relative_ns + self._spike_interval_ns
                stimuli = tuple(
                    RetinalStimulus(self.inputs[i].root_id, min(1.0, float(contrast[i])))
                    for i in fired
                )
            self._previous = luma
            self._last_sample_ns = relative_ns
        self._origin_pts_ns = origin
        self._last_pts_ns = pts
        return StimulationBatch(pts, relative_ns / 1_000_000.0, stimuli)
