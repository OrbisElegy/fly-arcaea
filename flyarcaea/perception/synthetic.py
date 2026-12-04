"""Synthetic RGB/music fixtures.

These fixtures are generated from primitives in this file.  They contain no
chart data, game art, or proprietary assets.  They exist to test causality and
basic detection/timing behaviour, not to prove generalisation to the real game.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi
from typing import Iterator

import numpy as np

from .calibration import Calibration, calibrate


@dataclass(frozen=True)
class VisionFixture:
    frames: tuple[np.ndarray, ...]
    pts_ns: tuple[int, ...]
    start_xy: tuple[float, float]
    velocity_xy: tuple[float, float]
    fps: float
    note_color: str
    arc_color: str

    def __len__(self) -> int:
        return len(self.frames)


def _disc_mask(height: int, width: int, cx: float, cy: float, radius: float) -> np.ndarray:
    y0 = max(0, int(np.floor(cy - radius)))
    y1 = min(height, int(np.ceil(cy + radius)) + 1)
    x0 = max(0, int(np.floor(cx - radius)))
    x1 = min(width, int(np.ceil(cx + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((height, width), dtype=bool)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    local = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= radius * radius
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = local
    return mask


def draw_disc(
    image: np.ndarray, center: tuple[float, float], radius: float, color: tuple[int, int, int]
) -> None:
    height, width = image.shape[:2]
    mask = _disc_mask(height, width, center[0] * width, center[1] * height, radius)
    image[mask] = np.asarray(color, dtype=np.float32)


def _draw_thick_polyline(
    image: np.ndarray,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    thickness: float,
) -> None:
    height, width = image.shape[:2]
    for start, end in zip(points, points[1:]):
        x0, y0 = start[0] * width, start[1] * height
        x1, y1 = end[0] * width, end[1] * height
        length = max(abs(x1 - x0), abs(y1 - y0), 1.0)
        steps = max(2, int(length / max(thickness * 0.35, 1.0)))
        for index in range(steps + 1):
            fraction = index / steps
            draw_disc(
                image,
                (start[0] + fraction * (end[0] - start[0]),
                 start[1] + fraction * (end[1] - start[1])),
                thickness / 2.0,
                color,
            )


def make_background(
    width: int = 640, height: int = 360, horizon: float = 0.55, seed: int = 0
) -> np.ndarray:
    """Dark generic rhythm-game-like background with a horizon and play line."""

    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    sky_top = np.asarray([6, 8, 20], dtype=np.float32)
    sky_bottom = np.asarray([22, 28, 52], dtype=np.float32)
    floor_top = np.asarray([16, 12, 28], dtype=np.float32)
    floor_bottom = np.asarray([33, 22, 41], dtype=np.float32)
    sky = sky_top + (sky_bottom - sky_top) * np.clip(ys / horizon, 0.0, 1.0)
    floor = floor_top + (floor_bottom - floor_top) * np.clip(
        (ys - horizon) / max(1.0 - horizon, 1e-3), 0.0, 1.0
    )
    image = np.where(ys[:, :, None] < horizon, sky[:, None, :], floor[:, None, :])
    image = np.repeat(image, width, axis=1)

    # Faint rule lines and horizon.  Their colours are intentionally far from
    # the default note palette so they cannot masquerade as notes.
    horizon_row = int(np.clip(horizon * height, 0, height - 1))
    image[max(0, horizon_row - 1):horizon_row + 1] = np.asarray([52, 62, 88], np.float32)
    for fraction in (0.18, 0.34, 0.5, 0.66, 0.82):
        column = int(fraction * width)
        image[:, max(0, column - 1):column + 1] += np.asarray([7, 9, 14], np.float32)
    # Judgement line.
    line_row = int(0.90 * height)
    image[line_row:line_row + 2, int(0.06 * width):int(0.94 * width)] = np.asarray(
        [74, 84, 112], np.float32
    )
    noise = rng.normal(0.0, 1.2, size=image.shape).astype(np.float32)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def make_vision_fixture(
    *,
    frames: int = 60,
    fps: float = 30.0,
    width: int = 640,
    height: int = 360,
    start_y: float = 0.18,
    end_y: float = 0.86,
    x: float = 0.50,
    include_arc: bool = True,
    seed: int = 7,
) -> VisionFixture:
    """A compact coloured note falls toward a calibrated judgement line."""

    if frames < 2:
        raise ValueError("frames must be >= 2")
    if fps <= 0:
        raise ValueError("fps must be positive")
    note_color = (242, 70, 130)
    arc_color = (170, 110, 245)
    radius = max(7.0, width * 0.026)
    output: list[np.ndarray] = []
    pts: list[int] = []
    origin_ns = 5_000_000_000 + seed * 10_000_000
    for index in range(frames):
        fraction = index / (frames - 1)
        y = start_y + (end_y - start_y) * fraction
        image = make_background(width, height, horizon=0.55, seed=seed + index)
        if include_arc:
            curve = [
                (0.58 + 0.27 * t, 0.32 + 0.34 * t + 0.06 * np.sin(pi * t))
                for t in np.linspace(0.0, 1.0, 20)
            ]
            _draw_thick_polyline(image, curve, arc_color, thickness=max(4.0, width * 0.008))
        draw_disc(image, (x, y), radius, note_color)
        output.append(image)
        pts.append(origin_ns + int(round(index * 1_000_000_000 / fps)))
    return VisionFixture(
        frames=tuple(output),
        pts_ns=tuple(pts),
        start_xy=(x, start_y),
        velocity_xy=(0.0, (end_y - start_y) * fps / (frames - 1)),
        fps=fps,
        note_color="pink",
        arc_color="violet",
    )


@dataclass(frozen=True)
class DenseFixture:
    frames: tuple[np.ndarray, ...]
    pts_ns: tuple[int, ...]
    note_count: int
    arc_count: int
    fps: float

    def __len__(self) -> int:
        return len(self.frames)


def make_dense_vision_fixture(
    *,
    frames: int = 120,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 11,
) -> DenseFixture:
    """Four falling notes (four colours) and two edge arcs for recall tests."""

    if frames < 2:
        raise ValueError("frames must be >= 2")
    note_specs = [
        (0.25, 0.10, 0.19, (242, 70, 130)),
        (0.43, 0.16, 0.15, (65, 175, 255)),
        (0.62, 0.08, 0.22, (90, 235, 140)),
        (0.79, 0.12, 0.17, (255, 185, 60)),
    ]
    output: list[np.ndarray] = []
    pts: list[int] = []
    origin_ns = 7_000_000_000
    for index in range(frames):
        image = make_background(width, height, horizon=0.55, seed=seed + index)
        # Edge arcs avoid crossing the falling-note columns.
        left = [(0.035 + 0.075 * t, 0.34 + 0.44 * t) for t in np.linspace(0, 1, 12)]
        right = [(0.89 + 0.065 * t, 0.52 - 0.26 * t) for t in np.linspace(0, 1, 12)]
        _draw_thick_polyline(
            image, left, (170, 110, 245), thickness=max(6.0, width * 0.008)
        )
        _draw_thick_polyline(
            image, right, (65, 175, 255), thickness=max(6.0, width * 0.008)
        )
        time = index / fps
        for x, y0, speed, color in note_specs:
            y = y0 + speed * time
            if y <= 1.02:
                draw_disc(
                    image,
                    (x, y),
                    max(7.0, width * 0.021),
                    color,
                )
        output.append(image)
        pts.append(origin_ns + int(round(index * 1_000_000_000 / fps)))
    return DenseFixture(
        frames=tuple(output),
        pts_ns=tuple(pts),
        note_count=len(note_specs),
        arc_count=2,
        fps=fps,
    )


def synthetic_calibration(
    image: np.ndarray | None = None,
    *,
    width: int = 640,
    height: int = 360,
) -> Calibration:
    """Calibration for the generated fixture background."""

    if image is None:
        image = make_background(width, height)
    return calibrate(
        image,
        pts_ns=5_000_000_000,
        config={
            "judgement_line": [[0.06, 0.90], [0.94, 0.90]],
            "detector": {
                "min_area_frac": 0.00004,
                "max_area_frac": 0.12,
                "min_detection_confidence": 0.13,
                "note_max_elongation": 2.4,
                "arc_min_elongation": 2.8,
                "arc_min_length_frac": 0.025,
                "max_track_distance_frac": 0.09,
                "min_target_confidence": 0.12,
            },
        },
    )


def _click(duration: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    samples = max(1, int(duration * sample_rate))
    time = np.arange(samples, dtype=np.float32) / sample_rate
    envelope = np.exp(-time * 55.0)
    tone = np.sin(2.0 * pi * 70.0 * time).astype(np.float32)
    noise = rng.normal(0.0, 0.35, size=samples).astype(np.float32)
    return (0.55 * tone + 0.22 * noise) * envelope


def _hat(duration: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    samples = max(1, int(duration * sample_rate))
    time = np.arange(samples, dtype=np.float32) / sample_rate
    noise = rng.normal(0.0, 0.2, size=samples).astype(np.float32)
    return noise * np.exp(-time * 120.0)


def make_click_track(
    *,
    duration: float = 8.0,
    bpm: float = 120.0,
    sample_rate: int = 48000,
    chords: bool = True,
    seed: int = 3,
    amplitude: float = 0.45,
) -> np.ndarray:
    """Stereo click/chord fixture with known BPM and A-major chroma."""

    if duration <= 0 or bpm <= 0:
        raise ValueError("duration and bpm must be positive")
    if not 8000 <= sample_rate <= 384000:
        raise ValueError("sample_rate out of supported range")
    rng = np.random.default_rng(seed)
    samples = int(round(duration * sample_rate))
    mono = np.zeros(samples, dtype=np.float32)
    beat_period = 60.0 / bpm
    beat_count = int(np.floor(duration / beat_period)) + 1
    for beat in range(beat_count):
        start = int(round(beat * beat_period * sample_rate))
        if start >= samples:
            break
        kick = _click(0.14, sample_rate, rng)
        end = min(samples, start + kick.size)
        mono[start:end] += kick[:end - start] * amplitude
        if beat % 2 == 1:
            hat = _hat(0.05, sample_rate, rng)
            hat_start = start
            hat_end = min(samples, hat_start + hat.size)
            mono[hat_start:hat_end] += hat[:hat_end - hat_start] * amplitude * 0.75
    if chords:
        time = np.arange(samples, dtype=np.float32) / sample_rate
        # A major triad: A3, C#4, E4.
        for frequency in (220.0, 277.1826, 329.6276):
            mono += 0.045 * amplitude * np.sin(
                2.0 * pi * frequency * time
            ).astype(np.float32)
    stereo = np.stack((mono, mono * 0.92 + np.roll(mono, 1) * 0.08), axis=1)
    return np.clip(stereo, -1.0, 1.0).astype(np.float32)


def make_silence(
    *, duration: float = 2.0, sample_rate: int = 48000, channels: int = 2
) -> np.ndarray:
    if duration < 0 or channels < 1:
        raise ValueError("duration and channels must be non-negative/positive")
    return np.zeros((int(round(duration * sample_rate)), channels), dtype=np.float32)


def iter_vision_fixture(
    fixture: VisionFixture,
) -> Iterator[tuple[np.ndarray, int]]:
    return iter(zip(fixture.frames, fixture.pts_ns))
