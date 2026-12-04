"""Deterministic synthetic Arcaea-like screen/audio for offline verification.

These are *sensor* fixtures, not chart playback: the live loop consumes frames
and PCM blocks exactly as it would from scrcpy.  No AFF file is read.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


_BG = np.array([12, 15, 28], dtype=np.uint8)
_FLOOR = np.array([24, 27, 43], dtype=np.uint8)
_LINE = np.array([220, 220, 230], dtype=np.uint8)
_PINK = np.array([242, 70, 130], dtype=np.uint8)
_BLUE = np.array([65, 175, 255], dtype=np.uint8)
_GREEN = np.array([90, 235, 140], dtype=np.uint8)
_VIOLET = np.array([170, 110, 245], dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class SyntheticNote:
    t_s: float
    lane: float  # 0..1
    color: tuple[int, int, int] = tuple(_PINK)
    travel_s: float = 1.2
    size_px: int = 54


@dataclass(frozen=True, slots=True)
class SyntheticArc:
    start_s: float
    end_s: float
    x0: float
    y0: float
    x1: float
    y1: float
    color: tuple[int, int, int] = tuple(_BLUE)
    width_px: int = 10


@dataclass(slots=True)
class SyntheticScene:
    width: int = 1280
    height: int = 720
    fps: float = 60.0
    bpm: float = 120.0
    duration_s: float = 8.0
    sample_rate: int = 48_000
    notes: tuple[SyntheticNote, ...] = field(default_factory=tuple)
    arcs: tuple[SyntheticArc, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.width < 64 or self.height < 64:
            raise ValueError("synthetic frame must be at least 64x64")
        if self.fps <= 0 or self.duration_s <= 0:
            raise ValueError("synthetic fps and duration must be positive")
        if not self.notes and not self.arcs:
            beat = 60.0 / self.bpm
            self.notes = tuple(
                SyntheticNote(
                    t_s=beat * index,
                    lane=lane,
                    color=color,
                )
                for index, (lane, color) in enumerate(
                    [
                        (0.22, tuple(_PINK)),
                        (0.50, tuple(_BLUE)),
                        (0.78, tuple(_PINK)),
                        (0.36, tuple(_GREEN)),
                        (0.64, tuple(_VIOLET)),
                    ],
                    start=2,
                )
            )
            self.arcs = (
                SyntheticArc(2.2, 3.8, 0.18, 0.50, 0.82, 0.92, tuple(_BLUE)),
                SyntheticArc(4.0, 5.6, 0.80, 0.55, 0.24, 0.92, tuple(_PINK)),
            )

    @property
    def frame_period_s(self) -> float:
        return 1.0 / self.fps

    def render(self, t_s: float) -> np.ndarray:
        width, height = self.width, self.height
        image = np.empty((height, width, 3), dtype=np.uint8)
        # A soft vertical background and a visibly different floor region.
        ramp = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
        image[:] = (_BG[None, None, :] * (1.0 - 0.35 * ramp) + _FLOOR[None, None, :] * 0.35 * ramp).astype(np.uint8)
        floor_y = int(0.55 * height)
        image[floor_y:] = np.maximum(image[floor_y:], _FLOOR[None, None, :] // 2)
        line_y = int(0.90 * height)
        _hline(image, line_y, int(0.03 * width), int(0.97 * width), _LINE, 3)
        for arc in self.arcs:
            _draw_arc(image, arc, t_s)
        for note in self.notes:
            _draw_note(image, note, t_s)
        return image

    def audio(self, start_s: float, frames: int) -> np.ndarray:
        """Mono float32 clicks on the beat, with a little musical noise."""

        start_sample = int(round(start_s * self.sample_rate))
        t = (start_sample + np.arange(frames, dtype=np.float64)) / self.sample_rate
        out = np.zeros(frames, dtype=np.float32)
        beat = 60.0 / self.bpm
        # Continuous quiet pad so silence/energy measurement is meaningful.
        out += (0.012 * np.sin(2 * math.pi * 110.0 * t)).astype(np.float32)
        flat = [float(note.t_s) for note in self.notes]
        for arc in self.arcs:
            flat.extend((float(arc.start_s), float(arc.end_s)))
        for event in flat:
            delta = t - event
            active = (delta >= 0) & (delta < 0.16)
            if not active.any():
                continue
            env = np.exp(-delta[active] * 34.0)
            click = (
                0.55 * np.sin(2 * math.pi * 880.0 * t[active])
                + 0.25 * np.sin(2 * math.pi * 1760.0 * t[active])
            )
            out[active] += (env * click).astype(np.float32)
        # A deterministic tiny noise floor, no RNG state shared with tests.
        out += (0.001 * np.sin(2 * math.pi * 37.0 * t)).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def audio_blocks(self, duration_s: float, block_frames: int = 1024) -> list[np.ndarray]:
        blocks = []
        for start in np.arange(0.0, duration_s, block_frames / self.sample_rate):
            blocks.append(self.audio(float(start), block_frames))
        return blocks


def _draw_note(image: np.ndarray, note: SyntheticNote, t_s: float) -> None:
    visible = note.t_s - note.travel_s <= t_s <= note.t_s + 0.10
    if not visible:
        return
    height, width = image.shape[:2]
    progress = np.clip((t_s - (note.t_s - note.travel_s)) / note.travel_s, 0.0, 1.0)
    x = (0.08 + note.lane * 0.84) * width
    y = (0.10 + progress * 0.80) * height
    half = note.size_px // 2
    x0, x1 = int(max(0, x - half)), int(min(width, x + half))
    y0, y1 = int(max(0, y - half)), int(min(height, y + half))
    if x1 <= x0 or y1 <= y0:
        return
    image[y0:y1, x0:x1] = note.color
    # A darker inner diamond makes the visual less flat but keeps the palette
    # segmentation connected.
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    radius = max(3, min(x1 - x0, y1 - y0) // 4)
    image[cy - radius : cy + radius, cx - radius : cx + radius] = (
        np.array(note.color, dtype=np.uint16) * 3 // 4
    ).astype(np.uint8)


def _draw_arc(image: np.ndarray, arc: SyntheticArc, t_s: float) -> None:
    if t_s < arc.start_s - 0.5 or t_s > arc.end_s + 0.4:
        return
    progress = float(np.clip((t_s - arc.start_s) / max(arc.end_s - arc.start_s, 1e-6), 0.0, 1.0))
    height, width = image.shape[:2]
    # Draw the traversed path plus a short lead so the component is elongated.
    samples = np.linspace(0.0, min(1.0, progress + 0.35), 16)
    points = []
    for value in samples:
        x = (arc.x0 + (arc.x1 - arc.x0) * value) * width
        y = (arc.y0 + (arc.y1 - arc.y0) * value) * height
        points.append((int(x), int(y)))
    for first, second in zip(points, points[1:]):
        _line(image, first, second, arc.color, arc.width_px)
    if points:
        x, y = points[-1]
        radius = max(4, arc.width_px)
        _disc(image, x, y, radius, arc.color)


def _hline(image: np.ndarray, y: int, x0: int, x1: int, color: np.ndarray, thickness: int) -> None:
    height, width = image.shape[:2]
    y0, y1 = max(0, y - thickness // 2), min(height, y + thickness // 2 + 1)
    image[y0:y1, max(0, x0) : min(width, x1)] = color


def _line(image: np.ndarray, first: tuple[int, int], second: tuple[int, int], color: Any, width: int) -> None:
    x0, y0 = first
    x1, y1 = second
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for step in range(steps + 1):
        value = step / steps
        x = int(round(x0 + (x1 - x0) * value))
        y = int(round(y0 + (y1 - y0) * value))
        _disc(image, x, y, max(1, width // 2), color)


def _disc(image: np.ndarray, x: int, y: int, radius: int, color: Any) -> None:
    height, width = image.shape[:2]
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    image[y0:y1, x0:x1] = color


def verify_vision(
    calibration: str | Path | None = None,
    *,
    frames: int = 40,
    scene: SyntheticScene | None = None,
) -> dict[str, Any]:
    """Run the real VisionPerceiver over synthetic frames and report health."""

    from .sensors import load_vision_perceiver

    scene = scene or SyntheticScene()
    perceiver = load_vision_perceiver(calibration)
    results = []
    max_notes = max_arcs = max_targets = 0
    for index in range(frames):
        t_s = 1.6 + index / scene.fps
        image = scene.render(t_s)
        pts_ns = int(round(t_s * 1e9))
        result = perceiver.process(image, pts_ns)
        max_notes = max(max_notes, len(result.notes))
        max_arcs = max(max_arcs, len(result.arcs))
        max_targets = max(max_targets, len(result.targets))
        results.append(
            {
                "index": index,
                "pts_ns": pts_ns,
                "notes": len(result.notes),
                "arcs": len(result.arcs),
                "targets": len(result.targets),
                "detections": result.detections,
            }
        )
    return {
        "ok": max_notes > 0 or max_arcs > 0,
        "frames": frames,
        "max_notes": max_notes,
        "max_arcs": max_arcs,
        "max_targets": max_targets,
        "last": results[-1] if results else None,
        "results": results,
    }


def verify_fusion() -> dict[str, Any]:
    """Prove an audible beat phase can change the scheduled touch time.

    This is a deterministic end-to-end timing check, not merely a perception
    smoke test: a confident 120 BPM grid with a beat 20 ms after the vision ETA
    must move the fused target toward that beat, while a far-offbeat target and
    stale audio must remain vision-only.
    """

    from types import SimpleNamespace

    from .fusion import AudioFusion

    checks: dict[str, Any] = {}
    fusion = AudioFusion()
    base = 10_000_000_000
    result = SimpleNamespace(
        pts_ns=base,
        t_s=0.0,
        next_beat_pts_ns=base + 200_000_000,
        bpm=120.0,
        beat_confidence=0.90,
        confident=True,
        onset_strength=0.0,
        new_onsets_s=(),
        rms_dbfs=-18.0,
        clock_reset=False,
    )
    fusion.observe(result, base, base)
    near = fusion.refine(
        frame_pts_ns=base + 100_000_000,
        eta_s=0.080,
        confidence=0.8,
        kind="note",
        now_host_ns=base + 100_000_000,
    )
    checks["near_used"] = bool(near.used)
    checks["near_source"] = near.source
    checks["near_delta_ms"] = round(near.delta_ms, 3)
    checks["near_vision_ms"] = round((near.vision_media_ns - base) / 1e6, 3)
    checks["near_fused_ms"] = round((near.fused_media_ns - base) / 1e6, 3)
    checks["near_ablated_unchanged"] = near.ablated_media_ns == near.vision_media_ns

    offbeat = fusion.refine(
        frame_pts_ns=base + 300_000_000,
        eta_s=0.0,
        confidence=0.8,
        kind="note",
        now_host_ns=base + 300_000_000,
    )
    checks["offbeat_used"] = bool(offbeat.used)
    checks["offbeat_reason"] = offbeat.reason

    stale = fusion.refine(
        frame_pts_ns=base + 350_000_000,
        eta_s=0.0,
        confidence=0.8,
        kind="note",
        now_host_ns=base + 900_000_000,
    )
    checks["stale_used"] = bool(stale.used)
    checks["stale_reason"] = stale.reason
    checks["stale_age_ms"] = round(stale.audio_age_ms or 0.0, 3)

    reset_result = SimpleNamespace(
        pts_ns=base + 1_200_000_000,
        t_s=0.0,
        next_beat_pts_ns=base + 1_700_000_000,
        bpm=120.0,
        beat_confidence=0.90,
        confident=True,
        onset_strength=0.0,
        new_onsets_s=(),
        rms_dbfs=-18.0,
        clock_reset=True,
    )
    fusion.observe(reset_result, base + 1_200_000_000, base + 1_200_000_000)
    checks["clock_resets"] = fusion.latest_status()["clock_resets"]
    checks["reset_onsets"] = fusion.latest_status()["onsets"]

    ok = (
        checks["near_used"]
        and checks["near_source"] == "beat"
        and checks["near_fused_ms"] > checks["near_vision_ms"]
        and checks["near_ablated_unchanged"]
        and not checks["offbeat_used"]
        and not checks["stale_used"]
        and checks["clock_resets"] == 1
    )
    return {"ok": ok, "checks": checks}


def verify_audio(*, seconds: float = 2.0) -> dict[str, Any]:
    """Run the real AudioPerceiver over synthetic blocks when it is available.

    Uses the perception package's click/chord fixture rather than this module's
    simplified scene audio, so the check exercises audible transients that the
    causal onset detector is designed to find.
    """

    from .sensors import AudioBlock, load_audio_perceiver, process_audio_block

    perceiver = load_audio_perceiver()
    if perceiver is None:
        return {"available": False, "ok": False, "reason": "AudioPerceiver is not present yet"}
    from flyarcaea.perception.synthetic import make_click_track

    sample_rate = 48_000
    block_frames = 1024
    audio = make_click_track(duration=max(seconds, 2.5), bpm=120.0, sample_rate=sample_rate)
    results = []
    onsets = 0.0
    max_strength = 0.0
    bpm = None
    origin_ns = 3_000_000_000
    for index in range(min(int(seconds * sample_rate) // block_frames, audio.shape[0] // block_frames)):
        start = index * block_frames
        pcm = audio[start:start + block_frames]
        pts_ns = origin_ns + int(round(start / sample_rate * 1e9))
        block = AudioBlock(
            sequence=index,
            pcm=pcm.mean(axis=1).astype(np.float32),
            raw=np.clip(pcm * 32767, -32768, 32767).astype(np.int16),
            pts_ns=pts_ns,
            recv_ns=pts_ns + 2_000_000,
            host_ns=None,
            sample_rate=sample_rate,
            channels=2,
        )
        result = process_audio_block(perceiver, block)
        onsets += len(getattr(result, "new_onsets_s", ()))
        max_strength = max(max_strength, float(getattr(result, "onset_strength", 0.0)))
        bpm = getattr(result, "bpm", bpm)
        results.append(
            {
                "sequence": index,
                "onsets": len(getattr(result, "new_onsets_s", ())),
                "bpm": getattr(result, "bpm", None),
                "confident": getattr(result, "confident", None),
                "rms_dbfs": getattr(result, "rms_dbfs", None),
            }
        )
    return {
        "available": True,
        "ok": onsets > 0,
        "blocks": len(results),
        "onsets": int(onsets),
        "max_onset_strength": max_strength,
        "bpm": bpm,
        "last": results[-1] if results else None,
    }
