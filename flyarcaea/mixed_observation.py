"""Bounded, symbolic playfield observations for full-chart neural training."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from .controller import _release_time


FRAME_MS = 5
PREVIEW_MS = 40
POSITION_GRID = 32
TAIL_MS = 15
FLOOR, SKY = 1, 2


@dataclass(frozen=True)
class MixedObservation:
    times_ms: np.ndarray
    phase_codes: np.ndarray
    positions: np.ndarray
    surfaces: np.ndarray
    tracks: np.ndarray
    active_label: np.ndarray
    position_label: np.ndarray
    unmatched_capacity: int
    late_allocations: int


def observe_chart(notes, *, slots=8, end_ms=None):
    """Convert AFF notes into a bounded symbolic view and separate supervision.

    A track first becomes visible up to PREVIEW_MS ahead of its onset. The
    oldest waiting track reserves the first free slot. Codes give broad time
    bands with boundaries straddling both onset and release. Positions are
    spatially quantized at the current frame. Labels are at the *next* frame's
    decision time, after the current observation has passed through FlyWire.
    """
    if not 1 <= slots <= 8:
        raise ValueError("choose between one and eight slots")
    notes = sorted(notes, key=lambda n: n.start_ms)
    duration = max((_release_time(note) for note in notes), default=0) + 250
    last_ms = duration if end_ms is None else end_ms
    if last_ms < 0:
        raise ValueError("chart time cannot end below zero")
    times = np.arange(0, last_ms + 1, FRAME_MS, dtype=np.int64)
    shape = (len(times), slots)
    codes = np.zeros(shape, dtype=np.uint8)
    surfaces = np.zeros(shape, dtype=np.uint8)
    positions = np.zeros((*shape, 2), dtype=np.float32)
    labels = np.zeros(shape, dtype=bool)
    label_positions = np.zeros_like(positions)
    tracks = np.zeros(shape, dtype=np.int32)
    free = [0] * slots
    missing = late = 0
    for index, note in enumerate(notes, 1):
        appear = max(0, ceil((note.start_ms - PREVIEW_MS) / FRAME_MS))
        if appear >= len(times):
            break
        release = _release_time(note)
        slot = min(range(slots), key=free.__getitem__)
        begin = max(appear, free[slot])
        finish = ceil((release + TAIL_MS) / FRAME_MS)
        if begin * FRAME_MS >= release:
            missing += 1
            continue
        if begin * FRAME_MS > note.start_ms:
            late += 1
        if begin >= len(times):
            continue
        stop = min(len(times), finish)
        free[slot] = finish
        observed = times[begin:stop]
        decision = observed + FRAME_MS
        ahead = note.start_ms - observed
        remaining = release - observed
        # Boundaries are -12/+8 ms around onset and -10/+10 around release.
        states = np.select(
            [ahead > 25, ahead > 12, ahead > -8, remaining > 30, remaining > 10, remaining > -10],
            [1, 2, 3, 4, 5, 6], default=7,
        )
        current_xy = np.array([note.position(t) for t in observed], dtype=np.float32)
        codes[begin:stop, slot] = states
        surfaces[begin:stop, slot] = FLOOR if note.surface == "floor" else SKY
        positions[begin:stop, slot] = np.round(current_xy * POSITION_GRID) / POSITION_GRID
        tracks[begin:stop, slot] = index
        labels[begin:stop, slot] = (decision >= note.start_ms) & (decision < release)
        label_positions[begin:stop, slot] = [note.position(t) for t in decision]
    return MixedObservation(times, codes, positions, surfaces, tracks, labels,
                            label_positions, missing, late)
