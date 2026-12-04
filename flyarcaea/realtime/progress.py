"""Causal detection of the song progress bar below the Arcaea score."""

from __future__ import annotations

from typing import Any

import numpy as np


def song_progress_position(rgb: Any, *, paused: bool = False) -> float | None:
    """Return the bright fill length in reference 1280px screen coordinates."""

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3 or image.shape[0] < 180:
        return None
    height, width = image.shape[:2]
    if not 1.72 <= width / height <= 1.84:
        return None
    left = round(width * 900 / 1280)
    y0, y1 = round(height * 108 / 720), round(height * 112 / 720)
    if y0 >= y1:
        return None
    margin = max(1, round(height * 4 / 720))
    green = image[y0 - margin:y1 + margin, left:, 1]
    core = green[margin:margin + y1 - y0]
    bright = core.mean(axis=0) >= (95 if paused else 195)
    if bright.size < 4 or not bright[0]:
        return None
    # Restore a single compressed pixel in a filled run. The dark remainder
    # still ends the prefix, so highlights elsewhere on the HUD cannot move it.
    bright[1:-1] |= bright[:-2] & bright[2:]
    dark = np.flatnonzero(~bright)
    end = int(dark[0]) if dark.size else bright.size
    if end < 2:
        return None
    above = green[:margin, :end]
    below = green[-margin:, :end]
    if core[:, :end].mean() - max(above.mean(), below.mean()) < (12 if paused else 25):
        return None
    return end * 1280.0 / width


class SongProgress:
    """Track genuine forward steps without renewing them on identical frames."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._position: float | None = None
        self._position_pts_ns = 0
        self._last_pts_ns = 0
        self._steps = 0
        self._last_advance_ns: int | None = None

    def observe(self, rgb: Any, pts_ns: int, recv_ns: int) -> int | None:
        """Return the receive time of the last confirmed forward observation."""

        if pts_ns <= self._last_pts_ns:
            return self._last_advance_ns
        self._last_pts_ns = pts_ns
        position = song_progress_position(rgb)
        if position is None:
            self.reset()
            return None
        if self._position is None:
            self._position = position
            self._position_pts_ns = pts_ns
            return None
        delta = position - self._position
        elapsed = (pts_ns - self._position_pts_ns) / 1e9
        if delta < -2 or delta > max(4.0, 10.0 * elapsed):
            self.reset()
            self._last_pts_ns = self._position_pts_ns = pts_ns
            self._position = position
            return None
        if delta >= 0.9:
            self._position = position
            self._position_pts_ns = pts_ns
            # A jump after a long stall is the first observation of a new
            # sequence. A single changed frame cannot establish progression.
            self._steps = self._steps + 1 if elapsed <= 1.4 else 1
            self._last_advance_ns = recv_ns if self._steps >= 2 else None
        return self._last_advance_ns
