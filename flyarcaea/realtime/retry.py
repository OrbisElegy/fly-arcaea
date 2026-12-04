"""One-shot handoff across a user-operated Retry while already attached."""

from __future__ import annotations

from typing import Any

from .progress import song_progress_position


class RetryHandoff:
    def __init__(self) -> None:
        self.paused_position: float | None = None
        self.previous_scene_pts_ns: int | None = None
        self.consumed = False

    def note_pause(self, rgb: Any, pts_ns: int) -> bool:
        if self.consumed:
            return False
        position = song_progress_position(rgb, paused=True)
        if position is None or position < 10.0:
            return False
        first = self.previous_scene_pts_ns is None
        self.paused_position = position
        self.previous_scene_pts_ns = pts_ns
        return first

    def note_results(self, pts_ns: int) -> bool:
        if self.consumed:
            return False
        first = self.previous_scene_pts_ns is None
        self.paused_position = None
        self.previous_scene_pts_ns = pts_ns
        return first

    def take_if_restarted(self, rgb: Any, pts_ns: int) -> bool:
        if (
            self.consumed or self.previous_scene_pts_ns is None or pts_ns <= self.previous_scene_pts_ns
        ):
            return False
        position = song_progress_position(rgb)
        if position is None or position > 12.0:
            return False
        if self.paused_position is not None and self.paused_position - position < 8.0:
            return False
        self.consumed = True
        return True
