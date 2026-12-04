"""Observe the selected Android display and send verified menu taps."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from flyarcaea.realtime.network_guard import assert_guest_offline


class Device:
    def __init__(self, adb: Path, serial: str):
        self.adb = str(adb)
        self.serial = serial

    def _run(self, *args: str) -> bytes:
        completed = subprocess.run(
            [self.adb, "-s", self.serial, *args], capture_output=True, timeout=12,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr.decode("utf-8", "replace").strip() or "ADB failed")
        return completed.stdout

    def foreground(self) -> str | None:
        data = self._run("shell", "dumpsys", "activity", "activities").decode("utf-8", "replace")
        match = re.search(r"(?:topResumedActivity|mResumedActivity)[^\n]*?\bu\d+\s+([\w.]+)/", data)
        return match.group(1) if match else None

    def screenshot(self) -> np.ndarray:
        raw = self._run("exec-out", "screencap", "-p")
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Android returned an unreadable screenshot")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def tap_menu(self, point: tuple[int, int] | list[int], reference: np.ndarray) -> None:
        x, y = map(int, point)
        if not (0 <= x < reference.shape[1] and 0 <= y < reference.shape[0]):
            raise ValueError(f"Menu tap outside capture: {(x, y)}")
        assert_guest_offline(self.adb, self.serial)
        if self.foreground() != "moe.low.arc":
            raise RuntimeError("Arcaea is not the foreground activity")
        current = self.screenshot()
        region = np.s_[max(0, y-13):y+14, max(0, x-20):x+21]
        if current.shape != reference.shape or cv2.matchTemplate(
            current[region], reference[region], cv2.TM_CCOEFF_NORMED
        ).item() < 0.8:
            raise RuntimeError("Menu control changed before tap")
        self._run("shell", "input", "tap", str(x), str(y))

    def scroll_song_list(self):
        from .selection import inspect_selection
        assert_guest_offline(self.adb, self.serial)
        if self.foreground() != "moe.low.arc":
            raise RuntimeError("Arcaea is not the foreground activity")
        image = self.screenshot()
        menu = inspect_selection(image, read_chart=False)
        if menu is None:
            raise RuntimeError("Song list disappeared before scroll")
        if menu["random_xy"] is not None:
            return None
        height, width = image.shape[:2]
        x, y0, y1 = round(width * .81), round(height * .82), round(height * .22)
        self._run("shell", "input", "swipe", str(x), str(y0), str(x), str(y1), "90")
        return {"from_xy_px": [x, y0], "to_xy_px": [x, y1], "duration_ms": 90}


def save_frame(path: Path, rgb: np.ndarray) -> None:
    success, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError("Could not encode screenshot")
    path.write_bytes(data.tobytes())
