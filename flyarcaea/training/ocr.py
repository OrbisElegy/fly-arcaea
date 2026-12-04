"""Read small RGB screen regions through the offline Windows English OCR engine."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def read_words(
    rgb: np.ndarray, rois: dict[str, tuple[int, int, int, int]], *, scale: float = 2.0
) -> dict[str, list[dict]]:
    """Return words with full-frame pixel boxes. ROI boundaries are half-open xyxy."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("OCR scale must be finite and positive")
    height, width = rgb.shape[:2]
    result: dict[str, list[dict]] = {name: [] for name in rois}
    tiles = []
    for name, (x0, y0, x1, y1) in rois.items():
        x0, x1 = max(x0, 0), min(x1, width)
        y0, y1 = max(y0, 0), min(y1, height)
        if x0 >= x1 or y0 >= y1:
            continue
        crop = rgb[y0:y1, x0:x1]
        grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
        tiles.append((name, x0, y0, grey))
    if not tiles:
        return result
    # Leave a gutter so Windows OCR does not group text across the crop boundaries.
    gutter = 24
    longest_width = max(grey.shape[1] for _, _, _, grey in tiles)
    total_height = sum(grey.shape[0] for _, _, _, grey in tiles)
    scale = min(scale, (4000 - 2 * gutter) / longest_width,
                (4000 - (len(tiles) + 1) * gutter - len(tiles)) / total_height)
    if scale <= 0:
        raise ValueError("too many OCR regions for a single image")
    strips = [(name, x, y, cv2.resize(grey, (max(1, round(grey.shape[1] * scale)),
                                              max(1, round(grey.shape[0] * scale))),
                                       interpolation=cv2.INTER_CUBIC))
              for name, x, y, grey in tiles]
    canvas = np.full((sum(img.shape[0] + gutter for _, _, _, img in strips) + gutter,
                      max(img.shape[1] for _, _, _, img in strips) + 2 * gutter),
                     255, dtype=np.uint8)
    offsets = []
    top = gutter
    for name, x0, y0, img in strips:
        h, w = img.shape
        canvas[top:top+h, gutter:gutter+w] = img
        offsets.append((name, x0, y0, top, top+h, gutter+w))
        top += h + gutter
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("could not encode OCR input")
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(Path(__file__).with_suffix(".ps1"))],
        input=base64.b64encode(png), capture_output=True, timeout=25,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode:
        raise RuntimeError("Windows OCR failed: " + completed.stderr.decode("utf-8", "replace")[:900])
    for word in json.loads(completed.stdout.decode("utf-8-sig")):
        cx, cy = word["x"] + word["w"] / 2, word["y"] + word["h"] / 2
        for name, x0, y0, top, bottom, right in offsets:
            if top <= cy < bottom and gutter <= cx < right:
                result[name].append({
                    "text": word["text"],
                    "x": round(x0 + (word["x"] - gutter) / scale),
                    "y": round(y0 + (word["y"] - top) / scale),
                    "w": max(1, round(word["w"] / scale)),
                    "h": max(1, round(word["h"] / scale)),
                })
                break
    return result
