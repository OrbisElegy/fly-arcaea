"""Small RGB scene anchors for the actual Arcaea playfield.

The Grimheart footage shows a tapered four-lane floor with a pink judgement
stripe near y=613 (1280x720). The anchor checks its width and alignment, and
recognizes the game's pause and results layouts as explicit scene changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class SceneState:
    playfield: bool
    pink_fraction: float
    pause_luma: float
    score_luma: float
    threshold: float
    paused: bool = False
    results: bool = False


@lru_cache(maxsize=8)
def _stripe_geometry(frame_shape: tuple[int, int], band_shape: tuple[int, int]):
    height, width = frame_shape
    band_height, band_width = band_shape
    columns = np.linspace(0, band_width, min(20, band_width) + 1, dtype=np.intp)
    centers = (columns[:-1] + columns[1:] - band_width) / (2.0 * width)
    slopes = np.linspace(-0.09, 0.09, 19)
    offsets = np.rint(slopes[:, None] * centers * height).astype(np.intp)
    rows = np.arange(band_height, dtype=np.intp)[None, :, None] + offsets[:, None, :]
    half_thickness = max(1, round(0.006 * height))
    flank_distance = max(half_thickness + 1, round(0.020 * height))

    def window(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.clip(center - half_thickness, 0, band_height),
            np.clip(center + half_thickness + 1, 0, band_height),
        )

    return columns, window(rows), window(rows - flank_distance), window(rows + flank_distance)


def _has_judgement_stripe(pink: np.ndarray, frame_shape: tuple[int, int]) -> bool:
    columns, line, above, below = _stripe_geometry(frame_shape, pink.shape)
    widths = np.diff(columns)
    strips = np.arange(widths.size)
    row_totals = np.add.reduceat(pink, columns[:-1], axis=1, dtype=np.int32)
    totals = np.zeros((pink.shape[0] + 1, widths.size), dtype=np.int32)
    np.cumsum(row_totals, axis=0, dtype=np.int32, out=totals[1:])

    def strip_counts(bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        top, bottom = bounds
        return totals[bottom, strips] - totals[top, strips]

    center = strip_counts(line)
    surrounding = np.maximum(strip_counts(above), strip_counts(below))
    supported = (center >= 0.35 * widths) & (center - surrounding >= 0.30 * widths)
    # Permit note/effect occlusion without letting a decoration at one side
    # stand in for the line across the playfield.
    flank = max(1, widths.size // 3)
    spans_floor = supported[:, :, :flank].any(axis=2) & supported[:, :, -flank:].any(axis=2)
    return bool(np.any(spans_floor & (supported.sum(axis=2) >= 0.55 * widths.size)))


def _has_pause_modal(image: np.ndarray) -> bool:
    """Match the aligned Resume, Retry and Quit outlines in the pause modal."""
    height, width = image.shape[:2]
    if height < 180 or not 1.72 <= width / height <= 1.84:
        return False

    def row(reference_y: int) -> int:
        return round(reference_y * height / 720)

    def columns(left: float, right: float) -> slice:
        return slice(round(left * width), round(right * width), 2)

    buttons = (columns(0.19, 0.32), columns(0.44, 0.56), columns(0.68, 0.80))
    gaps = (columns(0.37, 0.40), columns(0.61, 0.64))
    green = image[:, :, 1]
    tolerance = max(1, row(4))
    # Both borders of all three buttons must be bright against their flanks
    # and both inter-button gaps. A full-width divider cannot match this shape.
    for reference_y in (382, 434):
        center = row(reference_y)
        band = slice(center - tolerance, center + tolerance + 1)
        gap_level = np.maximum(*(green[band, gap].mean(axis=1) for gap in gaps))
        supported = np.ones(2 * tolerance + 1, dtype=bool)
        for button in buttons:
            above = green[row(reference_y - 12):row(reference_y - 6), button].mean()
            below = green[row(reference_y + 6):row(reference_y + 12), button].mean()
            border = green[band, button].mean(axis=1)
            supported &= border - np.maximum(gap_level, max(above, below)) >= 30.0
        if not supported.any():
            return False
    return True


def _has_results_panel(image: np.ndarray) -> bool:
    """Match the contrast of the Result header and three lower controls."""
    height, width = image.shape[:2]
    if height < 180 or not 1.72 <= width / height <= 1.84:
        return False
    green = image[:, :, 1]

    def mean(left: float, right: float, top: float, bottom: float) -> float:
        return float(green[
            round(top * height):round(bottom * height):2,
            round(left * width):round(right * width):2,
        ].mean())

    header = mean(0.02, 0.19, 0.008, 0.062)
    ribbon = max(mean(0.04, 0.19, 0.088, 0.232), mean(0.24, 0.38, 0.090, 0.227))
    if header < 105.0 or header - ribbon < 60.0:
        return False

    # Back, Share and Retry are light-filled, with darker areas immediately
    # under all three. The cutouts distinguish the row from a light lane floor.
    for left, right in ((0.013, 0.083), (0.467, 0.520), (0.910, 0.978)):
        fill = mean(left, right, 0.919, 0.966)
        below = mean(left, right, 0.975, 0.995)
        if fill < 90.0 or fill - below < 50.0:
            return False
    return True


class SceneAnchors:
    """Conservative pink judgement-stripe / HUD scene anchor."""

    def __init__(
        self,
        *,
        stripe_x: tuple[float, float] = (0.05, 0.95),
        stripe_y: tuple[float, float] = (0.79, 0.94),
        min_pink_fraction: float = 0.004,
    ) -> None:
        self.stripe_x = stripe_x
        self.stripe_y = stripe_y
        self.min_pink_fraction = float(min_pink_fraction)

    def analyze(self, rgb: Any) -> SceneState:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3 or image.shape[0] < 16 or image.shape[1] < 16:
            return SceneState(False, 0.0, 0.0, 0.0, self.min_pink_fraction)
        height, width = image.shape[:2]
        x0, x1 = int(self.stripe_x[0] * width), int(self.stripe_x[1] * width)
        y0, y1 = int(self.stripe_y[0] * height), int(self.stripe_y[1] * height)
        band = image[y0:y1, x0:x1, :3].astype(np.int16)
        if band.size == 0:
            return SceneState(False, 0.0, 0.0, 0.0, self.min_pink_fraction)
        red, green, blue = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        pink = (red > 120) & (green < 125) & ((red - green) > 40) & (blue > 60)
        fraction = float(pink.mean())

        def luma(xa: float, ya: float, xb: float, yb: float) -> float:
            region = image[
                int(ya * height) : int(yb * height),
                int(xa * width) : int(xb * width),
                :3,
            ].astype(np.float32)
            if region.size == 0:
                return 0.0
            return float(region.mean())

        pause = luma(0.01, 0.01, 0.14, 0.15)
        score = luma(0.83, 0.01, 0.99, 0.15)
        paused = _has_pause_modal(image)
        results = not paused and _has_results_panel(image)
        return SceneState(
            playfield=not (paused or results) and fraction >= self.min_pink_fraction
            and _has_judgement_stripe(pink, (height, width)),
            pink_fraction=fraction,
            pause_luma=pause,
            score_luma=score,
            threshold=self.min_pink_fraction,
            paused=paused,
            results=results,
        )

    def status(self) -> dict[str, Any]:
        return {
            "stripe_x": list(self.stripe_x),
            "stripe_y": list(self.stripe_y),
            "min_pink_fraction": self.min_pink_fraction,
        }


class PlayfieldReference:
    """Recognize the same session's HUD and dark judgement line on pale tracks."""

    def __init__(self, confirmed_rgb):
        import cv2
        self.shape = confirmed_rgb.shape
        self.templates = [cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                          for crop in self._hud(confirmed_rgb)]
        self.ready = all(patch.std() >= 18 for patch in self.templates)
        self.previous_score = None

    @staticmethod
    def _hud(image):
        h, w = image.shape[:2]
        for left, top, right, bottom in ((74,31,122,84), (973,29,1020,47), (959,135,1047,221)):
            yield image[round(top*h/720):round(bottom*h/720), round(left*w/1280):round(right*w/1280)]

    def matches(self, image, state):
        import cv2
        if not self.ready or state.paused or state.results or image.shape != self.shape:
            return False
        for patch, template in zip(self._hud(image), self.templates, strict=True):
            grey = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            if template.std() < 8 or cv2.matchTemplate(grey, template, cv2.TM_CCOEFF_NORMED).item() < .78:
                return False
        # Require a thin dark stripe across the floor as well as all three
        # HUD features. Use relative brightness to survive chart colour changes.
        h, w = image.shape[:2]
        # Changing white score digits on the recognized HUD also confirm
        # gameplay when foreground arc effects cover the judgement stripe.
        score = image[round(53*h/720):round(98*h/720):2,
                      round(975*w/1280):round(1263*w/1280):2].min(axis=2) > 220
        changed = (self.previous_score is not None and .05 < score.mean() < .55
                   and np.mean(score != self.previous_score) > .027)
        self.previous_score = score
        grey = image[round(.77*h):round(.95*h), round(.075*w):round(.925*w):2, 1].astype(np.int16)
        d = max(2, round(.018*h))
        dark = (np.minimum(grey[:-2*d], grey[2*d:]) - grey[d:-d]) > 26
        supported = dark.mean(axis=1) > .47
        return bool(supported.any() or changed)
