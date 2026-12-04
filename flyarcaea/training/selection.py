"""Recognize visible controls and the selected chart on the Arcaea song list."""

from __future__ import annotations

import re

import cv2
import numpy as np

from .ocr import read_words
from .templates import template as _template


def _locate(grey, name, box, threshold):
    x0, y0, x1, y1 = box
    crop = grey[y0:y1, x0:x1]
    template = _template(name)
    if template is None:
        return None
    h, w = template.shape
    if crop.shape[0] < h or crop.shape[1] < w:
        return None
    scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < threshold:
        return None
    return x0 + x + w // 2, y0 + y + h // 2


def _badge(rgb, x, y):
    # The numerical badge is left of START in the same row on both aspect ratios.
    # The suffix is superscript and extends right of two-digit levels.
    region = rgb[y-34:y+35, x-37:x+56]
    hsv = cv2.cvtColor(region[7:62, :75], cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    coloured = (saturation >= 85) & (value >= 85)
    if np.mean(coloured & ((hue <= 5) | (hue >= 173))) > 0.38:
        return "BYD", region
    colours = {
        "PST": (90, 112),
        "PRE": (28, 57),
        "FTR": (145, 170),
    }
    for name, (low, high) in colours.items():
        if np.mean(coloured & (hue >= low) & (hue <= high)) > 0.38:
            return name, region
    return None, region


def _digits(glyphs):
    digits_image = _template("menu-digits")
    if digits_image is None:
        return None
    atlas = np.hsplit(digits_image, 10)
    row_image = _template("level-2468")
    row_tiles = {} if row_image is None else dict(zip("2468", np.hsplit(row_image, 4)))
    digits = ""
    for _, glyph in glyphs:
        resized = cv2.resize(glyph.astype(np.uint8) * 255, (26, 36), interpolation=cv2.INTER_AREA)
        diff = resized.astype(float)
        distances = [np.abs(diff - tile).mean() for tile in atlas]
        for digit, tile in row_tiles.items():
            distances[int(digit)] = min(distances[int(digit)], np.abs(diff - tile).mean())
        first, second = np.argsort(distances)[:2]
        if distances[first] > 44 or distances[second] - distances[first] < 8:
            return None
        digits += str(first)
    return digits


def _glyphs(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if x > 0 and y > 0 and x+w < mask.shape[1] and y+h < mask.shape[0]:
            yield x, y, labels[y:y+h, x:x+w] == i


def _is_plus(mark):
    h, w = mark.shape
    return (0.7 <= w/h <= 1.4 and mark.sum(axis=0).max() >= 0.80*h
            and mark.sum(axis=1).max() >= 0.80*w and 0.12 <= mark.mean() <= 0.58)


def _level(region, words):
    mask = np.uint8((region.min(axis=2) > 175) & (np.ptp(region, axis=2) < 35))
    components = list(_glyphs(mask))
    glyphs = [(x, mark) for x, y, mark in components
              if 3 <= mark.shape[1] <= 32 and 24 <= mark.shape[0] <= 41
              and x < 58 and abs(y+mark.shape[0]/2-34) < 8]
    glyphs.sort(key=lambda item: item[0])
    if not 1 <= len(glyphs) <= 2:
        return None
    right = glyphs[-1][0] + glyphs[-1][1].shape[1]
    plus = False
    for x, y, mark in components:
        h, w = mark.shape
        if right <= x <= right+16 and 8 <= w <= 23 and 8 <= h <= 23 and 6 <= y+h/2 <= 29:
            if not _is_plus(mark):
                return None
            plus = True
    digits = _digits(glyphs)
    if digits is None:
        text = "".join(word["text"] for word in words).strip().rstrip("+")
        if not re.fullmatch(r"[1-9]|1[0-2]", text) or len(text) != len(glyphs):
            return None
        digits = text
    if not 1 <= int(digits) <= 12:
        return None
    return digits + ("+" if plus else "")


def _legend_level(rgb, difficulty):
    # The selected class identifies one diamond. Other diamonds describe
    # different charts. The suffix in this small UI font is on the baseline.
    centre = {"PST": 49, "PRE": 162, "FTR": 273, "BYD": 388}.get(difficulty)
    if centre is None:
        return None
    grey = cv2.cvtColor(rgb[76:109, centre-28:centre+29], cv2.COLOR_RGB2GRAY)
    pieces = list(_glyphs(np.uint8(grey > 170)))
    glyphs = [(x, mark) for x, y, mark in pieces
              if 17 <= mark.shape[0] <= 27 and abs(y+mark.shape[0]/2-17) < 5]
    glyphs.sort(key=lambda item: item[0])
    if not 1 <= len(glyphs) <= 2:
        return None
    digits = _digits(glyphs)
    if digits is None or not 1 <= int(digits) <= 12:
        return None
    right = glyphs[-1][0] + glyphs[-1][1].shape[1]
    plus = False
    for x, y, mark in pieces:
        h, w = mark.shape
        if right <= x <= right+9 and 7 <= h <= 16 and 6 <= w <= 16 and abs(y+h/2-17) < 5:
            if not _is_plus(mark):
                return None
            plus = True
    return digits + ("+" if plus else "")


def _title(words, left):
    # A genuine row title starts at the left edge of the dark label strip.
    # Stop at a gap rather than appending a rank or text from the jacket.
    chosen = []
    edge = left
    for word in sorted(words, key=lambda w: w["x"]):
        if word["x"] - edge > 30:
            break
        if word["h"] < 12:
            continue
        chosen.append(word["text"])
        edge = word["x"] + word["w"]
    title = " ".join(chosen)
    return title if any(char.isalnum() for char in title) else None


def _read_high_contrast_title(rgb, box):
    """Retry the selected row label when the jacket interferes with raw OCR."""
    x0, y0, x1, y1 = box
    row = rgb[y0:y1, x0:x1]
    ink = np.uint8((row.min(axis=2) >= 215) & (np.ptp(row, axis=2) < 34))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    clean = np.full(ink.shape, 255, np.uint8)
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if 1 <= w <= 38 and 2 <= h <= 31 and y > 0 and y+h < row.shape[0]:
            clean[labels == i] = 0
    words = read_words(clean, {"title": (0, 0, clean.shape[1], clean.shape[0])}, scale=2.2)
    return _title(words["title"], 0)


def inspect_selection(rgb: np.ndarray, *, read_chart: bool = True) -> dict | None:
    """Return visible controls in native frame pixels and identity of the START row.

    Missing controls and unreadable identity fields are None. Pass read_chart=False
    when only an inexpensive navigation check is needed.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB capture")
    native_h, native_w = rgb.shape[:2]
    ratio = 1280 / native_w
    if native_w != 1280:
        rgb = cv2.resize(rgb, (1280, round(native_h * ratio)), interpolation=cv2.INTER_LINEAR)
    h = rgb.shape[0]
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if (not _locate(grey, "menu-past", (12, 96, 90, 143), 0.77)
            or not _locate(grey, "menu-present", (111, 96, 222, 143), 0.75)
            or not _locate(grey, "pack-header", (582, 66, 682, 125), 0.72)):
        return None

    def native(point):
        return [round(v / ratio) for v in point] if point is not None else None

    random = _locate(grey, "random-button", (1024, 52, 1280, h), 0.80)
    start = _locate(grey, "selected-start", (665, 52, 1190, h), 0.75)
    record = dict(random_xy=native(random), start_xy=None, title=None,
                  difficulty_class=None, display_level=None)
    if start is None:
        return record
    x, y = start
    if y < 34 or y+63 >= h:
        return record
    difficulty, badge = _badge(rgb, x-128, y)
    record["start_xy"] = native(start)
    record["difficulty_class"] = difficulty
    if read_chart:
        title_left = x - 96
        title_box = (title_left, y+30, 1280, y+65)
        words = read_words(rgb, {
            "title": title_box,
            "level": (x-165, y-27, x-90, y+28),
        }, scale=1.8)
        row_level = _level(badge, words["level"])
        if row_level is not None and row_level == _legend_level(rgb, difficulty):
            record["display_level"] = row_level
        record["title"] = _title(words["title"], title_left) or _read_high_contrast_title(rgb, title_box)
    return record
