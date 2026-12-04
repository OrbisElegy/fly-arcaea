"""Recognize the game's results and optional pre-play confirmation screens."""

from __future__ import annotations

import re

import cv2
import numpy as np

from flyarcaea.realtime.scene import SceneAnchors

from .ocr import read_words
from .templates import template


_RESULT_ROIS = {
    "outcome": (365, 189, 915, 254),
    "score": (449, 280, 837, 340),
    "pure": (550, 514, 720, 551),
    "far": (550, 550, 720, 587),
    "lost": (550, 587, 720, 624),
    "back": (24, 656, 162, 702),
}
_OUTCOMES = {"TRACK LOST", "TRACK COMPLETE", "FULL RECALL", "PURE MEMORY"}
_GRADE_CENTERS = {"pure": 535, "far": 571, "lost": 608}


def _readout_frame(rgb):
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return None
    height, width = image.shape[:2]
    if height < 360 or not 1.75 <= width / height <= 1.81:
        return None
    if (width, height) == (1280, 720):
        return image
    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_LINEAR)


def _word_center(word, width, height):
    return (
        round((word["x"] + word["w"] / 2) * width / 1280),
        round((word["y"] + word["h"] / 2) * height / 720),
    )


def _prepare_grade(grey, name, ink):
    # The outlined white digits have a bright core over a shaded background.
    # A single zero is often dropped by the word OCR. Bracket the observed
    # digits with known sentinels and require both again when parsing.
    ys, xs = np.nonzero(ink)
    if not xs.size:
        return False
    glyphs = (255 * ~ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).astype(np.uint8)
    h, w = glyphs.shape
    x0, y0, x1, y1 = _RESULT_ROIS[name]
    grey[y0:y1, x0:x1] = 255
    baseline_y = y0 + 8 + h - 1
    for x in (x0 + 10, x0 + 26 + w):
        cv2.putText(grey, "2", (x, baseline_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, 0, 1, cv2.LINE_AA)
    grey[y0 + 8:y0 + 8 + h, x0 + 25:x0 + 25 + w] = glyphs
    return True


def _text(words, *, joiner=""):
    return joiner.join(str(word["text"]) for word in sorted(words, key=lambda word: word["x"]))


def _score(words):
    # The result font draws zero as a narrow ellipse. Windows OCR can read
    # a row of them as lowercase o. The score field contains eight digits.
    digits = re.sub(r"[\s'’,.]", "", _text(words)).upper().replace("O", "0")
    if not re.fullmatch(r"[0-9]{8}", digits):
        return None
    value = int(digits)
    return value if value <= 10_100_000 else None


def _glyphs(ink_mask, *, heights, widths):
    _, labels, components, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8))
    glyphs = []
    for index, (x, y, w, h, _) in enumerate(components[1:], 1):
        if heights[0] <= h <= heights[1] and widths[0] <= w <= widths[1]:
            ink = (labels[y:y+h, x:x+w] == index).astype(np.uint8) * 255
            glyphs.append((x, x + w, cv2.resize(ink, (32, 44), interpolation=cv2.INTER_AREA)))
    return sorted(glyphs, key=lambda item: item[0])


def _number(glyphs, kind):
    image = template(kind + "-digits")
    if image is None:
        return None
    atlas = np.hsplit(image, 10)
    digits = []
    for _, _, glyph in glyphs:
        scores = [
            float(cv2.matchTemplate(glyph, tile, cv2.TM_CCOEFF_NORMED)[0, 0])
            for tile in atlas
        ]
        best, second = sorted(range(10), key=scores.__getitem__, reverse=True)[:2]
        if scores[best] < 0.72 or scores[best] - scores[second] < 0.12:
            return None
        digits.append(str(best))
    return int("".join(digits))


def _glyph_score(frame):
    # Eight full-height components, excluding the short apostrophes.
    glyphs = _glyphs(frame[285:338, 466:815].min(axis=2) > 165,
                     heights=(38, 48), widths=(6, 35))
    if len(glyphs) != 8:
        return None
    value = _number(glyphs, "score")
    if value is None:
        return None
    return value if value <= 10_100_000 else None


def _glyph_grade(ink):
    glyphs = _glyphs(ink, heights=(11, 17), widths=(4, 14))
    if not 1 <= len(glyphs) <= 4:
        return None
    # A missing component shifts the center or leaves an empty digit slot.
    center = (glyphs[0][0] + glyphs[-1][1]) / 2
    if abs(center - 33.5) > 2 or any(b[0] - a[1] > 5 for a, b in zip(glyphs, glyphs[1:])):
        return None
    return _number(glyphs, "grade")


def _agree(ocr_value, glyph_value):
    if ocr_value is not None and glyph_value is not None and ocr_value != glyph_value:
        return None
    return glyph_value if glyph_value is not None else ocr_value


def inspect_results(rgb):
    """Return confirmed totals, outcome and a Back point in input-frame pixels."""
    frame = _readout_frame(rgb)
    if frame is None or not SceneAnchors().analyze(frame).results:
        return None
    grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    grade_masks = {name: frame[y-9:y+9, 647:715].min(axis=2) > 239
                   for name, y in _GRADE_CENTERS.items()}
    for name, ink in grade_masks.items():
        if not _prepare_grade(grey, name, ink):
            return None
    x0, y0, x1, y1 = _RESULT_ROIS["outcome"]
    green = frame[y0:y1, x0:x1, 1]
    grey[y0:y1, x0:x1] = np.where(green < 70, 0, 255)
    words = read_words(grey, _RESULT_ROIS)
    back = [w for w in words["back"] if w["text"].casefold() == "back"]
    score = _agree(_score(words["score"]), _glyph_score(frame))
    if len(back) != 1 or score is None:
        return None
    outcome = _text(words["outcome"], joiner=" ").upper()
    if outcome not in _OUTCOMES:
        grey[y0:y1, x0:x1] = np.where(green < 85, 0, 255)
        alternative = read_words(grey, {"outcome": _RESULT_ROIS["outcome"]})
        outcome = _text(alternative["outcome"], joiner=" ").upper()
    if outcome not in _OUTCOMES:
        original = read_words(frame, {"outcome": _RESULT_ROIS["outcome"]})
        outcome = _text(original["outcome"], joiner=" ").upper()
    if outcome not in _OUTCOMES:
        # On a clear the wider banner can overlap the partner illustration.
        clear = read_words((frame[:, :, 1] < 85).astype(np.uint8) * 255,
                           {"outcome": (380, 194, 900, 254)})
        outcome = _text(clear["outcome"], joiner=" ").upper()
    grades = {}
    for name, ink in grade_masks.items():
        observed = re.fullmatch(r"2([0-9]{1,4})2", _text(words[name]))
        count = _agree(int(observed[1]) if observed else None, _glyph_grade(ink))
        if count is None:
            return None
        grades[name] = count
    if not sum(grades.values()):
        return None
    if outcome not in _OUTCOMES:
        # On the striped PM banner OCR often inserts a vertical stroke
        # between the two words. Confirm the reading with score and counts.
        if score < 10_000_000 or grades["far"] or grades["lost"] or not grades["pure"]:
            return None
        banner = read_words(frame, {"pm": (425, 196, 852, 250)})
        if not re.fullmatch(r"PURE\W*[IW]?\W*MEMORY", _text(banner["pm"]).upper()):
            return None
        outcome = "PURE MEMORY"
    height, width = np.asarray(rgb).shape[:2]
    return {"score": score, **grades, "outcome": outcome,
            "return_xy": _word_center(back[0], width, height)}


def inspect_confirmation(rgb):
    """Locate Set on the optional Note Speed overlay without changing the speed.

    Some starts proceed directly from the selected song row to the loading
    screen. In that case there is no additional button to press.
    """
    frame = _readout_frame(rgb)
    if frame is None:
        return None
    words = read_words(frame, {
        "heading": (440, 72, 840, 138),
        "set": (532, 573, 747, 663),
    })
    if _text(words["heading"], joiner=" ").casefold() != "note speed":
        return None
    buttons = [w for w in words["set"] if w["text"].casefold() == "set"]
    if len(buttons) != 1:
        return None
    height, width = np.asarray(rgb).shape[:2]
    return {"action": "confirm_note_speed", "start_xy": _word_center(buttons[0], width, height)}
