"""Read operator-supplied recognition templates for the menu and results."""

from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np


ENVIRONMENT = "FLYARCAEA_TEMPLATE_DIR"
# Width and height in the recognizer's 1280-wide reference frame.
SIZES = {
    "menu-past": (39, 20),
    "menu-present": (74, 20),
    "pack-header": (50, 26),
    "selected-start": (136, 38),
    "random-button": (32, 40),
    "menu-digits": (260, 36),
    "level-2468": (104, 36),
    "score-digits": (320, 44),
    "grade-digits": (320, 44),
}
MENU = ("menu-past", "menu-present", "pack-header")
SELECTED = (*MENU, "selected-start", "menu-digits")
FEATURES = {
    "menu_screen": MENU,
    "start_control": (*MENU, "selected-start"),
    "random_control": (*MENU, "random-button"),
    "repeat_current": SELECTED,
    "random_training": (*SELECTED, "random-button"),
    "additional_level_glyphs": ("menu-digits", "level-2468"),
    "result_score_glyphs": ("score-digits",),
    "result_grade_glyphs": ("grade-digits",),
}


def template_directory():
    configured = os.environ.get(ENVIRONMENT)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "data" / "recognition-templates"


@lru_cache(maxsize=64)
def _read(path, size, mtime_ns, length):
    # The stat values invalidate the cache after an operator replaces a file.
    # Use Python to open Unicode paths on Windows.
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if len(data) else None
    except (OSError, cv2.error):
        image = None
    if image is None or image.shape[::-1] != size:
        return None
    tiles = {"menu-digits": 10, "level-2468": 4, "score-digits": 10, "grade-digits": 10}
    if any(np.ptp(tile) == 0 for tile in np.hsplit(image, tiles.get(path.stem, 1))):
        return None
    return image


def _inspect(name):
    size = SIZES[name]
    path = template_directory() / (name + ".png")
    try:
        stat = path.stat()
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "invalid", None
    image = _read(path, size, stat.st_mtime_ns, stat.st_size)
    return ("ready" if image is not None else "invalid"), image


def template(name):
    return _inspect(name)[1]


def template_status():
    states = {name: _inspect(name)[0] for name in SIZES}
    return {
        "directory": str(template_directory()),
        "files": {name + ".png": state for name, state in states.items()},
        "features": {feature: all(states[name] == "ready" for name in names)
                     for feature, names in FEATURES.items()},
    }


def require_training_templates(*, repeat_current):
    feature = "repeat_current" if repeat_current else "random_training"
    states = template_status()["files"]
    unavailable = [f"{name}.png ({states[name + '.png']})" for name in FEATURES[feature]
                   if states[name + ".png"] != "ready"]
    if unavailable:
        raise RuntimeError(
            f"{feature} requires recognition templates in {template_directory()}: "
            + ", ".join(unavailable) + f". Configure {ENVIRONMENT} or run 'training template-status'."
        )
