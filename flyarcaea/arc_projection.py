"""Pinhole projection of an AFF coloured arc onto the 16:9 judgement plane."""

from math import atan, cos, isfinite, radians, sin, tan


def project_arc_16x9(x: float, y: float, *, widen: float = 0, roll_degrees: float = 0) -> tuple[float, float]:
    """Return normalized screen coordinates (right/down), before device pixel rounding.

    x and y are AFF coordinates. widen is the current camera widening fraction.
    Positive roll rotates the projected image clockwise as seen on screen.
    Output can lie outside the viewport. Callers decide how to handle such touches.
    """
    if not all(isfinite(v) for v in (x, y, widen, roll_degrees)) or not 0 <= widen <= 1:
        raise ValueError("coordinates and roll must be finite, and widen must be in [0, 1]")

    camera_distance = 9 + 4.5 * widen
    pitch = atan(0.5)
    lateral = 8.5 * (x - 0.5)
    vertical = 1 + 4.5 * y - camera_distance
    depth = camera_distance * cos(pitch) - vertical * sin(pitch)
    if depth <= 0:
        raise ValueError("arc point is on or behind the camera plane")
    above_center = vertical * cos(pitch) + camera_distance * sin(pitch)
    focal_height = 0.5 / tan(radians(25))
    right = focal_height * lateral / depth
    down = -focal_height * above_center / depth
    roll = radians(roll_degrees)
    return (
        0.5 + (right * cos(roll) - down * sin(roll)) * 9 / 16,
        0.5 + right * sin(roll) + down * cos(roll),
    )
