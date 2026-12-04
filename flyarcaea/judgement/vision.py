"""Small computer-vision primitives with an exact OpenCV fast path.

NumPy is always required.  OpenCV is optional: when available the connected
component routine delegates to ``cv2.connectedComponentsWithStats`` with the
same mask, connectivity, component filtering, and discovery-order semantics as
the pure-Python fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # optional accelerated backend; callers fall back exactly if absent
    import cv2 as _cv2
except Exception:  # pragma: no cover - exercised when OpenCV is missing
    _cv2 = None


def as_rgb(image: Any) -> np.ndarray:
    """Validate and return an HxWx3 uint8 RGB array.

    ``uint8``, ``float`` in [0, 1], and ``float`` in [0, 255] inputs are
    accepted.  The array is never modified in place.
    """

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"expected HxWx3 RGB image, got shape {array.shape!r}")
    if array.shape[2] > 3:
        array = array[:, :, :3]
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    converted = array.astype(np.float32, copy=False)
    if converted.size and float(np.nanmax(converted)) <= 1.5:
        converted = converted * 255.0
    converted = np.clip(converted, 0.0, 255.0)
    return converted.astype(np.uint8)


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB->HSV with hue in degrees, saturation/value in [0, 1].

    This is intentionally the same arithmetic as the previous implementation;
    explicit per-channel ``np.maximum``/``np.minimum`` ufuncs avoid the slower
    last-axis reduction while producing identical arrays.
    """

    array = np.array(rgb, dtype=np.float32, copy=True)
    array /= 255.0
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    maximum = np.maximum(red, green)
    np.maximum(maximum, blue, out=maximum)
    minimum = np.minimum(red, green)
    np.minimum(minimum, blue, out=minimum)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)
    nonzero = delta > 0
    red_max = nonzero & (maximum == red)
    green_max = nonzero & (maximum == green)
    blue_max = nonzero & (maximum == blue)
    hue[red_max] = ((green[red_max] - blue[red_max]) / delta[red_max]) % 6.0
    hue[green_max] = (blue[green_max] - red[green_max]) / delta[green_max] + 2.0
    hue[blue_max] = (red[blue_max] - green[blue_max]) / delta[blue_max] + 4.0
    hue *= 60.0

    saturation = np.zeros_like(maximum)
    np.divide(delta, maximum, out=saturation, where=maximum > 0)
    return hue, saturation, maximum


@dataclass(frozen=True, slots=True)
class Component:
    size: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.width, self.height)


@dataclass(frozen=True, slots=True)
class TextGroup:
    """A set of nearby coloured components that may form one word."""

    size: int
    components: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.width, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


def connected_components(
    mask: np.ndarray,
    *,
    min_size: int = 3,
    connectivity: int = 8,
) -> list[Component]:
    """Connected components for a small/medium boolean mask.

    OpenCV is used when installed.  Its stats are converted to the same
    :class:`Component` fields and re-ordered by first true pixel in row-major
    order before the stable size-descending sort, so output is identical to
    :func:`connected_components_python` (including equal-size ties).
    Callers must still apply the pixel-count guard before this on huge masks.
    """

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    if _cv2 is not None:
        try:
            return _connected_components_cv2(
                mask, min_size=min_size, connectivity=connectivity
            )
        except Exception:  # pragma: no cover - defensive fallback
            pass
    return connected_components_python(
        mask, min_size=min_size, connectivity=connectivity
    )


def connected_components_python(
    mask: np.ndarray,
    *,
    min_size: int = 3,
    connectivity: int = 8,
) -> list[Component]:
    """Pure-Python/numpy fallback with the original traversal semantics."""

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    if not mask.any():
        return []
    if connectivity == 8:
        offsets = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        )
    else:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))

    seen = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    output: list[Component] = []

    for index in range(ys.size):
        y = int(ys[index])
        x = int(xs[index])
        if seen[y, x]:
            continue
        stack: list[tuple[int, int]] = [(y, x)]
        seen[y, x] = True
        size = 0
        x0 = x1 = x
        y0 = y1 = y
        while stack:
            cy, cx = stack.pop()
            size += 1
            if cx < x0:
                x0 = cx
            elif cx > x1:
                x1 = cx
            if cy < y0:
                y0 = cy
            elif cy > y1:
                y1 = cy
            for dy, dx in offsets:
                ny = cy + dy
                nx = cx + dx
                if 0 <= ny < height and 0 <= nx < width:
                    if mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if size >= min_size:
            output.append(Component(size, x0, y0, x1 + 1, y1 + 1))
    output.sort(key=lambda item: item.size, reverse=True)
    return output


def _connected_components_cv2(
    mask: np.ndarray,
    *,
    min_size: int,
    connectivity: int,
) -> list[Component]:
    if _cv2 is None:  # pragma: no cover - callers check first
        raise RuntimeError("OpenCV is not available")
    if mask.dtype == bool and mask.flags.c_contiguous:
        binary = mask.view(np.uint8)
    else:  # pragma: no cover - detector masks are contiguous bool arrays
        binary = np.ascontiguousarray(mask, dtype=np.uint8)

    # SAUF labels components in row-major first-pixel order.  A native stable
    # sort by area descending then reproduces the fallback's discovery order
    # (including equal-size ties) without any per-component tie recovery.
    if hasattr(_cv2, "CCL_SAUF") and hasattr(
        _cv2, "connectedComponentsWithStatsWithAlgorithm"
    ):
        count, _labels, stats, _ = _cv2.connectedComponentsWithStatsWithAlgorithm(
            binary,
            connectivity=int(connectivity),
            ltype=_cv2.CV_32S,
            ccltype=_cv2.CCL_SAUF,
        )
        if count <= 1:
            return []
        components: list[Component] = []
        for label in range(1, int(count)):
            area = int(stats[label, _cv2.CC_STAT_AREA])
            if area < min_size:
                continue
            x = int(stats[label, _cv2.CC_STAT_LEFT])
            y = int(stats[label, _cv2.CC_STAT_TOP])
            width = int(stats[label, _cv2.CC_STAT_WIDTH])
            height = int(stats[label, _cv2.CC_STAT_HEIGHT])
            components.append(Component(area, x, y, x + width, y + height))
        components.sort(key=lambda item: item.size, reverse=True)
        return components

    # Older OpenCV: default labelling order is not guaranteed, so recover the
    # exact first-pixel order from each component's top row.
    count, labels, stats, _ = _cv2.connectedComponentsWithStats(
        binary, connectivity=int(connectivity), ltype=_cv2.CV_32S
    )
    if count <= 1:
        return []

    areas = stats[1:, _cv2.CC_STAT_AREA].astype(np.int64, copy=False)
    if areas.size == 1:
        label = 1
        area = int(areas[0])
        if area < min_size:
            return []
        x = int(stats[label, _cv2.CC_STAT_LEFT])
        y = int(stats[label, _cv2.CC_STAT_TOP])
        width = int(stats[label, _cv2.CC_STAT_WIDTH])
        height = int(stats[label, _cv2.CC_STAT_HEIGHT])
        return [Component(area, x, y, x + width, y + height)]

    # The fallback discovers components in row-major order of their first true
    # pixel, then stable-sorts by area descending.  The first pixel is the
    # leftmost label pixel on the component's top row, found cheaply inside the
    # component bbox without scanning the whole mask.
    ordered: list[tuple[Component, int, int]] = []
    for label in range(1, int(count)):
        area = int(stats[label, _cv2.CC_STAT_AREA])
        if area < min_size:
            continue
        x = int(stats[label, _cv2.CC_STAT_LEFT])
        y = int(stats[label, _cv2.CC_STAT_TOP])
        width = int(stats[label, _cv2.CC_STAT_WIDTH])
        height = int(stats[label, _cv2.CC_STAT_HEIGHT])
        top_row = labels[y, x : x + width]
        first_x = x + int(np.argmax(top_row == label))
        ordered.append((Component(area, x, y, x + width, y + height), y, first_x))
    ordered.sort(key=lambda item: (-item[0].size, item[1], item[2]))
    return [component for component, _, _ in ordered]


def group_components(
    components: list[Component],
    *,
    max_gap: int = 7,
    max_width: int = 140,
) -> list[TextGroup]:
    """Merge components that overlap vertically and are horizontally close."""

    ordered = sorted(components, key=lambda item: (item.x0, item.y0))
    groups: list[list[int]] = []  # size, count, x0, y0, x1, y1
    for component in ordered:
        placed = False
        for group in groups:
            y_overlap = not (component.y1 <= group[2] or group[4] <= component.y0)
            x_gap_left = component.x0 - group[3]
            x_gap_right = group[1] - component.x1
            if not y_overlap:
                continue
            if x_gap_left > max_gap or x_gap_right > max_gap:
                continue
            merged_width = max(group[3], component.x1) - min(group[1], component.x0)
            if merged_width > max_width:
                continue
            group[0] += component.size
            group[1] = min(group[1], component.x0)
            group[2] = min(group[2], component.y0)
            group[3] = max(group[3], component.x1)
            group[4] = max(group[4], component.y1)
            group[5] += 1
            placed = True
            break
        if not placed:
            groups.append(
                [component.size, component.x0, component.y0, component.x1, component.y1, 1]
            )
    result = [
        TextGroup(size=group[0], components=group[5], x0=group[1], y0=group[2], x1=group[3], y1=group[4])
        for group in groups
    ]
    result.sort(key=lambda item: item.size, reverse=True)
    return result


def column_runs(mask: np.ndarray, *, min_fraction: float = 0.10) -> int:
    """Number of separated vertical bands in a word-sized boolean mask."""

    if mask.size == 0:
        return 0
    height = mask.shape[0]
    columns = mask.sum(axis=0)
    threshold = max(1, int(round(height * min_fraction)))
    active = columns >= threshold
    runs = 0
    previous = False
    for value in active:
        if value and not previous:
            runs += 1
        previous = bool(value)
    return runs


def group_metrics(mask: np.ndarray, group: TextGroup) -> dict[str, float]:
    """Return fill/run metrics for one group, in group-local coordinates."""

    local = mask[group.y0 : group.y1, group.x0 : group.x1]
    area = max(1, group.width * group.height)
    return {
        "pixels": float(group.size),
        "components": float(group.components),
        "runs": float(column_runs(local)),
        "fill": float(group.size) / float(area),
        "width": float(group.width),
        "height": float(group.height),
    }


def text_score(
    metrics: dict[str, float],
    *,
    expected_width: tuple[int, int],
    expected_height: tuple[int, int],
    centre_offset: tuple[float, float] | None = None,
    centre_tolerance: float = 24.0,
) -> float:
    """Confidence-like score in [0, 1] for one text-shaped colour group.

    The score combines evidence that the group is the right size, has several
    letter components and separated vertical bands, and sits where the overlay
    is expected.  It is intentionally conservative: a solid note/arc fails the
    run/component terms even when it is large and saturated.
    """

    width = metrics["width"]
    height = metrics["height"]
    pixels = metrics["pixels"]
    components = metrics["components"]
    runs = metrics["runs"]
    fill = metrics["fill"]

    low_w, high_w = expected_width
    low_h, high_h = expected_height
    if not (low_w <= width <= high_w and low_h <= height <= high_h):
        return 0.0

    size_score = min(1.0, pixels / 260.0)
    component_score = min(1.0, components / 4.0)
    run_score = min(1.0, runs / 4.0)
    fill_score = max(0.0, 1.0 - abs(fill - 0.28) / 0.28)
    width_score = 1.0 - min(1.0, abs(width - (low_w + high_w) / 2.0) / max(1.0, (high_w - low_w) / 2.0))
    height_score = 1.0 - min(1.0, abs(height - (low_h + high_h) / 2.0) / max(1.0, (high_h - low_h) / 2.0))

    penalty = 0.0
    if centre_offset is not None:
        distance = float(np.hypot(centre_offset[0], centre_offset[1]))
        penalty += max(0.0, distance - centre_tolerance) / max(1.0, centre_tolerance)
    if components < 2:
        return 0.0
    if runs < 2:
        return 0.0

    score = (
        0.30 * size_score
        + 0.20 * component_score
        + 0.22 * run_score
        + 0.16 * fill_score
        + 0.06 * width_score
        + 0.06 * height_score
        - 0.22 * min(1.0, penalty)
    )
    return float(max(0.0, min(1.0, score)))


def bbox_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two xywh rectangles."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - intersection
    return float(intersection) / float(max(1, union))
