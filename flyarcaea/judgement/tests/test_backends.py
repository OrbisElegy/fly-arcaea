"""Exactness regressions for the OpenCV acceleration and HSV rewrite.

The fast path must produce the same components, in the same order, and the same
HSV arrays as the pure-Python/numpy implementations.  A guarded end-to-end test
also compares complete offline event streams on the reference windows.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flyarcaea.judgement import DetectorConfig, decode_image, detect_video  # noqa: E402
from flyarcaea.judgement import vision  # noqa: E402

REFERENCE_VIDEO = ROOT / "output" / "emulator" / "first-live-reference.mkv"
REVIEW = ROOT / "output" / "emulator" / "review"


def _reference_hsv(rgb: np.ndarray):
    """The previous HSV implementation, used only by the regression test."""

    array = rgb.astype(np.float32) / 255.0
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    maximum = array.max(axis=-1)
    minimum = array.min(axis=-1)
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


def _component_key(components):
    return [(item.size, item.x0, item.y0, item.x1, item.y1) for item in components]


@unittest.skipUnless(vision._cv2 is not None, "OpenCV not installed")
class ConnectedComponentExactnessTests(unittest.TestCase):
    def test_random_masks_match_fallback_4_and_8(self) -> None:
        rng = np.random.default_rng(20261201)
        for connectivity in (4, 8):
            for index in range(400):
                height = int(rng.integers(3, 55))
                width = int(rng.integers(3, 75))
                density = float(rng.uniform(0.02, 0.7))
                mask = rng.random((height, width)) < density
                fast = vision.connected_components(
                    mask, min_size=3, connectivity=connectivity
                )
                slow = vision.connected_components_python(
                    mask, min_size=3, connectivity=connectivity
                )
                self.assertEqual(
                    _component_key(slow),
                    _component_key(fast),
                    f"connectivity={connectivity} case={index}",
                )

    def test_equal_size_tie_order_matches_fallback(self) -> None:
        for height, width in ((5, 20), (20, 5), (10, 10), (17, 13)):
            mask = np.zeros((height, width), dtype=bool)
            for y in range(0, height, 2):
                for x in range(0, width, 2):
                    if (x + y) % 4 == 0:
                        mask[y, x] = True
            for connectivity in (4, 8):
                self.assertEqual(
                    _component_key(
                        vision.connected_components_python(
                            mask, min_size=1, connectivity=connectivity
                        )
                    ),
                    _component_key(
                        vision.connected_components(
                            mask, min_size=1, connectivity=connectivity
                        )
                    ),
                )

    def test_real_arc_mask_matches_fallback(self) -> None:
        path = REVIEW / "game-58.5.png"
        if not path.exists():
            self.skipTest("reference frame absent")
        rgb = decode_image(path)
        config = DetectorConfig()
        x, y, width, height = config.arc_roi
        crop = rgb[y : y + height, x : x + width]
        hue, saturation, value = vision.rgb_to_hsv(crop)
        mask = config.colours.arc["PURE"].contains(hue, saturation, value)
        self.assertGreater(int(mask.sum()), 0)
        for connectivity in (4, 8):
            self.assertEqual(
                _component_key(
                    vision.connected_components_python(
                        mask, min_size=3, connectivity=connectivity
                    )
                ),
                _component_key(
                    vision.connected_components(
                        mask, min_size=3, connectivity=connectivity
                    )
                ),
            )

    def test_empty_and_threshold_filter(self) -> None:
        empty = np.zeros((10, 10), dtype=bool)
        self.assertEqual([], vision.connected_components(empty))
        mask = np.zeros((10, 10), dtype=bool)
        mask[1, 1] = True
        mask[5, 5] = True
        self.assertEqual([], vision.connected_components(mask, min_size=2))
        self.assertEqual(2, len(vision.connected_components(mask, min_size=1)))


class HsvExactnessTests(unittest.TestCase):
    def test_optimized_hsv_matches_reference_arrays(self) -> None:
        rng = np.random.default_rng(7)
        for index in range(100):
            rgb = rng.integers(
                0,
                256,
                (int(rng.integers(1, 40)), int(rng.integers(1, 40)), 3),
                dtype=np.uint8,
            )
            expected = _reference_hsv(rgb)
            actual = vision.rgb_to_hsv(rgb)
            for channel, (left, right) in enumerate(zip(expected, actual)):
                self.assertTrue(
                    np.array_equal(left, right),
                    f"case={index} channel={channel}",
                )

    def test_optimized_hsv_matches_reference_on_real_frame(self) -> None:
        path = REVIEW / "game-72.72.png"
        if not path.exists():
            self.skipTest("reference frame absent")
        rgb = decode_image(path)
        expected = _reference_hsv(rgb)
        actual = vision.rgb_to_hsv(rgb)
        for left, right in zip(expected, actual):
            self.assertTrue(np.array_equal(left, right))


def _event_key(events):
    return [
        (
            event.grade.value,
            event.direction.value if event.direction else None,
            event.position.value,
            event.lane,
            event.start_pts_ns,
            event.last_seen_pts_ns,
            event.frame_count,
            event.bbox,
        )
        for event in events
    ]


@unittest.skipUnless(
    os.environ.get("FLYARCAEA_CCL_COMPARE") == "1"
    and REFERENCE_VIDEO.exists()
    and vision._cv2 is not None,
    "set FLYARCAEA_CCL_COMPARE=1 with reference video + OpenCV to run",
)
class OfflineBackendComparisonTests(unittest.TestCase):
    def test_cv2_and_fallback_events_are_identical(self) -> None:
        windows = ((58.4, 58.7), (64.65, 71.5), (72.35, 73.2))
        for start_s, end_s in windows:
            with self.subTest(start_s=start_s, end_s=end_s):
                fast = detect_video(REFERENCE_VIDEO, start_s=start_s, end_s=end_s)
                original = vision._cv2
                try:
                    vision._cv2 = None
                    slow = detect_video(REFERENCE_VIDEO, start_s=start_s, end_s=end_s)
                finally:
                    vision._cv2 = original
                self.assertEqual([], fast.errors)
                self.assertEqual([], slow.errors)
                self.assertEqual(_event_key(slow.events), _event_key(fast.events))
                self.assertEqual(slow.counts(), fast.counts())


if __name__ == "__main__":
    unittest.main()
