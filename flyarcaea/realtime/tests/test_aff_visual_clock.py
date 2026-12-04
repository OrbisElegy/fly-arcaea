import tempfile
import unittest
from pathlib import Path

import numpy as np

from flyarcaea.realtime.aff_visual_clock import VisualClock, note_features


class VisualClockTests(unittest.TestCase):
    def test_signed_lag_and_causal_ramp(self):
        rng = np.random.default_rng(47)
        timestamps = np.arange(100) * (1000 / 60.)
        images = rng.integers(0, 256, (100, 54, 96, 3), dtype=np.uint8)
        features = np.array([note_features(frame) for frame in images])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.npz"
            np.savez(path, t=timestamps, f=features)
            for phase in (-27., 24.):
                with self.subTest(phase=phase):
                    clock = VisualClock(path, dispatch_offset_ms=-400.)
                    for i in range(8, 87):
                        correction = clock.observe(timestamps[i] + phase, images[i])
                        if i < 30:
                            self.assertIsNone(correction)
                    self.assertIsNotNone(correction)
                    self.assertEqual(350, correction["ramp_ms"])
                    self.assertGreaterEqual(correction["anchors"], 8)
                    self.assertAlmostEqual(phase, clock.report()["final_delta_ms"], delta=3.5)

    def test_static_reference_does_not_change_clock(self):
        image = np.zeros((54, 96, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.npz"
            np.savez(path, t=np.arange(100.) * 16., f=np.tile(note_features(image), (100, 1)))
            clock = VisualClock(path, dispatch_offset_ms=0)
            for t in range(100, 1400, 54):
                self.assertIsNone(clock.observe(t, image))
            self.assertEqual([], clock.report()["samples"])

    def test_rejects_reversed_media_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.npz"
            np.savez(path, t=np.arange(12.)[::-1], f=np.zeros((12, 4000), dtype=np.uint8))
            with self.assertRaises(ValueError):
                VisualClock(path, dispatch_offset_ms=0)
