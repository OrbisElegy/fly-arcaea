"""Focused checks for causal RGB stimulation and mapping validation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .encoder import RetinalEncoder, RetinalEncoderConfig, RetinalInput, load_retinal_inputs


_ON = RetinalInput(720575940000000101, 0.5, 0.5, "on")
_OFF = RetinalInput(720575940000000102, 0.5, 0.5, "off")


def _rgb(value: int) -> np.ndarray:
    return np.full((4, 6, 3), value, dtype=np.uint8)


class RetinalEncoderTests(unittest.TestCase):
    def test_matching_change_polarity_uses_current_pts_and_normalized_contrast(self) -> None:
        encoder = RetinalEncoder((_ON, _OFF), RetinalEncoderConfig(max_rate_hz=None))
        origin = 33_000_000_000
        self.assertEqual(encoder.encode(_rgb(0), origin).stimuli, ())

        rising = encoder.encode(_rgb(255), origin + 23_000_000)
        self.assertEqual(rising.pts_ns, origin + 23_000_000)
        self.assertEqual(rising.time_ms, 23.0)
        self.assertEqual([item.root_id for item in rising.stimuli], [_ON.root_id])
        self.assertAlmostEqual(rising.stimuli[0].strength, 1.0)
        self.assertEqual(encoder.encode(_rgb(255), origin + 47_000_000).stimuli, ())

        falling = encoder.encode(_rgb(128), origin + 71_000_000)
        self.assertEqual([item.root_id for item in falling.stimuli], [_OFF.root_id])
        self.assertAlmostEqual(falling.stimuli[0].strength, 127 / 255, places=6)
        self.assertEqual(encoder.encode(_rgb(127), origin + 95_000_000).stimuli, ())

    def test_bilinear_luma_uses_only_explicit_crop(self) -> None:
        encoder = RetinalEncoder((_ON,), crop=(2, 1, 2, 2))
        first = _rgb(0)
        second = _rgb(0)
        second[0] = 255  # Top row lies outside the crop.
        second[1, 2, 1] = 255
        encoder.encode(first, 0)
        stimulus, = encoder.encode(second, 40_000_000).stimuli
        self.assertAlmostEqual(stimulus.strength, 0.7152 * 0.25, places=6)

    def test_fixed_receptive_field_registers_adjacent_light(self) -> None:
        dark = np.zeros((9, 9, 3), dtype=np.uint8)
        bright = dark.copy()
        bright[2, 4] = 255
        point = RetinalEncoder((_ON,))
        pooled = RetinalEncoder((_ON,), RetinalEncoderConfig(receptive_radius=.25))
        for encoder in (point, pooled):
            encoder.encode(dark, 0)
        self.assertEqual((), point.encode(bright, 20_000_000).stimuli)
        response, = pooled.encode(bright, 20_000_000).stimuli
        self.assertAlmostEqual(1 / 9, response.strength, places=6)

    def test_center_surround_preserves_local_shape_when_brightness_settles(self) -> None:
        dark = np.zeros((9, 9, 3), dtype=np.uint8)
        bright = dark.copy()
        bright[4, 4] = 255
        encoder = RetinalEncoder((_ON,), RetinalEncoderConfig(receptive_radius=.25, center_surround_weight=.5))
        encoder.encode(dark, 0)
        encoder.encode(bright, 20_000_000)
        stable, = encoder.encode(bright, 40_000_000).stimuli
        self.assertAlmostEqual(4 / 9, stable.strength, places=6)
        uniform = np.full_like(dark, 255)
        encoder.encode(uniform, 60_000_000)
        self.assertEqual((), encoder.encode(uniform, 80_000_000).stimuli)

    def test_sampling_cadence_and_rate_cap_are_causal_and_per_input(self) -> None:
        config = RetinalEncoderConfig(sample_hz=20.0, max_rate_hz=5.0)
        sequence = [(0, 0), (20, 255), (50, 0), (100, 255), (150, 0), (200, 255), (250, 0), (300, 255)]
        expected = [(), (), (), (_ON.root_id,), (_OFF.root_id,), (), (), (_ON.root_id,)]
        results = []
        for _ in range(2):
            encoder = RetinalEncoder((_ON, _OFF), config)
            results.append([encoder.encode(_rgb(value), ms * 1_000_000) for ms, value in sequence])
        self.assertEqual(results[0], results[1])
        self.assertEqual([tuple(item.root_id for item in batch.stimuli) for batch in results[0]], expected)

    def test_timestamp_and_frame_errors_do_not_change_reference(self) -> None:
        encoder = RetinalEncoder((_ON,))
        origin = 3_000_000
        encoder.encode(_rgb(0), origin)
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            encoder.encode(_rgb(255), origin)
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            encoder.encode(_rgb(255), origin - 1)
        with self.assertRaisesRegex(ValueError, "within"):
            encoder.encode(np.full((4, 6, 3), np.nan), origin + 1)
        stimulus, = encoder.encode(_rgb(255), origin + 1).stimuli
        self.assertEqual(stimulus.root_id, _ON.root_id)
        encoder.reset()
        restarted = encoder.encode(_rgb(255), origin)
        self.assertEqual((restarted.time_ms, restarted.stimuli), (0.0, ()))

    def test_mapping_accepts_decimal_ids_and_rejects_duplicate_targets(self) -> None:
        item = {"root_id": str(_ON.root_id), "x": _ON.x, "y": _ON.y, "polarity": _ON.polarity}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "retinal.json"
            path.write_text(json.dumps({"inputs": [item]}), encoding="utf-8")
            self.assertEqual(load_retinal_inputs(path), (_ON,))
            path.write_text(json.dumps([item, item]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_retinal_inputs(path)
        with self.assertRaisesRegex(ValueError, "polarity"):
            RetinalInput(_ON.root_id, 0.0, 0.0, "any")


if __name__ == "__main__":
    unittest.main()
