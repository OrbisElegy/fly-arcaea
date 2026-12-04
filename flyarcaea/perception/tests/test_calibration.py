from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from flyarcaea.perception.calibration import (
    Calibration,
    calibrate,
    infer_horizon_fraction,
    load_calibration,
    prepare_rgb,
    save_calibration,
)
from flyarcaea.perception.synthetic import make_background, make_vision_fixture, synthetic_calibration


class CalibrationTests(unittest.TestCase):
    def test_eta_vanishing_point_can_be_above_the_frame_without_moving_lane_masks(self) -> None:
        default = Calibration.from_dict({})
        override = Calibration.from_dict({"detector": {"eta_vanishing_y": -0.037}})
        self.assertIsNone(default.detector["eta_vanishing_y"])
        self.assertEqual(default.detector["lane_vanishing"], override.detector["lane_vanishing"])
        self.assertEqual(-0.037, Calibration.from_dict(override.to_dict()).detector["eta_vanishing_y"])
        with self.assertRaisesRegex(ValueError, "eta_vanishing_y"):
            Calibration.from_dict({"detector": {"eta_vanishing_y": float("inf")}})

    def test_horizon_inference_and_zone_partition(self) -> None:
        image = make_background(640, 360, horizon=0.55, seed=1)
        horizon = infer_horizon_fraction(image)
        self.assertAlmostEqual(horizon, 0.55, delta=0.04)
        cal = calibrate(image)
        self.assertTrue(cal.inferred_zones)
        floor = cal.zone_mask("floor", 360, 640)
        sky = cal.zone_mask("sky", 360, 640)
        self.assertTrue(floor.any())
        self.assertTrue(sky.any())
        self.assertFalse(np.logical_and(floor, sky).any())
        self.assertTrue(np.logical_or(floor, sky).all())
        self.assertEqual(cal.zone_at((0.5, 0.70)), "floor")
        self.assertEqual(cal.zone_at((0.5, 0.20)), "sky")

    def test_json_round_trip(self) -> None:
        cal = synthetic_calibration()
        path = Path(__file__).parent / "_calibration_roundtrip.json"
        try:
            save_calibration(cal, path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], 1)
            self.assertEqual(payload["judgement_line"][0], [0.06, 0.9])
            loaded = load_calibration(path)
            self.assertEqual(loaded.summary, cal.summary)
            self.assertEqual(loaded.to_dict(), cal.to_dict())
            self.assertEqual(loaded.detector["min_area_frac"], cal.detector["min_area_frac"])
        finally:
            path.unlink(missing_ok=True)

    def test_explicit_zones_are_kept(self) -> None:
        image = make_background(320, 180)
        config = {
            "zones": {
                "floor": {
                    "polygon": [[0, 0.6], [1, 0.6], [1, 1], [0, 1]],
                    "accepts": ["note"],
                },
                "sky": {
                    "polygon": [[0, 0], [1, 0], [1, 0.6], [0, 0.6]],
                    "accepts": ["arc"],
                },
            },
            "judgement_line": [[0.1, 0.92], [0.9, 0.92]],
        }
        cal = calibrate(image, config=config)
        self.assertFalse(cal.inferred_zones)
        self.assertEqual(cal.zone("floor").accepts, ("note",))
        self.assertEqual(cal.zone("sky").accepts, ("arc",))

    def test_invalid_calibration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Calibration.from_dict({"zones": {"bad": [[0, 0], [1, 0]]}})
        with self.assertRaises(ValueError):
            Calibration.from_dict({
                "zones": {"floor": [[0, 0], [1, 0], [1, 2]]},
            })
        with self.assertRaises(ValueError):
            Calibration.from_dict({
                "palette": [{"name": "x", "rgb": [0, 0, 0], "tolerance": 0}],
            })

    def test_image_validation_is_explicit_rgb(self) -> None:
        image = np.zeros((10, 10), dtype=np.uint8)
        with self.assertRaises(ValueError):
            prepare_rgb(image)
        with self.assertRaises(ValueError):
            prepare_rgb(np.zeros((10, 10, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            prepare_rgb(np.full((10, 10, 3), np.nan, dtype=np.float32))
        float_rgb = np.ones((10, 10, 3), dtype=np.float32) * 0.5
        converted = prepare_rgb(float_rgb)
        self.assertEqual(converted.dtype, np.float32)
        self.assertAlmostEqual(float(converted[0, 0, 0]), 127.5, places=3)

    def test_real_game_preset_instantiates(self) -> None:
        preset = Path(__file__).parents[1] / "presets" / "grimheart_past2_1280x720.json"
        self.assertTrue(preset.exists())
        cal = load_calibration(preset)
        self.assertEqual(cal.detector["floor_mode"], "lanes")
        self.assertEqual(len(cal.detector["lane_edges_at_line"]), 5)
        self.assertEqual(cal.detector["lane_vanishing"], [0.5, 0.074])
        self.assertEqual(cal.detector["backend"], "auto")
        self.assertEqual(cal.detector["processing_max_width"], 320)
        from flyarcaea.perception import VisionPerceiver

        default_vision = VisionPerceiver()
        game_vision = VisionPerceiver(cal)
        self.assertEqual(default_vision.calibration.detector["floor_mode"], "palette")
        self.assertEqual(game_vision.calibration.detector["floor_mode"], "lanes")

    def test_auto_zones_follow_screenshot_aspect(self) -> None:
        fx = make_vision_fixture(frames=2, width=1280, height=720)
        cal = calibrate(fx.frames[0])
        self.assertEqual(cal.source["image_size_px"], [1280, 720])
        self.assertGreater(cal.zone("floor").polygon[0][1], 0.4)
        self.assertLess(cal.zone("floor").polygon[0][1], 0.7)


if __name__ == "__main__":
    unittest.main()
