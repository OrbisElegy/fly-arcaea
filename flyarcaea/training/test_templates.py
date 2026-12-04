import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from .__main__ import main
from .results import inspect_results
from .selection import inspect_selection
from .templates import ENVIRONMENT, FEATURES, SIZES, template, template_status


class OptionalTemplatesTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        self.enterContext(patch.dict(os.environ, {ENVIRONMENT: directory}))

    def write_image(self, name, image):
        ok, png = cv2.imencode(".png", image)
        self.assertTrue(ok)
        (self.directory / (name + ".png")).write_bytes(png.tobytes())

    def test_inspect_empty_directory_and_device_free_status(self):
        self.assertIsNone(inspect_selection(np.zeros((720, 1280, 3), np.uint8)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["template-status"]), 0)
        report = json.loads(out.getvalue())
        self.assertEqual(set(report["files"].values()), {"missing"})
        self.assertFalse(any(report["features"].values()))

    def test_partial_templates_and_replaced_atlas(self):
        for name in FEATURES["menu_screen"]:
            width, height = SIZES[name]
            self.write_image(name, np.indices((height, width)).sum(axis=0).astype(np.uint8))
        self.write_image("grade-digits", np.zeros((44, 320), np.uint8))
        self.write_image("menu-digits", np.zeros((26, 360), np.uint8))
        (self.directory / "score-digits.png").write_bytes(b"invalid PNG")
        report = template_status()
        self.assertTrue(report["features"]["menu_screen"])
        self.assertFalse(report["features"]["random_control"])
        for name in ("grade-digits", "menu-digits", "score-digits"):
            self.assertEqual(report["files"][name + ".png"], "invalid")
        image = (np.indices((44, 320)).sum(axis=0) % 255).astype(np.uint8)
        self.write_image("grade-digits", image)
        np.testing.assert_array_equal(template("grade-digits"), image)
        self.assertTrue(template_status()["features"]["result_grade_glyphs"])

    def test_missing_menu_templates_abort_before_batch_or_device(self):
        out = io.StringIO()
        with patch("flyarcaea.training.session.StatusSession") as status, contextlib.redirect_stdout(out):
            self.assertEqual(main(["run", "--inject", "--repeat-current"]), 1)
            status.assert_not_called()
        message = json.loads(out.getvalue())["error"]
        self.assertIn("menu-digits.png (missing)", message)
        self.assertNotIn("random-button.png", message)

    def test_without_digit_templates_complete_ocr_still_required(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for x in range(480, 640, 20):
            frame[290:332, x:x+12] = 255
        for y in (535, 571, 608):
            frame[y-6:y+7, 677:686] = 255

        def words(value):
            return [{"text": value, "x": 95, "y": 110, "w": 15, "h": 15}]

        readings = {key: words(value) for key, value in {
            "outcome": "TRACK LOST", "back": "Back", "score": "04267943",
            "pure": "23172", "far": "2422", "lost": "24332",
        }.items()}
        with patch("flyarcaea.training.results.SceneAnchors") as anchors, \
                patch("flyarcaea.training.results.read_words", return_value=readings):
            anchors.return_value.analyze.return_value.results = True
            result = inspect_results(frame)
            self.assertEqual([result[key] for key in ("score", "pure", "far", "lost")],
                             [4_267_943, 317, 42, 433])
            readings["far"] = []
            self.assertIsNone(inspect_results(frame))
