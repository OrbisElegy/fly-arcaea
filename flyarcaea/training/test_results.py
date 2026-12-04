from pathlib import Path
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from .results import _glyph_score, _score, inspect_confirmation, inspect_results
from .templates import template


class RecognitionTests(unittest.TestCase):
    def test_score_accepts_result_digits_only(self):
        def word(text):
            return [{"text": text, "x": 510}]

        self.assertEqual(_score(word("oo'137'372")), 137_372)
        self.assertEqual(_score(word("00'000'000")), 0)
        self.assertIsNone(_score(word("HIGH SCORE")))
        self.assertIsNone(_score(word("07'335'6")))
        self.assertIsNone(_score(word("99'000'123")))

    def test_unknown_frame_has_no_result(self):
        with patch("flyarcaea.training.results.read_words") as reader:
            self.assertIsNone(inspect_results(np.zeros((720, 1280, 3), dtype=np.uint8)))
            reader.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows OCR")
    def test_be_there_live_result_with_incomplete_word_ocr(self):
        configured = os.environ.get("FLYARCAEA_BE_THERE_RESULT")
        if not configured or not Path(configured).is_file():
            self.skipTest("optional Be There result reference unavailable")
        if any(template(kind) is None for kind in ("score-digits", "grade-digits")):
            self.skipTest("optional score and grade digit atlases required")
        capture = Path(configured)
        frame = cv2.imread(str(capture), cv2.IMREAD_COLOR_RGB)
        self.assertEqual(inspect_results(frame), {
            "score": 4_267_943, "pure": 317, "far": 42, "lost": 433,
            "outcome": "TRACK LOST", "return_xy": (96, 679),
        })
        def word(text, x=10):
            return {"text": text, "x": x, "y": 22, "w": 20, "h": 12}

        # Omitted OCR counts can be read from the individual glyphs. When
        # both readers produce values a disagreement invalidates the frame.
        decoded = {"score": [word("04267943")], "pure": [], "far": [], "lost": [],
                   "back": [word("Back")], "outcome": [word("TRACK"), word("LOST", 80)]}
        with patch("flyarcaea.training.results.read_words", return_value=decoded):
            recovered = inspect_results(frame)
            self.assertEqual([recovered[key] for key in ("pure", "far", "lost")], [317, 42, 433])
            decoded["far"] = [word("2432")]
            self.assertIsNone(inspect_results(frame))
            decoded["far"] = []
            decoded["score"] = [word("04267944")]
            self.assertIsNone(inspect_results(frame))
        self.assertEqual(_glyph_score(frame), 4_267_943)
        frame[285:338, 480:547] = 0  # Remove the first score digit.
        self.assertIsNone(_glyph_score(frame))

    def test_speed_confirmation_requires_title_and_control(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        header = [{"text": "Note", "x": 519}, {"text": "Speed", "x": 635}]
        button = [{"text": "Set", "x": 614, "y": 607, "w": 54, "h": 28}]
        with patch("flyarcaea.training.results.read_words") as reader:
            for heading, control in (([], button), (header, []), (header, button * 2)):
                reader.return_value = {"heading": heading, "set": control}
                self.assertIsNone(inspect_confirmation(frame))
            reader.return_value = {"heading": header, "set": button}
            self.assertEqual(inspect_confirmation(frame), {
                "action": "confirm_note_speed", "start_xy": (641, 621),
            })

    @unittest.skipUnless(os.name == "nt", "Windows OCR")
    def test_recorded_result_totals_and_back(self):
        directory = Path(__file__).resolve().parents[2] / "output" / "emulator"
        examples = {
            "live-game-validation/after-first-run.png": (137372, 10, 0, 718),
            "live-game-progress-validation/after-second-run.png": (3654096, 261, 10, 457),
            "live-game-fence-validation/after-third-run.png": (6559510, 472, 11, 245),
            "live-arc-pause-validation/after-fourth-run.png": (7205165, 518, 13, 197),
            "live-retry-validation/after-retry-run.png": (7582939, 549, 6, 173),
            "live-arc-continuity-validation/after-continuity-run.png": (7335668, 529, 10, 189),
            "difficulty-ladder-20261201-213855/chartaudit-5-result.png": (0, 0, 0, 984),
        }
        available = [p for p in examples if (directory / p).exists()]
        if not available:
            self.skipTest("No local result captures")
        if any(template(kind) is None for kind in ("score-digits", "grade-digits")):
            self.skipTest("optional score and grade digit atlases required")
        for path in available:
            with self.subTest(path=path):
                img = cv2.imread(str(directory / path), cv2.IMREAD_COLOR_RGB)
                result = inspect_results(img)
                self.assertIsNotNone(result)
                self.assertEqual(tuple(result[name] for name in ("score", "pure", "far", "lost")),
                                 examples[path])
                self.assertEqual(result["outcome"], "TRACK LOST")
                self.assertTrue(55 <= result["return_xy"][0] <= 140)
                self.assertTrue(660 <= result["return_xy"][1] <= 697)
