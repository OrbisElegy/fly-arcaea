from hashlib import sha256
from pathlib import Path
from unittest import TestCase, mock

import cv2
import numpy as np

from . import selection
from .templates import SIZES, SELECTED, template, template_directory


def synthetic_template(name):
    # Draw test-only control textures and OpenCV digits independently from game art.
    if name in {"menu-digits", "level-2468"}:
        tiles = []
        for digit in ("0123456789" if name == "menu-digits" else "2468"):
            canvas = np.zeros((80, 80), np.uint8)
            cv2.putText(canvas, digit, (5, 62), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 6)
            x, y, w, h = cv2.boundingRect(canvas)
            tiles.append(cv2.resize(canvas[y:y+h, x:x+w], (26, 36)))
        return np.hstack(tiles)
    w, h = SIZES[name]
    rng = np.random.default_rng(tuple(SIZES).index(name))
    pattern = rng.integers(12, 193, size=(h // 3, w // 3), dtype=np.uint8)
    return cv2.resize(pattern, (w, h), interpolation=cv2.INTER_NEAREST)


class TestMenu(TestCase):
    def fixture(self, *, start=True, random=True):
        rgb = np.full((720, 1280, 3), 224, np.uint8)

        def stamp(name, x, y):
            asset = selection._template(name)
            h, w = asset.shape
            rgb[y:y+h, x:x+w] = asset[:, :, None]

        stamp("menu-past", 31, 109)
        stamp("menu-present", 125, 109)
        stamp("pack-header", 606, 80)
        if random:
            stamp("random-button", 1184, 575)
        if start:
            stamp("selected-start", 912, 310)
            sx, sy = 980, 329
            x, y = sx - 128, sy
            rgb[y-34:y+35, x-37:x+56] = (32, 153, 200)
            atlas = np.hsplit(selection._template("menu-digits"), 10)
            for digit, offset, width in [(1, -32, 10), (0, -16, 23)]:
                glyph = cv2.resize(atlas[digit], (width, 34)) > 150
                patch = rgb[y-20:y+20, x+offset-3:x+offset+width+3]
                ink = np.pad(glyph.astype(np.uint8), 3)
                patch[cv2.dilate(ink, np.ones((5, 5), np.uint8)).astype(bool)] = (50, 28, 40)
                patch[ink.astype(bool)] = 233
            rgb[y-20:y-16, x+11:x+29] = 233
            rgb[y-27:y-9, x+18:x+22] = 233
            rgb[76:109, 21:78] = (32, 100, 120)
            for digit, left, width in [(1, 29, 8), (0, 42, 16)]:
                glyph = cv2.resize(atlas[digit], (width, 24)) > 145
                rgb[81:105, left:left+width][glyph] = 233
            rgb[92:95, 61:74] = 233
            rgb[87:100, 66:69] = 233
        return rgb

    def test_selected_row_includes_plus_and_native_coordinates(self):
        self.enterContext(mock.patch.object(selection, "_template", side_effect=synthetic_template))
        rgb = self.fixture()
        native = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        with mock.patch.object(selection, "read_words", return_value={
            "level": [], "title": [{"text": "Sample", "x": 894, "w": 70, "h": 18}],
        }):
            result = selection.inspect_selection(native)
        self.assertEqual(result, {
            "random_xy": [900, 446], "start_xy": [735, 247], "title": "Sample",
            "difficulty_class": "PST", "display_level": "10+",
        })

    def test_collapsed_list_does_not_assign_left_panel_to_chart(self):
        self.enterContext(mock.patch.object(selection, "_template", side_effect=synthetic_template))
        with mock.patch.object(selection, "read_words", side_effect=AssertionError):
            result = selection.inspect_selection(self.fixture(start=False))
        self.assertEqual(result["random_xy"], [1200, 595])
        self.assertIsNone(result["start_xy"])
        self.assertIsNone(result["difficulty_class"])
        self.assertIsNone(result["title"])

    def test_glyph_can_be_hidden_and_non_menu_is_rejected(self):
        self.enterContext(mock.patch.object(selection, "_template", side_effect=synthetic_template))
        self.assertIsNone(selection.inspect_selection(self.fixture(random=False),
                                                    read_chart=False)["random_xy"])
        self.assertIsNone(selection.inspect_selection(np.zeros((720, 1280, 3), np.uint8)))

    def test_captured_superscript_and_plain_seven_require_matching_badges(self):
        # Minimal native-pixel crops from two rounds. Singularity has a superscript
        # on its selected row and a baseline suffix on the small PRESENT diamond.
        # Be There has the same digit without either suffix.
        path = template_directory() / "fixtures" / "present-level-suffix.png"
        if not path.is_file() or any(template(name) is None for name in (*SELECTED, "random-button", "level-2468")):
            self.skipTest("optional original badge fixture and matching menu templates required")
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        badges = [image[y:y+69, :93] for y in (0, 69)]
        legends = [image[y:y+33, 93:] for y in (0, 69)]
        for row_index, left_index, expected in [(0, 0, "7+"), (1, 1, "7"),
                                                (0, 1, None), (1, 0, None)]:
            with self.subTest(row=row_index, left=left_index):
                rgb = self.fixture()
                rgb[295:364, 815:908] = badges[row_index]
                rgb[76:109, 134:191] = legends[left_index]
                with mock.patch.object(selection, "read_words", return_value={
                    "level": [], "title": [{"text": "Song", "h": 20, "w": 41, "x": 891}],
                }):
                    result = selection.inspect_selection(rgb)
                self.assertEqual(result["difficulty_class"], "PRE")
                self.assertEqual(result["display_level"], expected)

    def test_optional_captured_menus(self):
        if any(template(name) is None for name in (*SELECTED, "random-button", "level-2468")):
            self.skipTest("optional original menu templates required")
        base = Path(__file__).resolve().parents[2] / "output" / "training-inspect"
        checked = 0
        for name, digest, title, difficulty, level in [
                ("operator-after-random", "155b820b2393cfb8d6f90398f32e4b2740f368cd034eb7e9c338dbd0d4e32731",
                 "Chelsea", "PRE", "6"),
                ("selection-initial", "71dd71e3261dab56a274597508b834c147dfcffdbbafd3b0a172b4a4c5a1dde1",
                 "Cyaegha", "PRE", "8")]:
            path = base / (name + ".png")
            if not path.exists() or sha256(path.read_bytes()).hexdigest() != digest:
                continue
            with self.subTest(name=name):
                rgb = cv2.imread(str(path))[:, :, ::-1]
                row = selection.inspect_selection(rgb)
                self.assertEqual((row["title"], row["difficulty_class"], row["display_level"]),
                                 (title, difficulty, level))
                checked += 1
        if not checked:
            self.skipTest("reference operator captures unavailable")
