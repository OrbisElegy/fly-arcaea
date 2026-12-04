from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from flyarcaea.perception.arc_preview import (
    ArcPreview,
    ArcPreviewCandidate,
    ArcPreviewExtractor,
    ArcPreviewModel,
    ArcPreviewProfile,
)
from flyarcaea.perception.vision import opencv_available


def _profile(*, requires_background: bool = False) -> ArcPreviewProfile:
    return ArcPreviewProfile(
        (
            ArcPreviewModel(240, (0, 0, 0), (1, 1, 1), (2, 0, 0), 700, 312),
            ArcPreviewModel(120, (0, 0, 0), (1, 1, 1), (1, 0, 0), 600, 300),
        ),
        requires_background=requires_background,
    )


class ArcPreviewProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = ArcPreviewCandidate(
            "cyan", 0.55, 0.16, 0.25, ((0.54, 0.15), (0.551, 0.16)), 300
        )

    def test_profile_predicts_and_round_trips_without_extrapolation(self) -> None:
        profile = _profile()
        self.assertEqual(ArcPreviewProfile.from_dict(json.loads(json.dumps(profile.to_dict()))), profile)
        self.assertAlmostEqual(profile.predict(self.candidate, 120)[0], 664 / 1280)
        self.assertAlmostEqual(profile.predict(self.candidate, 180)[0], 746 / 1280)
        self.assertAlmostEqual(profile.predict(self.candidate, 180)[1], 306 / 720)
        self.assertAlmostEqual(profile.predict(self.candidate, 240)[0], 828 / 1280)
        for lead in (0, 119.9, 240.1, float("nan"), float("inf")):
            self.assertIsNone(profile.predict(self.candidate, lead))
        self.assertIsNone(profile.predict(replace(self.candidate, roi=(365, 43, 910, 145)), 180))

    def test_profile_abstains_on_spatial_predictions_outside_the_frame(self) -> None:
        model = ArcPreviewModel(120, (0, 0, 0), (1, 1, 1), (40, 0, 0), 600, 300)
        profile = ArcPreviewProfile((model,))
        self.assertIsNone(profile.predict(self.candidate, 120))
        self.assertIsNone(profile.predict(self.candidate, 121))

    def test_vertical_weights_round_trip_and_can_predict_ground_height(self) -> None:
        high = ArcPreviewModel(120, (0, 0, 0), (1, 1, 1), (0, 0, 0), 600, 350, (0, 0, 1))
        low = ArcPreviewModel(240, (0, 0, 0), (1, 1, 1), (0, 0, 0), 650, 575, (0, 0, -1))
        profile = ArcPreviewProfile.from_dict(ArcPreviewProfile((high, low)).to_dict())
        self.assertAlmostEqual(profile.predict(self.candidate, 120)[1], 320.2 / 720)
        self.assertAlmostEqual(profile.predict(self.candidate, 180)[1], 462.5 / 720)
        self.assertAlmostEqual(profile.predict(self.candidate, 240)[1], 604.8 / 720)
        bad = ArcPreviewProfile((replace(low, y_weights=(4, 0, 0)),))
        self.assertIsNone(bad.predict(self.candidate, 240))

    def test_invalid_geometry_and_profiles_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.candidate, slope_dx_dy=float("inf"))
        with self.assertRaises(ValueError):
            replace(self.candidate, centerline=((0.54, -0.1), (0.551, 0.16)))
        profile = _profile().to_dict()
        profile["models"][0]["scale"][1] = 0
        with self.assertRaises(ValueError):
            ArcPreviewProfile.from_dict(profile)
        with self.assertRaises(ValueError):
            ArcPreviewProfile.from_dict({"schema_version": 2})
        profile = _profile().to_dict()
        profile["models"][1]["lead_ms"] = profile["models"][0]["lead_ms"]
        with self.assertRaises(ValueError):
            ArcPreviewProfile.from_dict(profile)

    def test_centerline_abstains_outside_measurements_or_across_gaps(self) -> None:
        self.assertAlmostEqual(self.candidate.x_at(0.155), 0.5455)
        self.assertIsNone(self.candidate.x_at(0.149))
        self.assertIsNone(self.candidate.x_at(float("inf")))
        split = replace(self.candidate, centerline=((0.51, 0.10), (0.551, 0.16)))
        self.assertIsNone(split.x_at(0.12))


@unittest.skipUnless(opencv_available(), "Arc preview inference needs optional OpenCV")
class ArcPreviewExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((720, 1280, 3), 223, dtype=np.uint8)

    @staticmethod
    def add_ribbon(frame: np.ndarray, x: int, y0: int, y1: int, color: tuple[int, int, int]) -> None:
        for y in range(y0, y1):
            center = x + (y - y0) // 2
            frame[y, center - 12:center + 13] = color

    def test_all_components_are_returned_with_native_geometry_and_pts(self) -> None:
        self.add_ribbon(self.frame, 425, 50, 110, (32, 180, 200))
        self.add_ribbon(self.frame, 520, 65, 145, (26, 174, 200))
        self.add_ribbon(self.frame, 740, 55, 128, (208, 137, 210))
        self.frame[200:395, 350:900] = (218, 40, 220)
        extractor = ArcPreviewExtractor()
        candidates = extractor.extract(self.frame, frame_pts_ns=123456)
        self.assertEqual([c.color for c in candidates], ["cyan", "magenta", "cyan"])
        self.assertEqual([c.frame_pts_ns for c in candidates], [123456] * 3)
        self.assertEqual(candidates[0].y, 144 / 720)
        self.assertAlmostEqual(candidates[0].x, 559 / 1280, delta=0.001)
        self.assertAlmostEqual(candidates[0].slope_dx_dy, 0.5 * 720 / 1280, delta=0.01)
        self.assertAlmostEqual(candidates[0].x_at(100.5 / 720), 537.5 / 1280, delta=0.001)
        self.assertIsNone(candidates[0].x_at(301 / 720))
        self.assertEqual(extractor.extract(self.frame[::2, ::2]), ())
        self.assertEqual(extractor.extract(self.frame, frame_pts_ns=-1), ())

    def test_explicit_background_suppresses_static_cyan_but_preserves_new_ribbon(self) -> None:
        self.add_ribbon(self.frame, 425, 50, 125, (32, 180, 200))
        reference = self.frame.copy()
        extractor = ArcPreviewExtractor(background_rgb=reference)
        reference.fill(0)
        self.assertEqual(len(ArcPreviewExtractor().extract(self.frame)), 1)
        self.assertEqual(extractor.extract(self.frame), ())
        self.add_ribbon(self.frame, 565, 58, 144, (26, 174, 200))
        candidates = extractor.extract(self.frame)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].color, "cyan")
        self.assertGreater(candidates[0].x_at(120 / 720), 0.4)

    def test_background_is_explicit_and_its_file_hash_is_checked(self) -> None:
        import cv2

        profile = _profile(requires_background=True)
        with self.assertRaises(ValueError):
            ArcPreview(profile)
        with self.assertRaises(ValueError):
            ArcPreview(profile, background_rgb=self.frame[:, :300])
        with TemporaryDirectory(prefix="fly-arcaea-preview-") as folder:
            reference_path = Path(folder) / "reference.png"
            profile_path = Path(folder) / "profile.json"
            self.add_ribbon(self.frame, 425, 50, 125, (32, 180, 200))
            bgr = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".png", bgr)
            self.assertTrue(ok)
            reference_path.write_bytes(encoded.tobytes())
            profile = replace(profile, background_sha256=sha256(encoded).hexdigest())
            profile_path.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
            preview = ArcPreview.from_files(profile_path, reference_path)
            self.assertEqual(preview.observe(self.frame, 2000000), ())
            self.add_ribbon(self.frame, 565, 58, 144, (26, 174, 200))
            self.assertEqual(len(preview.observe(self.frame, 2000000)), 1)
            self.assertEqual(preview.observe(self.frame, -1), ())
            reference_path.write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ArcPreview.from_files(profile_path, reference_path)


if __name__ == "__main__":
    unittest.main()
