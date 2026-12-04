from unittest import TestCase
from unittest.mock import patch

import numpy as np

from flyarcaea.perception.arc_preview import ArcPreviewCandidate
from flyarcaea.realtime.arc_visibility_replay import ArcVisibilityReplay, OwnedArc


def ribbon(x, top, bottom, *, color="cyan", area=3000):
    path = tuple((x, float(y)) for y in np.linspace(top, bottom, 30))
    return ArcPreviewCandidate(color, x, bottom, 0, path, area)


class ArcVisibilityReplayTests(TestCase):
    def setUp(self):
        with patch("flyarcaea.realtime.arc_visibility_replay.ArcPreviewExtractor") as extractor:
            self.visibility = ArcVisibilityReplay()
            self.extract = extractor.return_value.extract
        self.rgb = np.zeros((720, 1280, 3), np.uint8)
        self.stock = ribbon(.5, .10, .38)
        self.fresh = OwnedArc("arc_cyan", self.stock.centerline)
        self.missing = OwnedArc("arc_cyan")

    def update(self, pts_ms, candidates, owners):
        self.extract.return_value = candidates
        return self.visibility.update(self.rgb, pts_ms * 1_000_000, owners)

    def test_near_fragment_retains_original_owner_and_stops_at_end(self):
        near_tip = ribbon(.505, .22, .388)
        shallow_fragment = ribbon(.5, .10, .18)
        new_unrelated_arc = ribbon(.507, .10, .19, area=4000)
        self.assertEqual(self.update(10, [self.stock], {7: self.fresh}), {7})
        self.assertEqual(self.update(25, [near_tip, shallow_fragment], {7: self.missing}), {7})
        self.assertEqual(self.update(40, [new_unrelated_arc], {7: self.missing}), set())
        self.assertEqual(self.update(55, [new_unrelated_arc], {7: self.missing}), set())

    def test_same_depth_competition_and_multiple_owners_are_ambiguous(self):
        competitor = ribbon(.51, .14, .39)
        self.assertEqual(self.update(10, [self.stock], {7: self.fresh, 8: self.fresh}), set())
        self.assertEqual(self.update(25, [self.stock], {7: self.fresh}), {7})
        self.assertEqual(self.update(40, [self.stock, competitor], {7: self.missing}), set())
        self.assertEqual(self.update(55, [self.stock], {7: self.missing}), set())

    def test_requires_fresh_anchor_and_never_publishes_on_a_missing_frame(self):
        self.assertEqual(self.update(10, [self.stock], {7: self.missing}), set())
        self.assertEqual(self.update(25, [self.stock], {7: self.fresh}), {7})
        self.assertEqual(self.update(40, [], {7: self.missing}), set())
        self.assertEqual(self.update(55, [self.stock], {7: self.missing}), {7})
        self.assertEqual(self.update(110, [self.stock], {7: self.missing}), set())
        self.assertEqual(self.update(125, [self.stock], {7: self.fresh}), {7})
        self.assertEqual(self.update(140, [self.stock], {}), set())
        self.assertEqual(self.update(155, [self.stock], {7: self.missing}), set())

    def test_total_horizon_and_color_limit(self):
        self.assertEqual(self.update(10, [self.stock], {7: OwnedArc("arc_magenta", self.stock.centerline)}), set())
        self.assertEqual(self.update(25, [ribbon(.5, .10, .38, color="magenta")], {7: self.fresh}), set())
        self.assertEqual(self.update(40, [self.stock], {7: self.fresh}), {7})
        for pts_ms in range(80, 741, 40):
            with self.subTest(pts_ms=pts_ms):
                self.assertEqual(self.update(pts_ms, [self.stock], {7: self.missing}), {7})
        self.assertEqual(self.update(760, [self.stock], {7: self.missing}), set())

    def test_tentative_down_claim_requires_the_same_current_unique_component(self):
        distinct = ribbon(.65, .11, .36)
        nearby_competitor = ribbon(.51, .12, .39)
        self.assertEqual(self.update(10, [self.stock, distinct], {7: self.fresh}), {7})
        self.assertEqual(self.visibility.claim(10_000_000, "arc_cyan", self.stock.centerline), 7)
        self.assertIsNone(self.visibility.claim(9_000_000, "arc_cyan", self.stock.centerline))
        self.assertIsNone(self.visibility.claim(10_000_000, "arc_cyan", distinct.centerline))
        self.assertIsNone(self.visibility.claim(10_000_000, "arc_magenta", self.stock.centerline))
        self.assertEqual(self.update(25, [self.stock, nearby_competitor], {7: self.missing}), set())
        self.assertIsNone(self.visibility.claim(25_000_000, "arc_cyan", self.stock.centerline))
