from types import SimpleNamespace
import unittest

from flyarcaea.perception.arc_preview import ArcPreviewCandidate
from flyarcaea.realtime.arc_preview import ArcPreviewFrame, associate_arc_preview
from flyarcaea.realtime.control import ContactController
from flyarcaea.realtime.fusion import AudioFusion
from flyarcaea.realtime.tests.test_realtime import _clock, _frame, _target


def _detail(track_id, x, color="arc_cyan", misses=0):
    return SimpleNamespace(track_id=track_id, color=color, hits=4, misses=misses,
                           touch_path=((x, .09), (x, .19), (x, .40)))


def _candidate(x, color="cyan"):
    return ArcPreviewCandidate(color, x, .18, 0.0, tuple((x, y) for y in (.10, .12, .14, .16, .18)), 600)


def _preview(pts, *candidates):
    return ArcPreviewFrame(pts, candidates, lambda candidate, _: (candidate.x + .1, .42))


class ArcPreviewAssociationTests(unittest.TestCase):
    def test_same_color_and_geometry_are_required_even_when_another_candidate_is_first(self):
        geometry = (_candidate(.40, "magenta"), _candidate(.51), _candidate(.401))
        tracks = [_detail(1, .40), _detail(2, .51)]
        result = associate_arc_preview(_preview(5, *geometry), tracks)
        self.assertIs(geometry[2], result[1].candidate)
        self.assertIs(geometry[1], result[2].candidate)

    def test_competing_same_color_identity_abstains_and_no_match_is_reused_after_miss(self):
        candidate = _candidate(.50)
        first, crossing = _detail(1, .50), _detail(2, .505)
        result = associate_arc_preview(_preview(5, candidate), [first, crossing])
        self.assertEqual(["ambiguous_geometry", "ambiguous_geometry"], [result[i].reason for i in (1, 2)])
        self.assertTrue(all(match.candidate is None for match in result.values()))
        first.misses = 1
        result = associate_arc_preview(_preview(6, candidate), [first, crossing])
        self.assertNotIn(1, result)
        self.assertIs(candidate, result[2].candidate)

    def test_same_column_without_enough_overlapping_ribbon_abstains(self):
        visible = _detail(1, .40)
        visible.touch_path = ((.40, .16), (.40, .30))
        result = associate_arc_preview(_preview(5, _candidate(.4)), [visible])
        self.assertEqual("geometry_unconfirmed", result[1].reason)

    def test_profile_can_abstain_even_at_a_positive_horizon(self):
        frame = ArcPreviewFrame(1_000_000_000, (_candidate(.4),), lambda *_: None)
        match = associate_arc_preview(frame, [_detail(1, .4)])[1]
        output = frame.describe(match, 1, "arc_cyan", (.4, .4), 1_145_000_000)
        self.assertEqual(145.0, output["lead_ms"])
        self.assertIsNone(output["predicted_xy"])
        self.assertEqual("no_calibrated_position", output["reason"])

    def test_only_fresh_moves_of_an_already_down_pointer_get_shadow_coordinates(self):
        controller = ContactController(_clock(), move_interval_ms=1, move_lead_ms=145)
        fusion = AudioFusion()
        pts = 1_000_000_000
        target = _target(6, "arc", .05, x=.4, y=.40)
        target.color = "arc_cyan"
        detail = _detail(6, .40)
        candidate = _candidate(.401)

        [down] = controller.update(_frame(pts, [target], arcs=[detail]), fusion, pts + 2_000_000,
                                   arc_preview=_preview(pts, candidate))
        self.assertEqual("down", down.phase)
        self.assertIsNone(down.arc_preview)
        controller.observe_due(pts + 2_000_000)
        controller.confirm_down(down.contact_id, pts + 2_000_000)

        fresh = pts + 40_000_000
        [move] = controller.update(_frame(fresh, [target], arcs=[detail]), fusion, fresh + 2_000_000,
                                   arc_preview=_preview(fresh, candidate))
        self.assertEqual((.4, .4), (move.x, move.y))
        self.assertEqual((.501, .42), move.arc_preview["predicted_xy"])
        self.assertEqual(fresh, move.arc_preview["source_pts_ns"])
        self.assertEqual(move.target_media_ns, move.arc_preview["target_pts_ns"])
        self.assertEqual(145.0, move.arc_preview["lead_ms"])
        self.assertEqual(down.contact_id, move.contact_id)

        following = fresh + 40_000_000
        [next_move] = controller.update(_frame(following, [target], arcs=[detail]), fusion, following + 2_000_000,
                                        arc_preview=_preview(fresh, candidate))
        self.assertIsNone(next_move.arc_preview)
        self.assertEqual(1, controller.counts["arc_preview_stale_source"])
        detail.misses = 1
        unseen = following + 40_000_000
        self.assertEqual([], controller.update(_frame(unseen, [target], arcs=[detail]), fusion, unseen + 2_000_000,
                                               arc_preview=_preview(unseen, candidate)))
        self.assertEqual("canceled", next_move.status)
        self.assertTrue(controller.contacts[down.contact_id].active)
