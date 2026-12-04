from __future__ import annotations

from collections import deque
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from flyarcaea.perception.calibration import Calibration, load_calibration
from flyarcaea.perception.synthetic import (
    draw_disc,
    make_background,
    make_vision_fixture,
    synthetic_calibration,
)
from flyarcaea.perception.vision import VisionPerceiver, _Detection, _TrackState


def _feed(perceiver: VisionPerceiver, fixture, count: int | None = None):
    result = None
    frame_count = len(fixture) if count is None else count
    for frame, pts in zip(fixture.frames[:frame_count], fixture.pts_ns[:frame_count]):
        result = perceiver.process(frame, pts)
    assert result is not None
    return result


def _arc_frame(*centres: int) -> np.ndarray:
    frame = np.full((180, 320, 3), 24, dtype=np.uint8)
    for centre in centres:
        for row in range(22, 70):
            x = centre + (row - 46) // 4
            frame[row, x - 2:x + 3] = (240, 65, 125)
    return frame


def _arc_recovery_perceiver(reacquire_s: float = 0.30) -> VisionPerceiver:
    calibration = Calibration.from_dict({
        "palette": [{"name": "arc_magenta", "rgb": (240, 65, 125), "kind": "arc"}],
        "detector": {
            "backend": "numpy",
            "max_track_misses": 3,
            "arc_reacquire_s": reacquire_s,
            "arc_active_target": True,
            "min_target_confidence": 0.0,
        },
    })
    return VisionPerceiver(calibration)


def _arc_path_detection(path):
    return _Detection(kind="arc", xy=(0.55, 0.31), bbox=(0.35, 0.21, 0.75, 0.36),
                      area=300, color="arc_magenta", color_index=1, zone="sky",
                      elongation=4.0, fill=0.4, confidence=1.0, component_index=1,
                      points=path)


class VisionTests(unittest.TestCase):
    def test_calibrated_floor_vacancy_requires_unoccupied_visible_pixels(self) -> None:
        preset = Path(__file__).resolve().parents[1] / "presets" / "grimheart_past2_1280x720.json"
        calibration = load_calibration(preset)
        vision = VisionPerceiver(calibration)
        game = np.full((180, 320, 3), 238, dtype=np.uint8)
        game[150:155, 24:296] = (80, 66, 97)  # dynamically fitted dark line
        game[155:157, 24:296] = (228, 182, 221)  # decorative stripe

        self.assertEqual(vision.process(game, 0).clear_floor_lanes, (0, 1, 2, 3))

        fragment = game.copy()
        fragment[146:148, 115:119] = (120, 200, 225)
        result = vision.process(fragment, 100_000_000)
        self.assertFalse(result.notes)
        self.assertEqual(result.clear_floor_lanes, (0, 2, 3))

        tap = game.copy()
        tap[139:150, 177:218] = (120, 200, 225)
        result = vision.process(tap, 200_000_000)
        self.assertTrue(any(note.lane == 2 and note.kind == "note" for note in result.notes))
        self.assertEqual(result.clear_floor_lanes, (0, 1, 3))

        occupied = game.copy()
        occupied[141:150, 24:296] = (120, 200, 225)
        self.assertEqual(VisionPerceiver(calibration).process(occupied, 0).clear_floor_lanes, ())

        striped = game.copy()
        striped[138:150, 24:296] = (228, 182, 221)
        result = VisionPerceiver(calibration).process(striped, 0)
        self.assertGreaterEqual(result.line_confidence, 0.65)
        self.assertIsNone(result.clear_floor_lanes)

        hold = game.copy()
        for y in range(75, 151):
            depth = (y / 180 - 0.074) / (0.852 - 0.074)
            left = round((0.5 + (0.0742 - 0.5) * depth) * 320)
            right = round((0.5 + (0.2891 - 0.5) * depth) * 320)
            hold[y, left:right] = (120, 200, 225)
        for index in range(3, 9):
            result = vision.process(hold, index * 100_000_000)
            self.assertEqual(result.clear_floor_lanes, (1, 2, 3))
        self.assertTrue(any(note.lane == 0 and note.hold_active for note in result.notes))
        self.assertEqual(vision.process(game, 900_000_000).clear_floor_lanes, (1, 2, 3))
        for index in range(10, 14):
            result = vision.process(game, index * 100_000_000)
        self.assertEqual(result.clear_floor_lanes, (0, 1, 2, 3))

        no_line = vision.process(np.full_like(game, 238), 1_400_000_000)
        self.assertLess(no_line.line_confidence, 0.65)
        self.assertIsNone(no_line.clear_floor_lanes)

    def setUp(self) -> None:
        self.fixture = make_vision_fixture(frames=50, include_arc=True)
        self.calibration = synthetic_calibration(self.fixture.frames[0])
        self.perceiver = VisionPerceiver(self.calibration)

    def test_note_and_arc_detected_with_eta(self) -> None:
        frame = _feed(self.perceiver, self.fixture)
        self.assertGreaterEqual(len(frame.notes), 1)
        self.assertGreaterEqual(len(frame.arcs), 1)
        note = frame.notes[0]
        self.assertGreater(note.track_id, 0)
        self.assertEqual(note.color, "pink")
        self.assertAlmostEqual(note.xy[0], 0.5, delta=0.02)
        self.assertGreater(note.velocity[1], 0.3)
        self.assertIsNotNone(note.eta_s)
        assert note.eta_s is not None
        expected_eta = (0.90 - note.xy[1]) / note.velocity[1]
        self.assertAlmostEqual(note.eta_s, expected_eta, delta=0.10)
        self.assertGreater(note.confidence, 0.3)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in note.bbox))

        self.assertTrue(frame.targets)
        target = frame.targets[0]
        self.assertEqual(target.track_id, note.track_id)
        self.assertAlmostEqual(target.target_xy[1], 0.90, delta=0.005)

        arc = frame.arcs[0]
        self.assertGreaterEqual(len(arc.touch_path), 3)
        self.assertGreaterEqual(len(arc.points), 3)
        self.assertEqual(arc.color, "violet")
        # The ordered touch path points from the far end toward the line.
        from flyarcaea.perception.vision import _distance_to_line

        line = self.calibration.judgement_line
        self.assertLessEqual(
            _distance_to_line(arc.touch_path[-1], line)[0],
            _distance_to_line(arc.touch_path[0], line)[0] + 1e-9,
        )

    def test_eta_decreases_causally(self) -> None:
        etas: list[float] = []
        for frame, pts in zip(self.fixture.frames, self.fixture.pts_ns):
            result = self.perceiver.process(frame, pts)
            if result.targets:
                eta = result.targets[0].eta_s
                assert eta is not None
                etas.append(eta)
        self.assertGreater(len(etas), 20)
        self.assertLess(etas[-1], etas[0] - 1.0)
        # All ETA changes are consistent with elapsed PTS; no future rewinding.
        for earlier, later in zip(etas, etas[1:]):
            self.assertLess(later, earlier + 0.06)

    def test_crossing_arcs_keep_their_color_and_track_id(self) -> None:
        magenta = (240, 65, 125)
        cyan = (65, 200, 230)
        calibration = Calibration.from_dict({
            "palette": [
                {"name": "arc_magenta", "rgb": magenta, "kind": "arc"},
                {"name": "arc_cyan", "rgb": cyan, "kind": "arc"},
            ],
            "detector": {
                "backend": "numpy",
                "max_track_distance_frac": 0.10,
                "min_track_hits": 1,
            },
        })
        vision = VisionPerceiver(calibration)

        def crossing_frame(left_color, right_color):
            frame = np.full((180, 320, 3), 24, dtype=np.uint8)
            for row in range(22, 70):
                offset = (row - 46) // 4
                left, right = 143 + offset, 177 - offset
                frame[row, left - 3:left + 4] = left_color
                frame[row, right - 3:right + 4] = right_color
            return frame

        before = vision.process(crossing_frame(magenta, cyan), 0)
        after = vision.process(crossing_frame(cyan, magenta), 32_000_000)
        before_ids = {arc.color: arc.track_id for arc in before.arcs}
        after_ids = {arc.color: arc.track_id for arc in after.arcs}
        self.assertEqual(set(before_ids), {"arc_magenta", "arc_cyan"})
        self.assertEqual(after_ids, before_ids)
        self.assertTrue(all(arc.hits == 2 and arc.misses == 0 for arc in after.arcs))

    def test_arc_reacquires_same_curve_within_bounded_gap(self) -> None:
        vision = _arc_recovery_perceiver()
        vision.process(_arc_frame(160), 0)
        initial = vision.process(_arc_frame(160), 40_000_000)
        arc_id = initial.arcs[0].track_id
        self.assertEqual([target.track_id for target in initial.targets], [arc_id])

        for pts_ms in (80, 120, 160, 200):
            gap = vision.process(_arc_frame(), pts_ms * 1_000_000)
            self.assertFalse(gap.vanished)
        self.assertEqual(gap.arcs[0].misses, 4)
        self.assertFalse(gap.targets)

        recovered = vision.process(_arc_frame(163), 240_000_000)
        self.assertEqual(len(recovered.arcs), 1)
        self.assertEqual(recovered.arcs[0].track_id, arc_id)
        self.assertEqual(recovered.arcs[0].hits, 3)
        self.assertEqual(recovered.arcs[0].misses, 0)

    def test_sky_ribbon_keeps_its_nearby_head_when_depth_order_flips(self) -> None:
        initial = ((0.37, 0.32), (0.46, 0.316), (0.55, 0.311), (0.64, 0.307), (0.72, 0.308))
        reversed_depth = ((0.372, 0.31), (0.46, 0.311), (0.55, 0.313), (0.64, 0.316), (0.735, 0.323))
        shifted_endpoint = ((0.442, 0.31), (0.51, 0.311), (0.58, 0.313), (0.65, 0.316), (0.735, 0.323))
        different_curve = ((0.372, 0.31), (0.46, 0.24), (0.55, 0.23), (0.64, 0.24), (0.735, 0.323))

        for path, elapsed_ms, expected in (
            (reversed_depth, 42, reversed_depth[0]),
            (shifted_endpoint, 42, shifted_endpoint[0]),
            (reversed_depth, 90, reversed_depth[-1]),
            (different_curve, 42, different_curve[-1]),
        ):
            with self.subTest(elapsed_ms=elapsed_ms, path=path):
                vision = _arc_recovery_perceiver()
                image = _arc_frame()
                observations = [([_arc_path_detection(initial)], 0), ([_arc_path_detection(path)], 0)]
                with patch.object(vision, "_components", side_effect=observations):
                    before = vision.process(image, 0)
                    after = vision.process(image, elapsed_ms * 1_000_000)
                self.assertEqual(initial[0], before.arcs[0].target_xy)
                self.assertEqual(before.arcs[0].track_id, after.arcs[0].track_id)
                self.assertEqual(expected, after.arcs[0].touch_path[-1])
                self.assertEqual(expected, after.targets[0].target_xy)

    def test_sky_ribbon_recovers_its_head_after_occlusion_only_for_a_unique_curve(self) -> None:
        initial = ((0.37, 0.32), (0.46, 0.316), (0.55, 0.311), (0.64, 0.307), (0.72, 0.308))
        returned = ((0.372, 0.31), (0.46, 0.311), (0.55, 0.313), (0.64, 0.316), (0.735, 0.323))
        nearby = tuple((x, y + 0.008) for x, y in returned)
        for paths in ((returned,), (returned, nearby)):
            with self.subTest(returning_candidates=len(paths)):
                vision = _arc_recovery_perceiver()
                blank = _arc_frame()
                original = [_arc_path_detection(initial)]
                recovered = [_arc_path_detection(path) for path in paths]
                observations = [(original, 0)] * 2 + [([], 0)] * 4 + [(recovered, 0)]
                with patch.object(vision, "_components", side_effect=observations):
                    vision.process(blank, 0)
                    before = vision.process(blank, 40_000_000)
                    for pts_ms in (80, 120, 160, 200):
                        missing = vision.process(blank, pts_ms * 1_000_000)
                    after = vision.process(blank, 240_000_000)
                self.assertEqual(4, missing.arcs[0].misses)
                track_id = before.arcs[0].track_id
                if len(paths) == 1:
                    self.assertEqual([track_id], [arc.track_id for arc in after.arcs])
                    self.assertEqual(returned[0], after.arcs[0].touch_path[-1])
                    self.assertEqual(returned[0], after.targets[0].target_xy)
                else:
                    visible = [arc.track_id for arc in after.arcs if not arc.misses]
                    self.assertEqual(2, len(visible))
                    self.assertNotIn(track_id, visible)

    def test_arc_reacquire_skips_ambiguous_shapes_in_both_directions(self) -> None:
        for initial_centres, returning_centres in (
            ((160,), (154, 166)),
            ((154, 166), (160,)),
        ):
            with self.subTest(initial=initial_centres, returning=returning_centres):
                vision = _arc_recovery_perceiver()
                vision.process(_arc_frame(*initial_centres), 0)
                initial = vision.process(_arc_frame(*initial_centres), 40_000_000)
                old_ids = {arc.track_id for arc in initial.arcs}
                self.assertEqual(len(old_ids), len(initial_centres))
                for pts_ms in (80, 120, 160, 200):
                    vision.process(_arc_frame(), pts_ms * 1_000_000)

                after = vision.process(_arc_frame(*returning_centres), 240_000_000)
                visible_ids = {arc.track_id for arc in after.arcs if arc.misses == 0}
                self.assertEqual(len(visible_ids), len(returning_centres))
                self.assertTrue(visible_ids.isdisjoint(old_ids))

    def test_arc_reacquire_expires_and_does_not_reuse_id(self) -> None:
        vision = _arc_recovery_perceiver()
        vision.process(_arc_frame(160), 0)
        initial = vision.process(_arc_frame(160), 40_000_000)
        arc_id = initial.arcs[0].track_id
        for pts_ms in (80, 120, 160, 200, 240, 280, 320):
            before_timeout = vision.process(_arc_frame(), pts_ms * 1_000_000)
            self.assertFalse(before_timeout.vanished)
        after_timeout = vision.process(_arc_frame(160), 360_000_000)
        self.assertEqual([arc.track_id for arc in after_timeout.vanished], [arc_id])
        self.assertEqual(len(after_timeout.arcs), 1)
        self.assertNotEqual(after_timeout.arcs[0].track_id, arc_id)

    def test_arc_reacquire_time_limit_also_applies_with_few_misses(self) -> None:
        for reacquire_s, return_ms, expired in (
            (0.30, 340, False),
            (0.30, 341, True),
            (0.0, 341, False),
        ):
            with self.subTest(reacquire_s=reacquire_s, return_ms=return_ms):
                vision = _arc_recovery_perceiver(reacquire_s)
                vision.process(_arc_frame(160), 0)
                initial = vision.process(_arc_frame(160), 40_000_000)
                arc_id = initial.arcs[0].track_id
                gap = vision.process(_arc_frame(), 80_000_000)
                self.assertEqual(gap.arcs[0].misses, 1)

                returning = vision.process(_arc_frame(160), return_ms * 1_000_000)
                self.assertEqual(len(returning.arcs), 1)
                self.assertEqual(returning.arcs[0].track_id != arc_id, expired)
                self.assertEqual([arc.track_id for arc in returning.vanished], [arc_id] if expired else [])

    def test_live_same_color_arc_matches_before_recovering_occluded_arc(self) -> None:
        vision = _arc_recovery_perceiver()
        initial = vision.process(_arc_frame(150, 200), 0)
        hidden, live = sorted(initial.arcs, key=lambda arc: arc.xy[0])
        vision.process(_arc_frame(150, 195), 40_000_000)
        for pts_ms, centre in ((80, 185), (120, 175), (160, 165), (200, 156)):
            vision.process(_arc_frame(centre), pts_ms * 1_000_000)
        # The visible arc enters the occluded arc's former curve, but its
        # uninterrupted live match must take priority.
        after = vision.process(_arc_frame(151), 240_000_000)
        self.assertEqual(
            {arc.track_id: arc.misses for arc in after.arcs},
            {hidden.track_id: 5, live.track_id: 0},
        )

    def test_prefix_matches_full_run_no_future_leak(self) -> None:
        prefix = VisionPerceiver(self.calibration)
        complete = VisionPerceiver(self.calibration)
        prefix_result = _feed(prefix, self.fixture, 24)
        full_result = _feed(complete, self.fixture, 50)
        # Compare the 24th frame by re-running full and keeping its own frame.
        rerun = VisionPerceiver(self.calibration)
        results = []
        for frame, pts in zip(self.fixture.frames, self.fixture.pts_ns):
            results.append(rerun.process(frame, pts))
        self.assertEqual(prefix_result.notes[0].track_id, results[23].notes[0].track_id)
        self.assertEqual(prefix_result.notes[0].xy, results[23].notes[0].xy)
        self.assertEqual(prefix_result.notes[0].velocity, results[23].notes[0].velocity)
        self.assertIsNotNone(full_result.targets)

    def test_vanished_ids_are_not_reused(self) -> None:
        fixture = make_vision_fixture(frames=16, include_arc=False, end_y=0.65)
        cal = synthetic_calibration(fixture.frames[0])
        vision = VisionPerceiver(cal)
        last = _feed(vision, fixture)
        first_id = last.notes[0].track_id
        self.assertIn(first_id, [target.track_id for target in last.targets])

        pts = fixture.pts_ns[-1]
        vanished = []
        for index in range(7):
            pts += int(1e9 / fixture.fps)
            last = vision.process(make_background(640, 360), pts)
            vanished.extend(last.vanished)
        self.assertTrue(any(event.track_id == first_id for event in vanished))
        self.assertFalse(last.notes)
        self.assertFalse(last.targets)

        for index in range(4):
            pts += int(1e9 / fixture.fps)
            image = make_background(640, 360)
            draw_disc(image, (0.31, 0.22 + index * 0.02), 17.0, (242, 70, 130))
            last = vision.process(image, pts)
        self.assertTrue(last.notes)
        self.assertGreater(last.notes[0].track_id, first_id)
        self.assertNotEqual(last.notes[0].track_id, first_id)

    def test_rgb_float_downscale_and_bbox(self) -> None:
        fixture = make_vision_fixture(frames=8, width=1280, height=720)
        cal = synthetic_calibration(fixture.frames[0])
        vision = VisionPerceiver(cal)
        image = fixture.frames[3].astype(np.float32) / 255.0
        frame = vision.process(image, fixture.pts_ns[3])
        self.assertLessEqual(frame.processing_shape[1], 384)
        self.assertTrue(frame.notes)
        for track in frame.notes + frame.arcs:
            self.assertTrue(0.0 <= track.bbox[0] <= track.bbox[2] <= 1.0)
            self.assertTrue(0.0 <= track.bbox[1] <= track.bbox[3] <= 1.0)

    def test_invalid_pts_and_frames_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.perceiver.process(self.fixture.frames[0], 1.5)  # type: ignore[arg-type]
        self.perceiver.process(self.fixture.frames[0], 100)
        with self.assertRaises(ValueError):
            self.perceiver.process(self.fixture.frames[1], 99)
        with self.assertRaises(ValueError):
            self.perceiver.process(np.zeros((10, 10), dtype=np.uint8), 200)
        with self.assertRaises(ValueError):
            self.perceiver.process(
                np.full((10, 10, 3), np.nan, dtype=np.float32), 200
            )

    def test_numpy_backend_can_be_forced(self) -> None:
        vision = VisionPerceiver(
            self.calibration,
            config={"detector": {"backend": "numpy", "processing_max_width": 320}},
        )
        self.assertEqual(vision.backend, "numpy")
        frame = _feed(vision, self.fixture, 12)
        self.assertTrue(frame.notes)
        self.assertTrue(frame.arcs)

    def test_lane_mode_hold_lifecycle(self) -> None:
        calibration = Calibration.from_dict({
            "zone_order": ["sky", "floor"],
            "zones": {
                "sky": {
                    "polygon": [[0.1, 0.05], [0.9, 0.05], [0.9, 0.40], [0.1, 0.40]],
                    "accepts": ["arc"],
                },
                "floor": {
                    "polygon": [[0.07, 0.87], [0.93, 0.87], [0.67, 0.40], [0.33, 0.40]],
                    "accepts": ["note", "hold"],
                },
            },
            "judgement_line": [[0.07, 0.85], [0.93, 0.85]],
            "palette": [
                {"name": "arc", "rgb": [70, 190, 220], "kind": "arc",
                 "tolerance": 40, "min_saturation": 0.3, "min_value": 0.6},
            ],
            "detector": {
                "floor_mode": "lanes",
                "lane_edges_at_line": [0.074, 0.289, 0.5, 0.711, 0.926],
                "lane_top_y": 0.40,
                "lane_vanishing": [0.5, 0.074],
                "floor_overlay_min_saturation": 0.12,
                "floor_overlay_min_value": 0.50,
                "floor_overlay_min_coverage": 0.03,
                "floor_overlay_min_height_frac": 0.02,
                "hold_min_coverage": 0.04,
                "hold_min_height_frac": 0.12,
                "hold_confirm_s": 0.10,
                "processing_max_width": 320,
                "backend": "numpy",
                "min_target_confidence": 0.10,
                "max_track_distance_frac": 0.10,
                "max_track_misses": 2,
            },
        })
        vision = VisionPerceiver(calibration)
        image = np.full((180, 320, 3), 238, dtype=np.uint8)
        image[153:155, 24:296] = (80, 66, 97)
        image[80:153, 30:90] = (190, 215, 235)
        last = None
        for index in range(10):
            last = vision.process(
                image, 5_000_000_000 + index * 20_000_000
            )
        assert last is not None
        hold_targets = [target for target in last.targets if target.kind == "hold"]
        self.assertTrue(hold_targets)
        self.assertEqual(hold_targets[0].lane, 0)
        self.assertGreater(hold_targets[0].confidence, 0.1)
        track_id = hold_targets[0].track_id

        blank = np.full_like(image, 238)
        blank[153:155, 24:296] = (80, 66, 97)
        vanished = []
        for index in range(6):
            last = vision.process(
                blank, 5_200_000_000 + index * 20_000_000
            )
            vanished.extend(last.vanished)
        released = [event for event in vanished if event.track_id == track_id]
        self.assertTrue(released)
        self.assertEqual(released[0].reason, "hold_released")
        self.assertGreater(released[0].hold_duration_s or 0.0, 0.10)

    def test_lane_mode_early_hold_body_rejects_tap_and_stripe(self) -> None:
        calibration = Calibration.from_dict({
            "zone_order": ["sky", "floor"],
            "zones": {
                "sky": {
                    "polygon": [[0.1, 0.05], [0.9, 0.05], [0.9, 0.40], [0.1, 0.40]],
                    "accepts": ["arc"],
                },
                "floor": {
                    "polygon": [[0.07, 0.87], [0.93, 0.87], [0.67, 0.40], [0.33, 0.40]],
                    "accepts": ["note", "hold"],
                },
            },
            "judgement_line": [[0.07, 0.85], [0.93, 0.85]],
            "palette": [
                {"name": "arc", "rgb": [70, 190, 220], "kind": "arc",
                 "tolerance": 40, "min_saturation": 0.3, "min_value": 0.6},
            ],
            "detector": {
                "floor_mode": "lanes",
                "lane_edges_at_line": [0.074, 0.289, 0.5, 0.711, 0.926],
                "lane_top_y": 0.40,
                "lane_vanishing": [0.5, 0.074],
                "floor_overlay_min_saturation": 0.12,
                "floor_overlay_min_value": 0.50,
                "floor_overlay_min_coverage": 0.03,
                "floor_overlay_min_height_frac": 0.02,
                "hold_body_min_run_frac": 0.133,
                "hold_body_min_top_frac": 0.22,
                "hold_body_min_bottom_frac": 0.48,
                "hold_head_confirm_s": 0.06,
                "eta_inverse_depth_samples": 7,
                "processing_max_width": 320,
                "backend": "numpy",
                "min_target_confidence": 0.10,
                "max_track_distance_frac": 0.10,
                "max_track_misses": 2,
            },
        })
        vision = VisionPerceiver(calibration)
        edges = calibration.detector["lane_edges_at_line"]
        vanishing_x = calibration.detector["lane_vanishing"][0]
        vanishing_y = calibration.detector["lane_vanishing"][1]
        line_y = calibration.judgement_line[0][1]
        image = np.full((180, 320, 3), 238, dtype=np.uint8)

        def fill_lane(target: np.ndarray, lane: int, y0: int, y1: int, color) -> None:
            for y in range(y0, y1 + 1):
                t = (y / 180.0 - vanishing_y) / (line_y - vanishing_y)
                left = vanishing_x + (edges[lane] - vanishing_x) * t
                right = vanishing_x + (edges[lane + 1] - vanishing_x) * t
                target[y, int(left * 320):int(right * 320)] = color

        last = None
        for index in range(10):
            frame = image.copy()
            frame[153:155, 24:296] = (228, 182, 221)  # magenta stripe
            fill_lane(frame, 0, 50, 88 + index * 2, (120, 200, 225))
            fill_lane(frame, 2, 120, 132, (120, 200, 225))  # short tap head
            last = vision.process(frame, 5_000_000_000 + index * 20_000_000)
        assert last is not None
        hold_targets = [target for target in last.targets if target.kind == "hold"]
        self.assertTrue(hold_targets)
        self.assertTrue(any(target.lane == 0 for target in hold_targets))
        self.assertGreater(hold_targets[0].eta_s or 0.0, 0.05)
        self.assertFalse(any(target.lane == 2 for target in hold_targets))
        hold_note = [note for note in last.notes if note.lane == 0][0]
        self.assertLess(hold_note.bbox[3], 0.70)

    def test_clipped_long_body_reuses_advancing_track_and_rejects_static_band(self) -> None:
        calibration = Calibration.load(Path(__file__).resolve().parents[1] / "presets" / "grimheart_past2_1280x720.json")
        vision = VisionPerceiver(calibration)
        edges = calibration.detector["lane_edges_at_line"]
        line_y = calibration.judgement_line[0][1]
        vanishing_x, vanishing_y = calibration.detector["lane_vanishing"]

        def fill_lane(frame, lane, bottom):
            for row in range(22, bottom + 1):
                depth = (row / 180 - vanishing_y) / (line_y - vanishing_y)
                left = vanishing_x + (edges[lane] - vanishing_x) * depth
                right = vanishing_x + (edges[lane + 1] - vanishing_x) * depth
                frame[row, round(left * 320):round(right * 320)] = (120, 200, 225)

        owner = None
        first_hold_frame = None
        for index in range(11):
            frame = np.full((180, 320, 3), 238, dtype=np.uint8)
            fill_lane(frame, 1, 77 + index * 3)
            fill_lane(frame, 2, 103)
            frame[153:156, 24:296] = (228, 182, 221)
            output = vision.process(frame, 1_000_000_000 + index * 20_000_000)
            advancing = [note for note in output.notes if note.lane == 1]
            if index == 0:
                self.assertFalse(advancing)
                continue
            self.assertEqual(len(advancing), 1)
            if owner is None:
                owner = advancing[0].track_id
            self.assertEqual(advancing[0].track_id, owner)
            if advancing[0].kind == "hold" and first_hold_frame is None:
                first_hold_frame = index
            self.assertFalse(any(note.kind == "hold" and note.lane == 2 for note in output.notes))
        self.assertEqual(first_hold_frame, 7)

    def test_pending_hold_cannot_mature_during_missed_observations(self) -> None:
        calibration = Calibration.load(Path(__file__).resolve().parents[1] / "presets" / "grimheart_past2_1280x720.json")
        vision = VisionPerceiver(calibration)
        line = calibration.judgement_line
        detected = _Detection(kind="hold", xy=(.39, .52), bbox=(.35, .27, .43, .77),
                              area=460, color="cyan", color_index=0, zone="floor", elongation=3.0,
                              fill=.2, confidence=.9, component_index=-1, lane=1)

        for now, detections in ((0.0, [detected]), (.03, [detected]), (.07, []), (.08, []),
                                (.09, [detected]), (.12, [detected])):
            vision._update_tracks(detections, now, line)
            notes, _, _ = vision._tracks_to_results(now, line, 1.0)
            self.assertEqual([(note.track_id, note.kind) for note in notes], [(1, "note")])

        vision._update_tracks([detected], .16, line)
        notes, _, _ = vision._tracks_to_results(.16, line, 1.0)
        self.assertEqual([(note.track_id, note.kind) for note in notes], [(1, "hold")])

    def test_relaxed_hold_tail_updates_only_its_confirmed_owner(self) -> None:
        vision = VisionPerceiver()
        hold = _TrackState(1, "hold", "cyan", "floor", deque([(0.0, 0.18, 0.54)]),
                           (0.12, 0.24, 0.26, 0.85), (0.18, 0.54), lane=0, hold_active=True)
        nearby = _TrackState(2, "note", "lavender", "floor", deque([(0.0, 0.18, 0.84)]),
                             (0.12, 0.83, 0.26, 0.86), (0.18, 0.84), lane=0)
        vision._tracks = {1: hold, 2: nearby}
        vision._next_track_id = 3
        tail = _Detection(kind="hold", xy=(0.18, 0.84), bbox=(0.12, 0.83, 0.26, 0.86),
                          area=120, color="lavender", color_index=0, zone="floor", elongation=2.0,
                          fill=0.1, confidence=0.9, component_index=-1, lane=0, hold_tail_of=1)
        line = vision.calibration.judgement_line

        vision._update_tracks([tail], 0.04, line)
        self.assertEqual(tail.bbox, hold.bbox)
        self.assertTrue(hold.hold_active)
        self.assertEqual(1, nearby.misses)
        self.assertEqual({1, 2}, set(vision._tracks))

        vision.reset()
        vision._update_tracks([tail], 0.08, line)
        self.assertEqual({}, vision._tracks)

    def test_near_line_tail_survives_a_strict_upper_fragment(self) -> None:
        calibration = Calibration.load(Path(__file__).resolve().parents[1] / "presets" / "grimheart_past2_1280x720.json")
        vision = VisionPerceiver(calibration)
        line = calibration.judgement_line
        owner = _TrackState(18, "hold", "violet", "floor", deque(), (.51, .839, .69, .861),
                            (.60, .85), lane=2, hold_active=True)
        vision._tracks = {18: owner}
        edges = calibration.detector["lane_edges_at_line"]
        vanishing_x, vanishing_y = calibration.detector["lane_vanishing"]

        def fill_lane(frame, bounded_rows, color):
            for row in bounded_rows:
                depth = (row / 180 - vanishing_y) / (line[0][1] - vanishing_y)
                left = vanishing_x + (edges[2] - vanishing_x) * depth
                right = vanishing_x + (edges[3] - vanishing_x) * depth
                frame[row, round(left * 320):round(right * 320)] = color

        for linked, crosses, expected in (
            (True, True, [("hold", 18)]),
            (False, True, [("hold", 18), ("hold", None)]),
            (True, False, [("hold", None)]),
        ):
            with self.subTest(linked=linked, crosses=crosses):
                frame = np.full((180, 320, 3), 238, dtype=np.uint8)
                fill_lane(frame, range(91, 149), (120, 200, 225))
                if linked:
                    fill_lane(frame, range(149, 151), (205, 211, 238))  # visible chroma below saturation gate
                fill_lane(frame, range(151, 157 if crosses else 153), (190, 195, 235))
                detections, _, _ = vision._lane_detections(frame, line, 1.0)
                self.assertEqual([(detection.kind, detection.hold_tail_of)
                                  for detection in detections if detection.lane == 2], expected)

    def test_hold_tail_fade_separation_and_release(self) -> None:
        calibration = Calibration.from_dict({
            "zone_order": ["sky", "floor"],
            "zones": {
                "sky": {
                    "polygon": [[0.1, 0.05], [0.9, 0.05], [0.9, 0.40], [0.1, 0.40]],
                    "accepts": ["arc"],
                },
                "floor": {
                    "polygon": [[0.07, 0.87], [0.93, 0.87], [0.67, 0.40], [0.33, 0.40]],
                    "accepts": ["note", "hold"],
                },
            },
            "judgement_line": [[0.07, 0.85], [0.93, 0.85]],
            "palette": [
                {"name": "arc", "rgb": [70, 190, 220], "kind": "arc",
                 "tolerance": 40, "min_saturation": 0.3, "min_value": 0.6},
            ],
            "detector": {
                "floor_mode": "lanes",
                "lane_edges_at_line": [0.074, 0.289, 0.5, 0.711, 0.926],
                "lane_top_y": 0.40,
                "lane_vanishing": [0.5, 0.074],
                "floor_overlay_min_saturation": 0.12,
                "floor_overlay_min_value": 0.50,
                "floor_overlay_min_coverage": 0.03,
                "floor_overlay_min_height_frac": 0.02,
                "hold_body_min_run_frac": 0.133,
                "hold_body_min_top_frac": 0.22,
                "hold_body_min_bottom_frac": 0.48,
                "hold_confirm_s": 0.06,
                "hold_head_confirm_s": 0.06,
                "eta_inverse_depth_samples": 7,
                "processing_max_width": 320,
                "backend": "numpy",
                "min_target_confidence": 0.10,
                "max_track_distance_frac": 0.10,
                "max_track_misses": 2,
            },
        })
        vision = VisionPerceiver(calibration)
        edges = calibration.detector["lane_edges_at_line"]
        vanishing_x = calibration.detector["lane_vanishing"][0]
        vanishing_y = calibration.detector["lane_vanishing"][1]
        line_y = calibration.judgement_line[0][1]

        def frame_with_bands(bands) -> np.ndarray:
            frame = np.full((180, 320, 3), 238, dtype=np.uint8)
            for lane, y0, y1, color in bands:
                for y in range(y0, y1 + 1):
                    t = (y / 180.0 - vanishing_y) / (line_y - vanishing_y)
                    left = vanishing_x + (edges[lane] - vanishing_x) * t
                    right = vanishing_x + (edges[lane + 1] - vanishing_x) * t
                    frame[y, int(left * 320):int(right * 320)] = color
            return frame

        cyan = (120, 200, 225)
        lavender = (170, 150, 220)
        hold_id = None
        separated_id = None
        vanished_ids = []
        for index in range(18):
            if index <= 4:
                bands = [(0, 50, 145, cyan), (2, 50, 145, lavender)]
            elif index <= 8:
                bands = [(0, 50, 145, lavender), (2, 50, 145, lavender)]
            elif index <= 12:
                top = 120 + (index - 9) * 8
                bands = [(0, top, 153, lavender), (2, 50, 145, lavender)]
                bands.append((0, 70 + (index - 9) * 3, 84 + (index - 9) * 3, cyan))
            else:
                bands = [(2, 50, 145, lavender)]
            result = vision.process(frame_with_bands(bands), 5_000_000_000 + index * 20_000_000)
            vanished_ids.extend(
                (event.track_id, event.reason) for event in result.vanished
            )
            if index == 8:
                hold_targets = [t for t in result.targets if t.kind == "hold" and t.lane == 0]
                self.assertTrue(hold_targets)
                hold_id = hold_targets[0].track_id
            if index == 11:
                self.assertIsNotNone(hold_id)
                lane_notes = [n for n in result.notes if n.lane == 0]
                self.assertTrue(any(
                    n.track_id == hold_id and n.kind == "hold" and n.hold_active
                    for n in lane_notes
                ))
                self.assertEqual([hold_id], [n.track_id for n in lane_notes if n.kind == "hold"])
                separated = [n for n in lane_notes if n.track_id != hold_id]
                self.assertTrue(separated)
                separated_id = separated[0].track_id
                self.assertEqual(separated[0].kind, "note")
            if index == 17:
                self.assertTrue(any(
                    track_id == hold_id and reason == "hold_released"
                    for track_id, reason in vanished_ids
                ))
                self.assertIsNotNone(separated_id)
        standalone_holds = []
        for index in range(8):
            result = vision.process(
                frame_with_bands([(2, 50, 145, lavender)]),
                6_000_000_000 + index * 20_000_000,
            )
            standalone_holds.extend(t for t in result.targets if t.kind == "hold")
        self.assertFalse(standalone_holds)

    def test_cyan_tap_head_ignores_disconnected_overlay(self) -> None:
        calibration = Calibration.from_dict({
            "zone_order": ["sky", "floor"],
            "zones": {
                "sky": {
                    "polygon": [[0.1, 0.05], [0.9, 0.05], [0.9, 0.40], [0.1, 0.40]],
                    "accepts": ["arc"],
                },
                "floor": {
                    "polygon": [[0.07, 0.87], [0.93, 0.87], [0.67, 0.40], [0.33, 0.40]],
                    "accepts": ["note", "hold"],
                },
            },
            "judgement_line": [[0.07, 0.85], [0.93, 0.85]],
            "palette": [
                {"name": "arc", "rgb": [70, 190, 220], "kind": "arc",
                 "tolerance": 40, "min_saturation": 0.3, "min_value": 0.6},
            ],
            "detector": {
                "floor_mode": "lanes",
                "lane_edges_at_line": [0.074, 0.289, 0.5, 0.711, 0.926],
                "lane_top_y": 0.40,
                "lane_vanishing": [0.5, 0.074],
                "floor_overlay_min_saturation": 0.12,
                "floor_overlay_min_value": 0.50,
                "floor_overlay_min_coverage": 0.03,
                "floor_overlay_min_height_frac": 0.02,
                "hold_body_min_run_frac": 0.133,
                "hold_body_min_top_frac": 0.22,
                "hold_body_min_bottom_frac": 0.48,
                "hold_confirm_s": 0.06,
                "hold_head_confirm_s": 0.06,
                "tap_cyan_head_min_run_frac": 0.028,
                "tap_cyan_head_jump_frac": 0.04,
                "eta_inverse_depth_samples": 7,
                "processing_max_width": 320,
                "backend": "numpy",
                "min_target_confidence": 0.10,
                "max_track_distance_frac": 0.10,
                "max_track_misses": 2,
            },
        })
        vision = VisionPerceiver(calibration)
        edges = calibration.detector["lane_edges_at_line"]
        vanishing_x = calibration.detector["lane_vanishing"][0]
        vanishing_y = calibration.detector["lane_vanishing"][1]
        line_y = calibration.judgement_line[0][1]
        result = None
        for index in range(6):
            frame = np.full((180, 320, 3), 238, dtype=np.uint8)
            for lane, y0, y1, color, inset in (
                (0, 70 + index * 5, 81 + index * 5, (120, 200, 225), 0),
                (0, 140, 150, (220, 120, 200), 0.45),
            ):
                for y in range(y0, y1 + 1):
                    t = (y / 180.0 - vanishing_y) / (line_y - vanishing_y)
                    left = vanishing_x + (edges[lane] - vanishing_x) * t
                    right = vanishing_x + (edges[lane + 1] - vanishing_x) * t
                    if inset:
                        left = left + inset * (right - left)
                        right = right - inset * (right - left)
                    frame[y, int(left * 320):int(right * 320)] = color
            result = vision.process(frame, 7_000_000_000 + index * 20_000_000)
        assert result is not None
        lane_notes = [note for note in result.notes if note.lane == 0]
        self.assertTrue(lane_notes)
        note = lane_notes[0]
        self.assertEqual(note.kind, "note")
        self.assertLess(note.bbox[3], 0.70)
        lane_targets = [target for target in result.targets if target.lane == 0]
        self.assertTrue(lane_targets)
        self.assertEqual(lane_targets[0].kind, "note")
        self.assertGreater(lane_targets[0].eta_s or 0.0, 0.05)

    def test_legacy_lane_short_broad_note_is_not_hold(self) -> None:
        calibration = Calibration.from_dict({
            "zone_order": ["sky", "floor"],
            "zones": {
                "sky": {
                    "polygon": [[0.1, 0.05], [0.9, 0.05], [0.9, 0.40], [0.1, 0.40]],
                    "accepts": ["arc"],
                },
                "floor": {
                    "polygon": [[0.07, 0.87], [0.93, 0.87], [0.67, 0.40], [0.33, 0.40]],
                    "accepts": ["note", "hold"],
                },
            },
            "judgement_line": [[0.07, 0.85], [0.93, 0.85]],
            "palette": [
                {"name": "arc", "rgb": [70, 190, 220], "kind": "arc",
                 "tolerance": 40, "min_saturation": 0.3, "min_value": 0.6},
            ],
            "detector": {
                "floor_mode": "lanes",
                "lane_edges_at_line": [0.074, 0.289, 0.5, 0.711, 0.926],
                "lane_top_y": 0.40,
                "lane_vanishing": [0.5, 0.074],
                "floor_overlay_min_saturation": 0.12,
                "floor_overlay_min_value": 0.50,
                "floor_overlay_min_coverage": 0.03,
                "floor_overlay_min_height_frac": 0.02,
                "hold_min_coverage": 0.04,
                "hold_min_height_frac": 0.12,
                "hold_confirm_s": 0.05,
                "processing_max_width": 320,
                "backend": "numpy",
                "min_target_confidence": 0.10,
                "max_track_distance_frac": 0.10,
                "max_track_misses": 2,
            },
        })
        vision = VisionPerceiver(calibration)
        edges = calibration.detector["lane_edges_at_line"]
        vanishing_x = calibration.detector["lane_vanishing"][0]
        vanishing_y = calibration.detector["lane_vanishing"][1]
        line_y = calibration.judgement_line[0][1]
        frame = np.full((180, 320, 3), 238, dtype=np.uint8)
        for y in range(130, 141):  # broad but only ~5.5% frame height
            t = (y / 180.0 - vanishing_y) / (line_y - vanishing_y)
            left = vanishing_x + (edges[0] - vanishing_x) * t
            right = vanishing_x + (edges[1] - vanishing_x) * t
            frame[y, int(left * 320):int(right * 320)] = (120, 200, 225)
        result = None
        for index in range(8):
            result = vision.process(
                frame, 8_000_000_000 + index * 20_000_000
            )
        assert result is not None
        lane_notes = [note for note in result.notes if note.lane == 0]
        self.assertTrue(lane_notes)
        self.assertTrue(all(note.kind == "note" for note in lane_notes))
        self.assertFalse(any(target.kind == "hold" for target in result.targets))

    def test_reset_restarts_ids_and_clock(self) -> None:
        _feed(self.perceiver, self.fixture, 8)
        self.perceiver.reset()
        result = _feed(self.perceiver, self.fixture, 6)
        self.assertTrue(result.notes)
        active_ids = [track.track_id for track in result.notes + result.arcs]
        self.assertLessEqual(max(active_ids), len(active_ids))
        self.assertAlmostEqual(result.time_s, 5 / self.fixture.fps, places=6)


if __name__ == "__main__":
    unittest.main()
