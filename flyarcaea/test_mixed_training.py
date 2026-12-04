import unittest

import numpy as np

from .chart import parse_aff
from .controller import TouchEvent
from .controller import ScreenMap
from .wide_projection import project_wide_16x9
from .mixed_observation import observe_chart
from .mixed_score import _assign_component, score_mixed
from .mixed_training import (
    _phase_design,
    emit_touches,
    fit_phase,
    onset_delays,
    phase_history,
    probabilities,
    read_spike_codes,
    repeat_symbols,
    time_onsets,
)


class MixedObservationTests(unittest.TestCase):
    def test_onset_margin_uses_visible_object_type(self):
        notes = parse_aff("(50,1);hold(60,180,2);(90,3);")
        history = np.array([[1, 2, 1], [2, 1, 2]])
        tracks = np.array([[1, 2, 3], [1, 2, 3]])
        delays = onset_delays(history, tracks, notes, (np.array([0, 3, 9]), 5))
        np.testing.assert_array_equal(delays, [[3, 4, 3], [9, 0, 9]])

    def test_spike_timing_preserves_chords_and_moves_received_before_down(self):
        times = np.arange(0, 30, 5)
        history = np.zeros((len(times), 2), dtype=int)
        history[0] = [1, 2]
        events = (TouchEvent(5, 1, "down", .1, .2, "sky"),
                  TouchEvent(5, 2, "down", .4, 0., "floor"),
                  TouchEvent(10, 1, "move", .2, .3, "sky"),
                  TouchEvent(15, 1, "move", .3, .4, "sky"),
                  TouchEvent(20, 1, "up", .3, .4, "sky"),
                  TouchEvent(20, 2, "up", .4, 0., "floor"))
        result = time_onsets(events, times, np.array([0, 8, 8])[history])
        self.assertEqual([(e.t_ms, e.contact_id, e.phase) for e in result],
                         [(13, 1, "down"), (13, 2, "down"), (15, 1, "move"),
                          (20, 1, "up"), (20, 2, "up")])
        self.assertEqual((result[0].x, result[0].y), (.2, .3))
        self.assertEqual(time_onsets(events, times, np.zeros_like(history)), events)
        self.assertEqual(time_onsets(events, times, np.full_like(history, 15)), ())

    def test_future_suffix_cannot_change_prefix_or_active_pointer(self):
        opening = "(200,0);\nhold(200,420,5);\n"
        first = observe_chart(parse_aff(opening), end_ms=300)
        extended = observe_chart(parse_aff(opening + "(400,1);\n(450,2);\n"), end_ms=300)
        for name in ("phase_codes", "positions", "surfaces", "tracks"):
            np.testing.assert_array_equal(getattr(first, name), getattr(extended, name))
        self.assertEqual(first.positions[first.active_label][:, 0].min(), -.75)
        self.assertEqual(first.positions[first.active_label][:, 0].max(), 1.75)

    def test_assigned_track_persists_until_release_and_reports_contention(self):
        view = observe_chart(parse_aff("hold(30,200,1);\n(60,4);"), slots=1)
        self.assertEqual(view.unmatched_capacity, 1)
        self.assertEqual(set(view.tracks[view.phase_codes != 0]), {1})
        self.assertTrue(view.active_label[5, 0])
        self.assertFalse(view.active_label[39, 0])

    def test_spike_extraction_cannot_see_next_frame_or_preceding_track(self):
        output = ((2.1, 7.7, 16.0),)
        codes = read_spike_codes(np.array([0, 5, 10, 15]), output, (2.1,))
        np.testing.assert_array_equal(codes.flat, [1, 3, 0, 0])
        histories = phase_history(np.array([[1], [3], [2]]), np.array([[10], [10], [11]]))
        np.testing.assert_array_equal(histories[:, 0], [1, 11, 2])

    def test_reminder_state_expires_and_never_carries_across_tracks(self):
        codes = np.array([[3, 3], [0, 0], [0, 0], [0, 6], [0, 0]])
        tracks = np.array([[1, 1], [1, 1], [1, 2], [1, 2], [1, 2]])
        result = repeat_symbols(codes, tracks, keep_frames=3)
        np.testing.assert_array_equal(result, [[3, 3], [3, 3], [3, 0], [0, 6], [0, 6]])


class MixedTrainingTests(unittest.TestCase):
    def test_widening_moves_a_stationary_finger_without_repressing(self):
        text = "scenecontrol(100,enwidencamera,100,1);scenecontrol(300,enwidencamera,100,0);"
        mapping = ScreenMap()
        events = [TouchEvent(80, 2, "down", 1.25, 0., "floor"),
                  TouchEvent(430, 2, "up", 1.25, 0., "floor")]
        projected, details = project_wide_16x9(text, events, mapping)
        self.assertEqual(projected[0].phase, "down")
        self.assertEqual(projected[-1].phase, "up")
        self.assertTrue(all(e.phase == "move" and e.contact_id == 2 for e in projected[1:-1]))
        self.assertAlmostEqual(projected[0].x, projected[-1].x)
        self.assertLess(min(e.x for e in projected), projected[0].x)
        self.assertEqual(details["projection_only_moves"], len(projected)-2)
        with self.assertRaisesRegex(ValueError, "camera motion"):
            project_wide_16x9("camera(0,0,0,1,0,0,0,l,10);", events, mapping)

    def test_logistic_fit_uses_response_patterns_and_needs_spikes(self):
        chart = parse_aff("(200,1);\nhold(350,600,2);\n(550,3);")
        view = observe_chart(chart)
        capture = dict(tracks=view.tracks, phase_codes=view.phase_codes,
                       response_codes=view.phase_codes, active_label=view.active_label)
        table = fit_phase([capture])
        self.assertEqual(len(table), len(_phase_design()))
        probabilities_live = probabilities(capture, table, "real")
        self.assertGreater(probabilities_live[view.active_label].mean(), .65)
        capture["response_codes"] = np.zeros_like(view.phase_codes)
        self.assertFalse(probabilities(capture, table, "silenced").any())

    def test_independent_seven_touches_and_early_release(self):
        chart = parse_aff("hold(100,180,1);\nhold(100,180,2);\n"
                          "arc(100,180,0,1,s,1,1,0,none,false);\n"
                          "arc(100,180,0,0,s,0,0,1,none,true)[arctap(100)];\n"
                          "arc(100,180,1,1,s,0,0,1,none,true)[arctap(100)];\n"
                          "(100,3);\n(100,4);")
        view = observe_chart(chart)
        capture = dict(tracks=view.tracks, times_ms=view.times_ms, surfaces=view.surfaces)
        events = emit_touches(capture, view.active_label.astype(float), view.position_label,
                              on=.5, off=.5, patience=1)
        self.assertEqual(len({event.contact_id for event in events if event.phase == "down"}), 7)
        score = score_mixed(chart, events)
        self.assertEqual(score["complete"], 7)
        self.assertEqual(score["overlaps_by_fingers"]["7"]["mixed_complete"], 1)
        early = [e for e in events if e.contact_id != 1]
        first = next(e for e in events if e.contact_id == 1 and e.phase == "down")
        early.extend((first, TouchEvent(110, 1, "up", first.x, first.y, first.surface)))
        score = score_mixed(chart, sorted(early, key=lambda e:e.t_ms))
        self.assertEqual(score["complete"], 6)
        self.assertLess(score["by_type"]["hold"]["samples_hit"], score["by_type"]["hold"]["samples"])

    def test_position_mismatch_and_dangling_contact(self):
        chart = parse_aff("hold(100,300,1);")
        wrong = (TouchEvent(100, 1, "down", .25, 0, "floor"),
                 TouchEvent(300, 1, "up", .25, 0, "floor"))
        score = score_mixed(chart, wrong)
        self.assertEqual((score["matched_onsets"], score["false"], score["complete"]), (0, 1, 0))
        self.assertEqual(score["by_type"]["hold"]["samples"], 40)
        with self.assertRaisesRegex(ValueError, "unreleased"):
            score_mixed(chart, wrong[:-1])

    def test_assignment_prefers_global_cardinality_then_lowest_cost(self):
        options = [{0: 0., 1: 1.}, {0: 1., 1: 2., 2: .4}, {0: .1}]
        self.assertEqual(_assign_component(range(3), options), {0: 1, 1: 2, 2: 0})

    def test_arc_continuity_separates_a_motionless_hold_path_gap_and_early_up(self):
        chart = parse_aff("arc(100,300,0,0,s,1,1,0,none,false);")
        def phase(t, p, x=0.):
            return TouchEvent(t, 1, p, x, 1., "sky")
        held = score_mixed(chart, [phase(100,"down"), phase(300,"up")])["arc_contact"]
        self.assertEqual((held["held_to_tail"], held["paths_with_interior_gaps"]), (1, 0))
        trace = [phase(100,"down"), phase(160,"move",1.), phase(190,"move"), phase(240,"up"),
                 TouchEvent(245, 2, "down", 0., 1., "sky"), TouchEvent(300, 2, "up", 0., 1., "sky")]
        broken = score_mixed(chart, trace)
        self.assertEqual(broken["arc_contact"]["longest_interior_gap_ms"], 30)
        self.assertEqual(broken["details"][0]["early_release_ms"], 60)
        self.assertEqual(broken["false"], 1)

    def test_shared_origin_arctap_and_divergent_arcs_use_actual_paths(self):
        chart = parse_aff("arc(100,300,.5,0,s,1,0,0,none,false);\n"
                          "arc(100,300,.5,.5,s,1,1,2,none,true)[arctap(100)];\n"
                          "arc(100,300,.5,1,s,1,0,1,none,false);")
        view = observe_chart(chart)
        capture = dict(tracks=view.tracks, times_ms=view.times_ms, surfaces=view.surfaces)
        original = emit_touches(capture, view.active_label.astype(float), view.position_label,
                                on=.5, off=.5, patience=1)
        swap = {1: 3, 2: 1, 3: 2}
        events = [TouchEvent(e.t_ms, swap[e.contact_id], e.phase, e.x, e.y, e.surface)
                  for e in original]
        score = score_mixed(chart, sorted(events, key=lambda event: (event.t_ms, event.contact_id)))
        self.assertEqual(score["by_type"]["arc"]["complete"], 2)
        self.assertEqual(score["by_type"]["arctap"]["complete"], 1)
