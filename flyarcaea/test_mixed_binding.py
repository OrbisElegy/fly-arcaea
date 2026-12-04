from dataclasses import asdict
from unittest import TestCase

import numpy as np

from .chart import parse_aff
from .controller import TouchEvent
from .mixed_binding import bind_contacts, fit_bindings
from .mixed_observation import observe_chart
from .mixed_training import emit_touches


class BindingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fit_bindings([], include_floor_taps=True)

    def bind(self, source, silent=False, model=None, **options):
        notes = parse_aff(source, arc_bridges=options.get("arc_bridges"))
        view = observe_chart(notes)
        probability = view.active_label.astype(float)
        # The trained gate has a short release margin; overlapping logical
        # contacts allow an ownership transfer without guessing future DOWNs.
        for lag in (1, 2):
            probability[lag:] = np.maximum(probability[lag:],
                view.active_label[:-lag] & (view.tracks[lag:] == view.tracks[:-lag]))
        if silent:
            probability[:] = 0
        capture = asdict(view)
        logical = emit_touches(capture, probability, view.position_label, on=.5, off=.5, patience=1)
        return bind_contacts(notes, logical, capture, self.model if model is None else model, **options)

    def test_rounded_arc_shares_its_physical_id_only_at_unique_endpoints(self):
        first = "arc(100,201,0,1,s,1,0,0,none,false);"
        second = "arc(200,301,1,0,s,0,1,0,none,false);"
        third = "arc(300,400,0,.5,s,1,.5,0,none,false);"
        events, joins = self.bind(first + second + third, continue_arc_ends=True)
        self.assertEqual([j["kind"] for j in joins], ["arc", "arc"])
        self.assertEqual(sum(e.phase=="down" for e in events), 1)
        self.assertEqual(sum(e.phase=="up" for e in events), 1)
        for source in (first + second + second.replace("1,0,s","1,.6,s"),
                       first + second.replace("0,none","1,none"),
                       first + second.replace("1,0,s",".9,0,s")):
            self.assertEqual(self.bind(source, continue_arc_ends=True)[1], [])
        self.assertEqual(self.bind(first + second)[1], [])

    def test_isolated_two_ms_gap_transfers_active_finger_to_successor(self):
        first = "arc(100,200,.25,.75,s,0,0,0,none,false);"
        next_arc = "arc(202,325,.75,1.25,si,0,0,0,none,false);"
        before, _ = self.bind(first + next_arc)
        after, joins = self.bind(first + next_arc, continue_two_ms_gaps=True)
        self.assertEqual([j["kind"] for j in joins], ["arc_gap_2ms"])
        self.assertEqual(sum(e.phase == "down" for e in before), 2)
        downs = [e for e in after if e.phase == "down"]
        ups = [e for e in after if e.phase == "up"]
        self.assertEqual(len(downs), 1)
        self.assertEqual(len(ups), 1)
        self.assertEqual({e.contact_id for e in after}, {downs[0].contact_id})
        self.assertEqual(after[-1].t_ms, before[-1].t_ms)
        self.assertTrue(any(e.phase == "move" and e.x > .8 for e in after))
        self.assertEqual(self.bind(first+next_arc, silent=True, continue_two_ms_gaps=True), ((), []))
        for invalid in (next_arc.replace("202","203"), next_arc.replace("0,none", "1,none"),
                        next_arc.replace(".75,1.25", ".74,1.25"), next_arc+next_arc.replace("1.25","1.0"),
                        "timinggroup(){"+next_arc+"};"):
            self.assertEqual(self.bind(first+invalid, continue_two_ms_gaps=True)[1], [])

    def test_between_frame_down_uses_latest_completed_observation(self):
        notes = parse_aff("(10,1);")
        capture = {"times_ms": np.array([0, 5, 10]), "tracks": np.array([[1], [0], [0]])}
        events = (TouchEvent(8, 1, "down", -.25, 0., "floor"),
                  TouchEvent(17, 1, "up", -.25, 0., "floor"))
        physical, joins = bind_contacts(notes, events, capture, self.model)
        self.assertEqual((physical, joins), (events, []))

    def test_instant_connector_preserves_the_finger_through_a_horizontal_jump(self):
        tail = "arc(100,200,1,.25,si,1,1,1,none,false);"
        bridge = "arc(200,200,.25,0,si,1,1,1,none,false);"
        head = "arc(200,400,0,1,si,1,1,1,none,false);"
        events, joins = self.bind(tail + head + bridge + "(200,4);", arc_bridges=[])
        self.assertEqual([j["kind"] for j in joins], ["arc_bridge"])
        self.assertEqual(sum(e.phase == "down" and e.surface == "sky" for e in events), 1)
        self.assertEqual(sum(e.phase == "down" and e.surface == "floor" for e in events), 1)
        for connector in ("", bridge.replace("false", "true"), bridge.replace("1,none", "0,none"),
                          bridge.replace("200,200", "201,201"), "timinggroup(noinput){" + bridge + "};",
                          bridge + bridge.replace(".25,0,", ".25,.5,")):
            self.assertEqual(self.bind(tail + head + connector, arc_bridges=[])[1], [])

    def test_rounded_x_requires_an_isolated_same_height_and_time(self):
        tail = "arc(100,200,0,.87,s,0,1,0,none,false);"
        head = "arc(200,400,.88,1,s,1,1,0,none,false);"
        events, joins = self.bind(tail + head, continue_rounded_x=True)
        self.assertEqual([j["kind"] for j in joins], ["arc_rounded_x"])
        self.assertEqual(sum(e.phase == "down" for e in events), 1)
        for changed in (head + head, head.replace(".88", ".89"), head.replace(".88", ".879"),
                        head.replace("s,1,1", "s,.99,1"), head.replace("200", "201"),
                        head.replace("0,none", "1,none")):
            self.assertFalse(self.bind(tail + changed, continue_rounded_x=True)[1])

    def test_floor_tap_at_arc_head_tracks_the_arc_with_one_finger(self):
        arc = "arc(100,400,-.25,.75,s,0,1,0,none,false);"
        tap = "(100,1);"
        for source in (tap + arc, arc + tap):
            events, joins = self.bind(source + "(100,4);")
            self.assertEqual([j["kind"] for j in joins], ["tap"])
            finger = joins[0]["physical_id"]
            joined = [e for e in events if e.contact_id == finger]
            self.assertEqual(sum(e.phase == "down" for e in events), 2)
            self.assertEqual(sum(e.phase == "down" for e in joined), 1)
            self.assertEqual(sum(e.phase == "up" for e in joined), 1)
            self.assertGreaterEqual(joined[-1].t_ms, 400)
            self.assertTrue(any(e.phase == "move" and e.x > .5 for e in joined))
        legacy = fit_bindings([])
        self.assertEqual(legacy["version"], 2)
        events, joins = self.bind(tap + arc, model=legacy)
        self.assertEqual((len(joins), sum(e.phase == "down" for e in events)), (0, 2))

    def test_floor_tap_near_an_arc_stays_independent(self):
        arc = "arc(100,400,.25,.9,s,0,1,0,none,false);"
        for source in ("(100,3);" + arc, "(125,2);" + arc,
                       "(100,2);arc(100,400,.25,.9,s,1,0,0,none,false);"):
            events, joins = self.bind(source)
            self.assertFalse(joins)
            self.assertEqual(sum(e.phase == "down" for e in events), 2)

    def test_hold_to_arc_and_still_independent_floor_press(self):
        source = ("hold(100,400,2); arc(400,600,.25,.9,s,0,1,0,none,false);"
                  "(400,4);")
        events, joins = self.bind(source)
        self.assertEqual([j["kind"] for j in joins], ["hold"])
        finger = joins[0]["physical_id"]
        phases = [(e.phase, e.surface) for e in events if e.contact_id == finger]
        self.assertEqual((phases[0], phases[-1]), (("down","floor"), ("up","sky")))
        self.assertEqual(sum(p=="down" for p,s in phases), 1)
        self.assertEqual(sum(e.phase=="down" for e in events), 2)
        self.assertEqual(self.bind(source, silent=True), ((), []))

    def test_one_shared_tap_with_two_diverging_snakes_in_either_order(self):
        arc = "arc(100,450,.5,0,s,1,0,0,none,false);"
        other = "arc(100,450,.5,1,s,1,0,1,none,false);"
        tap = "arc(100,200,.5,.5,s,1,1,0,none,true)[arctap(100)];"
        for source in (arc+other+tap, tap+other+arc):
            events, joins = self.bind(source)
            self.assertEqual([j["kind"] for j in joins], ["arctap"])
            self.assertEqual(sum(e.phase=="down" for e in events), 2)
            self.assertEqual(len({e.contact_id for e in events if e.phase=="move"}), 2)

    def test_nearby_objects_do_not_merge_or_extend_a_shorter_hold(self):
        for arc in ("arc(400,600,.259,.9,s,0,1,0,none,false);",
                    "arc(365,600,.25,.9,s,0,1,0,none,false);"):
            events, joins = self.bind("hold(100,400,2);"+arc)
            self.assertFalse(joins)
            self.assertEqual(sum(e.phase=="down" for e in events), 2)
