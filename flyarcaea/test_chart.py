import math
import unittest
from dataclasses import asdict
from types import SimpleNamespace

from .chart import ArcChain, join_arc_chains, parse_aff, parse_audio_offset
from .controller import ScreenMap, TouchEvent, decode, observations, prepare


class AffChartTests(unittest.TestCase):
    def test_audio_offset_keeps_planner_on_raw_chart_axis(self):
        for offset in (250, -1256, 0):
            source = f"\ufeffAudioOffset:{offset:+d}\r\n-\r\n(2513,2);"
            note, = parse_aff(source)
            offset_ms = parse_audio_offset(source)
            self.assertEqual(offset_ms, offset)
            self.assertEqual(note.start_ms, 2513)
            self.assertEqual(note.start_ms + offset_ms, 2513 + offset)
        self.assertEqual(parse_audio_offset("timing(0,120,4);"), 0)
        for header in ("AudioOffset:not-a-number", "AudioOffset:0\nAudioOffset:0"):
            with self.assertRaisesRegex(ValueError, "AudioOffset"):
                parse_audio_offset(header + "\n-\n")

    def test_noinput_groups_and_sky_tap_positions(self):
        notes = parse_aff("""
            timinggroup(noinput_anglex100){(100,2);};
            timinggroup(noinput,name="other"){arc(100,200,0,1,s,0,1,1,none,false);};
            timinggroup(name="kept,noinput",angley=20){(100,1);};
            (100,4);
            arc(100,200,0,1,siso,0,1,0,none,true)[arctap(150,2)];
        """, fixed_projection=True)
        a, b, tap = notes
        self.assertEqual((a.x0, b.x0), (-.25, 1.25))
        self.assertNotEqual(a.timing_group, b.timing_group)
        self.assertEqual(ScreenMap().position(a, 100), ScreenMap().lane1)
        self.assertEqual(ScreenMap().position(b, 100), ScreenMap().lane4)
        self.assertEqual(tap.kind, "arctap")
        self.assertAlmostEqual(tap.x0, math.sin(math.pi/4))
        self.assertAlmostEqual(tap.y0, 1 - math.cos(math.pi/4))
        self.assertAlmostEqual(ScreenMap().position(tap, 150)[1], .73 - .28*tap.y0)

    def test_fixed_projection_reports_unmodeled_changes(self):
        for row, message in (("camera(0,0,1,0,0,0,0,l,20);", "camera"),
                             ("scenecontrol(0,enwidencamera,1,1);", "scenecontrol"),
                             ("timinggroup(judgeoffsetx=1){(10,1);};", "judgeoffsetx")):
            parse_aff(row)
            with self.assertRaisesRegex(ValueError, message):
                parse_aff(row, fixed_projection=True)

    def test_join_preserves_each_curve_and_a_single_contact(self):
        raw = parse_aff("""
            arc(0,100,0,.5,si,0,.5,0,none,false);
            arc(101,200,.5,1,soso,.5,1,0,none,false);
            arc(200,330,1,0,b,1,0,0,none,false);
        """)
        chain, = join_arc_chains(raw)
        self.assertIsInstance(chain, ArcChain)
        self.assertEqual(chain.segments, raw)
        self.assertEqual(join_arc_chains((chain,)), (chain,))
        for i, pts in ((0,0), (0,40), (0,100), (1,100.5), (1,101), (1,130), (2,200), (2,245), (2,330)):
            self.assertEqual(chain.position(pts), raw[i].position(pts))
        phases = observations(prepare((chain,), (0.,)), move_ms=15)
        self.assertEqual([p.target_ms for p in phases if p.phase == "down"], [0])
        self.assertEqual([p.target_ms for p in phases if p.phase == "up"], [330])
        self.assertTrue(any(p.target_ms > 200 and p.phase == "move" for p in phases))

    def test_ambiguous_links_and_cross_group_links_stay_separate(self):
        start = "arc(0,100,0,.5,s,0,.5,0,none,false);"
        end = "arc(100,200,.5,1,s,.5,1,0,none,false);"
        for extra in (start + end + end, start + start + end,
                      start + "timinggroup(){" + end + "};",
                      start + end.replace("100,200", "102,200"),
                      start + end.replace(",0,none", ",1,none"),
                      start + end.replace("200,.5", "200,.501")):
            notes = parse_aff(extra)
            self.assertEqual(join_arc_chains(notes), notes)

    def test_gated_events_preserve_source_surface_even_at_equal_pixels(self):
        notes = parse_aff("""
            (100,1);
            arc(100,150,0,0,s,0,0,0,none,true)[arctap(100)];
            hold(200,300,1);
            arc(200,300,0,1,s,0,1,0,none,false);
        """)
        mapping = ScreenMap(lane1=(.33, .73), lane4=(.67, .73))
        cues = prepare(notes, (0., 0.))
        stimuli = observations(cues)
        spikes = tuple(tuple(s.target_ms for s in stimuli if s.channel == c) for c in range(2))
        trace = SimpleNamespace(output_spikes=spikes, total_spikes=len(stimuli), active_neurons=2)
        events, report = decode(cues, stimuli, trace, 0., mapping)
        self.assertEqual(report["emitted_notes"], 4)
        coincident = [e for e in events if e.t_ms == 100]
        self.assertEqual({(e.x, e.y) for e in coincident}, {mapping.lane1})
        self.assertEqual({e.surface for e in coincident}, {"floor", "sky"})
        self.assertEqual({(e.surface, e.phase) for e in events},
                         {("floor", "down"), ("floor", "up"), ("sky", "down"), ("sky", "move"), ("sky", "up")})
        for event in events:
            row = asdict(event)
            self.assertEqual(TouchEvent(**row), event)
            row.pop("surface")
            old = TouchEvent(**row)
            self.assertIsNone(old.surface)
            self.assertEqual((old.t_ms, old.contact_id, old.phase, old.x, old.y),
                             (event.t_ms, event.contact_id, event.phase, event.x, event.y))


if __name__ == "__main__":
    unittest.main()
