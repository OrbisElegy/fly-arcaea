from copy import deepcopy
from hashlib import sha256
import json
import unittest

from .outer_arc_heads import calibrate_heads


def inputs():
    chart = (b"AudioOffset:0\n-\narc(1000,1225,1.25,1.25,sisi,1,0,1,none,false);\n"
             b"arc(1000,1225,0.75,0.75,s,1,1,0,none,true)[arctap(1112)];\n(1112,4);\n")
    digest = sha256(chart).hexdigest()
    points = [(995, 2, "down", 1.25, 1, "sky"), (995, 3, "down", 1.25, 0, "floor"),
              (995, 4, "down", 1.25, 1, "sky"), (1010, 2, "move", 1.25, .8, "sky"),
              (1020, 3, "up", 1.25, 0, "floor"), (1032, 4, "up", 1.25, 1, "sky"),
              (1190, 2, "move", 1.25, .1, "sky"), (1240, 2, "up", 1.25, 0, "sky")]
    world = [dict(t_ms=t, contact_id=f, phase=p, x=x, y=y, surface=s) for t, f, p, x, y, s in points]
    motor = json.dumps(dict(format="flywire-chart-space", chart_sha256=digest, events=world)).encode()
    screen = dict(version=1, report=dict(chart_sha256=digest, event_clock="chart_ms"),
                  events=[dict(e, x=.82, y=.75-e["y"]*.4, annotation="kept") for e in world])
    target = dict(arc_start_ms=1000, down_ms=995, arctap_ms=1112, arc_x=1.25, arctap_x=.75,
                  source_screen_xy=[.82,.35], target_screen_x=.9)
    profile = dict(version=1, chart_sha256=digest, motor_sha256=sha256(motor).hexdigest(), targets=[target])
    return screen, motor, chart, profile


class OuterArcHeadsTests(unittest.TestCase):
    def test_explicit_lf_digest_accepts_identical_portable_json(self):
        s, m, c, p = inputs()
        lf = json.dumps(json.loads(m), indent=2).encode()
        crlf = lf.replace(b"\n", b"\r\n")
        p.update(motor_sha256=sha256(crlf).hexdigest(), motor_lf_sha256=sha256(lf).hexdigest())
        self.assertEqual(calibrate_heads(s, crlf, c, p)["events"], calibrate_heads(s, lf, c, p)["events"])
        with self.assertRaisesRegex(ValueError,"neural input hash"):
            calibrate_heads(s, lf+b"\n", c, p)

    def test_only_one_down_x_even_with_simultaneous_floor_and_independent_sky_tap(self):
        s, m, c, p = inputs()
        before = deepcopy(s)
        out = calibrate_heads(s, m, c, p, side="right")
        self.assertEqual(s, before)
        self.assertEqual(out["events"], [dict(before["events"][0], x=.9), *before["events"][1:]])
        self.assertEqual(out["report"]["outer_arc_heads"]["targets"][0]["contact_id"], 2)
        with self.assertRaisesRegex(ValueError, "already applied"):
            calibrate_heads(out, m, c, p)

    def test_chart_motor_and_source_screen_evidence_required(self):
        s, m, c, p = inputs()
        for motor, chart in ((m, c+b"\n"), (m+b"\n", c)):
            with self.assertRaisesRegex(ValueError, "hash"):
                calibrate_heads(s, motor, chart, p)
        s["events"][0]["y"] += .01
        with self.assertRaisesRegex(ValueError, "source position"):
            calibrate_heads(s, m, c, p)

    def test_rejects_wrong_link_side_duplicate_out_of_bounds_and_missing_move(self):
        for changes in ({"arctap_ms":1113}, {"arc_x":.75}, {"target_screen_x":1.01}, {"down_ms":996}):
            s, m, c, p = inputs()
            p["targets"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                calibrate_heads(s, m, c, p)
        s, m, c, p = inputs()
        p["targets"] *= 2
        with self.assertRaisesRegex(ValueError, "unique, unused"):
            calibrate_heads(s, m, c, p)
        s, m, c, p = inputs()
        del s["events"][3]
        with self.assertRaisesRegex(ValueError, "lifecycles differ"):
            calibrate_heads(s, m, c, p)

    def test_cannot_select_a_floor_or_standalone_sky_lifecycle(self):
        s, m, c, p = inputs()
        s["events"] = [r for r in s["events"] if r["contact_id"] != 2]
        with self.assertRaisesRegex(ValueError, "unique, unused"):
            calibrate_heads(s, m, c, p)
        with self.assertRaisesRegex(ValueError, "requested side"):
            calibrate_heads(*inputs(), side="left")
