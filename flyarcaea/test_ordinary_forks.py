import copy
from dataclasses import asdict
from hashlib import sha256
from unittest import TestCase

from .arc_projection import project_arc_16x9
from .controller import ScreenMap
from .ordinary_forks import project_forks


FORK = """timing(0,180,4);
arc(1000,1085,0.5,-0.25,s,1,0,0,none,false);
arc(1000,1085,0.5,1.25,s,1,0,1,none,false);
arc(1085,1255,-0.25,-0.25,s,0,0,0,none,false);
arc(1085,1255,1.25,1.25,s,0,0,1,none,false);
"""


def fixtures(chart_body=FORK):
    chart = ("AudioOffset:0\n-\n" + chart_body).encode()
    digest = sha256(chart).hexdigest()
    mapping = ScreenMap()
    events = [dict(t_ms=t, contact_id=finger, phase=phase, x=x, y=y, surface=surface)
              for t, finger, phase, x, y, surface in (
                  (940, 3, "down", 0.25, 0, "floor"), (968, 3, "up", 0.25, 0, "floor"),
                  (997, 1, "down", 0.5, 1, "sky"), (1002, 2, "down", 0.5, 1, "sky"),
                  (1053, 1, "move", -0.20, 0.33, "sky"), (1054, 2, "move", 0.72, 0.47, "sky"),
                  (1090, 1, "move", -0.25, 0, "sky"), (1091, 2, "move", 1.25, 0, "sky"),
                  (1273, 1, "up", -0.25, 0, "sky"), (1274, 2, "up", 1.25, 0, "sky"))]
    motor = dict(format="flywire-chart-space", chart_sha256=digest, events=events)
    screen = []
    for e in events:
        x, y = mapping.project(e["surface"], e["x"], e["y"])
        screen.append(dict(e, x=x, y=y, provenance="keep"))
    return dict(version=1, screen_map=asdict(mapping), events=screen,
                report=dict(chart_sha256=digest, event_clock="chart_ms")), motor, chart


class OrdinaryForkTests(TestCase):
    def test_projects_true_neural_positions_and_preserves_actions_and_inputs(self):
        screen, motor, chart = fixtures()
        original = copy.deepcopy((screen, motor))
        result = project_forks(screen, motor, chart, expected_pairs=1)
        self.assertEqual(original, (screen, motor))
        self.assertEqual(result["report"]["ordinary_forks"]["selected_events"], 8)
        self.assertEqual(result["events"][:2], screen["events"][:2])
        for before, world, after in zip(screen["events"][2:], motor["events"][2:], result["events"][2:], strict=True):
            p = project_arc_16x9(world["x"], world["y"])
            self.assertEqual(after, dict(before, x=p[0], y=p[1]))
        with self.assertRaisesRegex(ValueError, "already carries"):
            project_forks(result, motor, chart, expected_pairs=1)

    def test_rejects_wide_or_transitioning_camera_and_noinput(self):
        for chart in ("scenecontrol(800,enwidencamera,0,1);" + FORK,
                      "scenecontrol(1050,enwidencamera,120,1);" + FORK,
                      "scenecontrol(700,enwidencamera,0,1);scenecontrol(960,enwidencamera,90,0);" + FORK,
                      "timinggroup(noinput){" + FORK + "};"):
            with self.subTest(chart=chart), self.assertRaisesRegex(ValueError, "ordinary forks"):
                project_forks(*fixtures(chart), expected_pairs=1)

    def test_completed_return_to_ordinary(self):
        controls = "scenecontrol(0,enwidencamera,100,1);scenecontrol(700,enwidencamera,100,0);"
        out = project_forks(*fixtures(controls + FORK), expected_pairs=1)
        self.assertEqual(out["report"]["ordinary_forks"]["changed_events"], 8)

    def test_requires_matching_digest_and_unique_complete_normalized_paths(self):
        screen, motor, chart = fixtures()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            project_forks(screen, motor, chart+b"\n", expected_pairs=1)
        for which in ("screen", "motor"):
            s, m, _ = fixtures()
            del (s if which=="screen" else m)["events"][4]
            with self.subTest(missing_move=which), self.assertRaisesRegex(ValueError, "lifecycles differ"):
                project_forks(s,m,chart,expected_pairs=1)
        motor["events"][4]["x"] = 0.4
        with self.assertRaisesRegex(ValueError, "baseline"):
            project_forks(screen,motor,chart,expected_pairs=1)
        with self.assertRaisesRegex(ValueError, "expected 2 ordinary forks"):
            project_forks(*fixtures(),expected_pairs=2)

    def test_missing_end_reverse_side_and_ambiguous_duplicate_branch(self):
        missing_stationary=FORK.replace("arc(1085,1255,1.25,1.25,s,0,0,1,none,false);", "")
        for chart in (missing_stationary, FORK.replace("0.5,-0.25", "0.5,1.25")):
            with self.assertRaisesRegex(ValueError, "found 0"):
                project_forks(*fixtures(chart),expected_pairs=1)
        with self.assertRaisesRegex(ValueError, "ambiguous stationary"):
            project_forks(*fixtures(FORK+"arc(1085,1245,1.25,1.25,s,0,0,1,none,false);"),expected_pairs=1)
