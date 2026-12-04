import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import wave

from .arcade_replay import _world_position, export_project
from .controller import ScreenMap


class ArcCreateReplayTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.chart = self.root / "source.aff"
        self.chart.write_bytes(b"AudioOffset:-250\r\n-\r\ntiming(0,120,4);\r\n(2000,1);\r\n")
        self.trace = self.root / "trace.json"
        self.out = self.root / "export"
        self.info = dict(chart="missing_original_chart.aff", event_clock="chart_ms", audio_offset_ms=-250,
                         chart_sha256=hashlib.sha256(self.chart.read_bytes()).hexdigest())
        self.events = [
            dict(t_ms=2000.1, phase="down", x=.25, y=.75, contact_id=4),
            dict(t_ms=2000.1, phase="down", x=.875, y=.5, contact_id=5),
            dict(t_ms=2003.3, phase="move", x=.625, y=.875, contact_id=4),
            dict(t_ms=2012.5, phase="up", x=.625, y=.875, contact_id=4),
            dict(t_ms=2017.1, phase="up", x=.875, y=.5, contact_id=5),
        ]

    def write_trace(self):
        self.trace.write_text(json.dumps(dict(version=1, report=self.info, events=self.events)))

    def test_same_aff_chart_clock_multitouch_and_original_audio(self):
        self.write_trace()
        audio = self.root / "sample.ogg"
        audio.write_bytes(b"test audio copy")
        path = export_project(self.chart, self.trace, self.out, audio=audio, title="Demo")
        cfg = json.loads(path.read_text())["charts"][0]
        self.assertEqual((self.out / cfg["chartPath"]).read_bytes(), self.chart.read_bytes())
        self.assertEqual((self.out / cfg["audioPath"]).read_bytes(), audio.read_bytes())
        lua = (self.out / "Scenecontrol" / "0.lua").read_text()
        self.assertIn('{2001,0.25,0.25,1}', lua)
        self.assertIn('{2004,0.625,0.125,1}', lua)
        self.assertIn('{2013,0.625,0.125,0}', lua)
        self.assertIn('{2018,0.875,0.5,0}', lua)
        self.assertTrue((self.out / "Scenecontrol/finger-4.png").read_bytes().startswith(b"\x89PNG"))
        manifest = json.loads((self.out / "replay-manifest.json").read_text())
        self.assertEqual(manifest["trace_chart_verification"], "recorded_sha256")
        self.assertEqual(manifest["phases"], {"down": 2, "up": 2, "move": 1})
        with self.assertRaises(FileExistsError):
            export_project(self.chart, self.trace, self.out)

    def test_hash_more_authoritative_than_path_and_clock_mismatches_refused(self):
        self.info.update(chart=str(self.chart), chart_sha256="f"*64)
        self.write_trace()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            export_project(self.chart, self.trace, self.out)
        self.info.pop("chart_sha256")
        self.info["event_clock"] = "audio_ms"
        self.write_trace()
        with self.assertRaisesRegex(ValueError, "clock"):
            export_project(self.chart, self.trace, self.out)
        self.assertFalse(self.out.exists())

    def test_no_invented_touches_for_empty_trace_and_legacy_source_disclosure(self):
        self.events.clear()
        self.info.clear()
        self.write_trace()
        export_project(self.chart, self.trace, self.out)
        manifest = json.loads((self.out / "replay-manifest.json").read_text())
        self.assertFalse(manifest["trace_chart_verified"])
        self.assertEqual(manifest["events"], 0)
        self.assertFalse(list((self.out / "Scenecontrol").glob("*.png")))
        with wave.open(str(self.out / "silence.wav"), "rb") as wav:
            self.assertGreater(wav.getnframes()/wav.getframerate(), 1.75)

    def test_reject_missing_up_before_creating_any_project(self):
        self.events.pop()
        self.write_trace()
        with self.assertRaisesRegex(ValueError, "missing up"):
            export_project(self.chart, self.trace, self.out)
        self.assertFalse(self.out.exists())

    def test_world_projection_on_skewed_calibration_and_original_metadata(self):
        mapping = dict(lane1=[.2, .9], lane4=[.8, .84], sky00=[.25, .72],
                       sky10=[.75, .68], sky01=[.29, .32])
        self.events = [
            dict(t_ms=100, phase="down", x=.4, y=.88, contact_id=2, surface="floor"),
            dict(t_ms=100, phase="down", x=.51, y=.60, contact_id=4, surface="sky"),
            dict(t_ms=101, phase="up", x=.4, y=.88, contact_id=2, surface="floor"),
            dict(t_ms=130, phase="up", x=.51, y=.60, contact_id=4, surface="sky"),
        ]
        self.trace.write_text(json.dumps(dict(version=1, report=self.info,
                                              screen_map=mapping, events=self.events)))
        self.chart.with_suffix(".json").write_text(json.dumps(dict(
            title="Song", artist="Composer", difficulty_class="FTR", display_level="7+",
            chart={"sha256": self.info["chart_sha256"]})))
        project = export_project(self.chart, self.trace, self.out, space="world")
        settings = json.loads(project.read_text())["charts"][0]
        self.assertEqual((settings["title"], settings["composer"], settings["difficulty"]),
                         ("Song", "Composer", "FTR 7+"))
        self.assertNotIn("charter", settings)
        script = (self.out / "Scenecontrol/0.lua").read_text()
        self.assertIn("Scene.createCanvas(true)", script)
        self.assertIn('Scene.createSprite(file, "default", "notes")', script)
        self.assertIn("{100,2.125,0,1}", script)
        # AFF (0.5, 0.25) maps to (0.51, 0.60) on this non-orthogonal sky.
        world = _world_position(.51, .60, "sky", ScreenMap(**mapping))
        self.assertAlmostEqual(world[0], 0.)
        self.assertAlmostEqual(world[1], 2.125)
        self.assertNotIn("anchorMinX", script)

    def test_world_mode_refuses_ambiguous_or_degenerate_maps(self):
        mapping = ScreenMap()
        with self.assertRaisesRegex(ValueError, "floor/sky"):
            _world_position(.2, .1, None, mapping)
        with self.assertRaisesRegex(ValueError, "outside"):
            _world_position(.4, .5, "floor", mapping)
        with self.assertRaisesRegex(ValueError, "Singular"):
            _world_position(.3, .6, "sky", ScreenMap(sky10=mapping.sky00))
