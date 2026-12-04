"""Device-free checks for AFF identity, timing, dispatch interruption and packet receipts."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from queue import SimpleQueue
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from flyarcaea.controller import TouchEvent
from flyarcaea.realtime import aff_perform as performer
from flyarcaea.realtime import aff_record


class AssetsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        chart = b"AudioOffset:37\n-\ntiming(0,120,4);\n(500,1);\n"
        (d / "sample.aff").write_bytes(chart)
        events = [vars(TouchEvent(500, 1, "down", .2, .8, "floor")),
                  vars(TouchEvent(550, 1, "up", .2, .8, "floor"))]
        self.source = {"version": 1, "report": {"event_clock": "chart_ms",
                       "audio_offset_ms": 37, "chart_sha256": sha256(chart).hexdigest()}, "events": events}
        performer.write_json(d / "trace.json", self.source)
        performer.write_json(d / "timing.json", dict(crossing_minus_audio_prediction_ms=-10.,
                             capture_pts_minus_draw_ms=5., send_to_callback_ms=2.))
        performer.write_json(d / "clock.json", dict(serial="test-device", guest_to_host_ns=0))
        with wave.open(str(d / "song.wav"), "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            f.writeframes(np.random.default_rng(1).integers(-2000,2000,48000,dtype="<i2").tobytes())
        self.args = NS(aff=d/"sample.aff", trace=d/"trace.json", timing=d/"timing.json",
                       guest_clock=d/"clock.json", music=d/"song.wav", serial="test-device",
                       map=None, visual_reference=None)

    def test_clock_includes_header_and_calibration_in_visual_registration(self):
        self.args.visual_reference = Path("local-reference.npz")
        with patch.object(performer, "VisualClock") as visual:
            inputs = performer.load_inputs(self.args)
        self.assertEqual(inputs.offset_ms, 20.)
        visual.assert_called_once_with(self.args.visual_reference, dispatch_offset_ms=20.)
        self.assertEqual(len(inputs.plan), 2)
        self.assertEqual(performer.optical_shift({"start_chart_ms":100., "previous_delta_ms":2.,
                         "delta_ms":12., "ramp_ms":100.}, 150.), 7.)

    def test_mismatched_chart_and_invalid_lifecycles(self):
        self.args.aff.write_text("AudioOffset:37\n-\n(550,2);", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            performer.load_inputs(self.args)
        self.source["report"].update(chart_sha256=sha256(self.args.aff.read_bytes()).hexdigest(),
                                     audio_offset_ms=37)
        self.source["events"].pop()
        performer.write_json(self.args.trace, self.source)
        with self.assertRaisesRegex(ValueError, "missing up"):
            performer.load_inputs(self.args)

    def test_visible_chart_identity(self):
        device = Mock()
        device.screenshot.return_value = np.zeros((720,1280,3),dtype=np.uint8)
        device.foreground.return_value = "moe.low.arc"
        observed = dict(title="Example", difficulty_class="FTR", display_level="8", start_xy=(100,300))
        with patch.object(performer, "inspect_selection", return_value=observed):
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                performer.selected(device, ("Different","FTR","8"), self.args.aff.parent)
            _, xy = performer.selected(device, ("Example","FTR","8"), self.args.aff.parent)
            self.assertEqual(xy, (100,300))
        device.tap_menu.assert_not_called()

    def test_chart_space_projection_with_explicit_map(self):
        self.args.map = self.args.aff.parent / "map.json"
        performer.write_json(self.args.map, {})
        performer.write_json(self.args.trace, dict(format="flywire-chart-space",
            chart_sha256=self.source["report"]["chart_sha256"], events=self.source["events"]))
        projected = performer.load_inputs(self.args).plan[0]
        expected = performer.ScreenMap().project("floor", .2, .8)
        self.assertEqual((projected.x, projected.y), expected)
        performer.write_json(self.args.trace, self.source)
        with self.assertRaisesRegex(ValueError, "already projected"):
            performer.load_inputs(self.args)


class DispatchTests(unittest.TestCase):
    def test_dispatch_and_operator_stop_release(self):
        for interruption in (None, "stop", "offline"):
            with self.subTest(interruption=interruption), tempfile.TemporaryDirectory() as directory, ExitStack() as mocks:
                out = Path(directory)
                args = NS(adb="unused", serial="unused", title="Example", difficulty="FTR", level="8",
                          trace=out/"trace", stop_file=out/"stop", out=out)
                plan = [TouchEvent(t,1,phase,.2,.8,"floor")
                        for t,phase in ((100,"down"),(130,"move"),(180,"up"))]
                data = performer.Inputs(plan,np.ones(6000),0,0.,None,{"scheduled":3})
                t = [1000.0]
                now = lambda: round(t[0]*1e9)
                fake_time = NS(monotonic=lambda:t[0], monotonic_ns=now,
                               sleep=lambda dt:t.__setitem__(0,t[0]+max(dt,.000001)))
                origin_us = now()//1000
                state = {"active":0,"sequence":0,"released":0}
                image = np.zeros((720,1280,3),dtype=np.uint8)
                class Touch:
                    screen_size=(1280,720)
                    @property
                    def active_count(self):return state["active"]
                    def down(self,*args_,**kw):
                        state["active"]=1
                        if interruption == "stop":args.stop_file.touch()
                    def move(self,*args_,**kw):pass
                    def up(self,*args_,**kw):state["active"]=0
                    def release_all(self):
                        state["released"]=state["active"]
                        state["active"]=0
                        return state["released"]
                @dataclass
                class Stats:
                    video_frames:int=1

                @contextmanager
                def recording(opts,queue):
                    def frame():
                        state["sequence"]+=1
                        if state["sequence"]==1:
                            queue.put(NS(received_ns=now()+1,pts_us=origin_us,end_pts_us=origin_us+50000,
                                      duration_us=50000,sequence=1,data=bytes(4800*2)))
                        return NS(sequence=state["sequence"],received_ns=now()+1,pts_us=now()//1000,
                                  pts_ns=now(),to_numpy=lambda:image)
                    yield NS(screen_size=(1280,720),touch=Touch(),grabber=NS(latest_video=frame,stats=Stats),
                             clock=NS(to_host_ns=lambda value:value*1000,offset_ns=0))
                guard = Mock()
                guard.poll.side_effect=lambda *a: "expired" if interruption == "offline" and state["active"] else "ok"
                scene=NS(analyze=lambda im:NS(playfield=True,paused=False,results=t[0]>1000.25))
                for name,value in dict(time=fake_time, MenuDevice=lambda *a:NS(native_size=(1280,720),tap_menu=lambda *a:None),
                    assert_guest_offline=lambda *a:NS(ok=True), NetworkGuardWorker=lambda *a,**kw:guard,
                    SceneAnchors=lambda:scene, SongProgress=lambda:NS(observe=lambda *a:None),
                    PlayfieldReference=lambda im:NS(ready=True), save_frame=lambda *a:None,
                    selected=lambda *a:(image,(100,300)), inspect_results=lambda im:{"total":1},
                    recording_session=recording, IntroAudioMatcher=lambda *a:NS(
                        match_tail=lambda *a:[(origin_us,.97),(origin_us,.98)])).items():
                    mocks.enter_context(patch.object(performer,name,value))
                if interruption:
                    with self.assertRaisesRegex(RuntimeError,"stop file|offline guard"):
                        performer.play_round(args,data)
                else:
                    self.assertEqual(performer.play_round(args,data)["status"],"settled")
                report=performer.read_json(out/"report.json")
                sent=[json.loads(x) for x in (out/"sent-clock.jsonl").read_text(encoding="utf8").splitlines()]
                self.assertEqual([x["phase"] for x in sent],["down"] if interruption else ["down","move","up"])
                self.assertEqual(report["forced_releases"],int(bool(interruption)))
                self.assertEqual(report["active_after_release"],0)
                self.assertTrue(all(e["send_pts_us"]>=e["deadline_pts_us"] for e in sent))


class RecordingTests(unittest.TestCase):
    def test_session_local_raw_archive_and_audio_feed(self):
        class Transport:
            @classmethod
            @contextmanager
            def start(cls,*opts,**kwargs):
                session=cls()
                session._video_pipeline=NS(feed=lambda p:None)
                session.grabber=NS(publish_audio=lambda p:None)
                session._video_reader_loop()
                session._audio_reader_loop()
                yield session
            def _video_reader_loop(self):
                self._video_pipeline.feed(NS(data=b"abc",pts_us=25,config=False,keyframe=True))
            def _audio_reader_loop(self):
                self.grabber.publish_audio(NS(data=b"defg",pts_us=30,received_ns=51))
        with tempfile.TemporaryDirectory() as directory, patch.object(aff_record,"ScrcpySession",Transport):
            out=Path(directory)
            args=NS(out=out,serial="unused",server="unused",adb="unused",bit_rate=100)
            queue=SimpleQueue()
            with aff_record.recording_session(args,queue):self.assertEqual(queue.get_nowait().data,b"defg")
            self.assertEqual((out/"video.h264").read_bytes(),b"abc")
            self.assertEqual((out/"video-pts.txt").read_text().strip(),"25 3 0 1")
            self.assertEqual((out/"audio.pcm").read_bytes(),b"defg")
            self.assertEqual((out/"audio-pts.txt").read_text().strip(),"30 4 51")
