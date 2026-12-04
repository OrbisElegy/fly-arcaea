from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase, mock
import zipfile

import numpy as np

from . import android_lane as driver
from .input_latency import clock_interval, down_readout_latency


class AndroidLaneTests(TestCase):
    def test_readout_latency_joins_actual_clock_domains_and_preserves_scheduled_wait(self):
        ms = driver.MS
        sample = dict(source={"readout_ready_host_ns": 200*ms}, down_due_host_ns=225*ms,
                      down_send_host_ns=226*ms, down_callback_ns=128*ms)
        legacy = dict(source={"truth_note": 1})
        result = down_readout_latency([sample, legacy], 100*ms)
        self.assertEqual(1, result["count"])
        self.assertEqual(28, result["readout_to_callback_ms"]["p50"])
        self.assertEqual(25, result["planned_wait_ms"]["p50"])
        self.assertEqual(1, result["actionable_to_send_ms"]["p50"])
        self.assertEqual(3, result["actionable_to_callback_ms"]["p50"])
        self.assertIsNone(down_readout_latency([legacy], 100*ms))

    def test_bracketed_clock_respects_uptime_truncation_and_clock_domain(self):
        ms = driver.MS
        pair = dict(mono_before_ns=97*ms, mono_after_ns=98*ms, elapsed_realtime_ns=100*ms)
        samples = [(1009*ms, 1011*ms, 100*ms), (1017*ms, 1019*ms, 110*ms)]
        self.assertEqual(clock_interval(samples, pair), (901*ms, 912*ms))
        with self.assertRaisesRegex(ValueError, "no common offset"):
            clock_interval([*samples, (1900*ms, 1901*ms, 100*ms)], pair)

    def test_optical_encoding_and_non_fixture(self):
        rgb = np.zeros((720, 1280, 3), np.uint8)
        self.assertIsNone(driver.read_marker(rgb))
        for seq, y, color in ((319, .0575, (233, 88, 146)), (12, .1045, (62, 188, 225))):
            rgb[round(y*720), round(.0175*1280)] = color
            for i in range(16):
                rgb[round(y*720), round((.046+.016*i)*1280)] = 230 if seq >> i & 1 else 50
        self.assertEqual(driver.read_marker(rgb), (319, 12))

    def test_clock_ignores_slow_startup_and_optics_do_not_use_host_receipts(self):
        ms = driver.MS
        # Guest seconds=1.00 implies quantized midpoint 1005 ms. True host
        # offset to guest monotonic includes 3 ms where BOOTTIME advanced.
        def adb(*args):
            if args[-1] == "/proc/uptime":
                return "1.00 1.00"
            return '"t0_ns":1000000000\n"elapsed_realtime_ns":1003000000\n'
        times = []
        for before, after in [(1100, 1199), (1104, 1116), (1103, 1117), (1102, 1118),
                              (1100, 1144), (1100, 1145), (1100, 1146)]:
            times += [before*ms, after*ms]
        with mock.patch.object(driver, "_adb", side_effect=adb), mock.patch.object(
                driver.time, "monotonic_ns", side_effect=times):
            offset, _ = driver._clock_offset("adb", "test")
        self.assertEqual(offset, 108*ms)
        draws = [{"kind": "draw", "frame_seq": i, "draw_ns": i*16*ms} for i in range(1, 13)]
        frames = [{"draw_seq_low16": i, "pts_ns": i*16*ms + (44 if i == 1 else 38)*ms,
                   "recv_host_ns": 50_000_000_000+i*16*ms} for i in range(1, 13)]
        self.assertEqual(driver._presentation_offset(frames, draws)["pts_minus_draw_ns"], 38*ms)

    def test_mirrored_chord_requires_two_separate_overlapping_guest_pointers(self):
        truth = {"width": 1000, "height": 1000, "run_id": "test", "mirror": True,
                 "notes": [{"lane": lane, "target_ns": 100*driver.MS, "group": 0, "id": n}
                           for n, lane in enumerate((3, 1))]}
        fingers = [{"id": 8, "x": 800, "y": 780}, {"id": 3, "x": 400, "y": 780}]
        trace = []
        sent = []
        for seq, (phase, lane, pid, index, pointers, at_ms) in enumerate((
            ("down", 3, 1, 0, fingers[:1], 99), ("pointer_down", 1, 2, 1, fingers, 101),
            ("pointer_up", 3, 1, 0, fingers, 149), ("up", 1, 2, 0, fingers[1:], 151),
        ), 1):
            trace.append({"kind": "touch", "seq": seq, "phase": phase, "action_index": index,
                          "event_ns": at_ms*driver.MS, "callback_ns": (at_ms+1)*driver.MS,
                          "pointers": pointers})
            sent.append({"phase": phase.removeprefix("pointer_"), "lane": lane, "pointer": pid,
                         "send_host_ns": at_ms*driver.MS, "source": {"capture_sequence": 1}})
        trace += [{"kind": "draw", "frame_seq": 10, "ack_seq": 4, "draw_ns": 157*driver.MS},
                  {"kind": "complete", "run_id": "test"}]
        frames = [{"draw_seq_low16": 10, "ack_seq_low16": 4, "recv_host_ns": 180*driver.MS}]
        result = driver.audit_episode(truth, trace, sent, frames)
        self.assertTrue(result["transport_valid"])
        self.assertEqual((result["hits"], result["chords_hit"], result["extra_pairs"]), (2, 1, 0))
        self.assertEqual([p["host_pointer"] for p in result["touch_pairs"]], [1, 2])
        damaged = driver.audit_episode(truth, trace[:3]+trace[4:], sent, frames)
        self.assertFalse(damaged["transport_valid"])
        self.assertIn("outstanding_guest_pointers", damaged["errors"])

    def test_blank_counts_spurious_taps_and_dedup_is_per_lane(self):
        truth = {"width": 1280, "height": 720, "run_id": "blank", "notes": []}
        events = [{"kind": "draw", "frame_seq": 1, "draw_ns": 20, "ack_seq": 0},
                  {"kind": "complete", "run_id": "blank"}]
        frames = [{"draw_seq_low16": 1, "ack_seq_low16": 0, "recv_host_ns": 29}]
        result = driver.audit_episode(truth, events, [], frames)
        self.assertTrue(result["transport_valid"])
        self.assertTrue(result["blank_no_touches"])
        queue = driver.TouchSchedule(None, lambda: None)
        self.assertEqual(queue.submit(1, 100, 1000, {}), 1)
        self.assertIsNone(queue.submit(1, 200, 1100, {}))
        self.assertEqual(queue.submit(3, 100, 1000, {}), 2)

    def test_run_archives_masked_policy_input_and_independent_guest_evidence(self):
        offset, presentation = 18_000*driver.MS, 42*driver.MS
        start = time.monotonic_ns()
        events, inputs = [], []
        previous = None
        closed = False
        touch = mock.Mock()
        fake = SimpleNamespace(touch=touch, alive=True)
        limits = dict(profile="blank", mirror=True, lead_ms=150, start_ms=250,
                      interval_ms=650, groups=1, seed=4)
        truth = {**limits, "t0_ns": start-offset, "width": 320, "height": 180,
                 "run_id": "fake", "notes": []}

        def latest_video(*, max_age_ms):
            nonlocal previous
            now = time.monotonic_ns()
            count = (now-start)//(6*driver.MS) + 1
            if previous is None or previous.sequence != count:
                rgb = np.full((180, 320, 3), 45, dtype=np.uint8)
                for y, fingerprint, code in ((.0575, (233, 88, 146), count),
                                             (.1045, (62, 188, 225), 0)):
                    row = round(180*y)
                    rgb[row, round(320*.0175)] = fingerprint
                    for bit in range(16):
                        rgb[row, round(320*(.046+.016*bit))] = 230 if code >> bit & 1 else 45
                events.append({"kind": "draw", "draw_ns": now-offset, "frame_seq": count, "ack_seq": 0})
                previous = SimpleNamespace(rgb=rgb, sequence=count, received_ns=now,
                                           pts_ns=now-offset+presentation)
            return previous

        def predict(rgb, pts_ns):
            self.assertTrue(np.all(rgb[:26] == (17, 20, 28)))
            self.assertIsNone(driver.read_marker(rgb))
            inputs.append(pts_ns)
            return []

        def close():
            nonlocal closed
            closed = True

        def read_app(adb, serial, name):
            if name == "session.json":
                self.assertTrue(closed, "pixel policy may not read fixture truth while running")
                return json.dumps(truth)
            complete = [{"kind": "complete", "run_id": "fake"}] if closed else []
            return driver._dump_rows(events + complete)

        fake.latest_video = latest_video
        touch.release_all.side_effect = close
        offline = SimpleNamespace(ok=True, summary=lambda: {"ok": True})
        with TemporaryDirectory() as output, ExitStack() as scope:
            scope.enter_context(mock.patch.object(driver, "assert_guest_offline", return_value=offline))
            scope.enter_context(mock.patch.object(driver.Device, "foreground", return_value=driver.PACKAGE))
            scope.enter_context(mock.patch.object(driver.ScrcpySession, "start", return_value=nullcontext(fake)))
            cmd = scope.enter_context(mock.patch.object(driver, "_adb", return_value=""))
            scope.enter_context(mock.patch.object(driver, "_clock_offset", return_value=(offset, {})))
            scope.enter_context(mock.patch.object(driver, "_read_app", side_effect=read_app))
            report = driver.run_calibration(adb="mock", serial="test", server="mock", out=output,
                                            **limits, predict=predict)
            self.assertEqual(report["clock_calibration"]["optical"]["pts_minus_draw_ns"], presentation)
            self.assertTrue(report["transport_valid"] and report["blank_no_touches"])
            self.assertGreater(len(inputs), 18)
            self.assertEqual(report["frames"], len(inputs))
            self.assertIn(driver.PACKAGE + "/.CalibrationActivity", cmd.call_args.args)
            with zipfile.ZipFile(Path(output)/"calibration.zip") as archive:
                frames = [json.loads(row) for row in archive.read("frames.jsonl").splitlines()]
                self.assertEqual([row["pts_ns"] for row in frames], inputs)
                self.assertTrue(all(row["pts_ns"]-row["guest_draw_ns"] == presentation for row in frames))
                self.assertEqual(json.loads(archive.read("truth.json")), truth)
            touch.down.assert_not_called()
            touch.up.assert_not_called()
