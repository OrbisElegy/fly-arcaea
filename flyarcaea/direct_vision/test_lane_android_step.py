"""Protocol, pointer and timing tests using an in-memory step fixture."""

from contextlib import ExitStack, contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest import mock
import zipfile

import numpy as np

from . import lane_android_step as driver


class StepFixture:
    def __init__(self, total=6):
        self.total, self.step, self.ack = total, 0, 0
        self.rendered_step = self.rendered_ack = -1
        self.events = []
        self.active = {}
        self.touch = self
        self.frame = None
        self.draw_seq = 0
        self.freeze_ack = False
        self.commands = []

    @property
    def pts(self):
        return self.step*1_000_000_000//60

    def latest_video(self, max_age_ms):
        if self.frame is not None and self.rendered_step == self.step and (
                self.rendered_ack == self.ack or self.freeze_ack):
            return self.frame
        rgb = np.zeros((120, 240, 3), dtype=np.uint8)
        for y, color, code in ((.0575, (233, 88, 146), self.step), (.1045, (62, 188, 225), self.ack)):
            rgb[round(120*y), round(240*.0175)] = color
            for i in range(16):
                rgb[round(120*y), round(240*(.046+.016*i))] = 230 if code >> i & 1 else 45
        self.draw_seq += 1
        self.frame = SimpleNamespace(sequence=self.draw_seq, received_ns=time.monotonic_ns(),
                                     pts_ns=1_000_000_000+self.draw_seq, rgb=rgb)
        self.rendered_step, self.rendered_ack = self.step, self.ack
        self.events.append(dict(kind="draw", step=self.step, frame_seq=self.step,
                                draw_ns=time.monotonic_ns(), ack_seq=self.ack))
        return self.frame

    def control(self, cmd, **options):
        if cmd == "step":
            assert options == {"run_id": "run", "from": self.step, "expect_ack": self.ack}
            assert self.rendered_step == self.step and self.rendered_ack == self.ack
            self.commands.append((self.step, self.ack))
            self.step += 1
        return dict(ok=True, ready=True, run_id="run", step=self.step, logical_ns=self.pts,
                    drawn_step=self.rendered_step, drawn_ack=self.rendered_ack, ack_seq=self.ack,
                    complete=self.step == self.total)

    def _touch(self, phase, pointer):
        self.ack += 1
        self.events.append(dict(kind="touch", phase=phase, seq=self.ack, step=self.step,
                                logical_ns=self.pts, event_ns=time.monotonic_ns(),
                                callback_ns=time.monotonic_ns(), action_index=list(self.active).index(pointer),
                                pointers=list(self.active.values())))

    def down(self, pointer, x, y, normalized):
        assert normalized
        self.active[pointer] = dict(id=pointer, x=x*240, y=y*120)
        self._touch("down" if len(self.active) == 1 else "pointer_down", pointer)

    def up(self, pointer):
        self._touch("up" if len(self.active) == 1 else "pointer_up", pointer)
        del self.active[pointer]


def run(fixture, predict, **kwargs):
    steps, frames, decisions, sends = [], [], [], []
    outcome = driver._run_steps(fixture, fixture.control, fixture.control("state"),
                                lambda: None, lambda: None, predict, 0, steps, frames, decisions,
                                sends, max_steps=20, frame_timeout=.08, **kwargs)
    return outcome, steps, frames, decisions, sends


class AndroidStepTests(TestCase):
    def test_masked_logical_pts_and_acknowledged_chord_before_every_advance(self):
        guest = StepFixture()
        seen = []

        def policy(rgb, pts):
            self.assertIsNone(driver.android.read_marker(rgb))
            self.assertTrue(np.all(rgb[:17] == (17, 20, 28)))
            seen.append(pts)
            return [dict(lane=lane, eta_ms=16) for lane in (0, 2)] if pts == 0 else []

        outcome, steps, frames, decisions, sends = run(guest, policy)
        self.assertEqual(seen, [n*1_000_000_000//60 for n in range(7)])
        self.assertEqual([(r["step"], r["phase"]) for r in sends], [(1, "down")]*2 + [(4, "up")]*2)
        self.assertListEqual(guest.commands, [(0, 0), (1, 2), (2, 2), (3, 2), (4, 4), (5, 4)])
        self.assertEqual((len(steps), len(frames), len(decisions)), (7, 9, 2))
        self.assertEqual(outcome["unsent_future_downs"], 0)
        truth = dict(run_id="run", t0_ns=0, clock_mode="step", width=240, height=120,
                     notes=[dict(id=i, group=0, lane=lane, target_ns=seen[1]) for i,lane in enumerate((0,2))])
        events = guest.events + [dict(kind="judgement", run_id="run", matched=True, touch_seq=i,
                                      signed_error_ns=0) for i in (1,2)]
        events.append(dict(kind="complete", run_id="run", hits=2, misses=0, extra_downs=0))
        report = driver._audit(truth, events, sends, frames, "run")
        self.assertTrue(report["transport_valid"], report["errors"])
        self.assertEqual((report["hits"], report["chords_hit"], report["android_score"]["hits"]), (2, 1, 2))
        incorrect = [dict(sends[0], step=3), *sends[1:]]
        self.assertFalse(driver._audit(truth, events, incorrect, frames, "run")["transport_valid"])

    def test_no_advance_on_unconfirmed_motion_event(self):
        guest = StepFixture()
        guest.freeze_ack = True
        with self.assertRaisesRegex(TimeoutError, "step 1, ack 1"):
            run(guest, lambda rgb, pts: [dict(lane=1, eta_ms=16)] if pts == 0 else [])
        self.assertEqual(guest.commands, [(0, 0)])

    def test_blank_and_slow_policy_restore_dedup_without_rewinding_perception(self):
        guest = StepFixture(total=4)
        state = np.full(4, -np.inf)
        seen = []

        def policy(rgb, pts):
            self.assertTrue(np.isneginf(state).all())
            seen.append(pts)
            state[1] = pts
            return [dict(lane=1, eta_ms=16)]

        _, steps, frames, decisions, sends = run(guest, policy, inference_budget_ms=1e-9,
                                                 decision_state=state)
        self.assertEqual((len(seen), len(steps), len(frames)), (5, 5, 5))
        self.assertFalse(decisions or sends)
        self.assertTrue(all(r["budget_expired"] and r["discarded_proposals"] == 1 for r in steps))
        truth = dict(run_id="run", t0_ns=0, clock_mode="step", width=240, height=120, notes=[])
        done = dict(kind="complete", run_id="run", hits=0, misses=0, extra_downs=0)
        report = driver._audit(truth, guest.events+[done], sends, frames, "run")
        self.assertTrue(report["blank_no_touches"] and report["transport_valid"])
        self.assertEqual(driver._timings(steps)["predict_ms"]["n"], 5)

    def test_complete_archive_keeps_guest_truth_out_of_running_policy(self):
        guest = StepFixture(total=3)
        guest.alive, guest.release_all = True, mock.Mock()
        running = False
        seen = []
        truth = dict(clock_mode="step", profile="blank", seed=7193, groups=1, lead_ms=150,
                     start_ms=150, interval_ms=180, mirror=True, run_id="run", t0_ns=0,
                     notes=[], width=240, height=120)

        @contextmanager
        def connect(*_):
            nonlocal running
            running = True
            try:
                yield guest.control, guest.control("state")
            finally:
                running = False

        def policy(rgb, pts):
            self.assertTrue(running)
            seen.append(pts)
            return []

        def read(adb, serial, name):
            self.assertFalse(running, "ground truth was read while inference was active")
            if name == "session.json":
                return json.dumps(truth)
            done = dict(kind="complete", run_id="run", hits=0, misses=0, extra_downs=0)
            return driver.android._dump_rows(guest.events+[done])

        with TemporaryDirectory() as out, ExitStack() as scope:
            scope.enter_context(mock.patch.object(driver.android.ScrcpySession, "start",
                                                  return_value=nullcontext(guest)))
            scope.enter_context(mock.patch.object(driver, "step_connection", side_effect=connect))
            scope.enter_context(mock.patch.object(driver.android.Device, "foreground",
                                                  return_value=driver.android.PACKAGE))
            scope.enter_context(mock.patch.object(driver.android, "assert_guest_offline"))
            scope.enter_context(mock.patch.object(driver.android, "_adb"))
            scope.enter_context(mock.patch.object(driver.android, "_read_app", side_effect=read))
            guard = scope.enter_context(mock.patch.object(driver.android, "NetworkGuardWorker"))
            guard.return_value.poll.return_value = "ok"
            report = driver.run_step_calibration(adb="mock", serial="fake", server="mock", out=out,
                                                  predict=policy, profile="blank", groups=1, mirror=True,
                                                  interval_ms=180, start_ms=150, lead_ms=150)
            self.assertTrue(report["transport_valid"])
            self.assertEqual(report["steps"], 4)
            with zipfile.ZipFile(Path(out)/"step.zip") as archive:
                self.assertEqual(json.loads(archive.read("truth.json")), truth)
                frames = [json.loads(line) for line in archive.read("frames.jsonl").splitlines()]
                self.assertEqual([r["logical_ns"] for r in frames], seen)
                self.assertNotEqual([r["capture_pts_ns"] for r in frames], seen)
