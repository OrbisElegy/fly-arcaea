import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from . import session
from .device import Device
from .status import StatusSession


UNKNOWN, MENU, BLUE, RED, RESULT, OTHER_RESULT, SCROLLED_MENU = range(7)
RANDOM_XY = (10, 6)
START_XY = (8, 3)
BACK_XY = (1, 6)
BLUE_CHART = {"title": "Blue", "difficulty_class": "PST", "display_level": "2"}
RED_CHART = {"title": "Red", "difficulty_class": "PRE", "display_level": "7+"}


def selection(frame, *, read_chart=True):
    marker = int(frame[0, 0, 0])
    if marker not in (MENU, BLUE, RED, SCROLLED_MENU):
        return None
    chart = {BLUE: BLUE_CHART, RED: RED_CHART}.get(marker)
    return {"random_xy": None if marker == SCROLLED_MENU else RANDOM_XY,
            "start_xy": START_XY if chart else None,
            **(chart if chart and read_chart else {})}


def results(frame):
    marker = int(frame[0, 0, 0])
    if marker not in (RESULT, OTHER_RESULT):
        return None
    return {"score": 0 if marker == RESULT else 1, "pure": 0, "far": 0, "lost": 100,
            "outcome": "TRACK LOST", "return_xy": BACK_XY}


class Clock:
    def __init__(self):
        self.elapsed = 0.0

    def sleep(self, seconds):
        self.elapsed += seconds

    def monotonic(self):
        return self.elapsed

    def monotonic_ns(self):
        return round(self.elapsed * 1_000_000_000)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        args = SimpleNamespace(adb="unused", serial="test-" + uuid4().hex, timing_seed=None,
                               rounds=1, menu_timeout=2.0, round_timeout=240.0,
                               calibration="test-calibration", freeze_timing=False, server="unused")
        self.status = self.enterContext(StatusSession(self.root, args.serial))
        self.device = self.enterContext(patch.object(session, "Device", autospec=True)).return_value
        self.device.adb = args.adb
        self.device.serial = args.serial
        self.device.foreground.return_value = "moe.low.arc"
        self.enterContext(patch.object(session, "assert_guest_offline"))
        self.enterContext(patch.object(session, "inspect_selection", selection))
        self.enterContext(patch.object(session, "inspect_results", results))
        self.enterContext(patch.object(session, "time", Clock()))
        self.batch = session.Batch(args, self.status)
        self.seeds = []

    def frames(self, *markers):
        stream = iter(markers)
        self.captures = []

        def screenshot():
            img = np.full((8, 12, 3), next(stream, UNKNOWN), dtype=np.uint8)
            self.captures.append(img)
            return img

        self.device.screenshot.side_effect = screenshot

    def fake_play(self, chart):
        self.seeds.append(self.batch.seed)
        path = self.batch.folder / "timing.json"
        path.write_text('{"offset":1}', encoding="utf-8")
        self.batch.record["injected"] = 3
        return path

    def log(self, round_number):
        path = self.status.run_dir / f"round-{round_number:03d}" / "menu.jsonl"
        return [json.loads(line)["action"] for line in path.read_text(encoding="utf-8").splitlines()]

    def test_fixed_chart_repeats_without_random_and_records_alternating_variants(self):
        self.batch.args.rounds = 2
        self.batch.args.repeat_current = True
        self.batch.args.compare_ground_readout = self.root
        self.batch.args.freeze_timing = True
        self.frames(*([BLUE, BLUE, RESULT, RESULT, BLUE, BLUE] * 2))
        with patch.object(self.batch, "play", side_effect=self.fake_play) as play:
            self.batch.run()
        self.assertEqual([call.args[0] for call in play.call_args_list], [BLUE_CHART, BLUE_CHART])
        self.assertEqual(self.log(1), ["back_to_selection"])
        self.assertEqual(self.log(2), ["back_to_selection"])
        records = [json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted((self.status.run_dir / "episodes").glob("*.json"))]
        self.assertEqual([row["controller_variant"] for row in records], ["baseline", "ground_readout"])
        self.device.scroll_song_list.assert_not_called()

    def test_fixed_chart_does_not_launch_after_selection_changes_between_rounds(self):
        self.batch.args.rounds = 2
        self.batch.args.repeat_current = True
        self.frames(BLUE, BLUE, RESULT, RESULT, BLUE, BLUE, RED, RED, RED, RED)
        with patch.object(self.batch, "play", side_effect=self.fake_play) as play:
            with self.assertRaisesRegex(RuntimeError, "reading_fixed_chart"):
                self.batch.run()
        play.assert_called_once_with(BLUE_CHART)
        self.assertEqual(self.status.snapshot["last_episode"]["status"], "failed")

    def test_two_rounds_retry_unchanged_verify_result_then_promote(self):
        self.batch.args.rounds = 2
        self.frames(
            MENU, MENU, MENU, BLUE, UNKNOWN, BLUE, BLUE,
            OTHER_RESULT, RESULT, RESULT, MENU, MENU,
            BLUE,
            BLUE, BLUE, BLUE, BLUE,  # First tap on round two left Blue selected.
            BLUE, BLUE, RED, RED, RESULT, RESULT, MENU, MENU,
        )
        with patch.object(self.batch, "play", side_effect=self.fake_play):
            self.batch.run()
        self.assertEqual(self.seeds, [None, self.status.run_dir / "round-001" / "timing.json"])
        self.assertEqual(self.batch.seen, [BLUE_CHART, RED_CHART])
        self.assertEqual(self.log(1), ["random", "back_to_selection"])
        self.assertEqual(self.log(2), ["random", "random", "back_to_selection"])
        record = self.status.snapshot["last_episode"]
        self.assertEqual(record["draws"], [
            {"attempt": 1, "chart": BLUE_CHART, "repeated": True,
             "skipped_reason": "selection_unchanged"},
            {"attempt": 2, "chart": RED_CHART, "repeated": False, "skipped_reason": None},
        ])
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["result"]["score"], 0)
        self.assertNotIn("return_xy", record["result"])
        self.assertEqual(record["result"]["outcome"], "TRACK LOST")
        self.assertEqual(Path(record["timing_checkpoint"]), self.batch.seed)
        self.assertEqual(self.device.screenshot.call_count, 25)
        for call, frame_index in zip(self.device.tap_menu.call_args_list, (2, 9, 14, 18, 22),
                                     strict=True):
            self.assertIs(call.args[1], self.captures[frame_index])

    def test_missing_result_and_unconfirmed_return_do_not_promote(self):
        for stage in ("reading_result", "returning_to_selection"):
            with self.subTest(stage=stage):
                # Each case runs in its own batch directory with an existing seed.
                serial = "test-" + uuid4().hex
                with StatusSession(self.root, serial) as status:
                    batch = session.Batch(self.batch.args, status)
                    previous = self.root / "prior.json"
                    batch.seed = previous
                    markers = [MENU, MENU, MENU, BLUE, BLUE]
                    if stage == "returning_to_selection":
                        markers.extend((RESULT, RESULT))
                    self.frames(*markers)
                    candidate = self.root / "candidate.json"
                    candidate.write_text("{}", encoding="utf-8")
                    with patch.object(batch, "play", return_value=candidate):
                        with self.assertRaisesRegex(RuntimeError, stage):
                            batch.run()
                    self.assertEqual(batch.seed, previous)
                    self.assertFalse(batch.seen)
                    record = status.snapshot["last_episode"]
                    self.assertNotIn("timing_checkpoint", record)
                    self.assertEqual(record["status"], "failed")
                    self.assertEqual(record["failed_phase"], stage)
                    self.assertEqual(record["result"] is None, stage == "reading_result")
                    taps = [call.args[0] for call in self.device.tap_menu.call_args_list]
                    self.assertEqual(taps, [RANDOM_XY] if stage == "reading_result"
                                     else [RANDOM_XY, BACK_XY])
                    self.device.tap_menu.reset_mock()

    def test_three_unchanged_draws_never_start_the_song(self):
        self.frames(*([BLUE] * 13))
        with patch.object(self.batch, "play") as play:
            with self.assertRaisesRegex(RuntimeError, "same chart"):
                self.batch.run()
        play.assert_not_called()
        self.assertEqual(self.log(1), ["random"] * 3)
        self.assertEqual(len(self.status.snapshot["last_episode"]["draws"]), 3)
        self.assertIsNone(self.batch.seed)

    def test_play_rechecks_chart_and_requires_two_matching_popup_observations(self):
        self.batch.folder = self.status.run_dir / "round-001"
        self.batch.folder.mkdir()
        self.batch.record = {}
        self.frames(RED, BLUE, BLUE)
        set_point = (5, 5)
        accepted = Event()
        def accept(point, reference):
            self.assertIs(reference, self.captures[-1])
            if point == set_point:
                accepted.set()

        self.device.tap_menu.side_effect = accept
        popup = {"action": "confirm_note_speed", "start_xy": set_point}
        wrong_popup = {"action": "confirm_note_speed", "start_xy": (4, 4)}

        def controller(options):
            control = options.training_episode
            control.ready.set()
            if not control.started.wait(2) or not accepted.wait(2):
                return 1
            options.out.mkdir()
            (options.out / "summary.json").write_text(json.dumps({
                "injector": {"counts": {"injected": 8}, "active_contacts": []},
            }), encoding="utf-8")
            options.timing_state_out.write_text("{}", encoding="utf-8")
            control.consumed.set()
            return 0

        with patch.object(session, "run_realtime", side_effect=controller), patch.object(
            session, "inspect_confirmation", side_effect=[popup, wrong_popup, popup, popup]
        ) as confirm:
            candidate = self.batch.play(BLUE_CHART)
        self.assertTrue(candidate.exists())
        self.assertEqual(self.batch.record["injected"], 8)
        self.assertEqual(confirm.call_count, 4)
        self.assertEqual(self.log(1), ["start_chart", "confirm_note_speed"])
        self.assertEqual([entry.args[0] for entry in self.device.tap_menu.call_args_list],
                         [START_XY, set_point])

    def test_return_reveals_random_before_promoting_checkpoint(self):
        self.frames(MENU, MENU, MENU, BLUE, BLUE, RESULT, RESULT,
                    SCROLLED_MENU, SCROLLED_MENU, SCROLLED_MENU, MENU)

        def swipe():
            self.assertIsNone(self.batch.seed)
            self.assertEqual(self.status.snapshot["episode_count"], 0)
            return {"from_xy_px": [10, 7], "to_xy_px": [10, 2], "duration_ms": 90}

        self.device.scroll_song_list.side_effect = swipe
        with patch.object(self.batch, "play", side_effect=self.fake_play):
            self.batch.run()
        self.device.scroll_song_list.assert_called_once_with()
        self.assertEqual(self.log(1), ["random", "back_to_selection", "scroll_song_list"])
        self.assertEqual(self.batch.seed, self.status.run_dir / "round-001" / "timing.json")
        self.assertEqual(self.status.snapshot["last_episode"]["status"], "completed")

    def test_unknown_page_after_back_cannot_scroll_or_promote(self):
        self.frames(MENU, MENU, MENU, BLUE, BLUE, RESULT, RESULT, SCROLLED_MENU, SCROLLED_MENU)
        with patch.object(self.batch, "play", side_effect=self.fake_play):
            with self.assertRaisesRegex(RuntimeError, "Random button"):
                self.batch.run()
        self.device.scroll_song_list.assert_not_called()
        self.assertEqual(self.log(1), ["random", "back_to_selection"])
        self.assertIsNone(self.batch.seed)
        self.assertEqual(self.status.snapshot["last_episode"]["failed_phase"], "locating_random")


class DeviceNavigationTests(unittest.TestCase):
    def setUp(self):
        self.device = Device(Path("unused"), "no-real-device")
        self.enterContext(patch("flyarcaea.training.device.assert_guest_offline"))
        self.enterContext(patch.object(self.device, "foreground", return_value="moe.low.arc"))
        self.current = self.enterContext(patch.object(self.device, "screenshot"))
        self.command = self.enterContext(patch.object(self.device, "_run"))

    def test_menu_tap_compares_fresh_pixels_at_the_requested_control(self):
        reference = np.random.default_rng(33).integers(0, 256, (80, 120, 3), dtype=np.uint8)
        self.current.return_value = 255 - reference
        with self.assertRaisesRegex(RuntimeError, "changed before tap"):
            self.device.tap_menu((60, 40), reference)
        self.command.assert_not_called()
        current = reference.copy()
        current[:15] = 0  # An animation outside the control may change.
        self.current.return_value = current
        self.device.tap_menu((60, 40), reference)
        self.assertEqual(self.current.call_count, 2)
        self.command.assert_called_once_with("shell", "input", "tap", "60", "40")

    def test_scroll_rechecks_page_and_skips_a_newly_visible_button(self):
        self.current.return_value = np.zeros((720, 1280, 3), np.uint8)
        with patch("flyarcaea.training.selection.inspect_selection",
                   side_effect=[None, {"random_xy": RANDOM_XY}, {"random_xy": None}]) as inspect:
            with self.assertRaisesRegex(RuntimeError, "disappeared"):
                self.device.scroll_song_list()
            self.assertIsNone(self.device.scroll_song_list())
            self.command.assert_not_called()
            gesture = self.device.scroll_song_list()
        self.assertEqual(gesture["from_xy_px"], [1037, 590])
        self.assertEqual(gesture["to_xy_px"], [1037, 158])
        self.assertEqual(gesture["duration_ms"], 90)
        self.assertEqual(self.current.call_count, 3)
        self.assertTrue(all(call.kwargs == {"read_chart": False} for call in inspect.call_args_list))
        self.command.assert_called_once_with("shell", "input", "swipe", "1037", "590", "1037", "158", "90")

    def test_handoff_waits_for_any_menu_input_and_is_consumed_once(self):
        control = session.EpisodeControl()
        self.assertFalse(control.take_start())
        control.started.set()
        attempts = []
        with control.menu_lock:
            worker = Thread(target=lambda: attempts.append(control.take_start()), daemon=True)
            worker.start()
            worker.join(timeout=1.0)
            self.assertFalse(worker.is_alive(), "playfield callback blocked on a menu input")
            self.assertEqual(attempts, [False])
            self.assertFalse(control.consumed.is_set())
        self.assertTrue(control.take_start())
        self.assertFalse(control.take_start())
