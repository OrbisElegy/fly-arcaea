"""Run bounded random-song episodes on the visible, offline song-select screen."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flyarcaea.realtime.__main__ import parse_run_args
from flyarcaea.realtime.network_guard import assert_guest_offline
from flyarcaea.realtime.pipeline import run_realtime
from .device import Device, save_frame
from .results import inspect_confirmation, inspect_results
from .selection import inspect_selection
from .status import StatusSession
from .templates import require_training_templates


def chart_of(screen):
    if not screen or not screen.get("start_xy"):
        return None
    chart = {key: screen.get(key) for key in ("title", "difficulty_class", "display_level")}
    return chart if all(chart.values()) else None


class EpisodeControl:
    def __init__(self):
        self.ready = threading.Event()
        self.started = threading.Event()
        self.consumed = threading.Event()
        self.cancel = threading.Event()
        self.menu_lock = threading.Lock()
        self.progress = {}

    def take_start(self):
        if not self.started.is_set() or self.consumed.is_set() or not self.menu_lock.acquire(False):
            return False
        try:
            if self.consumed.is_set():
                return False
            self.consumed.set()
            return True
        finally:
            self.menu_lock.release()


class Batch:
    def __init__(self, args, status):
        self.args = args
        self.status = status
        self.device = Device(args.adb, args.serial)
        self.seed = args.timing_seed
        self.seen = []
        self.repeat_chart = None

    def stable(self, name, reader, key):
        self.status.update(phase=name)
        previous = None
        deadline = time.monotonic() + self.args.menu_timeout
        while True:
            image = self.device.screenshot()
            screen = reader(image)
            value = key(screen) if screen is not None else None
            if value is not None and value == previous:
                return image, screen
            previous = value
            if time.monotonic() >= deadline:
                break
            time.sleep(0.18)
        save_frame(self.folder / (name + "-timeout.png"), image)
        raise RuntimeError(f"Timed out waiting for two matching observations: {name}")

    def tap(self, action, point, image):
        self.device.tap_menu(point, image)
        self.log_menu(action, xy_px=list(point), frame_size_px=[image.shape[1], image.shape[0]])

    def log_menu(self, action, **details):
        record = dict(source="menu", action=action, host_ns=time.monotonic_ns(), **details)
        with (self.folder / "menu.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.status.update(last_action=record)

    def reveal_random(self):
        self.status.update(phase="locating_random")
        deadline = time.monotonic() + self.args.menu_timeout
        while True:
            image = self.device.screenshot()
            menu = inspect_selection(image, read_chart=False)
            if menu and menu.get("random_xy"):
                return image
            if time.monotonic() >= deadline:
                save_frame(self.folder / "locating_random-timeout.png", image)
                raise RuntimeError("Random button did not become visible on the song list")
            if menu is not None:
                gesture = self.device.scroll_song_list()
                if gesture:
                    self.log_menu("scroll_song_list", **gesture)
            time.sleep(0.4)

    def draw(self):
        self.reveal_random()
        for attempt in range(1, 4):
            image, screen = self.stable(
                "locating_random", inspect_selection,
                lambda s: (tuple(s["random_xy"]), chart_of(s)) if s.get("random_xy") else None,
            )
            before = chart_of(screen)
            self.status.update(random_button={"xy_px": list(screen["random_xy"]),
                                              "frame_size_px": [image.shape[1], image.shape[0]]})
            self.tap("random", screen["random_xy"], image)
            time.sleep(0.55)
            image, screen = self.stable("reading_chart", inspect_selection, chart_of)
            chart = chart_of(screen)
            repeated = chart in self.seen
            draw = dict(attempt=attempt, chart=chart, repeated=repeated,
                        skipped_reason="selection_unchanged" if chart == before else None)
            self.record["draws"].append(draw)
            self.status.update(chart=chart, draw=draw)
            if chart != before:
                save_frame(self.folder / "selection.png", image)
                self.record["chart"] = chart
                return chart
        raise RuntimeError("Three random taps left the same chart selected")

    def select_current(self):
        def expected_chart(screen):
            chart = chart_of(screen)
            if self.repeat_chart is not None and chart != self.repeat_chart:
                return None
            return chart

        image, screen = self.stable(
            "reading_fixed_chart", inspect_selection, expected_chart,
        )
        self.repeat_chart = chart_of(screen)
        self.record["chart"] = self.repeat_chart
        self.status.update(chart=self.repeat_chart)
        save_frame(self.folder / "selection.png", image)
        return self.repeat_chart

    def play(self, chart):
        control = EpisodeControl()
        realtime_dir = self.folder / "realtime"
        checkpoint = self.folder / "timing.json"
        argv = ["--serial", self.args.serial, "--server", str(self.args.server),
                "--adb", str(self.args.adb), "--calibration", str(self.args.calibration),
                "--inject", "--arm-mode", "both", "--vision-width", "320",
                "--duration", str(self.args.round_timeout), "--out", str(realtime_dir),
                "--timing-state-out", str(checkpoint)]
        if self.seed:
            argv.extend(["--timing-state-in", str(self.seed)])
        if self.args.freeze_timing:
            argv.append("--freeze-timing")
        if getattr(self.args, "dispatch_on_readout", False):
            argv.append("--dispatch-on-readout")
        model_dir = self.record.get("ground_readout_dir")
        if model_dir is not None:
            argv.extend(("--ground-readout-dir", model_dir))
        options = parse_run_args(argv)
        options.training_episode = control
        self.status.update(phase="preparing_controller", timing_seed=str(self.seed) if self.seed else None)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="training-play") as pool:
            task = pool.submit(run_realtime, options)
            try:
                until = time.monotonic() + 90
                while not control.ready.wait(0.25):
                    if task.done():
                        raise RuntimeError(f"Controller startup failed ({task.result()}), see {realtime_dir}")
                    if time.monotonic() >= until:
                        raise RuntimeError("Controller startup timed out")
                image, screen = self.stable(
                    "confirming_chart", inspect_selection,
                    lambda s: chart if chart_of(s) == chart else None,
                )
                self.tap("start_chart", screen["start_xy"], image)
                control.started.set()
                self.status.update(phase="starting_song")
                confirmed = False
                until = time.monotonic() + self.args.menu_timeout
                while not control.consumed.is_set() and not task.done():
                    if time.monotonic() > until:
                        save_frame(self.folder / "start-timeout.png", self.device.screenshot())
                        raise RuntimeError("Start did not reach a verified playfield")
                    if not confirmed:
                        frame = self.device.screenshot()
                        popup = inspect_confirmation(frame)
                        if popup and not control.consumed.is_set():
                            fresh = self.device.screenshot()
                            again = inspect_confirmation(fresh)
                            if again == popup:
                                with control.menu_lock:
                                    if not control.consumed.is_set():
                                        self.tap(popup["action"], popup["start_xy"], fresh)
                                        confirmed = True
                    control.consumed.wait(0.3)
                while not task.done():
                    progress = control.progress
                    phase = ("playing" if progress.get("armed") else
                             "waiting_for_playfield" if progress.get("arm_count") else "waiting_for_arm")
                    if progress != self.status.snapshot.get("gameplay") or phase != self.status.snapshot.get("phase"):
                        self.status.update(phase=phase, gameplay=progress)
                    time.sleep(1)
                code = task.result()
            finally:
                control.cancel.set()
        if code:
            raise RuntimeError(f"Controller exited with status {code}, see {realtime_dir}")
        summary = json.loads((realtime_dir / "summary.json").read_text(encoding="utf-8"))
        injector = summary["injector"]
        injections = injector["counts"].get("injected", 0)
        self.status.update(gameplay={
            **control.progress, "frames": summary.get("frames"), "armed": False,
            "injected": injections, "active_contacts": len(injector["active_contacts"]),
            "deadline_misses": summary.get("deadline_misses"), "timing_state": summary.get("timing_state"),
        })
        self.record.update(injected=injections, timing_state=summary.get("timing_state"),
                           timing_seed=str(self.seed) if self.seed else None)
        if injector["active_contacts"]:
            raise RuntimeError("Controller has outstanding contacts after shutdown")
        if not checkpoint.is_file():
            raise RuntimeError("Controller finished without a timing checkpoint")
        return checkpoint

    def run(self):
        assert_guest_offline(self.device.adb, self.device.serial)
        if self.device.foreground() != "moe.low.arc":
            raise RuntimeError("Open Arcaea and navigate to the visible random-song button")
        self.status.update(rounds_requested=self.args.rounds, configuration={
            "serial": self.args.serial, "calibration": str(self.args.calibration),
            "timing_mode": "frozen" if self.args.freeze_timing else "adaptive",
            "dispatch_on_readout": getattr(self.args, "dispatch_on_readout", False),
            "selection_mode": "current" if getattr(self.args, "repeat_current", False) else "random",
            "paired_readout_dir": str(self.args.compare_ground_readout)
            if getattr(self.args, "compare_ground_readout", None) else None,
            "ground_readout_dir": str(self.args.ground_readout_dir)
            if getattr(self.args, "ground_readout_dir", None) else None,
        })
        completed = 0
        baseline = None
        for number in range(1, self.args.rounds + 1):
            self.folder = self.status.run_dir / f"round-{number:03d}"
            self.folder.mkdir()
            self.record = dict(number=number, draws=[], chart=None, result=None,
                               evidence_dir=str(self.folder))
            model_dir = getattr(self.args, "ground_readout_dir", None)
            if number % 2 == 0:
                model_dir = model_dir or getattr(self.args, "compare_ground_readout", None)
            variant = "ground_readout" if model_dir else "baseline"
            self.record["controller_variant"] = variant
            self.record["ground_readout_dir"] = str(model_dir) if model_dir else None
            self.status.update(episode=number, chart=None, draw=None, gameplay=None,
                               result=None, last_action=None, controller_variant=variant,
                               timing_seed=str(self.seed) if self.seed else None)
            try:
                repeat = getattr(self.args, "repeat_current", False)
                chart = self.select_current() if repeat else self.draw()
                checkpoint = self.play(chart)
                image, result = self.stable(
                    "reading_result", inspect_results,
                    lambda r: tuple(r[k] for k in ("score", "pure", "far", "lost", "outcome")),
                )
                save_frame(self.folder / "result.png", image)
                self.record["result"] = {k: v for k, v in result.items() if k != "return_xy"}
                self.status.update(result=self.record["result"])
                self.tap("back_to_selection", result["return_xy"], image)
                image, returned = self.stable(
                    "returning_to_selection",
                    lambda rgb: inspect_selection(rgb, read_chart=repeat),
                    lambda s: ("selection" if not repeat else
                               self.repeat_chart if chart_of(s) == self.repeat_chart else None),
                )
                if not repeat and not returned.get("random_xy"):
                    image = self.reveal_random()
                save_frame(self.folder / "returned.png", image)
                if self.record.get("injected") == 0:
                    self.record.update(status="no_gameplay_touches",
                                       skipped_reason="No FlyWire touches were sent")
                else:
                    self.record.update(status="completed", timing_checkpoint=str(checkpoint))
                    self.seed = checkpoint
                    completed += 1
                if getattr(self.args, "compare_ground_readout", None):
                    if variant == "baseline":
                        baseline = self.record
                    else:
                        valid = (baseline is not None and baseline["status"] == self.record["status"] == "completed"
                                 and baseline["chart"] == self.record["chart"]
                                 and sum(baseline["result"][key] for key in ("pure", "far", "lost")) ==
                                 sum(self.record["result"][key] for key in ("pure", "far", "lost")))
                        comparison = {
                            "baseline_episode": number - 1, "ground_readout_episode": number,
                            "chart": chart, "valid": valid,
                            "delta": ({key: self.record["result"][key] - baseline["result"][key]
                                       for key in ("score", "pure", "far", "lost")} if valid else None),
                        }
                        (self.folder / "comparison.json").write_text(
                            json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                        )
                        self.record["comparison"] = comparison
                self.status.record_episode(self.record)
                self.seen.append(chart)
            except (Exception, KeyboardInterrupt) as error:
                self.record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                   failed_phase=self.status.snapshot.get("phase"),
                                   error=f"{type(error).__name__}: {error}")
                self.status.record_episode(self.record)
                raise
        self.status.update(phase="finished", controlled_episodes=completed,
                           timing_checkpoint=str(self.seed) if self.seed else None)
        if completed == 0:
            raise RuntimeError("The batch finished without an episode with gameplay touches")


def run_batch(args):
    require_training_templates(repeat_current=args.repeat_current)
    with StatusSession(args.root, args.serial) as status:
        Batch(args, status).run()
