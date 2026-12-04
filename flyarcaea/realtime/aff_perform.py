"""Play an AFF-derived touch trace against user-supplied music on a verified offline Android device."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import av
import cv2
import numpy as np

from flyarcaea.android_touch import _validate_events
from flyarcaea.chart import parse_audio_offset
from flyarcaea.controller import ScreenMap, TouchEvent
from flyarcaea.realtime.aff_record import recording_session
from flyarcaea.realtime.aff_sync import AffTimingCalibration, IntroAudioMatcher, match_music
from flyarcaea.realtime.aff_visual_clock import VisualClock
from flyarcaea.realtime.network_guard import NetworkGuardWorker, assert_guest_offline
from flyarcaea.realtime.progress import SongProgress, song_progress_position
from flyarcaea.realtime.scene import PlayfieldReference, SceneAnchors
from flyarcaea.training.device import Device, save_frame
from flyarcaea.training.ocr import read_words
from flyarcaea.training.results import inspect_confirmation, inspect_results
from flyarcaea.training.selection import inspect_selection

CLOCK_RATE = 6000
NS_MS = 1_000_000
ANALYSIS = (1280, 720)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def reference_intro(music):
    parts = []
    with av.open(str(music)) as source:
        resample = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
        length = 0
        for frame in source.decode(audio=0):
            for pcm in resample.resample(frame):
                part = pcm.to_ndarray().mean(axis=0)
                parts.append(part)
                length += len(part)
            if length >= 4 * 48000:
                break
    if length < 48000 // 4:
        raise ValueError("Music needs at least 250 ms of audio")
    pcm = np.concatenate(parts)
    reference = pcm[: len(pcm) // 8 * 8].reshape(-1, 8).mean(axis=1)
    if not np.all(np.isfinite(reference)) or not np.any(reference):
        raise ValueError("The reference music opening is silent or invalid")
    return reference


@dataclass
class Inputs:
    plan: list
    music: np.ndarray
    guest_to_host_ns: int
    offset_ms: float
    visual: VisualClock | None
    metadata: dict


def load_inputs(args):
    chart = args.aff.read_bytes()
    digest = sha256(chart).hexdigest()
    header = parse_audio_offset(chart.decode("utf-8-sig"))
    source = read_json(args.trace)
    report = source.get("report", {})
    if args.map is None:
        if source.get("version") != 1 or report.get("event_clock") != "chart_ms":
            raise ValueError("Expected a version 1 chart-clock screen trace, or specify --map for chart coordinates")
        expected_hash = report.get("chart_sha256")
        if report.get("audio_offset_ms", header) != header:
            raise ValueError("Trace and AFF disagree on AudioOffset")
        mapping = None
    else:
        if source.get("format") != "flywire-chart-space":
            raise ValueError("--map requires a flywire-chart-space trace; screen traces are already projected")
        expected_hash = source.get("chart_sha256")
        mapping = ScreenMap(**read_json(args.map))
    if digest != expected_hash:
        raise ValueError("AFF SHA-256 does not match the trace")
    plan = []
    for row in source["events"]:
        event = TouchEvent(**row)
        if mapping:
            x, y = mapping.project(event.surface, event.x, event.y)
            event = replace(event, x=x, y=y)
        plan.append(event)
    if not plan:
        raise ValueError("The trace is empty")
    _validate_events(plan)
    timing = AffTimingCalibration(**read_json(args.timing))
    profile = read_json(args.guest_clock)
    if profile.get("serial") != args.serial or type(profile.get("guest_to_host_ns")) is not int:
        raise ValueError("The clock calibration must identify this serial and a guest_to_host_ns integer")
    offset = timing.dispatch_audio_ms(0, header)
    visual = (VisualClock(args.visual_reference, dispatch_offset_ms=offset)
              if args.visual_reference else None)
    music = reference_intro(args.music)
    metadata = dict(chart_sha256=digest, trace_sha256=sha256(args.trace.read_bytes()).hexdigest(),
                    music_sha256=sha256(args.music.read_bytes()).hexdigest(), serial=args.serial,
                    audio_offset_ms=header, additional_dispatch_shift_ms=timing.dispatch_shift_ms,
                    dispatch_chart_offset_ms=offset, scheduled=len(plan), calibration=asdict(timing),
                    phases=dict(Counter(e.phase for e in plan)),
                    media_clock="send_pts_us maps host socket write completion into guest media PTS")
    return Inputs(plan, music, profile["guest_to_host_ns"], offset, visual, metadata)


class MenuDevice(Device):
    """Evaluate menu anchors on the same analysis frame used by the live controller."""
    native_size = None

    def screenshot(self):
        frame = super().screenshot()
        self.native_size = frame.shape[1::-1]
        if self.native_size[0] * 9 != self.native_size[1] * 16:
            raise ValueError("This controller requires a landscape 16:9 game viewport")
        return cv2.resize(frame, ANALYSIS, interpolation=cv2.INTER_AREA)

    def tap_menu(self, point, reference):
        x, y = map(int, point)
        w, h = ANALYSIS
        if reference.shape[1::-1] != ANALYSIS or not (0 <= x < w and 0 <= y < h):
            raise ValueError("Invalid menu detection")
        assert_guest_offline(self.adb, self.serial)
        if self.foreground() != "moe.low.arc":
            raise RuntimeError("Arcaea left the foreground")
        current = self.screenshot()
        roi = np.s_[max(0, y-13):min(h,y+14), max(0, x-20):min(w,x+21)]
        if cv2.matchTemplate(current[roi], reference[roi], cv2.TM_CCOEFF_NORMED).item() < .8:
            raise RuntimeError("Menu control changed before tap")
        native = (round(x*(self.native_size[0]-1)/(w-1)), round(y*(self.native_size[1]-1)/(h-1)))
        self._run("shell", "input", "tap", *map(str, native))


def selected(device, song, out):
    image = device.screenshot()
    result = inspect_selection(image) or {}
    actual = tuple(result.get(key) for key in ("title", "difficulty_class", "display_level"))
    if device.foreground() != "moe.low.arc" or actual != song or not result.get("start_xy"):
        raise RuntimeError(f"Selected chart mismatch: expected {song!r}, observed {actual!r}")
    save_frame(out / "selection.png", image)
    return image, result["start_xy"]


def startup_dialog(frame):
    found = inspect_confirmation(frame)
    if found:
        return found
    words = read_words(frame, {"title": (520,174,770,225), "action": (778,508,910,558)}, scale=1.8)
    title = " ".join(w["text"].casefold() for w in words["title"])
    skip = next((w for w in words["action"] if w["text"].casefold() == "skip"), None)
    if title == "level warning" and skip:
        return {"start_xy": (skip["x"] + skip["w"]//2, skip["y"] + skip["h"]//2)}
    return None


def optical_shift(correction, chart_ms):
    if not correction:
        return 0.
    progress = np.clip((chart_ms - correction["start_chart_ms"]) / correction["ramp_ms"], 0., 1.)
    previous = correction.get("previous_delta_ms", 0.)
    return float(previous + (correction["delta_ms"] - previous) * progress)


def check_stop(args):
    if args.stop_file is not None and args.stop_file.exists():
        raise RuntimeError("Operator stop file detected")



def play_round(args, inputs):
    device = MenuDevice(args.adb, args.serial)
    check_stop(args)
    initial_guard = assert_guest_offline(args.adb, args.serial)
    plan, aff_offset = inputs.plan, inputs.offset_ms
    reference = inputs.music
    intro_audio = IntroAudioMatcher(reference, CLOCK_RATE)
    worker = NetworkGuardWorker(args.adb, args.serial, interval_s=3.)
    received = SimpleQueue()
    scene = SceneAnchors()
    progress = SongProgress()
    song = (args.title, args.difficulty, args.level)
    state = dict(inputs.metadata, chart=args.title, difficulty=f"{args.difficulty} {args.level}",
                 touched=Counter(), source_trace=str(args.trace), status="starting")
    sent = []
    clocks = []
    menu_reader = ThreadPoolExecutor(max_workers=1)
    popup_job = None
    try:
        with recording_session(args, received) as session:
            if session.screen_size != ANALYSIS or session.touch is None or session.touch.screen_size != ANALYSIS:
                raise RuntimeError(f"Expected a 1280x720 scrcpy stream and matching control, received {session.screen_size}")
            state["session_header_px"] = session.screen_size
            state["analysis_px"] = ANALYSIS
            worker.note_external_pass(time.monotonic_ns(), {"ok": initial_guard.ok})
            worker.start()
            image, point = selected(device, song, args.out)
            state["physical_screenshot_px"] = device.native_size
            print("Selected chart and control channel verified. Starting the round.", flush=True)
            check_stop(args)
            device.tap_menu(point, image)
            start_command_ns = time.monotonic_ns()
            last_video_ns = 0
            frame_switch = 0
            last_playfield = 0
            last_visual_advance = 0
            field_reference = None
            popup_done = False
            chunks = deque()
            accept = deque(maxlen=2)
            captured_us = 0
            origin_ns = None
            chart_ended_early = False

            def check_frame():
                nonlocal last_video_ns, last_playfield, last_visual_advance, frame_switch, field_reference
                frame = session.grabber.latest_video()
                if frame is None or frame.received_ns == last_video_ns:
                    return None, None
                last_video_ns = frame.received_ns
                current = frame.to_numpy()
                if inputs.visual is not None and "music_origin_pts_us" in state and frame.pts_ns is not None:
                    audio_ms = (frame.pts_ns - state["music_origin_pts_us"] * 1000) / NS_MS
                    correction = inputs.visual.observe(audio_ms, current)
                    if correction is not None:
                        state["relative_visual_registration"] = correction
                status = scene.analyze(current)
                if status.playfield:
                    last_playfield = frame.received_ns
                    if field_reference is None:
                        candidate = PlayfieldReference(current)
                        if candidate.ready:
                            field_reference = candidate
                    if not frame_switch:
                        frame_switch = frame.received_ns
                        state["first_playfield_pts_us"] = frame.pts_us
                        save_frame(args.out / "playfield-first.png", current)
                elif field_reference is not None and field_reference.matches(current, status):
                    last_playfield = frame.received_ns
                advanced = progress.observe(current, frame.pts_ns or 0, frame.received_ns)
                if advanced and song_progress_position(current) is not None:
                    last_visual_advance = advanced
                return current, status

            def drain_audio():
                nonlocal captured_us
                while True:
                    try:
                        chunk = received.get_nowait()
                    except Empty:
                        break
                    if chunk.received_ns <= start_command_ns:
                        continue
                    if chunks and abs(chunks[-1].end_pts_us - chunk.pts_us) > 12000:
                        chunks.clear()
                        accept.clear()
                        captured_us = 0
                    chunks.append(chunk)
                    captured_us += chunk.duration_us
                    while captured_us - chunks[0].duration_us > 85_000:
                        captured_us -= chunks.popleft().duration_us

            last_match_chunk = 0
            def music_match():
                nonlocal last_match_chunk
                if not frame_switch or not chunks or captured_us < 44000 or chunks[-1].sequence == last_match_chunk:
                    return None
                last_match_chunk = chunks[-1].sequence
                raw = np.frombuffer(b"".join(chunk.data for chunk in chunks), dtype="<i2")
                data = raw[: (len(raw) // 16) * 16].reshape(-1, 16).mean(axis=1)
                search_limit = 2.5
                fast = intro_audio.match_tail(data, chunks[-1].end_pts_us)
                if fast and 0 <= (chunks[-1].end_pts_us-fast[-1][0])/1e6 <= search_limit:
                    accept.clear()
                    accept.extend(fast)
                    state["audio_lock_method"] = "two_disjoint_22ms"
                    return round(sum(item[0] for item in accept) / len(accept))
                if captured_us < 80_000:
                    return None
                matched = match_music(reference, data, rate_hz=CLOCK_RATE)
                if matched and matched[0] < search_limit * CLOCK_RATE and matched[1] >= .60:
                    accept.append((chunks[0].pts_us - round(matched[0] * 1e6 / CLOCK_RATE), matched[1]))
                    if len(accept) == 2 and abs(accept[0][0] - accept[1][0]) < 12000:
                        state["audio_lock_method"] = "long_window_consensus"
                        return round(sum(item[0] for item in accept) / len(accept))
                return None
            until = time.monotonic() + 30
            next_popup = time.monotonic() + .40
            while origin_ns is None and time.monotonic() < until:
                check_stop(args)
                if worker.poll() != "ok":
                    raise RuntimeError("offline guard expired before playback")
                frame, current_scene = check_frame()
                if current_scene and (current_scene.paused or current_scene.results):
                    raise RuntimeError("game entered pause or results before starting")
                if not frame_switch and not popup_done and popup_job is not None and popup_job.done():
                    popup, image = popup_job.result()
                    popup_job = None
                    if popup:
                        check_stop(args)
                        device.tap_menu(popup["start_xy"], image)
                        popup_done = True
                if not frame_switch and not popup_done and popup_job is None and time.monotonic() >= next_popup:
                    next_popup = time.monotonic() + .38
                    if frame is not None:
                        popup_job = menu_reader.submit(lambda image: (startup_dialog(image), image), frame)
                drain_audio()
                zero_us = music_match()
                if zero_us is not None:
                    state["audio_matches"] = list(accept)
                if zero_us is not None:
                    origin_ns = inputs.guest_to_host_ns + zero_us * 1000
                    state["media_clock_at_lock_ns"] = session.clock.to_host_ns(zero_us)
                    if abs(state["media_clock_at_lock_ns"] - origin_ns) > 180 * NS_MS:
                        raise RuntimeError("Current stream clock and external guest calibration disagree by over 180 ms")
                    state["music_origin_pts_us"] = zero_us
                    state["music_origin_host_ns"] = origin_ns
                    state["locked_at_audio_ms"] = (time.monotonic_ns()-origin_ns)/1e6
                time.sleep(.004)
            if origin_ns is None:
                save_frame(args.out / "sync-failed.png", device.screenshot())
                raise RuntimeError("could not confirm matching in-game audio and playfield")
            first_available = int(np.ceil((time.monotonic_ns() - origin_ns) / NS_MS - aff_offset))
            state["opening_lateness_ms"] = max(0., first_available - plan[0].t_ms)
            if first_available > plan[0].t_ms + 95:
                raise RuntimeError("Audio lock came too late for the opening notes")
            state["status"] = "playing"
            last_report_ns = time.monotonic_ns()
            last_scene_check = 0

            def safety(now):
                nonlocal last_scene_check, last_playfield
                check_stop(args)
                if worker.poll(now) != "ok":
                    raise RuntimeError("offline guard lost while playing")
                if now - last_scene_check < 22 * NS_MS:
                    return True
                last_scene_check = now
                image, status = check_frame()
                if status and status.results:
                    return False
                if status and status.paused:
                    raise RuntimeError("pause detected")
                if now - last_video_ns > 350 * NS_MS:
                    raise RuntimeError("playfield video stopped")
                if now - max(last_playfield, last_visual_advance) > 1100 * NS_MS:
                    raise RuntimeError("playfield stripe and recent progress both lost")
                drain_audio()
                return True

            try:
                for chart_ms, group in groupby(plan, key=lambda event: event.t_ms):
                    while True:
                        now = time.monotonic_ns()
                        if not safety(now):
                            chart_ended_early = True
                            break
                        registration = state.get("relative_visual_registration", {})
                        visual_adjustment = optical_shift(registration, chart_ms)
                        deadline = origin_ns + round((chart_ms + aff_offset + visual_adjustment) * NS_MS)
                        remaining = (deadline - now) / 1e9
                        if remaining <= 0:
                            break
                        time.sleep(min(.015, remaining))
                    if chart_ended_early:
                        break
                    for event in group:
                        check_stop(args)
                        if worker.poll() != "ok":
                            raise RuntimeError("Offline guard expired before touch")
                        send_begin_ns = time.monotonic_ns()
                        getattr(session.touch, event.phase)(event.contact_id, event.x, event.y, normalized=True)
                        send_at = time.monotonic_ns()
                        state["touched"][event.phase] += 1
                        origin_pts = state["music_origin_pts_us"]
                        clocks.append(dict(t_ms=event.t_ms,contact_id=event.contact_id,phase=event.phase,
                                surface=event.surface,x=event.x,y=event.y,send_begin_host_ns=send_begin_ns,
                                physical_x_px=round(event.x*(device.native_size[0]-1)),physical_y_px=round(event.y*(device.native_size[1]-1)),
                                socket_x_px=round(event.x*(session.screen_size[0]-1)),socket_y_px=round(event.y*(session.screen_size[1]-1)),
                                send_host_ns=send_at,send_pts_us=origin_pts + round((send_at-origin_ns)/1000),
                                send_audio_ms=(send_at-origin_ns)/1e6,
                                deadline_pts_us=origin_pts+round((deadline-origin_ns)/1000),
                                optical_shift_ms=visual_adjustment))
                        sent.append((event.t_ms, event.contact_id, event.phase, event.surface,
                                     round((send_at - deadline) / 1e6, 3), event.x, event.y))
                    if now - last_report_ns >= 25_000 * NS_MS:
                        print(f"At chart {chart_ms / 1000:.1f}s, {len(sent)} phases sent.", flush=True)
                        last_report_ns = now
            finally:
                state["forced_releases"] = session.touch.release_all()
                state["active_after_release"] = session.touch.active_count
                state["clock_final_offset_ns"] = session.clock.offset_ns
            state["ended_before_last_event"] = chart_ended_early
            last = session.grabber.latest_video()
            state["last_controls_video_pts_us"] = last.pts_us if last else None
            print("Touch stream released. Continuing recording through settlement.", flush=True)
            until = time.monotonic() + 45
            previous = None
            last_result_sequence = None
            while time.monotonic() < until:
                check_stop(args)
                latest = session.grabber.latest_video()
                if latest and latest.sequence != last_result_sequence:
                    last_result_sequence = latest.sequence
                    image = latest.to_numpy()
                    if scene.analyze(image).results:
                        save_frame(args.out/"result.png", image)
                        result = inspect_results(image)
                        if result and result == previous:
                            state["game_result"] = result
                            state["result_pts_us"] = latest.pts_us
                            time.sleep(2.)
                            break
                        previous = result
                time.sleep(.4)
            if "game_result" not in state:
                save_frame(args.out/"after-round.png", device.screenshot())
            state["stream_stats"] = asdict(session.grabber.stats())
            state["status"] = ("ended_before_last_event" if chart_ended_early else
                               "settled" if "game_result" in state else "result_unreadable")
    except BaseException as error:
        state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        state["error"] = str(error) or type(error).__name__
        raise
    finally:
        menu_reader.shutdown(wait=False, cancel_futures=True)
        worker.stop()
        if sent:
            state["send_jitter_ms"] = dict(zip(("p50", "p95", "max"),
                                               map(float, np.percentile([item[4] for item in sent],
                                                                       [50, 95, 100])),
                                               strict=True))
        if inputs.visual is not None:
            state["relative_visual_report"] = inputs.visual.report()
        write_json(args.out / "report.json", state)
        with (args.out/"sent-clock.jsonl").open("w",encoding="utf-8") as stream:
            for event in clocks:
                stream.write(json.dumps(event)+"\n")
        with (args.out / "sent.jsonl").open("w", encoding="utf-8") as stream:
            for event in sent:
                stream.write(json.dumps(event) + "\n")
    return state


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--aff", type=Path, required=True)
    shared.add_argument("--trace", type=Path, required=True, help="Chart-clock trace for this exact AFF")
    shared.add_argument("--map", type=Path, help="Project chart-space trace through this calibrated ScreenMap")
    shared.add_argument("--music", type=Path, required=True)
    shared.add_argument("--serial", required=True)
    shared.add_argument("--guest-clock", type=Path, required=True, help="Device-specific input_latency JSON")
    shared.add_argument("--timing", type=Path, required=True, help="AffTimingCalibration JSON")
    shared.add_argument("--visual-reference", type=Path, help="Optional optical reference NPZ")
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", parents=[shared], help="Verify local inputs and show scheduling metadata")
    play = sub.add_parser("play", parents=[shared], help="Start the selected chart, record and send the trace")
    play.add_argument("--adb", default="adb", help="Android platform-tools ADB executable")
    play.add_argument("--server", required=True, type=Path, help="scrcpy 3.3.4 server")
    play.add_argument("--title", required=True, help="Exact selected title")
    play.add_argument("--difficulty", required=True, help="Selected difficulty class, e.g. FTR")
    play.add_argument("--level", required=True, help="Displayed level, including + if present")
    play.add_argument("--out", type=Path, required=True, help="New recording directory")
    play.add_argument("--stop-file", type=Path, help="Stop if this file exists")
    play.add_argument("--bit-rate", type=int, default=8_000_000, help="Recorded H.264 bit rate")
    args = cli.parse_args(argv)
    inputs = load_inputs(args)
    if args.mode == "check":
        print(json.dumps(inputs.metadata, ensure_ascii=False, indent=2))
        return 0
    if args.bit_rate <= 0 or not args.server.is_file():
        cli.error("A positive bit rate and an existing scrcpy server file are required")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "settings.json", dict(inputs.metadata, title=args.title,
               difficulty=args.difficulty, level=args.level, visual_reference=str(args.visual_reference)
               if args.visual_reference is not None else None))
    try:
        result = play_round(args, inputs)
    except BaseException as exc:
        if not (args.out / "report.json").exists():
            write_json(args.out / "report.json", dict(inputs.metadata, status="error",
                       error=str(exc) or type(exc).__name__))
        raise
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "settled" else 1


if __name__ == "__main__":
    raise SystemExit(main())
