"""Calibrate a pixel-driven policy against a dedicated, offline Android Activity."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import heapq
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import zipfile

import cv2
import numpy as np

from flyarcaea.live.transport import ScrcpySession
from flyarcaea.realtime.network_guard import NetworkGuardWorker, assert_guest_offline
from flyarcaea.realtime.sensors import frame_pts_ns, frame_recv_ns, frame_to_rgb
from flyarcaea.training.device import Device


PACKAGE = "com.flyarcaea.calibration"
MS = 1_000_000
LANES = (0.2, 0.4, 0.6, 0.8)


def read_marker(rgb):
    """Read the fixture fingerprint, draw and acknowledged MotionEvent counters."""
    h, w = rgb.shape[:2]
    if w < 128 or h < 60 or w < h:
        return None

    rows = np.array([round(h * .0575), round(h * .1045)])
    tags = rgb[rows, round(w * .0175)].astype(float)
    if np.any(np.abs(tags - ((233, 88, 146), (62, 188, 225))) > 55):
        return None
    columns = [round(w * (.046 + .016 * bit)) for bit in range(16)]
    levels = rgb[rows[:, None], columns].mean(axis=2)
    if np.any((100 < levels) & (levels < 170)):
        return None
    codes = np.packbits(levels >= 170, axis=1, bitorder="little")
    return tuple(int.from_bytes(row, "little") for row in codes)


class TouchSchedule:
    """Dispatch on the host clock even when the model is processing another frame."""

    def __init__(self, touch, check_surface):
        self.touch = touch
        self.check_surface = check_surface
        self.condition = threading.Condition()
        self.pending = []
        self.sent = []
        self.next_id = 0
        self.last_pts = {}
        self.stopped = False
        self.error = None
        self.thread = threading.Thread(target=self._run, name="calibration-touch", daemon=True)

    def submit(self, lane, pts_ns, host_ns, source, hold_ms=50, *, dedup_ms=180):
        if type(lane) is not int or not 0 <= lane < 4 or not 1 <= hold_ms <= 250:
            raise ValueError("invalid lane or tap duration")
        with self.condition:
            if pts_ns - self.last_pts.get(lane, -math.inf) < dedup_ms * MS:
                return None
            self.last_pts[lane] = pts_ns
            self.next_id += 1
            pointer = self.next_id
            item = dict(pointer=pointer, lane=lane, target_pts_ns=pts_ns, source=source)
            heapq.heappush(self.pending, (host_ns, pointer, "down", item, hold_ms))
            self.condition.notify()
            return pointer

    def _run(self):
        try:
            while True:
                short_sleep = 0.
                with self.condition:
                    while not self.stopped:
                        if self.pending:
                            delay = (self.pending[0][0] - time.monotonic_ns()) / 1e9
                            if delay <= 0:
                                break
                            # Windows timed lock waits round up to milliseconds.
                            # Finish near the deadline with a high-resolution sleep
                            # outside the lock, rechecking for earlier submissions.
                            if sys.platform == "win32":
                                if delay <= .0015:
                                    short_sleep = min(delay, .00025)
                                    break
                                delay -= .0015
                        else:
                            delay = None
                        self.condition.wait(delay)
                    if self.stopped:
                        return
                    if not short_sleep:
                        due, pointer, phase, item, hold = heapq.heappop(self.pending)
                if short_sleep:
                    time.sleep(short_sleep)
                    continue
                marker = self.check_surface()
                started = time.monotonic_ns()
                if phase == "down":
                    self.touch.down(pointer, LANES[item["lane"]], .78, normalized=True)
                else:
                    self.touch.up(pointer)
                finished = time.monotonic_ns()
                self.sent.append({**item, "phase": phase, "due_host_ns": due,
                                  "send_host_ns": started, "sent_host_ns": finished,
                                  "surface_frame_seq_low16": marker[0]})
                if phase == "down":
                    with self.condition:
                        heapq.heappush(self.pending, (finished + round(hold * MS), pointer,
                                                      "up", item, hold))
        except Exception as exc:
            self.error = exc

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.thread.join()
        self.touch.release_all()


def audit_episode(truth, events, sent, frames, *, window_ms=100):
    """Join optical draw IDs, pointer lifecycles and target labels after prediction."""
    draws = {e["frame_seq"]: e for e in events if e["kind"] == "draw"}
    completed = any(e["kind"] == "complete" and e["run_id"] == truth["run_id"] for e in events)
    active = {}
    pairs = []
    phases = []
    errors = []
    for event in events:
        if event["kind"] != "touch":
            continue
        phase = event["phase"]
        if phase in ("move", "cancel"):
            errors.append("unexpected_motion_" + phase)
            continue
        contact = event["pointers"][event["action_index"]]
        pid = contact["id"]
        x, y = contact["x"] / truth["width"], contact["y"] / truth["height"]
        lane = min(range(4), key=lambda i: abs(x - LANES[i]))
        if abs(x - LANES[lane]) > .08 or abs(y - .78) > .05:
            errors.append("off_target_coordinates")
        phase = {"pointer_down": "down", "pointer_up": "up"}.get(phase, phase)
        phases.append((phase, lane, pid))
        if phase == "down" and pid not in active:
            active[pid] = {"guest_pointer": pid, "lane": lane, "down_ns": event["event_ns"],
                           "down_seq": event["seq"], "down_callback_ns": event["callback_ns"]}
        elif phase == "up" and pid in active:
            pair = active.pop(pid)
            if pair["lane"] != lane or event["event_ns"] < pair["down_ns"]:
                errors.append("invalid_up")
            pairs.append({**pair, "up_ns": event["event_ns"], "up_seq": event["seq"],
                          "up_callback_ns": event["callback_ns"]})
        else:
            errors.append("unpaired_" + phase)
    if active:
        errors.append("outstanding_guest_pointers")
    host_pairs = {}
    pointer_map = {}
    if len(phases) != len(sent):
        errors.append("host_guest_phase_count")
    else:
        for (phase, lane, pid), write in zip(phases, sent, strict=True):
            if (phase, lane) != (write["phase"], write["lane"]):
                errors.append("host_guest_phase_order")
                break
            if phase == "down":
                pointer_map[pid] = write["pointer"]
            elif pointer_map.pop(pid, None) != write["pointer"]:
                errors.append("host_guest_pointer_mapping")
                break
            host_pairs.setdefault(write["pointer"], {})[phase] = write
    pairs.sort(key=lambda p: p["down_seq"])
    if not errors:
        for pair, writes in zip(pairs, host_pairs.values(), strict=True):
            pair["host_pointer"] = writes["down"]["pointer"]
            pair["down_send_host_ns"] = writes["down"]["send_host_ns"]
            pair["up_send_host_ns"] = writes["up"]["send_host_ns"]
            pair["source"] = writes["down"]["source"]
            if "due_host_ns" in writes["down"]:
                pair["down_due_host_ns"] = writes["down"]["due_host_ns"]
    for f in frames:
        d = draws.get(f["draw_seq_low16"])
        if d is None or d["ack_seq"] & 65535 != f["ack_seq_low16"]:
            errors.append("unmatched_optical_frame")
        else:
            f["guest_draw_ns"] = d["draw_ns"]
    # Maximize correctly paired hits in order for each lane. Windows can overlap
    # for a short interval fixture, so the earliest pending eligible pair wins.
    matched = []
    remaining = defaultdict(list)
    for p in pairs:
        remaining[p["lane"]].append(p)
    for note in sorted(truth["notes"], key=lambda n: n["target_ns"]):
        candidates = remaining[note["lane"]]
        while candidates and candidates[0]["down_ns"] < note["target_ns"] - window_ms * MS:
            candidates.pop(0)
        if candidates and candidates[0]["down_ns"] <= note["target_ns"] + window_ms * MS:
            p = candidates.pop(0)
            matched.append({**p, "note_id": note["id"], "group": note["group"],
                            "target_ns": note["target_ns"],
                            "timing_error_ms": (p["down_ns"] - note["target_ns"]) / MS})
    by_group = defaultdict(list)
    for note in truth["notes"]:
        by_group[note["group"]].append(note)
    chords = [group for group, notes in by_group.items() if len(notes) > 1]
    chord_hits = 0
    for group in chords:
        hits = [h for h in matched if h["group"] == group]
        if (len(hits) == len(by_group[group]) and len({h["guest_pointer"] for h in hits}) == len(hits)
                and max(h["down_ns"] for h in hits) < min(h["up_ns"] for h in hits)):
            chord_hits += 1
    total = len(truth["notes"])
    return {"complete": completed, "transport_valid": completed and bool(frames) and not errors,
            "errors": sorted(set(errors)), "notes": total, "pairs": len(pairs), "hits": len(matched),
            "misses": total-len(matched), "extra_pairs": len(pairs)-len(matched),
            "chords": len(chords), "chords_hit": chord_hits, "window_ms": window_ms,
            "blank_no_touches": not phases if not total else None,
            "touch_pairs": pairs, "matched": matched}


def _adb(adb, serial, *args):
    cmd = [str(adb), "-s", serial, *map(str, args)]
    return subprocess.run(cmd, capture_output=True, check=True, timeout=15).stdout.decode("utf-8")


def _read_app(adb, serial, name):
    return _adb(adb, serial, "exec-out", "run-as", PACKAGE, "cat", "files/" + name)


def _clock_offset(adb, serial):
    # /proc/uptime uses BOOTTIME at 10 ms resolution. The touch API and
    # System.nanoTime use MONOTONIC. Collect the Activity's clock-only pair.
    clock_query = shlex.join(["run-as", PACKAGE, "grep", "-oE",
                              '"(t0_ns|elapsed_realtime_ns)"[[:space:]]*:[[:space:]]*[0-9]+',
                              "files/session.json"])
    fields = _adb(adb, serial, "exec-out", clock_query)
    pair = dict(re.findall(r'"(t0_ns|elapsed_realtime_ns)"\s*:\s*(\d+)', fields))
    suspend_ns = int(pair["elapsed_realtime_ns"]) - int(pair["t0_ns"])
    samples = []
    for _ in range(7):
        before = time.monotonic_ns()
        seconds = _adb(adb, serial, "exec-out", "cat", "/proc/uptime").split()[0]
        after = time.monotonic_ns()
        nominal = round(float(seconds) * 1e9) + 5*MS
        estimate = (before + after)//2 - nominal + suspend_ns
        samples.append({"host_before_ns": before, "host_after_ns": after,
                        "guest_boottime_text": seconds, "rtt_ns": after-before, "offset_ns": estimate})
    quickest = sorted(samples, key=lambda sample: sample["rtt_ns"])[:3]
    offset = int(np.median([sample["offset_ns"] for sample in quickest]))
    return offset, {"method": "three_lowest_rtt_median", "guest_to_host_ns": offset,
                    "boottime_minus_monotonic_ns": suspend_ns, "samples": samples}


def _presentation_offset(frames, draws):
    times = {e["frame_seq"]: e["draw_ns"] for e in draws if e["kind"] == "draw"}
    observed = {}
    for frame in frames:
        key = frame["draw_seq_low16"]
        if key in times and key not in observed:
            observed[key] = frame["pts_ns"] - times[key]
    if len(observed) < 6:
        return None
    values = list(observed.values())
    return {"pts_minus_draw_ns": int(np.median(values)), "paired_frames": len(values),
            "p10_ns": round(np.percentile(values, 10)), "p90_ns": round(np.percentile(values, 90))}


def _events(data):
    # A live app may still be appending its last line; consume complete lines.
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith("\n")]


def _dump_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def run_calibration(*, adb, serial, server, out, profile="mixed", seed=1, groups=12,
                    mirror=False, lead_ms=900, start_ms=6000, interval_ms=650,
                    predict=None, smoke=False, save_video=False, save_frames=False,
                    dispatch_on_readout=False):
    """Run an installed fixture once. A predictor sees only masked RGB and media PTS.

    Each decision gives lane (0..3) and eta_ms or target_pts_ns. The transport
    smoke is separately labelled and uses the generated truth as its schedule.
    """
    if not serial or not str(serial).strip() or (predict is None) != bool(smoke):
        raise ValueError("An explicit serial and exactly one predictor or transport smoke are required")
    if smoke and dispatch_on_readout:
        raise ValueError("dispatch_on_readout requires a pixel policy")
    if (profile not in ("blank", "singles", "chords", "mixed") or not 1 <= groups <= 512
            or not 150 <= lead_ms <= 5000 or not lead_ms <= start_ms <= 120_000
            or not 120 <= interval_ms <= 10_000):
        raise ValueError("Invalid calibration fixture parameters")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    archive_path = out / "calibration.zip"
    report_path = out / "summary.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    device = Device(adb, serial)
    settings = dict(profile=profile, seed=int(seed), groups=int(groups), mirror=bool(mirror),
                    lead_ms=int(lead_ms), start_ms=int(start_ms), interval_ms=int(interval_ms))
    mode = "privileged_transport_smoke" if smoke else "pixel_policy"
    frames, decisions = [], []
    sent = []
    truth, events = None, []
    failure = None
    calibration = {}

    def verify_guest():
        result = assert_guest_offline(adb, serial)
        if device.foreground() != PACKAGE:
            raise RuntimeError("Calibration Activity left the foreground")
        return result

    with zipfile.ZipFile(archive_path, "x", allowZip64=True) as archive, TemporaryDirectory() as tmp:
        writer = None
        try:
            assert_guest_offline(adb, serial)
            # Warm the stream before launch: a slow decoder/server startup must
            # not consume the first test notes. Accept portrait until Activity starts.
            with ExitStack() as scope:
                session = scope.enter_context(ScrcpySession.start(
                    serial, server, adb=adb, pixel_format="rgb24", require_audio=False,
                    require_landscape=False, control=True, max_fps=60,
                ))
                assert_guest_offline(adb, serial)
                extras = []
                for key, val in settings.items():
                    flag = "--ez" if type(val) is bool else "--ei" if type(val) is int else "--es"
                    extras += [flag, key, str(val).lower() if type(val) is bool else str(val)]
                _adb(adb, serial, "shell", "am", "start", "-W", "-S", "-n",
                     PACKAGE + "/.CalibrationActivity", *extras)
                ready_ns = time.monotonic_ns()
                checked = verify_guest()
                guard = NetworkGuardWorker(adb, serial, checker=verify_guest)
                guard.note_external_pass(time.monotonic_ns(), checked.summary())
                guard.start()
                scope.callback(guard.stop)
                def check_surface():
                    if guard.poll() != "ok":
                        raise RuntimeError("Calibration guest foreground/offline check expired or failed")
                    fresh = session.latest_video(max_age_ms=250)
                    marker = None if fresh is None else read_marker(frame_to_rgb(fresh))
                    if marker is None:
                        raise RuntimeError("No fresh calibration surface for touch")
                    return marker

                queue = TouchSchedule(session.touch, check_surface)
                sent = queue.sent
                queue.thread.start()
                scope.callback(queue.close)
                guest_to_host, calibration = _clock_offset(adb, serial)
                optics = None
                last_sequence = 0
                last_pts = -1
                smoke_scheduled = False
                end_ns = ready_ns + (start_ms + (groups-1)*interval_ms + 1200)*MS
                while time.monotonic_ns() < end_ns:
                    if queue.error:
                        raise queue.error
                    if not session.alive or guard.poll() != "ok":
                        raise RuntimeError("Capture or offline guard failed")
                    frame = session.latest_video(max_age_ms=250)
                    if frame is None or frame.sequence == last_sequence:
                        time.sleep(.002)
                        continue
                    last_sequence = frame.sequence
                    recv_ns, pts_ns = frame_recv_ns(frame), frame_pts_ns(frame)
                    if recv_ns <= ready_ns:
                        continue
                    rgb = frame_to_rgb(frame)
                    marker = read_marker(rgb)
                    if marker is None:
                        if frames:
                            raise RuntimeError("Calibration fingerprint disappeared")
                        continue
                    if pts_ns <= last_pts:
                        if pts_ns < last_pts:
                            raise RuntimeError("Calibration capture PTS rewound")
                        continue
                    last_pts = pts_ns
                    row = dict(sequence=frame.sequence, pts_ns=pts_ns, recv_host_ns=recv_ns,
                               draw_seq_low16=marker[0], ack_seq_low16=marker[1])
                    frames.append(row)
                    before = time.monotonic_ns()
                    if optics is None and len(frames) >= 18 and len(frames) % 6 == 0:
                        # Draw log holds only the rendering and input timestamps.
                        # The schedule is not opened during a pixel-policy run.
                        optics = _presentation_offset(frames, _events(_read_app(
                            adb, serial, "events.jsonl")))
                        if optics is not None:
                            calibration["optical"] = optics
                    if smoke and not smoke_scheduled and optics is not None:
                        truth = json.loads(_read_app(adb, serial, "session.json"))
                        for note in truth["notes"]:
                            target = note["target_ns"]
                            queue.submit(note["lane"], target + optics["pts_minus_draw_ns"],
                                         target + guest_to_host, {"truth_note": note["id"]}, dedup_ms=0)
                        smoke_scheduled = True
                    elif not smoke:
                        visible = rgb.copy()
                        visible[:math.ceil(visible.shape[0] * .14)] = (17, 20, 28)
                        proposed = list(predict(visible, pts_ns))
                        readout_ready_ns = time.monotonic_ns()
                        for item in proposed:
                            lane = int(item["lane"])
                            if item["lane"] != lane:
                                raise ValueError("Policy returned a non-integer lane")
                            target = (int(item["target_pts_ns"]) if "target_pts_ns" in item else
                                      pts_ns + round(float(item["eta_ms"]) * MS))
                            guest_target = None if optics is None else target - optics["pts_minus_draw_ns"]
                            deadline = (guest_target + guest_to_host if guest_target is not None else None)
                            if dispatch_on_readout:
                                deadline = readout_ready_ns
                            pointer = None if deadline is None else queue.submit(
                                lane, target, deadline,
                                {"capture_sequence": frame.sequence, "target_guest_ns": guest_target,
                                 "readout_ready_host_ns": readout_ready_ns},
                                hold_ms=float(item.get("hold_ms", 50)))
                            decisions.append(dict(sequence=frame.sequence, source_pts_ns=pts_ns,
                                                  readout_ready_host_ns=readout_ready_ns,
                                                  lane=lane, target_pts_ns=target, pointer=pointer,
                                                  probability=item.get("probability")))
                    row["compute_start_host_ns"] = before
                    row["compute_end_host_ns"] = time.monotonic_ns()
                    if save_frames:
                        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                              [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok:
                            raise RuntimeError("Could not encode captured frame")
                        archive.writestr(f"frames/{frame.sequence:08}.png", png.tobytes())
                    if save_video:
                        if writer is None:
                            writer = cv2.VideoWriter(str(Path(tmp)/"capture.avi"),
                                cv2.VideoWriter_fourcc(*"MJPG"), 60, (rgb.shape[1], rgb.shape[0]))
                            if not writer.isOpened():
                                raise RuntimeError("Could not initialize calibration video writer")
                        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if not frames or optics is None or (smoke and not smoke_scheduled):
                    raise RuntimeError("No optically verified calibration sequence")
                if queue.error:
                    raise queue.error
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        finally:
            if writer is not None:
                writer.release()
                path = Path(tmp)/"capture.avi"
                if path.exists():
                    archive.write(path, "capture.avi")
        try:
            truth = json.loads(_read_app(adb, serial, "session.json"))
            events = _events(_read_app(adb, serial, "events.jsonl"))
            if any(truth.get(k) != val for k, val in settings.items()):
                raise RuntimeError("Activity manifest does not match requested fixture")
            audit = audit_episode(truth, events, sent, frames)
        except Exception as exc:
            audit = {"transport_valid": False}
            failure = failure or f"{type(exc).__name__}: {exc}"
        report = {**audit, "mode": mode, "fixture": settings, "serial": serial,
                  "dispatch_on_readout": dispatch_on_readout,
                  "frames": len(frames), "decisions": len(decisions), "host_writes": len(sent),
                  "failure": failure, "clock_calibration": calibration, "archive": str(archive_path.resolve())}
        if failure:
            report["transport_valid"] = False
        for name, data in (("frames", frames), ("motion_and_draw", events), ("decisions", decisions),
                           ("host_writes", sent)):
            archive.writestr(name + ".jsonl", _dump_rows(data), compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("truth.json", json.dumps(truth))
        archive.writestr("summary.json", json.dumps(report, ensure_ascii=False))
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if failure:
        raise RuntimeError(f"{failure}; details in {report_path}")
    return report
