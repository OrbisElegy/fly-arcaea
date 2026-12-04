"""Frozen-frame Android lane benchmark with optical and real MotionEvent barriers."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import heapq
import json
import math
from pathlib import Path
import socket
import time
import zipfile

import numpy as np

from . import android_lane as android
from .lane_benchmark import Geometry, Predictor


ABSTRACT = "localabstract:flyarcaea-calibration-step"
MS = android.MS
BUDGETS = (16.7, 33.3, 133.3)


@contextmanager
def step_connection(adb, serial):
    port = int(android._adb(adb, serial, "forward", "tcp:0", ABSTRACT).strip())
    with ExitStack() as scope:
        scope.callback(android._adb, adb, serial, "forward", "--remove", f"tcp:{port}")
        # The adb listener can accept before the abstract guest socket is ready.
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            try:
                with ExitStack() as attempt:
                    sock = attempt.enter_context(socket.create_connection(("127.0.0.1", port), timeout=4))
                    io = attempt.enter_context(sock.makefile("rwb"))

                    def request(cmd, **kwargs):
                        io.write(json.dumps(dict(cmd=cmd, **kwargs)).encode() + b"\n")
                        io.flush()
                        line = io.readline(65536)
                        if not line.endswith(b"\n"):
                            raise ConnectionError("Calibration socket disconnected")
                        return json.loads(line)

                    initial = request("state")
                    if initial.get("ok") and initial.get("ready"):
                        scope.enter_context(attempt.pop_all())
                        break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(.025)
        else:
            raise TimeoutError("Android calibration clock did not become ready")
        yield request, initial


def _timings(rows):
    result = {}
    for field in ("predict_ms", "render_and_transfer_ms", "input_barrier_ms", "step_wall_ms"):
        values = np.array([r[field] for r in rows], dtype=float)
        if values.size:
            result[field] = dict(n=len(values), p50=float(np.percentile(values, 50)),
                                 p95=float(np.percentile(values, 95)), max=float(values.max()),
                                 over_budget={str(b): int((values > b).sum()) for b in BUDGETS})
    return result


class LogicalTouches:
    """Queue decisions on the logical clock. All notes retain distinct pointers."""

    def __init__(self):
        self.pending = []
        self.next_pointer = 0
        self.active = {}

    def schedule(self, decisions, pts, step):
        for item in decisions:
            lane = int(item["lane"])
            if lane != item["lane"] or lane not in range(4):
                raise ValueError("Lane must be an integer 0..3")
            target = (int(item["target_pts_ns"]) if "target_pts_ns" in item
                      else pts + round(float(item["eta_ms"]) * MS))
            hold = round(float(item.get("hold_ms", 50)) * MS)
            if target < pts or not MS <= hold <= 250*MS:
                raise ValueError("Invalid logical tap schedule")
            self.next_pointer += 1
            row = dict(lane=lane, pointer=self.next_pointer, target_pts_ns=target,
                       source=dict(step=step, logical_ns=pts), probability=item.get("probability"))
            heapq.heappush(self.pending, (target, self.next_pointer, "down", hold, row))
            yield row

    def due(self, pts, final):
        result = []
        while self.pending and self.pending[0][0] <= pts:
            _, pointer, phase, hold, row = heapq.heappop(self.pending)
            if phase == "down":
                if final:
                    heapq.heappush(self.pending, (row["target_pts_ns"], pointer, phase, hold, row))
                    break
                self.active[pointer] = row
                heapq.heappush(self.pending, (pts + hold, pointer, "up", hold, row))
            else:
                del self.active[pointer]
            result.append(dict(**row, phase=phase))
        if final:
            result.extend(dict(**row, phase="up") for row in self.active.values())
            self.active.clear()
        return result


def _run_steps(session, control, initial, guard, before_write, predict, launched,
               steps, frames, decisions, sent, *, max_steps, frame_timeout=8,
               inference_budget_ms=None, decision_state=None):
    run_id = initial["run_id"]
    current, ack, last_frame = 0, 0, -1
    queued = LogicalTouches()

    def check_state(state):
        if (not state.get("ok") or state.get("run_id") != run_id or state["step"] != current
                or state["logical_ns"] != current*1_000_000_000//60 or state["ack_seq"] != ack):
            raise RuntimeError(f"Unexpected step control response: {state}")

    def get_frame():
        nonlocal last_frame
        deadline = time.monotonic() + frame_timeout
        tested = last_frame
        while time.monotonic() < deadline:
            guard()
            frame = session.latest_video(max_age_ms=None)
            if frame is not None and frame.sequence > tested:
                tested = frame.sequence
                if android.frame_recv_ns(frame) >= launched:
                    rgb = android.frame_to_rgb(frame)
                    optical = android.read_marker(rgb)
                    if optical == (current & 65535, ack & 65535):
                        last_frame = frame.sequence
                        frames.append(dict(sequence=frame.sequence, logical_ns=current*1_000_000_000//60,
                                           step=current, ack_seq=ack, draw_seq_low16=optical[0],
                                           ack_seq_low16=optical[1], capture_pts_ns=android.frame_pts_ns(frame),
                                           recv_host_ns=android.frame_recv_ns(frame)))
                        return rgb
            time.sleep(.001)
        raise TimeoutError(f"No captured Android frame for step {current}, ack {ack}")

    check_state(initial)
    started = time.monotonic_ns()
    while current <= max_steps:
        rgb = get_frame()
        state = control("state")
        check_state(state)
        if state["drawn_step"] != current or state["drawn_ack"] != ack:
            raise RuntimeError("Captured frame differs from the app's drawn state")
        pts = state["logical_ns"]
        final = state["complete"]
        ready = time.monotonic_ns()
        previous_times = (decision_state.copy() if decision_state is not None
                          and inference_budget_ms is not None else None)
        visible = rgb.copy()
        visible[:math.ceil(visible.shape[0]*.14)] = (17, 20, 28)
        proposed = list(predict(visible, pts))
        predicted = time.monotonic_ns()
        predict_ms = (predicted-ready)/MS
        expired = inference_budget_ms is not None and predict_ms > inference_budget_ms
        if expired:
            if previous_times is not None:
                decision_state[:] = previous_times
        else:
            decisions.extend(queued.schedule(proposed, pts, current))
        actions = queued.due(pts, final)
        if actions:
            before_write()
            guard()
            latest = session.latest_video(max_age_ms=None)
            if latest is None or android.read_marker(android.frame_to_rgb(latest)) != (current & 65535, ack & 65535):
                raise RuntimeError("Calibration surface changed before touch")
            for action in actions:
                now = time.monotonic_ns()
                if action["phase"] == "down":
                    session.touch.down(action["pointer"], android.LANES[action["lane"]], .78, normalized=True)
                else:
                    session.touch.up(action["pointer"])
                sent.append(dict(**action, send_host_ns=now, sent_host_ns=time.monotonic_ns(),
                                 step=current, logical_ns=pts, expected_ack=ack + 1))
                ack += 1
            get_frame()
            admitted = control("state")
            check_state(admitted)
            if admitted["drawn_ack"] != ack or admitted["drawn_step"] != current:
                raise RuntimeError("Android MotionEvent barrier is unconfirmed")
        end = time.monotonic_ns()
        steps.append(dict(step=current, logical_ns=pts, ack_seq=ack, writes=len(actions),
                          raw_proposals=len(proposed), budget_expired=expired,
                          discarded_proposals=len(proposed) if expired else 0,
                          render_and_transfer_ms=(ready-started)/MS, predict_ms=predict_ms,
                          input_barrier_ms=(end-predicted)/MS, step_wall_ms=(end-started)/MS))
        if final:
            return dict(run_id=run_id, unsent_future_downs=sum(x[2] == "down" for x in queued.pending))
        started = time.monotonic_ns()
        next_state = control("step", run_id=run_id, **{"from": current, "expect_ack": ack})
        current += 1
        check_state(next_state)
    raise RuntimeError("Android fixture exceeded its logical duration")


def _audit(truth, events, sent, frames, run_id):
    if truth["run_id"] != run_id or truth["t0_ns"] != 0 or truth.get("clock_mode") != "step":
        raise ValueError("Audit manifest does not match the step-mode run")
    # The same logical step can render multiple physical frames as touches arrive.
    # Re-key by (step, ack) before passing to the wall-mode pointer/chord matcher.
    draws = {}
    logical_events = []
    guest_touches = []
    for event in events:
        if event["kind"] == "draw":
            key = (event["step"], event["ack_seq"])
            if key not in draws:
                draws[key] = len(draws) + 1
                logical_events.append(dict(event, frame_seq=draws[key]))
        elif event["kind"] == "touch":
            if event["logical_ns"] != event["step"]*1_000_000_000//60:
                raise ValueError("Incorrect logical timestamp for guest MotionEvent")
            guest_touches.append(event)
            logical_events.append(dict(event, event_ns=event["logical_ns"]))
        else:
            logical_events.append(event)
    joined = [dict(frame, draw_seq_low16=draws.get((frame["step"], frame["ack_seq"]), -1))
              for frame in frames]
    report = android.audit_episode(truth, logical_events, sent, joined)
    if (len(guest_touches) != len(sent) or any(
            (guest["seq"], guest["step"]) != (host["expected_ack"], host["step"])
            for guest, host in zip(guest_touches, sent))):
        report["errors"].append("motion_event_on_wrong_step_or_unacknowledged")
        report["transport_valid"] = False
    judgements = [e for e in events if e["kind"] == "judgement" and e["run_id"] == run_id]
    terminal = next((e for e in events if e["kind"] == "complete" and e["run_id"] == run_id), {})
    hits = [e for e in judgements if e["matched"]]
    metric = dict(hits=len(hits), misses=len(truth["notes"])-len(hits),
                  extra_downs=len(judgements)-len(hits))
    metric["agrees_with_completion"] = all(terminal.get(k) == v for k, v in metric.items())
    metric["agrees_with_guest_pointers"] = [e["touch_seq"] for e in judgements] == [
        e["seq"] for e in guest_touches if e["phase"] in ("down", "pointer_down")]
    if not metric["agrees_with_completion"] or not metric["agrees_with_guest_pointers"]:
        report["errors"].append("android_judgement_trace_mismatch")
        report["transport_valid"] = False
    metric["window_ms"] = 100
    errors = [abs(e["signed_error_ns"])/MS for e in hits]
    metric["signed_error_ms"] = [e["signed_error_ns"]/MS for e in hits]
    metric["median_abs_ms"] = float(np.median(errors)) if errors else None
    metric["p95_abs_ms"] = float(np.percentile(errors, 95)) if errors else None
    report["android_score"] = metric
    return report


def run_step_calibration(*, adb, serial, server, out, predict, decision_state=None,
                         mode="pixel_policy", profile="mixed", seed=7193, groups=12,
                         mirror=False, lead_ms=900, start_ms=1000, interval_ms=250,
                         inference_budget_ms=None, policy_metadata=None):
    """Run a 60 Hz logical game through scrcpy, then score Android's observed events."""
    if (not serial or not str(serial).strip() or not callable(predict)
            or profile not in ("mixed", "dense", "blank", "singles", "chords") or not 1 <= groups <= 512
            or not 150 <= lead_ms <= 5000 or not lead_ms <= start_ms <= 120_000
            or not 120 <= interval_ms <= 10000
            or inference_budget_ms is not None and not (0 < inference_budget_ms < math.inf)):
        raise ValueError("Invalid fixed-step fixture or deadline")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    archive_path, summary_path = out / "step.zip", out / "summary.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    settings = dict(clock_mode="step", profile=profile, seed=int(seed), groups=int(groups),
                    lead_ms=int(lead_ms), start_ms=int(start_ms), interval_ms=int(interval_ms),
                    mirror=bool(mirror))
    steps, frames, decisions, sent, events = [], [], [], [], []
    truth = run_id = failure = None
    audit, closed = {}, {}
    device = android.Device(adb, serial)

    def foreground():
        if device.foreground() != android.PACKAGE:
            raise RuntimeError("Calibration Activity left the foreground")

    def offline_and_foreground():
        checked = android.assert_guest_offline(adb, serial)
        foreground()
        return checked

    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        try:
            android.assert_guest_offline(adb, serial)
            with ExitStack() as scope:
                session = scope.enter_context(android.ScrcpySession.start(
                    serial, server, adb=adb, pixel_format="rgb24", require_audio=False,
                    require_landscape=False, control=True, max_fps=60))
                extras = []
                for key, value in settings.items():
                    flag = "--ez" if type(value) is bool else "--ei" if type(value) is int else "--es"
                    extras.extend((flag, key, str(value).lower() if type(value) is bool else str(value)))
                android.assert_guest_offline(adb, serial)
                launched = time.monotonic_ns()
                android._adb(adb, serial, "shell", "am", "start", "-W", "-S", "-n",
                             android.PACKAGE + "/.CalibrationActivity", *extras)
                checked = offline_and_foreground()
                guard = android.NetworkGuardWorker(adb, serial, checker=offline_and_foreground)
                guard.note_external_pass(time.monotonic_ns(), checked.summary())
                guard.start()
                scope.callback(guard.stop)
                scope.callback(session.touch.release_all)
                request, initial = scope.enter_context(step_connection(adb, serial))
                run_id = initial["run_id"]

                def check():
                    if not session.alive or guard.poll() != "ok":
                        raise RuntimeError("Calibration guard or capture failed")

                max_steps = math.ceil((start_ms + (groups-1)*interval_ms + 1000)*.060)
                closed = _run_steps(session, request, initial, check, foreground, predict, launched,
                                    steps, frames, decisions, sent, max_steps=max_steps,
                                    inference_budget_ms=inference_budget_ms, decision_state=decision_state)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        if run_id is not None:
            try:
                truth = json.loads(android._read_app(adb, serial, "session.json"))
                events = android._events(android._read_app(adb, serial, "events.jsonl"))
                if any(truth.get(k) != v for k, v in settings.items()):
                    raise RuntimeError("Calibration manifest settings mismatch")
                audit = _audit(truth, events, sent, frames, run_id)
            except Exception as exc:
                failure = failure or f"{type(exc).__name__}: {exc}"
        report = dict(**audit, **closed, fixture=settings, policy=mode, policy_metadata=policy_metadata,
                      failure=failure, serial=serial,
                      logical_hz=60, steps=len(steps), frames=len(frames), decisions=len(decisions),
                      host_writes=len(sent), inference_budget_ms=inference_budget_ms,
                      expired_frames=sum(r["budget_expired"] for r in steps),
                      discarded_proposals=sum(r["discarded_proposals"] for r in steps),
                      timing_ms=_timings(steps), archive=str(archive_path.resolve()))
        report["transport_valid"] = bool(closed and audit.get("transport_valid") and not failure)
        for name, rows in (("steps", steps), ("frames", frames), ("decisions", decisions),
                           ("motion_and_draw", events), ("host_writes", sent)):
            archive.writestr(name+".jsonl", android._dump_rows(rows))
        archive.writestr("truth.json", json.dumps(truth))
        archive.writestr("summary.json", json.dumps(report))
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failure:
        raise RuntimeError(f"{failure}; see {summary_path}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", type=Path, default=Path("runtime/sdk/platform-tools/adb.exe"))
    parser.add_argument("--serial", required=True)
    parser.add_argument("--server", type=Path, default=Path("data/scrcpy-server-v3.3.4"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("geometry", "real", "encoder_only", "silenced", "shuffled"),
                        default="real")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--mapping", type=Path, default=Path("output/direct-vision/visual-map-dense.json"))
    parser.add_argument("--data", type=Path, default=Path("data/flywire"))
    parser.add_argument("--profile", choices=("blank", "mixed", "singles", "chords", "dense"), default="mixed")
    parser.add_argument("--seed", type=int, default=7193)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--interval-ms", type=int, default=250)
    parser.add_argument("--start-ms", type=int, default=1000)
    parser.add_argument("--lead-ms", type=int, default=900)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--inference-budget-ms", type=float)
    args = parser.parse_args(argv)
    metadata = {}
    if args.mode == "geometry":
        geometry, policy = Geometry(), Predictor(None, None, 1.)

        def predict(rgb, pts):
            return policy.decide(*geometry.observe(rgb, pts), pts)
    else:
        if args.models is None:
            parser.error("--models is required for a learned readout")
        from .lane_readout import LaneFeatures, LaneReadout
        config = json.loads((args.models / f"{args.mode}.json").read_text(encoding="utf-8"))
        weights = args.models / f"{args.mode}.npz"
        metadata = dict(weights=str(weights), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                        mapping_sha256=hashlib.sha256(args.mapping.read_bytes()).hexdigest(),
                        threshold=config["threshold"], min_lead_ms=config.get("min_lead_ms", 15),
                        decision_lead_ms=config.get("decision_lead_ms", 100),
                        train_seeds=config.get("train_seeds"), validation_seed=config.get("validation_seed"))
        policy = Predictor(LaneFeatures(args.mapping, args.data, args.mode),
                           LaneReadout.load(weights), metadata["threshold"],
                           min_lead_ms=metadata["min_lead_ms"],
                           decision_lead_ms=metadata["decision_lead_ms"])
        predict = policy.observe
    report = run_step_calibration(adb=args.adb, serial=args.serial, server=args.server, out=args.out,
                                  predict=predict, decision_state=policy.predicted_times, mode=args.mode,
                                  profile=args.profile, seed=args.seed, groups=args.groups, mirror=args.mirror,
                                  lead_ms=args.lead_ms, start_ms=args.start_ms, interval_ms=args.interval_ms,
                                  inference_budget_ms=args.inference_budget_ms, policy_metadata=metadata)
    print(json.dumps({k: report[k] for k in ("transport_valid", "steps", "hits", "notes", "extra_pairs",
                                             "host_writes", "expired_frames", "timing_ms")}))
    return 0 if report["transport_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
