"""User-facing realtime capture and (later) closed-loop controller CLI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .capture import DEFAULT_SERVER, default_adb, run_capture
from .sensors import REPO_ROOT


DEFAULT_DATA = REPO_ROOT / "data" / "flywire"
DEFAULT_SERIAL = "emulator-5554"


def _capture(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m flyarcaea.realtime capture",
        description="Observe the live game screen/audio; never sends Android input.",
    )
    parser.add_argument("--serial", default=DEFAULT_SERIAL,
                        help="explicit ADB serial (default: %(default)s)")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER,
                        help="official scrcpy-server v3.3.4 path")
    parser.add_argument("--adb", default=None, help="path to adb (default: bundled or PATH)")
    parser.add_argument("--out", type=Path, default=None,
                        help="capture directory (default: output/realtime/capture-TIMESTAMP)")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="wall seconds to capture; 0 runs until Ctrl-C")
    parser.add_argument("--fps", type=float, default=60.0, help="scrcpy max capture fps")
    parser.add_argument("--stale-ms", type=float, default=250.0,
                        help="transport freshness limit; capture still reads newest")
    parser.add_argument("--decoder", choices=("auto", "pyav", "ffmpeg"), default="auto")
    parser.add_argument("--capture-orientation", default=None,
                        help="optional scrcpy capture_orientation; default None for an "
                             "already-upright landscape game")
    parser.add_argument("--force-adb-forward", action="store_true",
                        help="use scrcpy's force-adb-forward when the transport supports it")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="perception calibration JSON (game screen geometry/palette)")
    parser.add_argument("--save-pcm", action="store_true", help="write audio.wav")
    parser.add_argument("--save-screens", action="store_true",
                        help="write raw PPM screenshots for offline calibration")
    parser.add_argument("--screens-every", type=int, default=30)
    parser.add_argument("--max-screens", type=int, default=240)
    parser.add_argument("--no-audio-perception", action="store_true",
                        help="only measure/save PCM, do not run AudioPerceiver")
    parser.add_argument("--audio-gain-db", type=float, default=0.0,
                        help="software gain for perception only; saved PCM stays unaltered")
    parser.add_argument("--allow-no-audio", action="store_true",
                        help="continue if the device cannot provide audio")
    parser.add_argument("--status-seconds", type=float, default=1.0)
    parser.set_defaults(command="capture")
    args = parser.parse_args(argv)
    if args.duration < 0:
        parser.error("--duration must be nonnegative")
    if not math.isfinite(args.audio_gain_db):
        parser.error("--audio-gain-db must be finite")
    if not -40.0 <= args.audio_gain_db <= 40.0:
        parser.error("--audio-gain-db must be within [-40, 40]")
    if args.fps <= 0 or args.status_seconds <= 0 or args.stale_ms <= 0:
        parser.error("--fps, --status-seconds and --stale-ms must be positive")
    return run_capture(args)


def _verify_sensors(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m flyarcaea.realtime verify-sensors",
        description="Run real perception over deterministic synthetic frames/PCM (no device).",
    )
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--audio-seconds", type=float, default=2.0)
    parser.add_argument("--dump-frame", type=Path, default=None,
                        help="write the first synthetic frame as a PPM")
    parser.add_argument("--json", type=Path, default=None, help="write verification JSON")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be positive")
    from .synthetic import SyntheticScene, verify_audio, verify_fusion, verify_vision

    scene = SyntheticScene()
    if args.dump_frame:
        args.dump_frame.parent.mkdir(parents=True, exist_ok=True)
        image = scene.render(1.8)
        header = f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii")
        args.dump_frame.write_bytes(header + image.tobytes())
    vision = verify_vision(args.calibration, frames=args.frames, scene=scene)
    audio = verify_audio(seconds=args.audio_seconds)
    fusion = verify_fusion()
    payload = {
        "ok": bool(vision["ok"] and audio["ok"] and fusion["ok"]),
        "vision": vision,
        "audio": audio,
        "fusion": fusion,
        "gaps": [],
    }
    if not audio.get("available"):
        payload["gaps"].append(
            "AudioPerceiver is not present yet; audio remains recorded and measured"
        )
    if not vision["ok"]:
        payload["gaps"].append(
            "VisionPerceiver found no note/arc in the synthetic scene; check calibration "
            "palette/zones before using the live capture for tuning"
        )
    if not fusion["ok"]:
        payload["gaps"].append(
            "causal fusion did not move a near-beat target or failed its offbeat/stale guards"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"vision: {'PASS' if vision['ok'] else 'FAIL'} "
        f"frames={vision['frames']} notes<={vision['max_notes']} "
        f"arcs<={vision['max_arcs']} targets<={vision['max_targets']}"
    )
    if audio.get("available"):
        print(
            f"audio:  {'PASS' if audio['ok'] else 'FAIL'} blocks={audio['blocks']} "
            f"onsets={audio['onsets']} bpm={audio['bpm']} "
            f"max_strength={audio['max_onset_strength']:.2f}"
        )
    else:
        print("audio:  GAP (AudioPerceiver not present yet)")
    fusion_checks = fusion["checks"]
    print(
        f"fusion: {'PASS' if fusion['ok'] else 'FAIL'} "
        f"beat_source={fusion_checks['near_source']} "
        f"delta={fusion_checks['near_delta_ms']:+.2f}ms "
        f"offbeat_used={fusion_checks['offbeat_used']} "
        f"stale_used={fusion_checks['stale_used']}"
    )
    for gap in payload["gaps"]:
        print(f"  gap: {gap}")
    print("PASS" if payload["ok"] else "FAIL")
    return 0 if payload["ok"] else 1


def parse_run_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m flyarcaea.realtime run",
        description="Closed-loop live controller with synthetic or recorded offline dry-run.",
    )
    parser.add_argument("--serial", default=DEFAULT_SERIAL,
                        help="explicit ADB serial (default: %(default)s)")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--adb", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--timing-state-in", type=Path, help="seed ordinary floor taps from a timing checkpoint")
    parser.add_argument("--timing-state-out", type=Path, help="save a floor tap timing checkpoint on success")
    parser.add_argument("--freeze-timing", action="store_true",
                        help="apply the initial floor tap bias without updating it from judgements")
    parser.add_argument("--mode", choices=("real", "shuffled", "silenced"), default="real")
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--ground-readout-dir", type=Path, default=None,
                        help="experimental real.npz and real.json for RGB ground-note readout")
    parser.add_argument("--ground-readout-mapping", type=Path,
                        default=REPO_ROOT / "output/direct-vision/visual-map-dense.json",
                        help="retinal column and independent neural probe mapping")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="wall/media seconds; 0 = until Ctrl-C or the offline source ends")
    parser.add_argument("--dry-run", action="store_true",
                        help="offline synthetic or recorded media; no device access")
    parser.add_argument("--replay-video", type=Path, default=None,
                        help="recorded video source instead of synthetic media in --dry-run")
    parser.add_argument("--replay-start", type=float, default=0.0, metavar="S",
                        help="start timestamp in the offline recording, in seconds")
    parser.add_argument("--replay-end", type=float, default=None, metavar="S",
                        help="end timestamp in the offline recording, in seconds")
    parser.add_argument("--replay-video-lag-ms", type=float, default=80.0, metavar="MS",
                        help="simulated capture-to-receive lag for recorded video (default: %(default)s)")
    parser.add_argument("--arc-preview-profile", type=Path, default=None,
                        help="log experimental arc forecasts as shadow data in --dry-run only")
    parser.add_argument("--arc-preview-background", type=Path, default=None,
                        help="background image for the offline arc preview profile")
    parser.add_argument("--arctap-contact-width-px", type=float, default=None, metavar="PX",
                        help="experimental apparent sky-tap width at the contact plane, scaled to 1280px video; recorded dry-run only")
    parser.add_argument("--arctap-shadow-reference-s", type=float, default=None, metavar="S",
                        help="earlier clear-floor frame PTS in the same recording for experimental sky-tap shadow timing")
    parser.add_argument("--arctap-bridge-edge-rejections", action="store_true",
                        help="preserve confirmed sky-tap tracks briefly across weak edges in recorded replay")
    parser.add_argument("--hold-tail-forecast", action="store_true",
                        help="estimate ground hold releases in a native 1280x720 recording replay")
    parser.add_argument("--inject", action="store_true",
                        help="allow Android touch injection (default: observe only)")
    parser.add_argument("--audio-ablation", action="store_true",
                        help="record a shadow vision-only timing prediction")
    parser.add_argument("--arm-mode", choices=("evidence", "handoff", "both"), default="both",
                        help="physical --inject requires both: one-shot handoff AND fresh "
                             "sustained field evidence")
    parser.add_argument("--scene-anchors", action=argparse.BooleanOptionalAction, default=True,
                        help="require the pink playfield judgement-stripe anchor for live injection")
    parser.add_argument("--arm-evidence-frames", type=int, default=4)
    parser.add_argument("--arm-lost-ms", type=float, default=650.0,
                        help="disarm/release after this long without a moving gameplay field")
    parser.add_argument("--handoff-file", type=Path, default=None,
                        help="a newer file marker (mtime) counts as one handoff")
    parser.add_argument("--handoff-after-retry", action="store_true",
                        help="one handoff after the operator retries from Pause or Result and the song resets")
    parser.add_argument("--handoff-ttl-ms", type=float, default=8000.0,
                        help="handoff must be followed by fresh field evidence within this window")
    parser.add_argument("--network-guard-timeout", type=float, default=8.0)
    parser.add_argument("--network-recheck-s", type=float, default=5.0,
                        help="async read-only offline guard refresh interval while armed")
    parser.add_argument("--save-pcm", action="store_true")
    parser.add_argument("--save-screens", action="store_true")
    parser.add_argument("--audio-gain-db", type=float, default=0.0,
                        help="software gain for perception only; saved PCM/energy stay raw")
    parser.add_argument("--screens-every", type=int, default=30)
    parser.add_argument("--max-screens", type=int, default=240)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--decoder", choices=("auto", "pyav", "ffmpeg"), default="auto")
    parser.add_argument("--capture-orientation", default=None)
    parser.add_argument("--force-adb-forward", action="store_true")
    parser.add_argument("--stale-ms", type=float, default=250.0)
    parser.add_argument("--allow-no-audio", action="store_true")
    parser.add_argument("--schedule-lead-ms", type=float, default=20.0)
    parser.add_argument("--dispatch-on-readout", action="store_true",
                        help="dispatch confirmed neural output as soon as it is available, even before its target")
    parser.add_argument("--tap-hold-ms", type=float, default=32.0)
    parser.add_argument("--gate-tolerance-ms", type=float, default=3.0)
    parser.add_argument("--gate-ahead-ms", type=float, default=32.0,
                        help="runtime integration look-ahead; defaults to at least lead+8")
    parser.add_argument("--observe-lead-ms", type=float, default=90.0)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--max-contacts", type=int, default=8)
    parser.add_argument("--start-horizon-s", type=float, default=1.25)
    parser.add_argument("--max-late-ms", type=float, default=110.0)
    parser.add_argument("--lost-grace-ms", type=float, default=320.0,
                        help="hold an already active arc at its last point through a brief visual gap")
    parser.add_argument("--move-hz", type=float, default=30.0)
    parser.add_argument("--move-lead-ms", type=float, default=55.0,
                        help="arc move target lead; raised automatically above gate look-ahead")
    parser.add_argument("--max-audio-age-ms", type=float, default=260.0)
    parser.add_argument("--vision-width", type=int, default=480,
                        help="vision processing width override (default 480, lower is cheaper)")
    parser.add_argument("--vision-thread", action=argparse.BooleanOptionalAction, default=True,
                        help="run full vision off the injection loop (default: true)")
    parser.add_argument("--synthetic-width", type=int, default=1280)
    parser.add_argument("--synthetic-height", type=int, default=720)
    parser.add_argument("--synthetic-duration", type=float, default=8.0)
    parser.add_argument("--synthetic-bpm", type=float, default=120.0)
    parser.add_argument("--synthetic-speed", type=float, default=1.0)
    parser.add_argument("--status-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.ground_readout_dir is not None:
        if not all((args.ground_readout_dir / name).is_file() for name in ("real.npz", "real.json")):
            parser.error("--ground-readout-dir requires real.npz and real.json")
        if not args.ground_readout_mapping.is_file():
            parser.error("--ground-readout-mapping must be a retinal mapping JSON file")
    if args.inject and args.dry_run:
        parser.error("--inject is not allowed with --dry-run (no device session)")
    if args.replay_video is not None:
        if not args.dry_run:
            parser.error("--replay-video requires --dry-run and cannot run on a device session")
        if not math.isfinite(args.replay_start) or args.replay_start < 0:
            parser.error("--replay-start must be finite and nonnegative")
        if args.replay_end is not None and (
            not math.isfinite(args.replay_end) or args.replay_end <= args.replay_start
        ):
            parser.error("--replay-end must be finite and greater than --replay-start")
        if not math.isfinite(args.replay_video_lag_ms) or args.replay_video_lag_ms < 0:
            parser.error("--replay-video-lag-ms must be finite and nonnegative")
    if args.arc_preview_profile is not None or args.arc_preview_background is not None:
        if not args.dry_run:
            parser.error("arc preview requires --dry-run and cannot run on a device session")
        if args.arc_preview_profile is None:
            parser.error("--arc-preview-background requires --arc-preview-profile")
    arctap_projection = args.arctap_contact_width_px is not None or args.arctap_shadow_reference_s is not None
    if arctap_projection or args.arctap_bridge_edge_rejections:
        if not args.dry_run or args.inject or args.replay_video is None:
            parser.error("sky-tap projection requires --dry-run --replay-video")
    if args.hold_tail_forecast and (not args.dry_run or args.inject or args.replay_video is None):
        parser.error("hold-tail forecasting requires --dry-run --replay-video")
    if args.arctap_bridge_edge_rejections and not arctap_projection:
        parser.error("--arctap-bridge-edge-rejections requires a sky-tap width or shadow reference")
    if args.arctap_contact_width_px is not None and (
        not math.isfinite(args.arctap_contact_width_px) or not 0 < args.arctap_contact_width_px <= 1280
    ):
        parser.error("--arctap-contact-width-px must be in (0, 1280]")
    if args.arctap_shadow_reference_s is not None and (
        not math.isfinite(args.arctap_shadow_reference_s) or not 0 <= args.arctap_shadow_reference_s < args.replay_start
    ):
        parser.error("--arctap-shadow-reference-s must precede --replay-start")
    if args.handoff_after_retry and not args.inject:
        parser.error("--handoff-after-retry requires --inject")
    if args.inject and args.arm_mode != "both":
        parser.error(
            "physical --inject requires --arm-mode both "
            "(one-shot handoff AND fresh sustained field evidence)"
        )
    if args.inject and not args.scene_anchors:
        parser.error(
            "physical --inject requires --scene-anchors; "
            "--no-scene-anchors is only allowed for observe/dry-run"
        )
    if args.duration < 0:
        parser.error("--duration must be nonnegative")
    if not 1 <= args.channels <= 8:
        parser.error("--channels must be in [1, 8]")
    if args.max_contacts < 1 or args.max_contacts > 10:
        parser.error("--max-contacts must be in [1, 10]")
    if args.arm_evidence_frames < 1:
        parser.error("--arm-evidence-frames must be positive")
    if args.arm_lost_ms <= 0 or args.network_guard_timeout <= 0:
        parser.error("--arm-lost-ms and --network-guard-timeout must be positive")
    if args.handoff_ttl_ms <= 0:
        parser.error("--handoff-ttl-ms must be positive")
    if args.network_recheck_s <= 0:
        parser.error("--network-recheck-s must be positive")
    if not math.isfinite(args.audio_gain_db):
        parser.error("--audio-gain-db must be finite")
    if not -40.0 <= args.audio_gain_db <= 40.0:
        parser.error("--audio-gain-db must be within [-40, 40]")
    if args.schedule_lead_ms < 0 or args.gate_ahead_ms < 0:
        parser.error("scheduling lead and gate look-ahead must be nonnegative")
    args.gate_ahead_ms = max(float(args.gate_ahead_ms), float(args.schedule_lead_ms) + 8.0)
    for name in (
        "fps", "stale_ms", "status_seconds", "start_horizon_s", "max_late_ms",
        "lost_grace_ms", "move_hz", "move_lead_ms", "max_audio_age_ms",
        "synthetic_duration", "synthetic_bpm", "synthetic_speed",
    ):
        if float(getattr(args, name)) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.vision_width < 64:
        parser.error("--vision-width must be >= 64")
    if args.synthetic_width < 64 or args.synthetic_height < 64:
        parser.error("synthetic dimensions must be >= 64")
    return args


def _run(argv: list[str] | None = None) -> int:
    from .pipeline import run_realtime
    return run_realtime(parse_run_args(argv))


def _self_test(argv: list[str] | None = None) -> int:
    import unittest

    parser = argparse.ArgumentParser(
        prog="python -m flyarcaea.realtime self-test",
        description="Device-free synthetic tests for scheduling, gating, audio ablation, and fusion.",
    )
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    from .synthetic import verify_audio, verify_fusion, verify_vision

    tests_dir = Path(__file__).resolve().parent / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests_dir), pattern="test_*.py", top_level_dir=str(REPO_ROOT)
    )
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    unit = runner.run(suite)
    vision = verify_vision(frames=20)
    audio = verify_audio(seconds=2.5)
    fusion = verify_fusion()
    gaps = [
        "real device/APK end-to-end was not exercised here (operator runs capture/run)",
        "vision at 640 px measured around 40 ms; the run loop defaults to 480 px plus a worker thread",
        "audio tempo confidence needs roughly two seconds of music; early-note fusion may stay vision-only",
        "default palette/zones need real screenshots; use `capture --save-screens` to tune calibration",
        "injection requires explicit `run --inject`; capture and plain run never send control",
        "scrcpy protocol/decoder behavior is covered by the sibling transport job, not this test",
        "scene anchors and live arming require the actual game field; only local recorded/synthetic frames were tested",
    ]
    payload = {
        "ok": unit.wasSuccessful() and vision["ok"] and audio["ok"] and fusion["ok"],
        "unittest": {
            "run": unit.testsRun,
            "failures": len(unit.failures),
            "errors": len(unit.errors),
        },
        "vision": {"ok": vision["ok"], "max_notes": vision["max_notes"], "max_arcs": vision["max_arcs"]},
        "audio": {
            "ok": audio["ok"],
            "available": audio["available"],
            "onsets": audio.get("onsets"),
            "bpm": audio.get("bpm"),
        },
        "fusion": fusion,
        "gaps": gaps,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"unittest: {'PASS' if unit.wasSuccessful() else 'FAIL'} "
        f"({unit.testsRun} tests, {len(unit.failures)} failures, {len(unit.errors)} errors)"
    )
    print(f"vision:   {'PASS' if vision['ok'] else 'FAIL'}")
    print(f"audio:    {'PASS' if audio['ok'] else 'FAIL'} (onsets={audio.get('onsets')}, bpm={audio.get('bpm')})")
    print(
        f"fusion:   {'PASS' if fusion['ok'] else 'FAIL'} "
        f"(beat correction {fusion['checks']['near_delta_ms']:+.2f} ms)"
    )
    for gap in gaps:
        print(f"  gap: {gap}")
    print("PASS" if payload["ok"] else "FAIL")
    return 0 if payload["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        print(
            "usage: python -m flyarcaea.realtime {capture,verify-sensors,self-test,run} ...\n\n"
            "  capture         observe live screen/audio, never inject\n"
            "  verify-sensors  synthetic perception/audio/fusion verification\n"
            "  self-test       device-free unit + synthetic integration tests\n"
            "  run             closed-loop controller (dry-run or explicit --inject)\n\n"
            "Run a subcommand with --help for its options."
        )
        return 0
    command, rest = arguments[0], arguments[1:]
    if command == "capture":
        return _capture(rest)
    if command == "verify-sensors":
        return _verify_sensors(rest)
    if command == "self-test":
        return _self_test(rest)
    if command == "run":
        return _run(rest)
    print(f"unknown command {command!r}; choose capture, verify-sensors, self-test, or run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
