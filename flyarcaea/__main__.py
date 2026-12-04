import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from .chart import join_arc_chains, parse_aff, parse_audio_offset
from .controller import ScreenMap, TouchEvent, calibrate, decode, observations, prepare, stimulate


def fetch(args):
    from .brain import fetch_data

    fetch_data(args.data_dir)
    print(f"Verified pinned FlyWire data in {args.data_dir.resolve()}")


def plan(args):
    from .brain import CHANNELS, SOURCE_REVISION, load_brain

    started = perf_counter()
    mapping = ScreenMap(**json.loads(args.map.read_text(encoding="utf-8"))) if args.map else ScreenMap()
    chart_bytes = args.chart.read_bytes()
    chart_text = chart_bytes.decode("utf-8-sig")
    notes = parse_aff(chart_text, fixed_projection=args.join_arcs)
    if not notes:
        raise ValueError("The chart has no playable notes.")
    chart_note_count = len(notes)
    if args.join_arcs:
        notes = join_arc_chains(notes)
    brain = load_brain(args.data_dir)
    latencies = calibrate(brain, args.channels)
    cues = prepare(notes, latencies)
    stimuli = observations(cues, args.move_ms)
    trace, preroll = stimulate(brain, stimuli)
    events, results = decode(cues, stimuli, trace, preroll, mapping)
    report = {
        "chart": str(args.chart),
        "chart_sha256": sha256(chart_bytes).hexdigest(),
        "audio_offset_ms": parse_audio_offset(chart_text),
        "event_clock": "chart_ms",
        "chart_note_count": chart_note_count,
        "joined_arcs": args.join_arcs,
        "flywire_revision": SOURCE_REVISION,
        "neurons": brain.n_neurons,
        "weighted_edges": brain.n_edges,
        "channels": [
            {"contact_id": i + 1, "input": str(source), "output": str(target), "latency_ms": latency}
            for i, ((source, target), latency) in enumerate(zip(CHANNELS, latencies))
        ],
        "real": results,
    }
    if args.controls:
        del brain
        for mode in ("silenced", "shuffled"):
            brain = load_brain(args.data_dir, mode=mode)
            trace, preroll = stimulate(brain, stimuli)
            _, report[mode] = decode(cues, stimuli, trace, preroll, mapping)
            del brain
    report["wall_seconds"] = round(perf_counter() - started, 3)
    output = {
        "version": 1,
        "screen_map": asdict(mapping),
        "report": report,
        "events": [asdict(event) for event in events],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Trace saved to {args.output.resolve()}")


def play_android(args):
    from .android_touch import play

    payload = json.loads(args.trace.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError("Expected a version 1 trace from the plan command.")
    if not payload.get("events"):
        raise ValueError("The trace has no touches.")
    if not args.serial and not args.dry_run:
        raise ValueError("Live playback needs --serial from adb devices -l.")
    if not isfinite(args.delay_ms):
        raise ValueError("--delay-ms must be finite.")
    events = [
        replace(event, t_ms=event.t_ms + args.delay_ms)
        for event in (TouchEvent(**item) for item in payload["events"])
    ]
    if args.start_tap is not None:
        if events[0].t_ms <= 40:
            raise ValueError("Set --delay-ms so the first gameplay touch is after the start tap.")
        x, y = args.start_tap
        events[:0] = [TouchEvent(0, 0, "down", x, y), TouchEvent(35, 0, "up", x, y)]
    result = play(events, args.serial or "", args.server, lead_ms=args.lead_ms, dry_run=args.dry_run,
                  adb=args.adb, screen_size=args.size, viewport=args.viewport)
    print(json.dumps(asdict(result), indent=2))


def main():
    parser = argparse.ArgumentParser(description="FlyWire spike-driven Arcaea touch experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download verified FlyWire model data")
    plan_parser = commands.add_parser("plan", help="simulate an AFF chart and write a multitouch trace")
    for command in (fetch_parser, plan_parser):
        command.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    fetch_parser.set_defaults(run=fetch)

    plan_parser.add_argument("chart", type=Path)
    plan_parser.add_argument("--output", "-o", type=Path, default=Path("output/touch-trace.json"))
    plan_parser.add_argument("--map", type=Path, help="JSON screen calibration")
    plan_parser.add_argument("--channels", type=int, default=8)
    plan_parser.add_argument("--move-ms", type=float, default=1000 / 60)
    plan_parser.add_argument("--controls", action="store_true", help="repeat with shuffled and silent wiring")
    plan_parser.add_argument("--join-arcs", action="store_true",
                             help="validate the fixed playfield and follow unambiguous connected arcs as one touch")
    plan_parser.set_defaults(run=plan)

    android_parser = commands.add_parser("play-android", help="send a trace to the selected Android screen")
    android_parser.add_argument("trace", type=Path)
    android_parser.add_argument("--serial", help="target serial printed by adb devices -l")
    android_parser.add_argument("--server", type=Path, default=Path("data/scrcpy-server-v3.3.4"))
    android_parser.add_argument("--adb", default="adb", help="path to adb, or adb on PATH")
    android_parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                                help="landscape Android display pixels")
    android_parser.add_argument("--viewport", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                                help="game rectangle in Android display pixels")
    android_parser.add_argument("--lead-ms", type=float, default=3000.0,
                                help="time from connection ready to trace start")
    android_parser.add_argument("--delay-ms", type=float, default=0.0,
                                help="add this delay to the chart clock")
    android_parser.add_argument("--start-tap", type=float, nargs=2, metavar=("X", "Y"),
                                help="optional song start button in normalized viewport coordinates")
    android_parser.add_argument("--dry-run", action="store_true", help="validate playback offline")
    android_parser.set_defaults(run=play_android)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
