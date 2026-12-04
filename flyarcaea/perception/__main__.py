"""Command line entry points for calibration, demo, and synthetic benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .audio import AudioPerceiver
from .bench import main as bench_main
from .calibration import calibrate, save_calibration
from .fusion import FusionController
from .synthetic import (
    make_click_track,
    make_vision_fixture,
    synthetic_calibration,
)
from .vision import VisionPerceiver, opencv_available


def _calibrate(args: argparse.Namespace) -> int:
    image = np.load(args.image_npy, allow_pickle=False)
    config = None
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    calibration = calibrate(image, config=config)
    save_calibration(calibration, args.out)
    print(
        f"wrote {args.out} zones={calibration.zone_names} "
        f"inferred={calibration.inferred_zones}"
    )
    return 0


def _demo(args: argparse.Namespace) -> int:
    fixture = make_vision_fixture(
        frames=args.frames, width=args.width, height=args.height, end_y=0.82
    )
    calibration = synthetic_calibration(fixture.frames[0])
    vision = VisionPerceiver(
        calibration,
        config={"detector": {"backend": args.backend}},
    )
    audio = AudioPerceiver({"sample_rate": 48000})
    controller = FusionController(vision, audio)
    pcm = make_click_track(
        duration=args.frames / fixture.fps + 1.0,
        bpm=120.0,
        sample_rate=48000,
    )
    samples_per_frame = int(round(48000 / fixture.fps))
    cursor = 0
    last_action = None
    for frame, pts in zip(fixture.frames, fixture.pts_ns):
        block = pcm[cursor:cursor + samples_per_frame]
        cursor += samples_per_frame
        last_action = controller.step(frame, pts, block, audio_pts_ns=pts)
    print(f"backend={vision.backend} opencv_available={opencv_available()}")
    assert last_action is not None
    print(
        f"vision targets={last_action.vision_targets} "
        f"audio_confident={last_action.audio_confident}"
    )
    print(
        f"action gated={last_action.gated} reason={last_action.reason} "
        f"id={last_action.track_id} eta={last_action.eta_s} "
        f"timing={last_action.timing_source}"
    )
    if args.json:
        print(calibration.to_json())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m flyarcaea.perception")
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser("demo", help="run a synthetic end-to-end demo")
    demo.add_argument("--frames", type=int, default=120)
    demo.add_argument("--width", type=int, default=1280)
    demo.add_argument("--height", type=int, default=720)
    demo.add_argument("--backend", choices=("auto", "numpy", "opencv"), default="auto")
    demo.add_argument("--json", action="store_true", help="also print calibration JSON")
    demo.set_defaults(func=_demo)

    calibration = subparsers.add_parser(
        "calibrate", help="build calibration JSON from an RGB .npy screenshot"
    )
    calibration.add_argument("image_npy")
    calibration.add_argument("--out", required=True)
    calibration.add_argument("--config", help="optional JSON overrides")
    calibration.set_defaults(func=_calibrate)

    benchmark = subparsers.add_parser("bench", help="run synthetic speed/recall benchmark")
    benchmark.set_defaults(func=lambda args: bench_main(args.bench_args))

    args, unknown = parser.parse_known_args(argv)
    if args.command == "bench":
        args.bench_args = unknown
        return args.func(args)
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
