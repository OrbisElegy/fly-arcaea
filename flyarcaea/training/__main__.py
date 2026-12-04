"""Command-line interface for local emulator training."""

import argparse
import json
import math
from pathlib import Path

from .status import read_status

PROJECT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m flyarcaea.training")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("template-status", help="report local recognition templates without a device")
    for name in ("status", "inspect", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--serial", default="emulator-5554")
        sub.add_argument("--root", type=Path, default=PROJECT / "output/training")
        if name != "status":
            sub.add_argument("--adb", type=Path, default=PROJECT / "runtime/sdk/platform-tools/adb.exe")
        if name == "run":
            sub.add_argument("--inject", required=True, action="store_true")
            sub.add_argument("--server", type=Path, default=PROJECT / "data/scrcpy-server-v3.3.4")
            sub.add_argument("--calibration", type=Path,
                             default=PROJECT / "flyarcaea/perception/presets/grimheart_past2_1280x720.json")
            sub.add_argument("--rounds", type=int, default=1)
            sub.add_argument("--menu-timeout", type=float, default=35)
            sub.add_argument("--round-timeout", type=float, default=300)
            sub.add_argument("--timing-seed", type=Path)
            sub.add_argument("--freeze-timing", action="store_true")
            sub.add_argument("--dispatch-on-readout", action="store_true",
                             help="dispatch each gated output immediately during gameplay")
            sub.add_argument("--repeat-current", action="store_true",
                             help="repeat the chart already selected on the menu")
            variants = sub.add_mutually_exclusive_group()
            variants.add_argument("--ground-readout-dir", type=Path,
                                  help="run the experimental ground readout on each round")
            variants.add_argument("--compare-ground-readout", type=Path,
                                  help="alternate baseline and this readout, beginning with baseline")
    args = parser.parse_args(argv)
    if args.command == "template-status":
        from .templates import template_status
        print(json.dumps(template_status(), ensure_ascii=False))
        return 0
    try:
        if args.command == "run":
            if args.rounds < 1 or not all(math.isfinite(v) and v > 0 for v in
                                         (args.menu_timeout, args.round_timeout)):
                parser.error("rounds and timeouts must be positive and finite")
            if args.compare_ground_readout is not None:
                if not args.repeat_current or not args.freeze_timing or args.rounds < 2 or args.rounds % 2:
                    parser.error("paired comparison needs an even number of rounds, --repeat-current and --freeze-timing")
            model_dir = args.compare_ground_readout or args.ground_readout_dir
            if model_dir and not all((model_dir / name).is_file() for name in ("real.npz", "real.json")):
                parser.error("the ground readout directory requires real.npz and real.json")
            from .session import run_batch
            run_batch(args)
        if args.command == "inspect":
            from .device import Device
            from .results import inspect_results
            from .selection import inspect_selection
            from .templates import template_status
            from flyarcaea.realtime.scene import SceneAnchors
            device = Device(args.adb, args.serial)
            frame = device.screenshot()
            selection = inspect_selection(frame)
            result = None if selection else inspect_results(frame)
            anchors = SceneAnchors().analyze(frame)
            scene = ("selection" if selection else "results" if anchors.results else
                     "pause" if anchors.paused else "playfield" if anchors.playfield else "unknown")
            record = dict(serial=args.serial, foreground=device.foreground(), scene=scene,
                          size_px=[frame.shape[1], frame.shape[0]], selection=selection, result=result,
                          recognition_templates=template_status())
        else:
            record = read_status(args.root, args.serial)
        print(json.dumps(record, ensure_ascii=False))
        return 0
    except (RuntimeError, ValueError, OSError) as error:
        print(json.dumps({"error": str(error), "serial": args.serial}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
