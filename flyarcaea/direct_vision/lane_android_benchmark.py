"""Run a frozen four-lane readout through the offline Android calibration app."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .lane_benchmark import Geometry, Predictor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", type=Path, default=Path("runtime/sdk/platform-tools/adb.exe"))
    parser.add_argument("--serial", default="emulator-5554")
    parser.add_argument("--server", type=Path, default=Path("data/scrcpy-server-v3.3.4"))
    parser.add_argument("--mapping", type=Path, default=Path("output/direct-vision/visual-map-dense.json"))
    parser.add_argument("--data", type=Path, default=Path("data/flywire"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="real",
                        choices=["real", "encoder_only", "shuffled", "silenced", "geometry", "transport"])
    parser.add_argument("--profile", default="mixed", choices=["mixed", "blank", "singles", "chords"])
    parser.add_argument("--seed", type=int, default=3167)
    parser.add_argument("--groups", type=int, default=11)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--dispatch-on-readout", action="store_true",
                        help="send each accepted pixel-policy DOWN immediately; measure output latency")
    parser.add_argument("--interval-ms", type=int, default=650)
    args = parser.parse_args(argv)
    if args.mode == "transport" and args.dispatch_on_readout:
        parser.error("--dispatch-on-readout requires a pixel policy")

    from .android_lane import run_calibration
    if args.mode == "transport":
        predict = None
    elif args.mode == "geometry":
        geometry = Geometry()
        policy = Predictor(None, None, 1.0)

        def predict(rgb, pts_ns):
            return policy.decide(*geometry.observe(rgb, pts_ns), pts_ns)

    else:
        from .lane_readout import LaneFeatures, LaneReadout
        model = LaneReadout.load(args.models / f"{args.mode}.npz")
        config = json.loads((args.models / f"{args.mode}.json").read_text(encoding="utf-8"))
        features = LaneFeatures(args.mapping, args.data, mode=args.mode)
        policy = Predictor(features, model, config["threshold"],
                           min_lead_ms=config.get("min_lead_ms", 15),
                           decision_lead_ms=config.get("decision_lead_ms", 100))
        predict = policy.observe

    report = run_calibration(adb=args.adb, serial=args.serial, server=args.server, out=args.out,
                             profile=args.profile, seed=args.seed, groups=args.groups,
                             mirror=args.mirror, interval_ms=args.interval_ms,
                             predict=predict, smoke=args.mode == "transport",
                             dispatch_on_readout=args.dispatch_on_readout)
    keys = ("transport_valid", "notes", "hits", "misses", "extra_pairs", "chords",
            "chords_hit", "blank_no_touches", "archive")
    print(json.dumps({key: report.get(key) for key in keys}, ensure_ascii=False))
    return 0 if report["transport_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
