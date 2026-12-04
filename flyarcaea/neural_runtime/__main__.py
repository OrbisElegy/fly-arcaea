"""Command line verification for :mod:`flyarcaea.neural_runtime`."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..brain import MODES
from .verify import verify, write_report


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA = _REPO_ROOT / "data" / "flywire"
_DEFAULT_CHART = _REPO_ROOT / "examples" / "demo.aff"


def _print_summary(report: dict[str, object]) -> None:
    modes = report["modes"]
    for mode, mode_report in modes.items():
        calibration = mode_report["calibration_fixture"]
        chart = mode_report["chart_fixture"]
        gate = mode_report["contact_gate"]
        print(
            f"{mode:8s} convergence: calib={calibration['exact']} chart={chart['exact']} "
            f"| contacts={gate['emitted']} (decode {gate['offline_events']}) "
            f"| {chart['realtime_factor']}x real time"
        )
    print("PASS" if report["ok"] else "FAIL")
    for failure in report["failures"]:
        print(f"  - {failure}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m flyarcaea.neural_runtime",
        description="Verify the incremental FlyWire LIF runtime against Brain.simulate",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    verify_parser = commands.add_parser(
        "verify",
        help="check all modes, fixture convergence, contact gating, and CPU speed",
    )
    verify_parser.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA)
    verify_parser.add_argument("--chart", type=Path, default=_DEFAULT_CHART)
    verify_parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="graph modes to verify (default: real shuffled silenced)",
    )
    verify_parser.add_argument("--channels", type=int, default=8)
    verify_parser.add_argument("--move-ms", type=float, default=1000 / 60)
    verify_parser.add_argument("--json", type=Path, help="write the full report here")
    verify_parser.set_defaults(run="verify")

    args = parser.parse_args(argv)
    if args.run == "verify":
        try:
            report = verify(
                args.data_dir,
                args.chart,
                modes=args.modes,
                channels=args.channels,
                move_ms=args.move_ms,
            )
        except (OSError, ValueError) as error:
            parser.exit(2, f"{error}\n")
        if args.json:
            write_report(report, args.json)
            print(f"Report saved to {args.json.resolve()}")
        _print_summary(report)
        return 0 if report["ok"] else 1
    parser.error(f"Unknown command {args.run!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
