"""Command line entry point for the standalone judgement observer.

Examples
--------
Scan the gameplay-only part of the collected reference::

    python -m flyarcaea.judgement detect \
        --video output/emulator/first-live-reference.mkv \
        --start 37 --end 80

Run the deterministic self-check without any video/device::

    python -m flyarcaea.judgement selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import DetectorConfig
from .detector import JudgementDetector
from .offline import detect_video, summarize_events
from .tracker import JudgementTracker
from .types import FrameDetection, Grade, LabelCandidate, Position


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flyarcaea.judgement")
    sub = parser.add_subparsers(dest="command", required=True)

    detect = sub.add_parser("detect", help="scan a recorded video for visible judgements")
    detect.add_argument("--video", required=True)
    detect.add_argument("--start", type=float, default=0.0, help="skip before this media time (s)")
    detect.add_argument("--end", type=float, default=None, help="stop after this media time (s)")
    detect.add_argument("--config", default=None, help="detector calibration JSON")
    detect.add_argument("--json", default=None, help="write full result JSON here")
    detect.add_argument("--quiet", action="store_true")

    sub.add_parser("selftest", help="run a deterministic no-video smoke test")
    return parser


def _synthetic_selftest() -> int:
    detector = JudgementDetector()
    tracker = JudgementTracker()
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    detection = detector.detect(blank, 0)
    if detection.labels or detection.timing is not None:
        print("selftest failed: blank frame produced a judgement", file=sys.stderr)
        return 1
    tracker.update(detection)
    if tracker.events:
        print("selftest failed: blank frame produced an event", file=sys.stderr)
        return 1
    frame = FrameDetection(
        pts_ns=1_000_000_000,
        labels=(
            LabelCandidate(
                grade=Grade.PURE,
                confidence=0.9,
                bbox=(460, 505, 70, 22),
                position=Position.FLOOR,
                lane=2,
            ),
        ),
    )
    events = tracker.update(frame)
    events += tracker.update(
        FrameDetection(
            pts_ns=1_016_000_000,
            labels=(
                LabelCandidate(
                    grade=Grade.PURE,
                    confidence=0.9,
                    bbox=(460, 505, 70, 22),
                    position=Position.FLOOR,
                    lane=2,
                ),
            ),
        )
    )
    if len(events) != 1 or events[0].grade is not Grade.PURE:
        print("selftest failed: synthetic PURE was not grouped", file=sys.stderr)
        return 1
    if not tracker.finish():
        print("selftest failed: finish() lost the event", file=sys.stderr)
        return 1
    print("selftest ok: detector abstains on blank, tracker groups one PURE")
    return 0


def _run_detect(args: argparse.Namespace) -> int:
    config = DetectorConfig.from_json(args.config) if args.config else DetectorConfig()
    result = detect_video(args.video, detector_config=config, start_s=args.start, end_s=args.end)
    payload = result.to_dict()
    payload["summary"] = summarize_events(result.events)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.json:
        path = Path(args.json)
        path.write_text(text + "\n", encoding="utf-8")
        if not args.quiet:
            print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    else:
        print(text)
    return 0 if not result.errors else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "selftest":
        return _synthetic_selftest()
    if args.command == "detect":
        return _run_detect(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
