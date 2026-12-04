"""Measurable analysis of the real 1280x720 gameplay clip.

Run with PyAV/OpenCV supplied through uv (no project dependency changes):

    uv run --extra realtime python -m flyarcaea.perception.real_fixture

The report covers three actual gameplay windows: outer holds, sky arcs, and
ground taps/doubles.  It reads only the video and the calibrated review labels;
it never reads a chart or AFF data.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import Calibration, load_calibration
from .models import ArcTrack, NoteTrack, Target, VisionFrame
from .vision import VisionPerceiver, opencv_available


DEFAULT_VIDEO = Path("output/emulator/first-live-reference.mkv")
DEFAULT_PRESET = Path(__file__).parent / "presets" / "grimheart_past2_1280x720.json"
DEFAULT_LABELS = Path("output/emulator/review/judgement-labels.json")
DEFAULT_OUT = Path("output/real_analysis/grimheart_real_report.json")
WINDOWS = (
    ("holds_42_53", 42.0, 53.5),
    ("arcs_53_64", 53.5, 64.0),
    ("taps_64_74", 64.5, 74.5),
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _new_track(track: NoteTrack | ArcTrack, kind: str) -> dict[str, Any]:
    return {
        "track_id": track.track_id,
        "kind": kind,
        "colors": set([track.color]),
        "lane": getattr(track, "lane", None),
        "first_s": None,
        "last_s": None,
        "frames": 0,
        "target_frames": 0,
        "first_target_s": None,
        "last_target_s": None,
        "eta_min": None,
        "eta_max": None,
        "last_target_xy": None,
        "last_bbox": None,
        "hold_active": False,
        "hold_start_s": getattr(track, "hold_start_s", None),
        "hold_duration_s": None,
        "path_points": len(getattr(track, "touch_path", ())),
    }


def _update_track(
    record: dict[str, Any],
    track: NoteTrack | ArcTrack,
    kind: str,
    ts: float,
    origin_s: float,
) -> None:
    if record["first_s"] is None:
        record["first_s"] = ts
    record["last_s"] = ts
    record["frames"] += 1
    record["colors"].add(track.color)
    if kind == "hold":
        record["kind"] = "hold"
    lane = getattr(track, "lane", None)
    if lane is not None:
        record["lane"] = lane
    record["last_bbox"] = track.bbox
    hold_active = bool(getattr(track, "hold_active", False))
    if hold_active:
        record["hold_active"] = True
        record["kind"] = "hold"
        hold_start = getattr(track, "hold_start_s", None)
        record["hold_start_s"] = (
            None if hold_start is None else origin_s + float(hold_start)
        )
    if kind == "arc":
        record["path_points"] = max(
            record["path_points"], len(getattr(track, "touch_path", ()))
        )


def _update_target(
    record: dict[str, Any], target: Target, ts: float, origin_s: float
) -> None:
    record["target_frames"] += 1
    if record["first_target_s"] is None:
        record["first_target_s"] = ts
    record["last_target_s"] = ts
    eta = target.eta_s
    if eta is not None:
        record["eta_min"] = eta if record["eta_min"] is None else min(record["eta_min"], eta)
        record["eta_max"] = eta if record["eta_max"] is None else max(record["eta_max"], eta)
    record["last_target_xy"] = target.target_xy
    if target.hold_active:
        record["hold_active"] = True
        record["kind"] = "hold"
        record["hold_start_s"] = (
            None
            if target.hold_start_s is None
            else origin_s + float(target.hold_start_s)
        )


def _line_stats(frames: list[VisionFrame]) -> dict[str, Any]:
    if not frames:
        return {}
    confidences = np.asarray([frame.line_confidence for frame in frames], dtype=np.float64)
    tilts: list[float] = []
    for frame in frames:
        line = frame.judgement_line
        if line is None:
            continue
        tilts.append(abs(line[1][1] - line[0][1]) * 720.0)
    return {
        "confidence_median": float(np.median(confidences)),
        "confidence_min": float(confidences.min()),
        "tilt_px_median": float(np.median(tilts)) if tilts else None,
        "tilt_px_p95": float(np.percentile(tilts, 95)) if tilts else None,
        "tilt_px_max": float(np.max(tilts)) if tilts else None,
    }


def _label_checks(
    labels: dict[str, Any],
    start: float,
    end: float,
    timeline: list[tuple[float, tuple[Target, ...]]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for sample in labels.get("samples", []):
        ts = float(sample.get("pts_s", -1))
        if not (start <= ts <= end):
            continue
        for judgement in sample.get("judgements", []):
            position = judgement.get("position")
            expected_lane = (
                int(judgement["lane"]) - 1 if judgement.get("lane") is not None else None
            )
            match = None
            for frame_ts, targets in timeline:
                if abs(frame_ts - ts) > 0.25:
                    continue
                for target in targets:
                    if position == "arc" and target.kind == "arc":
                        match = (frame_ts, target)
                        break
                    if (
                        position == "floor"
                        and target.kind in ("note", "hold")
                        and (expected_lane is None or target.lane == expected_lane)
                    ):
                        match = (frame_ts, target)
                        break
                if match:
                    break
            checks.append({
                "pts_s": ts,
                "position": position,
                "expected_lane": expected_lane,
                "grade": judgement.get("grade"),
                "matched": match is not None,
                "matched_s": None if match is None else match[0],
                "track_id": None if match is None else match[1].track_id,
                "kind": None if match is None else match[1].kind,
                "lane": None if match is None else match[1].lane,
                "eta_s": None if match is None else match[1].eta_s,
                "target_xy": None if match is None else match[1].target_xy,
            })
    return checks


ANNOTATE_TIMES = {
    "holds_42_53": (46.5, 50.0),
    "arcs_53_64": (53.8, 55.6, 58.5),
    "taps_64_74": (65.0, 67.0, 72.8),
}


def _annotate(
    rgb: np.ndarray,
    result: VisionFrame,
    path: Path,
    timestamp: float,
) -> None:
    import cv2

    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    line = result.judgement_line
    if line is not None:
        cv2.line(
            image,
            (int(line[0][0] * width), int(line[0][1] * height)),
            (int(line[1][0] * width), int(line[1][1] * height)),
            (0, 255, 0),
            1,
        )
    for note in result.notes:
        x0, y0, x1, y1 = note.bbox
        cv2.rectangle(
            image,
            (int(x0 * width), int(y0 * height)),
            (int(x1 * width), int(y1 * height)),
            (0, 0, 255),
            1,
        )
        cv2.putText(
            image,
            f"{note.track_id}:{note.kind}:L{note.lane}:{note.color}",
            (int(x0 * width), max(12, int(y0 * height) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    for arc in result.arcs:
        if arc.touch_path:
            points = np.asarray(
                [[int(x * width), int(y * height)] for x, y in arc.touch_path],
                dtype=np.int32,
            )
            cv2.polylines(image, [points], False, (255, 0, 255), 2)
        x0, y0, x1, y1 = arc.bbox
        cv2.putText(
            image,
            f"{arc.track_id}:arc:{arc.color}",
            (int(x0 * width), max(12, int(y0 * height) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )
    for target in result.targets:
        x, y = target.target_xy
        cv2.circle(
            image,
            (int(x * width), int(y * height)),
            6,
            (0, 255, 255),
            2,
        )
    cv2.putText(
        image,
        f"t={timestamp:.2f}s line_conf={result.line_confidence:.2f}",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def analyze_window(
    cap: Any,
    calibration: Calibration,
    backend: str,
    name: str,
    start: float,
    end: float,
    labels: dict[str, Any] | None,
    annotate_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stream = cap.streams.video[0]
    cap.seek(int(start * 1000), stream=stream)
    vision = VisionPerceiver(
        calibration,
        config={"detector": {"backend": backend}},
    )
    tracks: dict[int, dict[str, Any]] = {}
    frames: list[VisionFrame] = []
    timeline: list[tuple[float, tuple[Target, ...]]] = []
    timings: list[float] = []
    samples: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    last_sample = -1e9
    frame_count = 0
    annotated: set[float] = set()
    origin_s: float | None = None
    for decoded in cap.decode(stream):
        ts = float(decoded.pts * decoded.time_base)
        if ts < start - 1e-6:
            continue
        if ts > end:
            break
        rgb = decoded.to_ndarray(format="rgb24")
        pts_ns = int(round(ts * 1e9))
        started = time.perf_counter()
        result = vision.process(rgb, pts_ns)
        timings.append((time.perf_counter() - started) * 1000.0)
        frame_count += 1
        if origin_s is None:
            origin_s = ts - result.time_s
        absolute_s = float(origin_s) + result.time_s
        frames.append(result)
        timeline.append((ts, result.targets))

        for note in result.notes:
            kind = "hold" if note.hold_active else "note"
            record = tracks.setdefault(note.track_id, _new_track(note, kind))
            _update_track(record, note, kind, absolute_s, float(origin_s))
        for arc in result.arcs:
            record = tracks.setdefault(arc.track_id, _new_track(arc, "arc"))
            _update_track(record, arc, "arc", absolute_s, float(origin_s))
        for target in result.targets:
            record = tracks.get(target.track_id)
            if record is None:
                record = {
                    "track_id": target.track_id,
                    "kind": target.kind,
                    "colors": set([target.color]),
                    "lane": target.lane,
                    "first_s": ts,
                    "last_s": ts,
                    "frames": 0,
                    "target_frames": 0,
                    "first_target_s": None,
                    "last_target_s": None,
                    "eta_min": None,
                    "eta_max": None,
                    "last_target_xy": None,
                    "last_bbox": None,
                    "hold_active": False,
                    "hold_start_s": target.hold_start_s,
                    "hold_duration_s": None,
                    "path_points": 0,
                }
                tracks[target.track_id] = record
            _update_target(record, target, absolute_s, float(origin_s))
            csv_rows.append({
                "window": name,
                "t_s": ts,
                "kind": target.kind,
                "track_id": target.track_id,
                "lane": target.lane,
                "color": target.color,
                "eta_s": target.eta_s,
                "target_x": target.target_xy[0],
                "target_y": target.target_xy[1],
                "confidence": target.confidence,
                "hold_active": target.hold_active,
                "hold_duration_s": target.hold_duration_s,
                "line_confidence": result.line_confidence,
            })
        if annotate_dir is not None and name in ANNOTATE_TIMES:
            for target_ts in ANNOTATE_TIMES[name]:
                if target_ts not in annotated and abs(ts - target_ts) <= 0.03:
                    annotated.add(target_ts)
                    _annotate(
                        rgb,
                        result,
                        annotate_dir / f"{name}_{target_ts:.2f}s.png",
                        ts,
                    )
        if ts - last_sample >= 0.5:
            last_sample = ts
            samples.append({
                "t_s": ts,
                "line_confidence": result.line_confidence,
                "judgement_line": result.judgement_line,
                "targets": [
                    {
                        "track_id": target.track_id,
                        "kind": target.kind,
                        "lane": target.lane,
                        "color": target.color,
                        "eta_s": target.eta_s,
                        "xy": target.target_xy,
                        "confidence": target.confidence,
                        "hold_active": target.hold_active,
                        "hold_duration_s": target.hold_duration_s,
                    }
                    for target in result.targets
                ],
                "track_ids": [track.track_id for track in result.notes + result.arcs],
            })

    track_items: list[dict[str, Any]] = []
    for record in tracks.values():
        record["colors"] = sorted(record["colors"])
        record["duration_s"] = (
            None
            if record["first_s"] is None or record["last_s"] is None
            else record["last_s"] - record["first_s"]
        )
        if record["hold_active"] and record["hold_start_s"] is not None:
            record["hold_duration_s"] = max(
                0.0, record["last_s"] - record["hold_start_s"]
            )
        else:
            record["hold_duration_s"] = None
        track_items.append(record)
    track_items.sort(key=lambda item: (item["kind"], item["track_id"]))

    counts: dict[str, int] = defaultdict(int)
    target_frames: dict[str, int] = defaultdict(int)
    confidence_by_kind: dict[str, list[float]] = defaultdict(list)
    floor_target_frames = 0
    arc_target_frames = 0
    hold_target_frames = 0
    for result in frames:
        floor_hit = False
        arc_hit = False
        hold_hit = False
        for target in result.targets:
            counts[target.kind] += 1
            target_frames[target.kind] += 1
            confidence_by_kind[target.kind].append(target.confidence)
            if target.kind in ("note", "hold"):
                floor_hit = True
            if target.kind == "hold":
                hold_hit = True
            if target.kind == "arc":
                arc_hit = True
        floor_target_frames += int(floor_hit)
        arc_target_frames += int(arc_hit)
        hold_target_frames += int(hold_hit)

    unique_counts = {
        kind: sum(1 for item in track_items if item["kind"] == kind)
        for kind in ("note", "hold", "arc")
    }
    checks = _label_checks(labels or {}, start, end, timeline) if labels else []
    report = {
        "name": name,
        "start_s": start,
        "end_s": end,
        "frames": frame_count,
        "backend": vision.backend,
        "detector_width": calibration.detector["processing_max_width"],
        "timing_ms": {
            "median": float(np.median(timings)) if timings else None,
            "p95": float(np.percentile(timings, 95)) if timings else None,
            "max": float(np.max(timings)) if timings else None,
        },
        "line": _line_stats(frames),
        "targets": {
            "by_kind": dict(counts),
            "per_kind_frames": dict(target_frames),
            "any_target_frame_fraction": (
                sum(1 for result in frames if result.targets) / max(frame_count, 1)
            ),
            "floor_target_frame_fraction": floor_target_frames / max(frame_count, 1),
            "hold_target_frame_fraction": hold_target_frames / max(frame_count, 1),
            "arc_target_frame_fraction": arc_target_frames / max(frame_count, 1),
            "median_confidence_by_kind": {
                kind: float(np.median(values))
                for kind, values in confidence_by_kind.items()
            },
        },
        "unique_tracks": unique_counts,
        "tracks": track_items,
        "label_checks": checks,
        "samples": samples,
    }
    return report, csv_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="write annotated evidence frames for key hold/arc/tap moments",
    )
    parser.add_argument("--backend", choices=("auto", "numpy", "opencv"), default="auto")
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="override detector processing width for this evaluation",
    )
    parser.add_argument(
        "--window",
        choices=[item[0] for item in WINDOWS],
        action="append",
        default=None,
        help="analyze only the named window(s); default is all three",
    )
    args = parser.parse_args(argv)
    try:
        import av
    except ImportError as exc:  # pragma: no cover - command-line tool
        raise SystemExit(
            "PyAV is required: use uv run --with av ... python -m "
            "flyarcaea.perception.real_fixture"
        ) from exc
    calibration = load_calibration(args.preset)
    if args.width is not None:
        if args.width < 64:
            raise SystemExit("--width must be >= 64")
        calibration.detector["processing_max_width"] = int(args.width)
    if args.backend == "opencv" and not opencv_available():
        raise SystemExit("OpenCV backend requested but cv2 is not importable")
    labels = None
    if args.labels.exists():
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
    selected = [
        window for window in WINDOWS if args.window is None or window[0] in args.window
    ]
    cap = av.open(str(args.video))
    reports: list[dict[str, Any]] = []
    all_csv: list[dict[str, Any]] = []
    try:
        for name, start, end in selected:
            report, rows = analyze_window(
                cap,
                calibration,
                args.backend,
                name,
                start,
                end,
                labels,
                args.output.parent / "annotated" if args.annotate else None,
            )
            reports.append(report)
            all_csv.extend(rows)
            print(
                f"{name}: frames={report['frames']} "
                f"median={report['timing_ms']['median']:.2f}ms "
                f"p95={report['timing_ms']['p95']:.2f}ms "
                f"tracks={report['unique_tracks']} "
                f"coverage(floor/arc)="
                f"{report['targets']['floor_target_frame_fraction']:.2f}/"
                f"{report['targets']['arc_target_frame_fraction']:.2f}"
            )
            matched = sum(1 for check in report["label_checks"] if check["matched"])
            if report["label_checks"]:
                print(
                    f"  label hits {matched}/{len(report['label_checks'])} "
                    f"line_conf={report['line']['confidence_median']:.2f} "
                    f"tilt_p95={report['line']['tilt_px_p95']:.1f}px"
                )
    finally:
        cap.close()

    output = {
        "source_video": str(args.video),
        "preset": str(args.preset),
        "labels": str(args.labels) if labels is not None else None,
        "windows": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_jsonable(output), indent=2), encoding="utf-8"
    )
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "window", "t_s", "kind", "track_id", "lane", "color", "eta_s",
            "target_x", "target_y", "confidence", "hold_active",
            "hold_duration_s", "line_confidence",
        ]
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_csv)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
