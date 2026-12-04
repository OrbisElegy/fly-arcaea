"""Synthetic performance/recall benchmark for the causal vision path.

Usage (from the repository root):

    python -m flyarcaea.perception.bench

This measures generated RGB frames only.  It is not evidence of in-game recall;
use real screenshots/video to tune the palette and polygons before judging that.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from .audio import AudioPerceiver
from .synthetic import (
    make_click_track,
    make_dense_vision_fixture,
    synthetic_calibration,
)
from .vision import VisionPerceiver, opencv_available


@dataclass(frozen=True)
class BenchRow:
    backend: str
    width: int
    shape: tuple[int, int]
    median_ms: float
    p95_ms: float
    note_recall: float
    arc_recall: float
    target_rate: float


def _quantile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def run_vision_benchmark(
    *,
    frames: int = 120,
    width: int = 1280,
    height: int = 720,
    widths: tuple[int, ...] = (320, 384, 640),
    backends: tuple[str, ...] = ("numpy", "opencv"),
) -> list[BenchRow]:
    fixture = make_dense_vision_fixture(frames=frames, width=width, height=height)
    calibration = synthetic_calibration(fixture.frames[0])
    rows: list[BenchRow] = []
    for backend in backends:
        if backend == "opencv" and not opencv_available():
            continue
        for processing_width in widths:
            vision = VisionPerceiver(
                calibration,
                config={
                    "detector": {
                        "backend": backend,
                        "processing_max_width": processing_width,
                    }
                },
            )
            # Warm up once so allocations/imports do not pollute the first frames.
            vision.process(fixture.frames[0], fixture.pts_ns[0])
            timings: list[float] = []
            note_hits = 0
            arc_hits = 0
            target_hits = 0
            scored = 0
            shape = (0, 0)
            for index, (frame, pts) in enumerate(zip(fixture.frames, fixture.pts_ns)):
                started = time.perf_counter()
                result = vision.process(frame, pts)
                timings.append((time.perf_counter() - started) * 1000.0)
                shape = result.processing_shape
                if index < 2:
                    continue
                scored += 1
                note_hits += int(len(result.notes) >= fixture.note_count)
                arc_hits += int(len(result.arcs) >= fixture.arc_count)
                target_hits += int(len(result.targets) > 0)
            rows.append(
                BenchRow(
                    backend=backend,
                    width=processing_width,
                    shape=shape,
                    median_ms=float(np.median(timings)),
                    p95_ms=_quantile(timings, 95),
                    note_recall=note_hits / max(scored, 1),
                    arc_recall=arc_hits / max(scored, 1),
                    target_rate=target_hits / max(scored, 1),
                )
            )
    return rows


def run_audio_benchmark(
    *, seconds: float = 8.0, sample_rate: int = 48000, bpm: float = 150.0
) -> tuple[float, float, int]:
    pcm = make_click_track(
        duration=seconds, bpm=bpm, sample_rate=sample_rate, seed=5
    )
    audio = AudioPerceiver({"sample_rate": sample_rate})
    hop = int(round(audio.config["hop_samples"]))
    timings: list[float] = []
    for start in range(0, pcm.shape[0], hop):
        started = time.perf_counter()
        audio.process_block(pcm[start:start + hop])
        timings.append((time.perf_counter() - started) * 1000.0)
    return float(np.median(timings)), _quantile(timings, 95), hop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--widths", type=int, nargs="+", default=[320, 384, 640])
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--budget-ms", type=float, default=16.7)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if any requested width exceeds the median budget",
    )
    args = parser.parse_args(argv)

    rows = run_vision_benchmark(
        frames=args.frames,
        width=args.width,
        height=args.height,
        widths=tuple(args.widths),
    )
    print(f"OpenCV optional path: {'available' if opencv_available() else 'not installed'}")
    print("backend  req_width  shape      median_ms  p95_ms  note_recall  arc_recall  targets")
    exceeded = False
    for row in rows:
        exceeded |= row.median_ms > args.budget_ms
        print(
            f"{row.backend:<8} {row.width:>9}  {str(row.shape):<10} "
            f"{row.median_ms:>9.2f} {row.p95_ms:>7.2f} "
            f"{row.note_recall:>11.3f} {row.arc_recall:>10.3f} {row.target_rate:>8.3f}"
        )
    if not args.no_audio:
        median, p95, hop = run_audio_benchmark()
        print(
            f"audio hop={hop} samples: median={median:.3f} ms p95={p95:.3f} ms "
            f"budget={hop / 48000 * 1000:.2f} ms"
        )
    if exceeded:
        print(f"WARNING: a median exceeded the {args.budget_ms:.2f} ms frame budget")
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
