"""Test causal raw-RGB readouts against held-out, manually marked arc intervals."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..brain import DT_MS, MODES, load_brain, load_root_indices
from ..neural_runtime import NeuralRuntime
from .encoder import RetinalEncoder, RetinalEncoderConfig, RetinalInput, load_retinal_inputs
from .video import iter_rgb_frames


FRAME_SIZE = (1280, 720)
WARMUP_NS = 320_000_000
READ_DELAY_MS = 12.0
GAIN_MV = 24.0
HISTORY_NS = (70_000_000, 180_000_000)


@dataclass(frozen=True, slots=True)
class Point:
    pts_ns: int
    x_px: float
    y_px: float
    flash: bool
    arc_id: str


@dataclass(frozen=True, slots=True)
class Block:
    start_ns: int
    end_ns: int
    points: tuple[Point, ...]


def _load_blocks(paths: list[Path], marker: str = "cursor", *, extra_lookback_ns: int = 0) -> list[Block]:
    intervals: list[Block] = []
    seen_pts: set[int] = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for arc in payload["arcs"]:
            arc_id = str(arc["arc_id"])
            points: list[Point] = []
            for row in arc["points"]:
                if row.get("marker") != marker:
                    continue
                if type(row["flash"]) is not bool:
                    raise ValueError(f"Point at {row['pts_ns']} must have an explicit flash label")
                point = Point(int(row["pts_ns"]), float(row["x_px"]), float(row["y_px"]), row["flash"], arc_id)
                if point.pts_ns in seen_pts:
                    raise ValueError(f"Duplicate manual timestamp {point.pts_ns}; single-head probe needs one label per frame")
                if not 0 <= point.x_px < FRAME_SIZE[0] or not 0 <= point.y_px < FRAME_SIZE[1]:
                    raise ValueError(f"Point at {point.pts_ns} is outside the frame")
                seen_pts.add(point.pts_ns)
                points.append(point)
            if points:
                start = min(int(arc["interval_start_pts_ns"]), min(p.pts_ns for p in points))
                end = max(int(arc["interval_end_pts_ns"]), max(p.pts_ns for p in points))
                intervals.append(Block(max(0, start - WARMUP_NS - extra_lookback_ns),
                                       end + round(READ_DELAY_MS * 1e6), tuple(points)))
    blocks: list[Block] = []
    for interval in sorted(intervals, key=lambda item: item.start_ns):
        if blocks and interval.start_ns <= blocks[-1].end_ns:
            previous = blocks.pop()
            blocks.append(Block(previous.start_ns, max(previous.end_ns, interval.end_ns), previous.points + interval.points))
        else:
            blocks.append(interval)
    return blocks


def _temporal_features(times: np.ndarray, rows: np.ndarray, points: tuple[Point, ...]) -> np.ndarray:
    by_timestamp = {int(pts): index for index, pts in enumerate(times)}
    output = []
    for point in points:
        if point.pts_ns not in by_timestamp:
            raise ValueError(f"Manually marked exact frame {point.pts_ns} is missing from the video")
        index = by_timestamp[point.pts_ns]
        history = [rows[np.searchsorted(times, point.pts_ns - window):index + 1].mean(axis=0)
                   for window in HISTORY_NS]
        output.append(np.concatenate((rows[index], *history)))
    return np.stack(output)


def _block_features(
    video: Path,
    block: Block,
    inputs: tuple[RetinalInput, ...],
    indices: dict[int, int],
    runtime: NeuralRuntime | None,
    config: RetinalEncoderConfig,
    aperture: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, dict[str, int]]:
    times, rows, statistics = _replay_activity(video, block, inputs, indices, runtime, config, aperture)
    return _temporal_features(times, rows, block.points), statistics


def _replay_activity(
    video: Path,
    block: Block,
    inputs: tuple[RetinalInput, ...],
    indices: dict[int, int],
    runtime: NeuralRuntime | None,
    config: RetinalEncoderConfig,
    aperture: tuple[int, int, int, int] | None,
    *,
    gain_mv: float = GAIN_MV,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    encoder = RetinalEncoder(inputs, config, crop=aperture)
    ordinals = {item.root_id: ordinal for ordinal, item in enumerate(inputs)}
    if runtime is not None:
        runtime.reset()
    pending: tuple[int, int] | None = None
    times: list[int] = []
    rows: list[np.ndarray] = []
    pulses = 0
    previous = -1

    def record_probe(pts: int, step: int) -> None:
        assert runtime is not None
        if step >= 0:
            runtime.advance_to(step * DT_MS)
        times.append(pts)
        rows.append(runtime.probe_voltage_mv())

    for image, pts in iter_rgb_frames(video, start_s=block.start_ns / 1e9, end_s=block.end_ns / 1e9):
        if pts <= previous:
            continue
        previous = pts
        if (image.shape[1], image.shape[0]) != FRAME_SIZE:
            raise ValueError("Manual positions expect the original 1280×720 recording")
        batch = encoder.encode(image, pts)
        pulses += len(batch.stimuli)
        if runtime is None:
            row = np.zeros(len(inputs), dtype=np.float32)
            for pulse in batch.stimuli:
                row[ordinals[pulse.root_id]] = pulse.strength
            times.append(pts)
            rows.append(row)
        else:
            # Sample before the next input when it arrives within the read window.
            # The row for this PTS then uses only this frame and earlier frames.
            frame_step = round(batch.time_ms / DT_MS)
            if pending is not None:
                last_pts, deadline_step = pending
                record_probe(last_pts, min(deadline_step, frame_step - 1))
            runtime.cue_neurons(batch.time_ms, ((indices[p.root_id], gain_mv * p.strength) for p in batch.stimuli))
            pending = (pts, round((batch.time_ms + READ_DELAY_MS) / DT_MS))
    if pending is not None:
        record_probe(*pending)
    if not rows:
        raise ValueError(f"No source frames available for {block.start_ns}–{block.end_ns}")
    statistics = {"decoded_frames": len(rows), "input_pulses": pulses}
    if runtime is not None:
        statistics["visual_probe_spikes"] = sum(map(len, runtime.probe_spikes.values()))
    return np.asarray(times), np.stack(rows), statistics


def _ridge_prediction(train: np.ndarray, labels: np.ndarray, test: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mean = np.average(train, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((train - mean) ** 2, axis=0, weights=weights)), 0.007)
    normalized = (train - mean) / (scale * np.sqrt(train.shape[1]))
    target_mean = np.average(labels, axis=0, weights=weights)
    weighted = normalized * np.sqrt(weights[:, None])
    dual = np.linalg.solve(weighted @ weighted.T + 0.2 * np.eye(len(weighted)),
                           (labels - target_mean) * np.sqrt(weights[:, None]))
    return target_mean + ((test - mean) / (scale * np.sqrt(train.shape[1]))) @ weighted.T @ dual


def _metrics(errors: np.ndarray) -> dict[str, float | int | None]:
    if not len(errors):
        return {"n": 0, "median_px": None, "p90_px": None, "within_48px": 0}
    return {"n": len(errors), "median_px": round(float(np.median(errors)), 2),
            "p90_px": round(float(np.quantile(errors, .9)), 2), "within_48px": int(np.sum(errors <= 48))}


def _cross_validate(blocks: list[Block], features: list[np.ndarray] | None) -> dict[str, Any]:
    screen = np.array(FRAME_SIZE)
    targets = [np.array([(p.x_px, p.y_px) for p in block.points]) / screen for block in blocks]
    rows = []
    displacements = []
    for held_out, block in enumerate(blocks):
        train_indices = [index for index in range(len(blocks)) if index != held_out]
        labels = np.concatenate([targets[index] for index in train_indices])
        weights = np.concatenate([np.full(len(targets[index]), 1.0 / len(targets[index])) for index in train_indices])
        if features is None:
            predicted = np.broadcast_to(np.average(labels, axis=0, weights=weights), targets[held_out].shape)
        else:
            training = np.concatenate([features[index] for index in train_indices])
            predicted = _ridge_prediction(training, labels, features[held_out], weights)
        errors = np.linalg.norm((predicted - targets[held_out]) * screen, axis=1)
        order = sorted(range(len(block.points)), key=lambda index: (block.points[index].arc_id, block.points[index].pts_ns))
        for first, second in zip(order, order[1:]):
            a, b = block.points[first], block.points[second]
            if a.arc_id == b.arc_id and 0 < b.pts_ns - a.pts_ns <= 250_000_000:
                actual_x = b.x_px - a.x_px
                predicted_x = float((predicted[second, 0] - predicted[first, 0]) * screen[0])
                displacements.append((actual_x, predicted_x))
        for point, position, error in zip(block.points, predicted * screen, errors):
            rows.append({"arc_id": point.arc_id, "pts_ns": point.pts_ns, "fold": held_out,
                         "flash": point.flash, "predicted_xy_px": position.round(2).tolist(),
                         "error_px": round(float(error), 3)})
    directional = [(actual, predicted) for actual, predicted in displacements if abs(actual) >= 24.0]
    return {
        "all": _metrics(np.array([row["error_px"] for row in rows])),
        "flash": _metrics(np.array([row["error_px"] for row in rows if row["flash"]])),
        "clear": _metrics(np.array([row["error_px"] for row in rows if not row["flash"]])),
        "motion": {
            "n_pairs": len(displacements),
            "median_x_displacement_error_px": (round(float(np.median([abs(a - p) for a, p in displacements])), 2)
                                                if displacements else None),
            "directional_pairs_24px": len(directional),
            "correct_horizontal_direction": int(sum(a * p > 0.0 for a, p in directional)),
        },
        "predictions": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    parser.add_argument("--aperture", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"))
    parser.add_argument("--receptive-radius", type=float, default=0.0)
    parser.add_argument("--center-surround-weight", type=float, default=0.0)
    parser.add_argument("--marker", choices=("cursor", "front_cap"), default="cursor")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks = _load_blocks(args.labels, args.marker)
    if len(blocks) < 2:
        parser.error("At least two non-overlapping manually marked replay blocks are required")
    inputs = load_retinal_inputs(args.mapping)
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    probe_ids = tuple(int(row["root_id"]) for row in mapping["probes"])
    indices = load_root_indices(args.data_dir)
    read_indices = [indices[root] for root in probe_ids]
    if not read_indices or len(set(read_indices)) != len(read_indices) or set(probe_ids) & {item.root_id for item in inputs}:
        parser.error("Stimulated and probed root IDs must be distinct and disjoint")
    config = RetinalEncoderConfig(
        receptive_radius=args.receptive_radius, center_surround_weight=args.center_surround_weight
    )
    aperture = tuple(args.aperture) if args.aperture else None
    results = {"position_prior": _cross_validate(blocks, None)}
    for mode in ("encoder_only", *MODES):
        runtime = None if mode == "encoder_only" else NeuralRuntime(load_brain(args.data_dir, mode=mode), probe_indices=read_indices)
        observations = [_block_features(args.video, block, inputs, indices, runtime, config, aperture) for block in blocks]
        scores = _cross_validate(blocks, [observation[0] for observation in observations])
        scores["response_by_fold"] = [observation[1] for observation in observations]
        results[mode] = scores
        print(f"{mode}: {scores['all']} flash={scores['flash']}", flush=True)
    report = {
        "source": str(args.video), "labels": [str(path) for path in args.labels],
        "target_marker": args.marker,
        "aperture": aperture, "receptive_radius": config.receptive_radius,
        "center_surround_weight": config.center_surround_weight,
        "read_delay_ms": READ_DELAY_MS, "history_ms": [ns / 1e6 for ns in HISTORY_NS],
        "folds": [{"start_ns": block.start_ns, "end_ns": block.end_ns,
                   "arcs": sorted({p.arc_id for p in block.points}), "labels": len(block.points)} for block in blocks],
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
