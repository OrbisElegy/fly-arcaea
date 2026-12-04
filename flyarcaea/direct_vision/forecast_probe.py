"""Predict future touches from prerecorded frames available before the target."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ..brain import MODES, load_brain, load_root_indices
from ..neural_runtime import NeuralRuntime
from .encoder import RetinalEncoderConfig, load_retinal_inputs
from .track_probe import GAIN_MV, READ_DELAY_MS, Block, _cross_validate, _load_blocks, _metrics, _replay_activity, _temporal_features


NS_PER_MS = 1_000_000
READ_DELAY_NS = round(READ_DELAY_MS * NS_PER_MS)


def _forecast_features(
    block: Block, times: np.ndarray, rows: np.ndarray, lead_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    cutoffs = np.asarray([point.pts_ns - lead_ms * NS_PER_MS - READ_DELAY_NS for point in block.points])
    source_indices = np.searchsorted(times, cutoffs, side="right") - 1
    if np.any(source_indices < 0):
        raise ValueError("Each forecast needs at least one source frame before its cutoff")
    sources = times[source_indices]
    source_points = tuple(replace(point, pts_ns=int(pts)) for point, pts in zip(block.points, sources))
    return _temporal_features(times, rows, source_points), sources


def _forecast_metrics(
    blocks: list[Block], sources: list[np.ndarray], scores: dict[str, Any]
) -> None:
    persistence_errors = []
    model_errors = []
    correct_direction = 0
    moving = 0
    for (point, source), prediction in zip(
        ((point, int(source)) for block, fold_sources in zip(blocks, sources)
         for point, source in zip(block.points, fold_sources)),
        scores["predictions"],
    ):
        prediction["last_input_pts_ns"] = source
        prediction["available_lead_ms"] = (point.pts_ns - source - READ_DELAY_NS) / NS_PER_MS
        previous = max(
            (item for item in blocks[prediction["fold"]].points
             if item.arc_id == point.arc_id and 0 <= source - item.pts_ns <= 250 * NS_PER_MS),
            key=lambda item: item.pts_ns, default=None,
        )
        if previous is None:
            continue
        dx = point.x_px - previous.x_px
        persistence_error = float(np.hypot(dx, point.y_px - previous.y_px))
        prediction["persistence_label_pts_ns"] = previous.pts_ns
        prediction["persistence_error_px"] = round(persistence_error, 3)
        persistence_errors.append(persistence_error)
        model_errors.append(prediction["error_px"])
        if abs(dx) >= 24.0:
            moving += 1
            correct_direction += int(dx * (prediction["predicted_xy_px"][0] - previous.x_px) > 0)
    scores["matched_persistence"] = {
        "baseline": _metrics(np.asarray(persistence_errors)),
        "model": _metrics(np.asarray(model_errors)),
        "horizontal_motion_at_least_24px": moving,
        "predicted_correct_horizontal_direction": correct_direction,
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
    parser.add_argument("--gain-mv", type=float, default=GAIN_MV)
    parser.add_argument("--lead-ms", type=int, action="append")
    parser.add_argument("--mode", choices=("encoder_only", *MODES), action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    leads = sorted(set(args.lead_ms or (120, 240)))
    if min(leads) <= 0:
        parser.error("Each forecast lead must be positive")
    if not isfinite(args.gain_mv) or args.gain_mv <= 0:
        parser.error("Neural stimulation gain must be finite and positive")
    blocks = _load_blocks(args.labels, extra_lookback_ns=max(leads) * NS_PER_MS + READ_DELAY_NS)
    if len(blocks) < 2:
        parser.error("Need at least two separate blocks after accounting for forecast history")
    replay_blocks = [replace(block, end_ns=max(p.pts_ns for p in block.points) - min(leads) * NS_PER_MS - READ_DELAY_NS)
                     for block in blocks]
    aperture = tuple(args.aperture) if args.aperture else None
    config = RetinalEncoderConfig(receptive_radius=args.receptive_radius, center_surround_weight=args.center_surround_weight)
    inputs = load_retinal_inputs(args.mapping)
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    probes = tuple(int(row["root_id"]) for row in mapping["probes"])
    indices = load_root_indices(args.data_dir)
    stimulated = {p.root_id for p in inputs}
    if (not probes or len(set(probes)) != len(probes) or set(probes) & stimulated
            or (stimulated | set(probes)) - indices.keys()):
        parser.error("Stimulated and probed IDs must exist in FlyWire and be unique and disjoint")

    results: dict[str, dict] = {str(lead): {} for lead in leads}
    for mode in dict.fromkeys(args.mode or ("encoder_only", *MODES)):
        runtime = None if mode == "encoder_only" else NeuralRuntime(
            load_brain(args.data_dir, mode=mode), probe_indices=[indices[root] for root in probes]
        )
        activity = [_replay_activity(args.video, block, inputs, indices, runtime, config, aperture, gain_mv=args.gain_mv)
                    for block in replay_blocks]
        for lead in leads:
            samples = [_forecast_features(block, times, rows, lead)
                       for block, (times, rows, _) in zip(blocks, activity)]
            features, sources = map(list, zip(*samples))
            horizon = results[str(lead)]
            if "position_prior" not in horizon:
                prior = _cross_validate(blocks, None)
                _forecast_metrics(blocks, sources, prior)
                horizon["position_prior"] = prior
            scores = _cross_validate(blocks, features)
            _forecast_metrics(blocks, sources, scores)
            scores["response_by_fold"] = [stats for _, _, stats in activity]
            horizon[mode] = scores
            print(f"{lead} ms {mode}: {scores['all']} persistence={scores['matched_persistence']}", flush=True)

    report = {
        "source": str(args.video), "labels": list(map(str, args.labels)), "mapping": str(args.mapping),
        "aperture": aperture, "receptive_radius": config.receptive_radius,
        "center_surround_weight": config.center_surround_weight, "gain_mv": args.gain_mv, "read_delay_ms": READ_DELAY_MS,
        "method": ("Latest source PTS plus read budget at or before target PTS minus forecast lead. "
                   "Whole overlapping observation blocks held out. Manual cursor coordinates are targets only. "
                   "Persistence checks use the most recent manual same-arc point available in the preceding 250 ms."),
        "folds": [{"start_ns": block.start_ns, "last_allowed_input_ns": block.end_ns,
                   "arcs": sorted({p.arc_id for p in block.points}), "labels": len(block.points)}
                  for block in replay_blocks],
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
