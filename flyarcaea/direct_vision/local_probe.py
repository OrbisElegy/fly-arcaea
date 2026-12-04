"""Fit a shared local heatmap readout on whole held-out video blocks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..brain import DT_MS, MODES, load_brain, load_root_indices
from ..neural_runtime import NeuralRuntime
from .encoder import RetinalEncoderConfig, load_retinal_inputs
from .track_probe import FRAME_SIZE, READ_DELAY_MS, Block, _block_features, _cross_validate, _load_blocks, _metrics
from .video import iter_rgb_frames


_NEIGHBOURS = ((0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
_TARGET_SIGMA_SITES = 0.75
_RIDGE = 0.20


@dataclass(frozen=True)
class Columns:
    ids: tuple[int, ...]
    xy_px: np.ndarray
    steps_px: np.ndarray
    neighbourhood: np.ndarray


def _columns(
    records: list[dict[str, Any]], aperture: tuple[int, int, int, int] | None
) -> Columns:
    items = sorted(records, key=lambda item: int(item["column_id"]))
    ids = tuple(int(item["column_id"]) for item in items)
    axial = tuple((int(item["p"]), int(item["q"])) for item in items)
    if not ids or len(set(ids)) != len(ids) or len(set(axial)) != len(ids):
        raise ValueError("mapping must have unique column IDs and axial p/q positions")
    xy = np.asarray([(item["x"], item["y"]) for item in items], dtype=np.float64)
    if not np.all((0.0 <= xy) & (xy <= 1.0)):
        raise ValueError("mapping column coordinates must be normalized")
    left, top, width, height = aperture or (0, 0, *FRAME_SIZE)
    xy_px = xy * np.asarray([width - 1, height - 1]) + np.asarray([left, top])
    axis_gaps = [np.diff(np.unique(xy_px[:, axis])) for axis in (0, 1)]
    if any(not len(gaps) for gaps in axis_gaps):
        raise ValueError("mapping needs at least two distinct positions along each axis")
    steps_px = np.asarray([np.median(gaps) for gaps in axis_gaps])
    neighbour_index = {point: index for index, point in enumerate(axial)}
    neighbourhood = np.asarray([
        [neighbour_index.get((p + dp, q + dq), len(ids)) for dp, dq in _NEIGHBOURS]
        for p, q in axial
    ])
    return Columns(ids, xy_px, steps_px, neighbourhood)


def _site_features(
    rows: np.ndarray,
    cells: list[dict[str, Any]],
    columns: Columns,
) -> np.ndarray:
    """Assemble the same ordered cell types and axial neighbours at each site."""

    cell_types = sorted({str(row["cell_type"]) for row in cells})
    column_index = {column: index for index, column in enumerate(columns.ids)}
    type_index = {cell_type: index for index, cell_type in enumerate(cell_types)}
    sentinel = len(cells)
    index_map = np.full((len(columns.ids), len(cell_types)), sentinel, dtype=np.intp)
    for ordinal, row in enumerate(cells):
        column_id = int(row["column_id"])
        if column_id not in column_index:
            raise ValueError(f"neuron is assigned to missing column {column_id}")
        key = (column_index[column_id], type_index[str(row["cell_type"])])
        if index_map[key] != sentinel:
            raise ValueError("each column must have at most one mapped neuron of each type")
        index_map[key] = ordinal
    frame_count = len(rows)
    temporal = rows.reshape(frame_count, -1, len(cells))
    zero_root = np.zeros((*temporal.shape[:2], 1), dtype=rows.dtype)
    all_roots = np.concatenate((temporal, zero_root), axis=2)
    mapped = np.take(all_roots, index_map, axis=2).transpose(0, 2, 1, 3)
    local = mapped.reshape(frame_count, len(columns.ids), -1)
    zero_column = np.zeros((frame_count, 1, local.shape[-1]), dtype=rows.dtype)
    local = np.concatenate((local, zero_column), axis=1)
    return local[:, columns.neighbourhood].reshape(frame_count, len(columns.ids), -1)


def _heatmap_scores(
    training: np.ndarray, targets: np.ndarray, testing: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Fit one regularized linear scorer on pooled training locations."""

    mean = np.average(training, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((training - mean) ** 2, axis=0, weights=weights)), 0.007)
    scale *= np.sqrt(training.shape[-1])
    target_mean = np.average(targets, weights=weights)
    weighted = ((training - mean) / scale) * np.sqrt(weights[:, None])
    response = (targets - target_mean) * np.sqrt(weights)
    coefficients = np.linalg.solve(
        weighted.T @ weighted + _RIDGE * np.eye(weighted.shape[1]), weighted.T @ response
    )
    return target_mean + ((testing - mean) / scale) @ coefficients


def _validate_causality(video: Path, blocks: list[Block]) -> list[dict[str, float | int]]:
    result = []
    for block in blocks:
        last_pts = -1
        old_read_step = None
        origin_pts = None
        gaps = []
        ties = 0
        shortened = 0
        for _, pts in iter_rgb_frames(video, start_s=block.start_ns / 1e9, end_s=block.end_ns / 1e9):
            if pts <= last_pts:
                continue  # replay uses the same duplicate-frame filter
            if origin_pts is None:
                origin_pts = pts
            time_ms = (pts - origin_pts) / 1e6
            frame_step = round(time_ms / DT_MS)
            if old_read_step is not None:
                ties += int(frame_step == old_read_step)
                shortened += int(frame_step <= old_read_step)
                gaps.append((pts - last_pts) / 1e6)
            old_read_step = round((time_ms + READ_DELAY_MS) / DT_MS)
            last_pts = pts
        if not gaps:
            raise ValueError(f"insufficient frames in replay block starting at {block.start_ns}")
        result.append({"minimum_gap_ms": min(gaps), "same_step_input_ties": ties,
                       "readouts_clipped_before_next_frame": shortened})
    return result


def _evaluate(
    blocks: list[Block],
    features: list[np.ndarray],
    columns: Columns,
    *,
    include_heatmaps: bool,
) -> dict[str, Any]:
    truth = [np.asarray([(p.x_px, p.y_px) for p in block.points]) for block in blocks]
    kernels = []
    for xy in truth:
        site_offsets = (columns.xy_px[None, :, :] - xy[:, None, :]) / columns.steps_px
        kernels.append(np.exp(-np.sum(site_offsets ** 2, axis=-1) / (2 * _TARGET_SIGMA_SITES ** 2)))
    n_columns = len(columns.ids)
    rows = []
    for held_out, block in enumerate(blocks):
        train = [index for index in range(len(blocks)) if index != held_out]
        training = np.concatenate([features[index] for index in train], axis=0)
        targets = np.concatenate([kernels[index] for index in train], axis=0)
        frame_weights = np.concatenate([np.full(len(truth[index]), 1.0 / len(truth[index])) for index in train])
        scores = _heatmap_scores(
            training.reshape(-1, training.shape[-1]),
            targets.ravel(),
            features[held_out],
            np.repeat(frame_weights / n_columns, n_columns),
        )
        prior_xy = np.average(np.concatenate([truth[index] for index in train]), axis=0, weights=frame_weights)
        for point, heatmap, actual in zip(block.points, scores, truth[held_out]):
            flat = float(np.ptp(heatmap)) <= 1e-9
            peak = int(np.argmax(heatmap))
            prediction = prior_xy if flat else columns.xy_px[peak]
            row = {
                "arc_id": point.arc_id, "pts_ns": point.pts_ns, "fold": held_out,
                "flash": point.flash, "predicted_xy_px": prediction.round(2).tolist(),
                "error_px": round(float(np.linalg.norm(prediction - actual)), 3),
                "peak_column_id": None if flat else columns.ids[peak],
            }
            if include_heatmaps:
                row["scores"] = heatmap.round(7).tolist()
            rows.append(row)
    return {
        "all": _metrics(np.asarray([row["error_px"] for row in rows])),
        "flash": _metrics(np.asarray([row["error_px"] for row in rows if row["flash"]])),
        "clear": _metrics(np.asarray([row["error_px"] for row in rows if not row["flash"]])),
        "by_fold": [
            _metrics(np.asarray([row["error_px"] for row in rows if row["fold"] == index]))
            for index in range(len(blocks))
        ],
        "flat_heatmaps": sum(row["peak_column_id"] is None for row in rows),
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
    parser.add_argument("--mode", choices=("encoder_only", *MODES), action="append")
    parser.add_argument("--include-heatmaps", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks = _load_blocks(args.labels)
    if len(blocks) < 2:
        parser.error("At least two non-overlapping whole blocks of manual cursor labels are required")
    aperture = tuple(args.aperture) if args.aperture else None
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    inputs = load_retinal_inputs(args.mapping)
    probes = tuple(int(row["root_id"]) for row in mapping["probes"])
    indices = load_root_indices(args.data_dir)
    if not probes or len(set(probes)) != len(probes) or set(probes) & {item.root_id for item in inputs}:
        parser.error("Stimulated and probed root IDs must be unique and disjoint")
    if (set(probes) | {item.root_id for item in inputs}) - indices.keys():
        parser.error("Every mapped root ID must appear in the FlyWire model")
    columns = _columns(mapping["columns"], aperture)
    config = RetinalEncoderConfig(receptive_radius=args.receptive_radius)
    result = {"position_prior": _cross_validate(blocks, None)}
    nearest_errors = [
        float(np.min(np.linalg.norm(columns.xy_px - (point.x_px, point.y_px), axis=1)))
        for block in blocks for point in block.points
    ]
    causality = _validate_causality(args.video, blocks)
    for mode in dict.fromkeys(args.mode or ("encoder_only", *MODES)):
        runtime = None if mode == "encoder_only" else NeuralRuntime(
            load_brain(args.data_dir, mode=mode), probe_indices=[indices[root] for root in probes]
        )
        raw = [_block_features(args.video, block, inputs, indices, runtime, config, aperture) for block in blocks]
        cells = mapping["inputs" if runtime is None else "probes"]
        features = [_site_features(rows, cells, columns) for rows, _ in raw]
        result[mode] = _evaluate(blocks, features, columns, include_heatmaps=args.include_heatmaps)
        result[mode]["response_by_fold"] = [stats for _, stats in raw]
        print(f"{mode}: {result[mode]['all']} flash={result[mode]['flash']}", flush=True)
    report = {
        "source": str(args.video), "labels": list(map(str, args.labels)), "mapping": str(args.mapping),
        "aperture": aperture, "receptive_radius": config.receptive_radius,
        "read_delay_ms": READ_DELAY_MS, "ridge": _RIDGE, "target_sigma_sites": _TARGET_SIGMA_SITES,
        "decoder": "argmax on a shared per-column heatmap, training-fold mean when scores are flat",
        "neighbour_offsets_pq": _NEIGHBOURS,
        "columns": [
            {"column_id": value, "xy_px": xy.round(4).tolist()}
            for value, xy in zip(columns.ids, columns.xy_px)
        ],
        "nearest_site_oracle": _metrics(np.asarray(nearest_errors)),
        "folds": [
            {"start_ns": block.start_ns, "end_ns": block.end_ns,
             "arcs": sorted({point.arc_id for point in block.points}),
             "labels": len(block.points), **timing}
            for block, timing in zip(blocks, causality)
        ],
        "results": result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
