"""Compare the full FlyWire graph with controls on raw RGB input, offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..brain import MODES, load_brain, load_root_indices
from ..neural_runtime import NeuralRuntime
from . import RetinalEncoder, load_retinal_inputs
from .video import iter_rgb_frames


FRAME_NS = 25_000_000
GAIN_MV = 24.0
PROBE_DELAY_MS = 12.0


def _synthetic_frames(task: str, label: int, seed: int, flash: bool) -> Iterable[tuple[np.ndarray, int]]:
    """Use matched scenes for the two labels, with independent flash positions."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:80, 0:128] / np.array([79.0, 127.0])[:, None, None]
    center_x = rng.uniform(.41, .59)
    center_y = rng.uniform(.19, .81)
    travel = rng.uniform(.012, .023)
    radius = rng.uniform(.075, .135)
    contrast = rng.uniform(.42, .78) * rng.choice((-1, 1))
    background = np.clip(.49 + rng.normal(0.0, .014, xx.shape), 0.0, 1.0)
    flash_x, flash_y = rng.uniform(.15, .85, 2)
    flash_start = int(rng.integers(5, 9))
    for frame in range(14):
        luminance = background.copy()
        if frame:
            if task == "position":
                x = center_x + label * .27
            else:
                x = center_x + label * travel * (frame - 7)
            dot = (xx - x) ** 2 + (yy - center_y) ** 2 <= radius ** 2
            luminance[dot] += contrast
        if flash and flash_start <= frame < flash_start + 4:
            glare = (xx - flash_x) ** 2 + (yy - flash_y) ** 2 < .34 ** 2
            luminance[glare] = .98
        image = np.repeat(np.uint8(np.clip(luminance, 0, 1)[:, :, None] * 255), 3, axis=2)
        yield image, 1_000_000_000 + frame * FRAME_NS


def _video_frames(path: Path, start_s: float, length_s: float) -> Iterable[tuple[np.ndarray, int]]:
    previous_pts = -FRAME_NS
    for rgb, pts_ns in iter_rgb_frames(path, start_s=start_s, end_s=start_s + length_s):
        if pts_ns - previous_pts >= FRAME_NS:
            previous_pts = pts_ns
            yield rgb, pts_ns


def _features(rows: list[np.ndarray]) -> np.ndarray:
    if not rows:
        raise ValueError("No usable frames in trial")
    return np.concatenate([part.mean(axis=0) for part in np.array_split(np.stack(rows), 3) if len(part)])


def _trial(inputs, root_indices, frames, runtime: NeuralRuntime | None, *,
           gain_mv: float = GAIN_MV, pulse_offsets_ms: tuple[float, ...] = (0.0,)) -> tuple[np.ndarray, dict[str, Any]]:
    encoder = RetinalEncoder(inputs)
    if runtime is not None:
        runtime.reset()
    ordinal = {item.root_id: i for i, item in enumerate(inputs)}
    rows = []
    pulses = 0
    for image, pts_ns in frames:
        batch = encoder.encode(image, pts_ns)
        pulses += len(batch.stimuli)
        if runtime is None:
            receptor = np.zeros(len(inputs), dtype=np.float32)
            for pulse in batch.stimuli:
                receptor[ordinal[pulse.root_id]] = pulse.strength
            rows.append(receptor)
        else:
            weights = [(root_indices[pulse.root_id], gain_mv * pulse.strength) for pulse in batch.stimuli]
            for offset_ms in pulse_offsets_ms:
                runtime.cue_neurons(batch.time_ms + offset_ms, weights)
            runtime.advance_to(batch.time_ms + PROBE_DELAY_MS)
            rows.append(runtime.probe_voltage_mv())
    statistics = {"frames": len(rows), "retinal_pulses": pulses}
    if runtime is not None:
        spikes = runtime.probe_spikes
        amplitudes = np.abs(np.stack(rows))
        statistics.update(
            electrical_pulses=pulses * len(pulse_offsets_ms),
            all_spikes=runtime.total_spikes,
            probe_spikes=sum(len(values) for values in spikes.values()),
            active_spiking_probes=sum(bool(values) for values in spikes.values()),
            probes_with_voltage_response=int(np.count_nonzero(amplitudes.max(axis=0) >= 0.01)),
            peak_abs_sampled_voltage_mv=round(float(amplitudes.max()), 4),
            existing_touch_readout_spikes=sum(len(values) for values in runtime.output_spikes),
        )
    return _features(rows), statistics


def _linear_accuracy(train: np.ndarray, labels: np.ndarray, test: np.ndarray, truth: np.ndarray) -> float:
    mean = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 0.02)
    training = (train - mean) / scale
    weights = np.linalg.solve(training @ training.T + np.eye(len(train)) * 6.0, labels)
    predictions = np.where(((test - mean) / scale) @ training.T @ weights > 0, 1, -1)
    return float(np.mean(predictions == truth))


def _evaluate(inputs, indices, runtime) -> dict[str, Any]:
    scores = {}
    for task in ("position", "motion"):
        split = {}
        for name, seeds, flash in (("train", range(11, 19), False),
                                   ("clean", range(71, 77), False),
                                   ("flash", range(71, 77), True)):
            rows = []
            labels = []
            spikes = []
            for seed in seeds:
                for label in (-1, 1):
                    features, stats = _trial(inputs, indices, _synthetic_frames(task, label, seed, flash), runtime)
                    rows.append(features)
                    labels.append(label)
                    spikes.append(stats.get("probe_spikes", 0))
            split[name] = (np.stack(rows), np.asarray(labels), spikes)
        training, labels, _ = split["train"]
        scores[task] = {
            name: {"accuracy": _linear_accuracy(training, labels, rows, truth), "n": len(truth),
                   "median_probe_spikes_per_trial": float(np.median(spikes))}
            for name, (rows, truth, spikes) in split.items() if name != "train"
        }
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--start-s", type=float, default=53.55)
    parser.add_argument("--video-seconds", type=float, default=1.70)
    args = parser.parse_args()
    inputs = load_retinal_inputs(args.mapping)
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    probes = tuple(int(row["root_id"]) for row in mapping["probes"])
    if not inputs or not probes or len(set(probes)) != len(probes):
        parser.error("The map needs nonempty inputs and distinct probe IDs")
    if set(probes) & {item.root_id for item in inputs}:
        parser.error("Stimulated and probed neurons must be disjoint")
    indices = load_root_indices(args.data_dir)
    if (set(probes) | {item.root_id for item in inputs}) - indices.keys():
        parser.error("All mapped root IDs must appear in the pinned Eon completeness table")
    result = {
        "inputs": len(inputs), "probes": len(probes), "model_step_ms": .1,
        "gain_mv_at_full_contrast": GAIN_MV, "probe_delay_ms": PROBE_DELAY_MS,
        "method": "offline synthetic clips, seed-separated linear probe of bounded causal samples",
        "video_source": None if args.video is None else str(args.video),
        "conditions": {},
    }
    for mode in ("encoder_only", *MODES):
        runtime = None if mode == "encoder_only" else NeuralRuntime(
            load_brain(args.data_dir, mode=mode), probe_indices=(indices[root] for root in probes)
        )
        condition = _evaluate(inputs, indices, runtime)
        if args.video is not None:
            _, condition["recorded_rgb_response"] = _trial(
                inputs, indices, _video_frames(args.video, args.start_s, args.video_seconds), runtime
            )
        result["conditions"][mode] = condition
        print(f"{mode}: {json.dumps(condition)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
