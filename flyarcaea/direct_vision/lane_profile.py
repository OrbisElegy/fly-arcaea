"""Time the frozen four-lane readout using recorded RGB and original presentation times."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from .lane_benchmark import Predictor
from .lane_game_shadow import FloorAperture
from .lane_readout import LaneFeatures, LaneReadout
from .video import iter_rgb_frames


def _stats(values):
    """Convert nanosecond samples to milliseconds."""
    samples = np.asarray(values, dtype=np.float64) / 1e6
    return {"n": len(samples), "p50_ms": float(np.percentile(samples, 50)),
            "p95_ms": float(np.percentile(samples, 95)), "total_ms": float(samples.sum())}


def _interval(cadence):
    if cadence == "native":
        return None
    rate = float(cadence)
    if not math.isfinite(rate) or not 0 < rate <= 1000:
        raise ValueError("cadence must be native or a positive frequency up to 1000 Hz")
    return round(1e9 / rate)


def profile(frames, stream, model, config, warp, cadence):
    interval = _interval(cadence)
    stream.reset()
    predictor = Predictor(stream, model, config["threshold"],
                          min_lead_ms=config.get("min_lead_ms", 15),
                          decision_lead_ms=config.get("decision_lead_ms", 100))
    rows, accepted, proposals = [], [], []
    digest = hashlib.sha256()
    due = previous = None
    prior_steps = 0
    while True:
        start = perf_counter_ns()
        try:
            rgb, pts = next(frames)
        except StopIteration:
            break
        decoded = perf_counter_ns()
        if previous is not None and pts <= previous:
            raise ValueError("recorded frame PTS must be strictly increasing")
        previous = pts
        if due is None:
            due = pts
        selected = interval is None or pts >= due
        if selected and interval is not None:
            due += ((pts - due) // interval + 1) * interval
        row = {"pts_ns": pts, "decode_rgb": decoded - start, "selected": selected}
        rows.append(row)
        routed = perf_counter_ns()
        row["route"] = routed - decoded
        if not selected:
            continue
        img = warp(rgb)
        warped = perf_counter_ns()
        feature = stream.observe(img, pts, timing_ns=row)
        observed = perf_counter_ns()
        probability, eta = model.predict(feature)
        predicted = perf_counter_ns()
        decisions = predictor.decide(probability, eta, pts)
        done = perf_counter_ns()
        row.update(floor_warp=warped-routed, linear_readout=predicted-observed, dispatch=done-predicted,
                   compute=done-routed, decoded_frame_to_decision=done-start)
        accepted.append(row)
        steps = stream.runtime.integrated_steps if stream.runtime is not None else 0
        row["steps"] = steps - prior_steps
        prior_steps = steps
        digest.update(feature.tobytes())
        proposals.extend({"pts_ns": pts, **item} for item in decisions)

    if len(accepted) < 2:
        raise ValueError("recording window must have at least two retained frames")
    stats = {k: _stats([r[k] for r in rows]) for k in ("decode_rgb", "route")}
    for k in ("floor_warp", "retinal_encoder", "cue_queue", "integrator", "probes_and_pooling",
              "linear_readout", "dispatch", "compute", "decoded_frame_to_decision"):
        stats[k] = _stats([r[k] for r in accepted])
    # Each submitted frame has until the *next selected input PTS* before fresh work is due.
    gaps = np.diff([r["pts_ns"] for r in accepted])
    durations = np.asarray([r["compute"] for r in accepted[:-1]])
    return {
        "cadence": cadence, "decoded": len(rows), "processed": len(accepted),
        "filtered": len(rows)-len(accepted), "first_pts_ns": accepted[0]["pts_ns"],
        "last_pts_ns": accepted[-1]["pts_ns"], "first_decode_including_seek_ms": rows[0]["decode_rgb"]/1e6,
        "next_input_gap": _stats(gaps),
        "compute_over_next_gap": int(np.count_nonzero(durations > gaps)),
        "integrated_steps": prior_steps, "input_pulses": stream.input_pulses, "probe_spikes": stream.probe_spikes,
        "feature_sha256": digest.hexdigest(), "decisions": proposals, "timing": stats, "samples": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--start-s", type=float, required=True)
    parser.add_argument("--end-s", type=float, required=True)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path, help="Directory containing the frozen model")
    parser.add_argument("--mapping", type=Path, default=Path("output/direct-vision/visual-map-dense.json"))
    parser.add_argument("--data", type=Path, default=Path("data/flywire"))
    parser.add_argument("--mode", choices=("real", "shuffled", "silenced", "encoder_only"), default="real")
    parser.add_argument("--cadences", nargs="+", default=["native", "60", "45", "30"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for rate in args.cadences:
        _interval(rate)
    cv2.setNumThreads(1)
    model_path = args.models / f"{args.mode}.npz"
    model = LaneReadout.load(model_path)
    config = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    stream = LaneFeatures(args.mapping, args.data, args.mode)
    runs = []
    for rate in args.cadences:
        frames = iter_rgb_frames(args.recording, start_s=args.start_s, end_s=args.end_s)
        floor = FloorAperture(calibration, floor_input=config.get("floor_input", "rgb"))
        run = profile(frames, stream, model, config, floor, rate)
        runs.append(run)
        print(rate, run["processed"], "compute p95 ms", round(run["timing"]["compute"]["p95_ms"], 3),
              flush=True)
    report = {"mode": args.mode, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "recording": str(args.recording), "window_s": [args.start_s, args.end_s],
              "mapping": str(args.mapping), "calibration": str(args.calibration), "models": str(args.models),
              "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
              "opencv_threads": cv2.getNumThreads(),
              "thread_environment": {name: os.environ.get(name) for name in
                                     ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
              "sample_units": "stage wall time in nanoseconds", "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
