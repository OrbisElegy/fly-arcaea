"""Measure the flat-track readout's transfer to labeled game recordings."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .lane_benchmark import LANE_X, Note, Predictor, STRIKE_Y, metrics
from .lane_readout import LaneFeatures, LaneReadout
from .video import iter_rgb_frames


class FloorAperture:
    """Project the known floor geometry into the four-lane input aperture."""

    def __init__(self, config, *, floor_input="rgb"):
        if floor_input not in ("rgb", "cyan_bands"):
            raise ValueError(f"unknown floor input {floor_input!r}")
        self.floor_input = floor_input
        self.strike = np.mean(np.asarray(config["judgement_line"], float)[:, 1])
        detector = config["detector"]
        self.edges = np.asarray(detector["lane_edges_at_line"], float)[[0, 4]]
        self.top = float(detector["lane_top_y"])
        self.vanish_x, self.vanish_y = detector["lane_vanishing"]
        self.shape = None
        self.width, self.height = 480, 270

    def __call__(self, img):
        height, width = img.shape[:2]
        if self.shape != (width, height):
            top_edges = self.vanish_x + ((self.top - self.vanish_y) / (self.strike - self.vanish_y)
                                          * (self.edges - self.vanish_x))
            source = np.float32([
                [top_edges[0] * width, self.top * height],
                [top_edges[1] * width, self.top * height],
                [self.edges[0] * width, self.strike * height],
                [self.edges[1] * width, self.strike * height],
            ])
            dest = np.float32([
                [.1 * self.width, .19 * self.height], [.9 * self.width, .19 * self.height],
                [.1 * self.width, STRIKE_Y * self.height], [.9 * self.width, STRIKE_Y * self.height],
            ])
            self.matrix = cv2.getPerspectiveTransform(source, dest)
            self.shape = width, height
        result = cv2.warpPerspective(img, self.matrix, (self.width, self.height))
        result[:round(.19 * self.height)] = 0
        result[round(.84 * self.height):] = 0
        if self.floor_input == "cyan_bands":
            # Pool chromatic contrast across each lane core before driving the
            # luminance retina. Narrow trails and text contribute little support.
            red, green, blue = cv2.split(result)
            cyan = ((cv2.subtract(blue, red) > 45) & (cv2.subtract(green, red) > 22)
                    & (blue > 125) & (green > 105))
            result.fill(0)
            sample_radius = round(.045 * self.width)
            output_radius = round(.035 * self.width)
            for lane_x in LANE_X:
                center = round(lane_x * self.width)
                support = cyan[:, center-sample_radius:center+sample_radius].mean(axis=1)
                strength = (255 * np.clip((support - .45) / .4, 0, 1)).astype(np.uint8)
                result[:, center-output_radius:center+output_radius] = strength[:, None, None]
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True,
                        help="Ground-tap windows with lane 1–4 and visible crossing intervals")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path("output/direct-vision/visual-map-dense.json"))
    parser.add_argument("--data", type=Path, default=Path("data/flywire"))
    parser.add_argument("--mode", default="real", choices=["real", "shuffled", "silenced", "encoder_only"])
    parser.add_argument("--sample-hz", type=float,
                        help="causally subsample the recording before the retinal encoder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sample_hz is not None and (not math.isfinite(args.sample_hz) or not 0 < args.sample_hz <= 1000):
        parser.error("--sample-hz must be positive, finite and at most 1000")
    interval_ns = round(1e9 / args.sample_hz) if args.sample_hz else 1
    stream = LaneFeatures(args.mapping, args.data, mode=args.mode)
    model = LaneReadout.load(args.models / f"{args.mode}.npz")
    config = json.loads((args.models / f"{args.mode}.json").read_text(encoding="utf-8"))
    geometry = FloorAperture(json.loads(args.calibration.read_text(encoding="utf-8")),
                             floor_input=config.get("floor_input", "rgb"))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    report = {}
    for name, window in labels["windows"].items():
        notes = tuple(Note(row["lane"]-1, sum(row["visual_interval_ns"])/2e6, 0., 0., 0., 0)
                      for row in window["rows"])
        first, last = min(n.time_ms for n in notes), max(n.time_ms for n in notes)
        stream.reset()
        predictor = Predictor(stream, model, config["threshold"],
                              min_lead_ms=config.get("min_lead_ms", 15),
                              decision_lead_ms=config.get("decision_lead_ms", 100))
        results, frame_count, last_pts, next_sample_ns = [], 0, -1, None
        started = time.monotonic()
        for frame, pts in iter_rgb_frames(args.recording, start_s=max(0., first/1000-.8), end_s=last/1000+.2):
            if pts <= last_pts:
                continue
            last_pts = pts
            if next_sample_ns is None:
                next_sample_ns = pts
            if pts < next_sample_ns:
                continue
            next_sample_ns += ((pts - next_sample_ns) // interval_ns + 1) * interval_ns
            frame_count += 1
            for decision in predictor.observe(geometry(frame), pts):
                when = pts / 1e6 + decision["eta_ms"]
                if first - 75 <= when <= last + 75:
                    results.append({**decision, "decision_pts_ns": pts, "target_ms": when})
        stats = metrics(notes, results)
        # The labeled intervals omit other note types, so unmatched proposals
        # are retained for review and cannot be treated as confirmed false taps.
        stats["unmatched_proposals"] = stats.pop("false")
        stats["unmatched_predictions"] = stats.pop("false_predictions")
        stats["frames"] = frame_count
        stats["elapsed_s"] = time.monotonic() - started
        report[name] = stats
        print(name, stats["matched"], "/", stats["targets"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"mode": args.mode, "sample_hz": args.sample_hz, "windows": report},
                                   indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
