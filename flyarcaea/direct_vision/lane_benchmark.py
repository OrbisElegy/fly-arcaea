"""Compare causal four-lane readouts on original, held-out moving-note patterns."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np



LANE_X = np.array([.2, .4, .6, .8])
STRIKE_Y = .78
FPS = 60
NS_PER_MS = 1_000_000
MIN_LEAD_MS = 15
MAX_LEAD_MS = 220
TRAIN_SEEDS = (12, 38, 80)
VALIDATION_SEED = 149
TEST_SEED = 271


@dataclass(frozen=True)
class Note:
    lane: int
    time_ms: float
    speed: float
    width: float
    height: float
    brightness: int


def original_pattern(seed: int, *, mirrored: bool = False, groups: int = 14) -> tuple[Note, ...]:
    rng = np.random.default_rng(seed)
    notes = []
    time_ms = 960.0
    for group in range(groups):
        lanes = rng.choice(4, 2 if group % 3 == 1 else 1, replace=False)
        for lane in lanes:
            notes.append(Note(int(3 - lane if mirrored else lane), time_ms,
                              float(rng.uniform(.58, .94)), float(rng.uniform(.051, .082)),
                              float(rng.uniform(.027, .050)), int(rng.integers(181, 254))))
        time_ms += rng.uniform(300, 590)
    return tuple(notes)


def original_frames(notes, width=480, height=270):
    """Render flat tracks and moving targets. Timing labels are separate."""
    background = np.full((height, width, 3), (12, 17, 25), np.uint8)
    for center in LANE_X:
        x0, x1 = (round((center + dx) * width) for dx in (-.066, .066))
        background[round(.18 * height):round(.83 * height), x0:x1] = (22, 30, 42)
    background[round(STRIKE_Y * height):round(STRIKE_Y * height) + 2,
               round(.13 * width):round(.87 * width)] = (73, 99, 110)
    final_ms = max((note.time_ms for note in notes), default=950.0) + 400.0
    for frame in range(math.ceil(final_ms * FPS / 1000)):
        pts_ns = round(frame * 1e9 / FPS)
        image = background.copy()
        for note in notes:
            y = STRIKE_Y - note.speed * (note.time_ms - pts_ns / NS_PER_MS) / 1000.0
            if .17 <= y <= .84:
                x = LANE_X[note.lane]
                left, right = (round((x + dx) * width) for dx in (-note.width / 2, note.width / 2))
                top, bottom = (round((y + dy) * height) for dy in (-note.height / 2, note.height / 2))
                image[top:bottom, left:right] = (note.brightness - 15, note.brightness, note.brightness)
        yield image, pts_ns


def targets(pts_ns, notes):
    eta = np.full((len(pts_ns), 4), np.nan)
    for note in notes:
        remaining = note.time_ms - pts_ns / NS_PER_MS
        eligible = (remaining >= MIN_LEAD_MS) & (remaining <= MAX_LEAD_MS)
        existing = eta[:, note.lane]
        updated = eligible & (np.isnan(existing) | (remaining < existing))
        existing[updated] = remaining[updated]
    return eta


class Geometry:
    """Independent reference using ascending image y and recent causal velocity."""

    def __init__(self):
        self.previous: list[tuple[int, float] | None] = [None] * 4
        self.velocities = [.75] * 4

    def observe(self, rgb, pts_ns):
        height, width = rgb.shape[:2]
        y0, y1 = round(.17 * height), round(.825 * height)
        probability, eta = np.zeros(4), np.zeros(4)
        for lane, center in enumerate(LANE_X):
            x0, x1 = (round((center + d) * width) for d in (-.035, .035))
            rows = np.flatnonzero((rgb[y0:y1, x0:x1, 1] > 135).mean(axis=1) >= .55)
            if not rows.size:
                self.previous[lane] = None
                continue
            last_block = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)[-1]
            current_y = (last_block[[0, -1]].mean() + y0 + .5) / height
            previous = self.previous[lane]
            if previous and 0 < pts_ns - previous[0] <= 100_000_000:
                speed = (current_y - previous[1]) * 1e9 / (pts_ns - previous[0])
                if .35 <= speed <= 1.2:
                    self.velocities[lane] = .7 * self.velocities[lane] + .3 * speed
            self.previous[lane] = pts_ns, current_y
            remaining = 1000.0 * (STRIKE_Y - current_y) / self.velocities[lane]
            if MIN_LEAD_MS <= remaining <= MAX_LEAD_MS:
                probability[lane], eta[lane] = 1, remaining
        return probability, eta


class Predictor:
    """Convert predictions made on received pixels to one scheduled tap per event."""

    def __init__(self, features, readout, threshold, *, min_lead_ms=MIN_LEAD_MS, decision_lead_ms=100):
        self.features = features
        self.readout = readout
        self.threshold = threshold
        self.min_lead_ms = min_lead_ms
        self.decision_lead_ms = decision_lead_ms
        self.predicted_times = np.full(4, -math.inf)

    def decide(self, probability, eta_ms, pts_ns):
        decisions = []
        for lane, (score, eta) in enumerate(zip(probability, eta_ms, strict=True)):
            if not (score >= self.threshold and self.min_lead_ms <= eta <= self.decision_lead_ms):
                continue
            hit_ms = pts_ns / NS_PER_MS + eta
            if hit_ms - self.predicted_times[lane] < 180:
                continue
            self.predicted_times[lane] = hit_ms
            decisions.append({"lane": lane, "eta_ms": float(eta), "probability": float(score)})
        return decisions

    def observe(self, rgb, pts_ns):
        feature = self.features.observe(rgb, pts_ns)
        if feature is None:
            return []
        return self.decide(*self.readout.predict(feature), pts_ns)


def collect(read_features, notes):
    times, values = [], []
    for rgb, pts_ns in original_frames(notes):
        features = read_features(rgb, pts_ns)
        if features is not None:
            times.append(pts_ns)
            values.append(features)
    return np.asarray(times, np.int64), np.asarray(values)


def dispatch(times, probabilities, etas, threshold, *, decision_lead_ms=100):
    predictor = Predictor(None, None, threshold, decision_lead_ms=decision_lead_ms)
    records = []
    for pts, score, eta in zip(times, probabilities, etas, strict=True):
        for decision in predictor.decide(score, eta, int(pts)):
            records.append({**decision, "decision_pts_ns": int(pts),
                            "target_ms": float(pts / NS_PER_MS + decision["eta_ms"])})
    return records


def metrics(notes, records, tolerance_ms=75):
    remaining = set(range(len(notes)))
    matches, false = [], []
    for record in records:
        lane, predicted = record["lane"], record["target_ms"]
        same_lane = [i for i in remaining if notes[i].lane == lane]
        closest = min(same_lane, key=lambda i: abs(notes[i].time_ms - predicted), default=None)
        if closest is None or abs(notes[closest].time_ms - predicted) > tolerance_ms:
            false.append(record)
            continue
        remaining.remove(closest)
        matches.append({"lane": lane, "truth_ms": notes[closest].time_ms,
                        "signed_error_ms": predicted - notes[closest].time_ms,
                        "decision_lead_ms": notes[closest].time_ms - record["decision_pts_ns"] / NS_PER_MS})
    errors = [abs(match["signed_error_ms"]) for match in matches]
    chords = {n.time_ms for n in notes if sum(m.time_ms == n.time_ms for m in notes) > 1}
    return {"targets": len(notes), "matched": len(matches), "missed": len(remaining),
            "false": len(false), "median_abs_ms": float(np.median(errors)) if errors else None,
            "p95_abs_ms": float(np.percentile(errors, 95)) if errors else None,
            "chords": len(chords), "chords_matched": sum(
                all(notes[i].time_ms != when for i in remaining) for when in chords),
            "matches": matches, "false_predictions": false,
            "misses": [{"lane": notes[i].lane, "truth_ms": notes[i].time_ms} for i in sorted(remaining)]}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    training = list(map(original_pattern, TRAIN_SEEDS))
    validation = original_pattern(VALIDATION_SEED)
    splits = {"held_out": original_pattern(TEST_SEED), "mirrored": original_pattern(TEST_SEED, mirrored=True),
              "blank": ()}
    for mode in args.mode:
        started = time.monotonic()
        print(f"Collecting {mode} features", flush=True)
        if mode == "geometry":
            threshold = 1.0
        else:
            from .lane_readout import LaneFeatures, fit_readout

            features = LaneFeatures(args.mapping, args.data, mode=mode)

            def read(notes):
                features.reset()
                return collect(features.observe, notes)

            train = [read(notes) for notes in training]
            readout = fit_readout(np.concatenate([features for _, features in train]),
                                  np.concatenate([targets(t, notes) for (t, _), notes in zip(train, training)]),
                                  min_eta_ms=MIN_LEAD_MS, max_eta_ms=MAX_LEAD_MS)
            t, x = read(validation)
            score, eta = readout.predict(x)
            candidates = np.arange(.15, .81, .05)
            validation_scores = [
                (metrics(validation, dispatch(t, score, eta, q)), float(q)) for q in candidates
            ]
            _, threshold = max(validation_scores, key=lambda result: (
                result[0]["matched"] - 2 * result[0]["false"],
                -result[0]["false"], -(result[0]["median_abs_ms"] or 1e6), result[1]))
            readout.save(args.out / f"{mode}.npz")
        results = {}
        for title, notes in splits.items():
            if mode == "geometry":
                pts, observations = collect(Geometry().observe, notes)
                score, eta = observations.transpose(1, 0, 2)
            else:
                pts, observations = read(notes)
                score, eta = readout.predict(observations)
            records = dispatch(pts, score, eta, threshold)
            results[title] = metrics(notes, records) | {"dispatch": records}
        report = {"mode": mode, "threshold": threshold, "train_seeds": list(TRAIN_SEEDS),
                  "validation_seed": VALIDATION_SEED, "test_seed": TEST_SEED,
                  "matching_tolerance_ms": 75, "elapsed_s": time.monotonic() - started,
                  "results": results}
        (args.out / f"{mode}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({name: {k: value[k] for k in ("matched", "missed", "false", "p95_abs_ms")}
                          for name, value in results.items()}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=Path("output/direct-vision/visual-map-dense.json"))
    parser.add_argument("--data", type=Path, default=Path("data/flywire"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", nargs="+", default=["real", "shuffled", "silenced", "encoder_only", "geometry"],
                        choices=["real", "shuffled", "silenced", "encoder_only", "geometry"])
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
