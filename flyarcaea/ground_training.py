"""Train a four-lane tap readout from bounded AFF observations and FlyWire spikes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .brain import CHANNELS, SOURCE_REVISION, load_brain
from .chart import Note, parse_aff, parse_audio_offset
from .controller import ScreenMap, TAP_MS, TouchEvent
from .direct_vision.lane_readout import LaneReadout, fit_readout
from .ground_score import score_taps


FRAME_MS = 5
BANDS_MS = (0, 25, 100)
HISTORY_MS = (0, 5, 10, 15, 25, 45, 75, 110)
TARGET_WINDOW_MS = 20
SCORE_WINDOW_MS = 40
REFRACTORY_MS = 25
CONFIG = {
    "version": 1,
    "brain_revision": SOURCE_REVISION,
    "channel_pairs": [[str(source), str(target)] for source, target in CHANNELS],
    "frame_ms": FRAME_MS,
    "bands_ms": list(BANDS_MS),
    "history_ms": list(HISTORY_MS),
    "target_window_ms": TARGET_WINDOW_MS,
    "score_window_ms": SCORE_WINDOW_MS,
    "refractory_ms": REFRACTORY_MS,
    "tap_duration_ms": TAP_MS,
}


@dataclass(frozen=True)
class Episode:
    song_id: str
    difficulty: str
    chart_sha256: str
    duration_ms: int
    targets: tuple[tuple[int, int], ...]


def episode_from_aff(song_id, difficulty, data):
    notes = parse_aff(data.decode("utf-8-sig"), fixed_projection=True)
    targets = []
    for note in notes:
        if note.kind == "tap":
            lane = round(2 * note.x0 + 1.5)
            if not 1 <= lane <= 4 or note.start_ms < 0:
                raise ValueError("ground training requires four lanes and nonnegative tap times")
            targets.append((note.start_ms, lane))
    duration_ms = max((note.end_ms for note in notes), default=0) + 250
    return Episode(song_id, difficulty, hashlib.sha256(data).hexdigest(),
                   duration_ms, tuple(targets))


def load_catalog(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["charts"]
    episodes, skipped = [], []
    for row in rows:
        if row["display_level"] is None:
            continue
        source = row["chart"]
        if "exported_path" not in source:
            continue
        filename = (path.parent / source["exported_path"]).resolve()
        if not filename.is_relative_to(path.parent.resolve()):
            raise ValueError(f"chart path outside the catalog directory: {filename}")
        data = filename.read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"chart differs from the catalog: {filename}")
        difficulty = f'{row["difficulty_class"]} {row["display_level"]}'
        try:
            episode = episode_from_aff(row["song_id"], difficulty, data)
        except ValueError as exc:
            skipped.append(dict(song_id=row["song_id"], difficulty=difficulty, reason=str(exc)))
            continue
        if episode.targets:
            episodes.append(episode)
    return episodes, skipped


def split_episodes(episodes, seed, max_songs, one_chart_per_song):
    by_song = defaultdict(list)
    for episode in episodes:
        by_song[episode.song_id].append(episode)
    songs = sorted(by_song, key=lambda song: (hashlib.sha256(f"{seed}:{song}".encode()).digest(), song))
    if max_songs is not None:
        songs = songs[:max_songs]
    if len(songs) < 3:
        raise ValueError("training, validation and test need at least three different songs")
    held_out = max(1, len(songs) // 5)
    groups = {"test": songs[:held_out], "validation": songs[held_out:2 * held_out],
              "train": songs[2 * held_out:]}
    return {group: [
        chart for song in members
        for chart in (by_song[song][:1] if one_chart_per_song else by_song[song])
    ] for group, members in groups.items()}


def sample_observations(times_ms, targets):
    """For each frame, count only whether a lane has notes in upcoming time bands."""
    occupied = np.zeros((len(times_ms), 4, len(BANDS_MS) - 1), dtype=bool)
    labels = np.full((len(times_ms), 4), np.nan)
    for channel in range(4):
        onsets = np.array(sorted(t for t, lane in targets if lane == channel + 1), dtype=np.int64)
        indices = np.searchsorted(onsets, times_ms[:, None] + BANDS_MS)
        occupied[:, channel] = indices[:, 1:] > indices[:, :-1]
        upcoming = np.append(onsets, np.inf)[indices[:, 0]] - times_ms
        relevant = upcoming <= TARGET_WINDOW_MS
        labels[relevant, channel] = upcoming[relevant]
    return occupied, labels


def spike_features(times_ms, outputs):
    """Use only spikes observed at or before the frame, in disjoint history bins."""
    cutoff = times_ms[:, None] - HISTORY_MS
    features = []
    for spikes in outputs:
        indices = np.searchsorted(spikes, cutoff, side="right")
        features.append(indices[:, :-1] - indices[:, 1:])
    return np.stack(features, axis=1).reshape(len(times_ms), 4, -1).astype(np.float32)


def collect(brain, episode):
    started = perf_counter()
    times = np.arange(0, episode.duration_ms + 1, FRAME_MS)
    occupied, labels = sample_observations(times, episode.targets)
    pulses = [(int(times[row]), int(channel)) for row, channel in zip(
        *np.nonzero(occupied.reshape(len(times), len(CHANNELS))), strict=True
    )]
    trace = brain.simulate(pulses, int(times[-1]))
    features = spike_features(times, trace.output_spikes)
    print(f"{episode.song_id} {episode.difficulty}: {len(episode.targets)} taps, "
          f"{trace.active_neurons} active neurons, {perf_counter() - started:.2f}s", flush=True)
    return times, labels, features, occupied[:, :, 0], {
        "input_pulses": len(pulses), "output_spikes": sum(map(len, trace.output_spikes)),
        "active_neurons": trace.active_neurons,
    }


def presses_from_active(times, active):
    """Emit on a rising decision and re-arm only after the decision falls."""
    rising = active & ~np.vstack((np.zeros((1, 4), dtype=bool), active[:-1]))
    latest = [float("-inf")] * 4
    presses = []
    for row, channel in zip(*np.nonzero(rising), strict=True):
        when = int(times[row])
        if when - latest[channel] >= REFRACTORY_MS:
            presses.append((when, int(channel) + 1))
            latest[channel] = when
    return presses


def touch_events(presses):
    mapping = ScreenMap()
    events = []
    for when, lane in presses:
        x = 0.5 * lane - 0.75
        point = mapping.position(Note("tap", when, when, x, 0, x, 0), when)
        events.extend((
            TouchEvent(when, lane, "down", *point, surface="floor"),
            TouchEvent(when + TAP_MS, lane, "up", *point, surface="floor"),
        ))
    return [asdict(event) for event in sorted(events, key=lambda event: event.t_ms)]


def score(episode, presses):
    result = score_taps(episode.targets, presses, duration_ms=episode.duration_ms,
                        tolerance_ms=SCORE_WINDOW_MS)
    matched = {match["target_index"]: match["press_ms"] for match in result["matches"]}
    for chord in result["chord_details"]:
        chord["fingers"] = len(set(chord["lanes"]))
        chord["press_spread_ms"] = None
        chord["overlap_ms"] = 0.
        if chord["complete"]:
            times = [matched[index] for index in chord["target_indices"]]
            spread = max(times) - min(times)
            chord["press_spread_ms"] = spread
            chord["overlap_ms"] = max(0., TAP_MS - spread)
    return result


def tune_threshold(model, validation):
    prepared = [(episode, times, model.predict(features)[0])
                for episode, (times, _, features, _, _) in validation]

    def quality(threshold):
        scores = [
            score(episode, presses_from_active(times, probability >= threshold))
            for episode, times, probability in prepared
        ]
        matches = sum(result["matched"] for result in scores)
        denominator = sum(result["targets"] + result["presses"] for result in scores)
        error = sum(abs(value) for result in scores for value in result["signed_errors_ms"])
        joint = sum(chord["overlap_ms"] > 0 for result in scores for chord in result["chord_details"])
        return 2 * matches / denominator, matches, joint, -error

    candidates = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    return max(candidates, key=quality)


def summary(results):
    counts = ("targets", "presses", "matched", "missed", "false", "wrong_lane",
              "chords", "chords_matched")
    total = {key: sum(row["score"][key] for row in results) for key in counts}
    minutes = sum(row["duration_ms"] for row in results) / 60000
    signed = [error for row in results for error in row["score"]["signed_errors_ms"]]
    chords_by_fingers = defaultdict(lambda: dict(targets=0, complete=0, concurrent=0))
    for row in results:
        for chord in row["score"]["chord_details"]:
            counts = chords_by_fingers[chord["fingers"]]
            counts["targets"] += 1
            counts["complete"] += int(chord["complete"])
            counts["concurrent"] += int(chord["overlap_ms"] > 0)
    total.update(recall=total["matched"] / total["targets"] if total["targets"] else None,
                 false_per_minute=total["false"] / minutes if minutes else 0,
                 median_signed_error_ms=float(np.median(signed)) if signed else None,
                 p95_abs_error_ms=float(np.percentile(np.abs(signed), 95)) if signed else None,
                 chords_by_fingers=dict(chords_by_fingers))
    return total


def evaluate(model, threshold, episodes):
    methods = defaultdict(list)
    for episode, (times, _, features, near, activity) in episodes:
        probability = model.predict(features)[0]
        actions = {
            "neural": presses_from_active(times, probability >= threshold),
            "near_band_rule": presses_from_active(times, near),
        }
        for method, presses in actions.items():
            methods[method].append(dict(song_id=episode.song_id, difficulty=episode.difficulty,
                                        chart_sha256=episode.chart_sha256, duration_ms=episode.duration_ms,
                                        activity=activity, score=score(episode, presses),
                                        events=touch_events(presses)))
    return {method: dict(summary=summary(results), charts=results) for method, results in methods.items()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def train(args):
    episodes, skipped = load_catalog(args.catalog)
    groups = split_episodes(episodes, args.seed, args.max_songs, args.one_chart_per_song)
    args.out.mkdir(parents=True, exist_ok=False)
    brain = load_brain(args.data_dir)
    fit_data = [collect(brain, episode) for episode in groups["train"]]
    model = fit_readout(np.concatenate([data[2] for data in fit_data]),
                        np.concatenate([data[1] for data in fit_data]),
                        max_eta_ms=TARGET_WINDOW_MS)
    validation = [(episode, collect(brain, episode)) for episode in groups["validation"]]
    threshold = tune_threshold(model, validation)
    model.save(args.out / "readout.npz")
    write_json(args.out / "checkpoint.json", dict(config=CONFIG, threshold=threshold))
    test_data = [(episode, collect(brain, episode)) for episode in groups["test"]]
    blank = Episode("blank", "synthetic", "", 60000, ())
    report = dict(config=CONFIG, threshold=threshold, seed=args.seed,
                  catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
                  splits={group: [dict(song_id=e.song_id, difficulty=e.difficulty,
                                       chart_sha256=e.chart_sha256) for e in entries]
                          for group, entries in groups.items()},
                  skipped=skipped, validation=evaluate(model, threshold, validation),
                  test=evaluate(model, threshold, test_data),
                  blank=evaluate(model, threshold, [(blank, collect(brain, blank))]))
    write_json(args.out / "report.json", report)
    print(json.dumps({method: result["summary"] for method, result in report["test"].items()},
                     ensure_ascii=False, indent=2))


def replay(args):
    checkpoint = json.loads((args.model / "checkpoint.json").read_text(encoding="utf-8"))
    if checkpoint["config"] != CONFIG:
        raise ValueError("checkpoint does not match the current FlyWire and feature configuration")
    model = LaneReadout.load(args.model / "readout.npz")
    chart_bytes = args.chart.read_bytes()
    episode = episode_from_aff(args.chart.stem, "unlabelled", chart_bytes)
    brain = load_brain(args.data_dir)
    outcomes = evaluate(model, float(checkpoint["threshold"]), [(episode, collect(brain, episode))])
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "report.json", outcomes)
    write_json(args.out / "touch-trace.json", dict(
        version=1, screen_map=asdict(ScreenMap()),
        report=dict(chart=str(args.chart), chart_sha256=episode.chart_sha256,
                    audio_offset_ms=parse_audio_offset(chart_bytes.decode("utf-8-sig")),
                    event_clock="chart_ms", flywire_revision=SOURCE_REVISION),
        events=outcomes["neural"]["charts"][0]["events"],
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--catalog", type=Path, required=True)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--max-songs", type=int)
    train_parser.add_argument("--one-chart-per-song", action="store_true")
    train_parser.set_defaults(run=train)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--chart", type=Path, required=True)
    replay_parser.add_argument("--model", type=Path, required=True)
    replay_parser.set_defaults(run=replay)
    for command in (train_parser, replay_parser):
        command.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, "max_songs", None) is not None and args.max_songs < 3:
        parser.error("--max-songs must be at least 3")
    args.run(args)


if __name__ == "__main__":
    main()
