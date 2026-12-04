"""Train multi-contact control from symbolic playfield observations and FlyWire spikes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .android_touch import _validate_events
from .brain import CHANNELS, SOURCE_REVISION, load_brain
from .chart import join_arc_chains, parse_aff, parse_audio_offset
from .arc_hold import arc_hold_decisions
from .controller import ScreenMap, TouchEvent, calibrate
from .ground_training import write_json
from .mixed_binding import bind_contacts, fit_bindings
from .mixed_observation import FRAME_MS, FLOOR, PREVIEW_MS, POSITION_GRID, observe_chart
from .mixed_score import score_mixed
from .motion_network import (
    MotionNetwork, VERSION as MOTION_VERSION, fit_currents, motion_errors, select_circuits, summarize_errors,
)


PHASE_STEP_MS = 0.30
CODE_COUNT = 7
SPIKE_HISTORY = 4
VERSION = 1
MODES = ("real", "silenced", "shuffled")


@dataclass(frozen=True)
class Chart:
    song_id: str
    title: str
    difficulty: str
    sha256: str
    path: Path

    def notes(self, *, arc_bridges=None):
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"chart digest differs from the catalog: {self.path}")
        return join_arc_chains(parse_aff(data.decode("utf-8-sig"), arc_bridges=arc_bridges))


def load_charts(path):
    root = path.resolve().parent
    rows = json.loads(path.read_text(encoding="utf-8"))["charts"]
    result = {}
    for row in rows:
        chart = row["chart"]
        if not chart.get("exported_path"):
            continue
        source = (root / chart["exported_path"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"chart path outside catalog: {source}")
        selection = f'{row["song_id"]}:{row["rating_class"]}'
        result[selection] = Chart(
            row["song_id"], row.get("title") or row["song_id"],
            f'{row["difficulty_class"]} {row["display_level"]}', chart["sha256"], source,
        )
    return result


def read_spike_codes(times, outputs, latencies):
    """Read only spikes in the elapsed symbol window."""
    codes = np.zeros((len(times), len(outputs)), dtype=np.uint8)
    for slot, (output, latency) in enumerate(zip(outputs, latencies, strict=True)):
        spikes = np.append(output, np.inf)
        first = np.searchsorted(spikes, times + latency - 0.2)
        rel = spikes[first] - times - latency
        received = (rel + latency < FRAME_MS) & (rel <= (CODE_COUNT - 1) * PHASE_STEP_MS + 0.40)
        index = np.rint(rel[received] / PHASE_STEP_MS).astype(int)
        codes[received, slot] = 1 + np.clip(index, 0, CODE_COUNT - 1)
    return codes


def repeat_symbols(codes, tracks, *, keep_frames):
    """Hold the last received symbol only while the same track is visible."""
    response = codes.copy()
    for lag in range(1, keep_frames):
        valid = (response[lag:] == 0) & (tracks[lag:] == tracks[:-lag]) & (tracks[lag:] != 0)
        response[lag:] = np.where(valid, codes[:-lag], response[lag:])
    return response


def stimulus_mask(view, pulse_frames):
    visible = view.phase_codes > 0
    if pulse_frames == 1:
        return visible
    earlier = np.zeros_like(view.phase_codes)
    earlier[1:] = np.where(view.tracks[1:] == view.tracks[:-1], view.phase_codes[:-1], 0)
    regular = np.arange(len(earlier))[:, None] % pulse_frames == 0
    return visible & ((view.phase_codes != earlier) | regular)


def _brain_features(job):
    chart, data_dir, path, mode, pulse_frames = job
    started = perf_counter()
    print(f"Simulating {chart.song_id} {chart.difficulty} [{mode}]", flush=True)
    brain = load_brain(data_dir, mode=mode)
    # The control has an identical clock and receives the same stimuli.
    calibration_brain = brain if mode == "real" else load_brain(data_dir)
    latencies = calibrate(calibration_brain, 8)
    notes = chart.notes()
    view = observe_chart(notes)
    stimulated = stimulus_mask(view, pulse_frames)
    frames, channels = np.nonzero(stimulated)
    pulses = [(float(view.times_ms[row] + (int(view.phase_codes[row, channel]) - 1) * PHASE_STEP_MS),
               int(channel)) for row, channel in zip(frames, channels, strict=True)]
    trace = brain.simulate(pulses, float(view.times_ms[-1] + FRAME_MS))
    received = read_spike_codes(view.times_ms, trace.output_spikes, latencies)
    codes = repeat_symbols(received, view.tracks, keep_frames=pulse_frames)
    stat = [trace.active_neurons, trace.total_spikes, len(pulses), int((received > 0).sum()),
            int(((received == view.phase_codes) & stimulated).sum()), view.unmatched_capacity,
            view.late_allocations]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, phase_codes=view.phase_codes, response_codes=codes,
                            times_ms=view.times_ms, positions=view.positions, surfaces=view.surfaces,
                            tracks=view.tracks, active_label=view.active_label,
                            position_label=view.position_label, statistics=stat, latencies=latencies)
    temporary.replace(path)
    print(f"{chart.song_id} {chart.difficulty} [{mode}]: {len(notes)} gestures, "
          f"{stat[0]} active neurons, {100*stat[4]/max(1,stat[2]):.1f}% phase codes recovered, "
          f"{perf_counter()-started:.1f}s", flush=True)
    return path


def feature_path(root, chart, mode, pulse_frames=1):
    cadence = f"-period-{pulse_frames}" if pulse_frames != 1 else ""
    return root / f"v{VERSION}-{SOURCE_REVISION[:10]}-{mode}{cadence}-{chart.sha256}.npz"


def cache_features(args):
    chart_list = load_charts(args.catalog)
    charts = [chart_list[key] for key in args.chart]
    jobs = []
    for chart in charts:
        output = feature_path(args.cache, chart, args.mode, args.pulse_frames)
        if not output.is_file():
            jobs.append((chart, args.data_dir, output, args.mode, args.pulse_frames))
    if args.jobs == 1:
        for job in jobs:
            _brain_features(job)
    elif jobs:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            tuple(executor.map(_brain_features, jobs))


def phase_history(codes, tracks):
    """Pack only available readout symbols from the current tracked gesture."""
    history = codes.astype(np.int32)
    for lag in range(1, SPIKE_HISTORY):
        past = np.zeros_like(codes)
        past[lag:] = np.where(tracks[lag:] == tracks[:-lag], codes[:-lag], 0)
        history += past.astype(np.int32) * (CODE_COUNT + 1) ** lag
    return history


def _phase_design():
    count = CODE_COUNT + 1
    keys = np.arange(count**SPIKE_HISTORY)
    symbols = (keys[:, None] // count ** np.arange(SPIKE_HISTORY)) % count
    return np.column_stack((np.ones(len(keys)), np.eye(count)[symbols].reshape(len(keys), -1)))


def _sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def padded_active(capture, lead_frames, tail_frames):
    """Provide training targets with a small approach and release margin."""
    active = capture["active_label"]
    tracks = capture["tracks"]
    wanted = active.copy()
    for lag in range(1, lead_frames + 1):
        wanted[:-lag] |= active[lag:] & (tracks[:-lag] == tracks[lag:])
    for lag in range(1, tail_frames + 1):
        wanted[lag:] |= active[:-lag] & (tracks[lag:] == tracks[:-lag])
    return wanted


def fit_phase(training, *, lead_frames=0, tail_frames=0):
    design = _phase_design()
    rows = len(design)
    count, active = np.zeros(rows), np.zeros(rows)
    for capture in training:
        visible = capture["tracks"] > 0
        keys = phase_history(capture["response_codes"], capture["tracks"])[visible]
        count += np.bincount(keys, minlength=rows)
        wanted = padded_active(capture, lead_frames, tail_frames)
        active += np.bincount(keys, weights=wanted[visible], minlength=rows)
    if not count.sum() or not active.sum() or not (count - active).sum():
        raise ValueError("training requires both active and inactive visible tracks")
    observed = count > 0
    values = design[observed]
    weights = count[observed]
    positives = active[observed]
    coefficients = np.zeros(values.shape[1])
    ridge = np.eye(values.shape[1]) * 3.
    ridge[0, 0] = 1e-6
    for _ in range(25):
        probability = _sigmoid(values @ coefficients)
        uncertainty = np.maximum(probability * (1 - probability), 1e-8)
        hessian = values.T @ ((weights * uncertainty)[:, None] * values) + ridge
        gradient = values.T @ (weights * probability - positives) + ridge @ coefficients
        step = np.linalg.solve(hessian, gradient)
        step /= max(1., np.max(np.abs(values @ step)) / 3.)
        coefficients -= step
        if np.linalg.norm(step) < 1e-6:
            break
    return _sigmoid(design @ coefficients)


def position_design(positions, tracks):
    """Derive current velocity and its change from the observed track history."""
    one_step = np.zeros_like(positions)
    one_step[1:] = np.where((tracks[1:] == tracks[:-1])[..., None],
                            positions[1:] - positions[:-1], 0)
    two_steps = np.zeros_like(positions)
    two_steps[2:] = np.where((tracks[2:] == tracks[:-2])[..., None],
                             (positions[2:] - positions[:-2]) / 2, 0)
    return np.concatenate((one_step, two_steps), axis=-1)


def fit_position(training):
    normal = np.eye(4) * 0.003
    cross = np.zeros((4, 2))
    for capture in training:
        active = (capture["surfaces"] != FLOOR) & capture["active_label"]
        design = position_design(capture["positions"], capture["tracks"])[active].astype(float)
        delta = (capture["position_label"] - capture["positions"])[active]
        normal += design.T @ design
        cross += design.T @ delta
    return np.linalg.solve(normal, cross)


def probabilities(capture, table, mode):
    tracks = capture["tracks"]
    codes = capture["phase_codes"] if mode == "direct" else capture["response_codes"]
    history = phase_history(codes, tracks)
    return np.where((tracks > 0) & (history > 0), table[history], 0.)


def band_rule(capture):
    codes = capture["phase_codes"]
    tracks = capture["tracks"]
    previous = np.zeros_like(codes)
    previous[1:] = np.where(tracks[1:] == tracks[:-1], codes[:-1], 0)
    active = (codes == 4) | (codes == 5) | ((codes == 3) & (previous == 3))
    active |= (codes == 6) & (previous >= 3) & (previous <= 5)
    return active.astype(float)


def predicted_positions(capture, coefficients):
    current = capture["positions"]
    correction = position_design(current, capture["tracks"]) @ coefficients
    return current + np.where((capture["surfaces"] != FLOOR)[..., None], correction, 0)


def emit_touches(capture, probability, xy, *, on, off, patience):
    """Emit one independent contact per assigned track at actual decision times."""
    times = capture["times_ms"]
    surfaces = capture["surfaces"]
    tracks = capture["tracks"]
    events = []
    for slot in range(tracks.shape[1]):
        prev_track, started, active, quiet = 0, False, False, 0
        last_xy, previous_surface, down_time = None, None, None
        pointer = slot + 1
        for frame in np.flatnonzero((tracks[:, slot] > 0)
                                    | np.r_[False, tracks[:-1, slot] > 0]):
            when = int(times[frame] + FRAME_MS)
            track = tracks[frame, slot]
            if track != prev_track:
                if active:
                    events.append(TouchEvent(when, pointer, "up", *last_xy, previous_surface))
                prev_track, started, active, quiet = track, False, False, 0
            if not track:
                continue
            point = tuple(map(float, xy[frame, slot]))
            surface = "floor" if surfaces[frame, slot] == FLOOR else "sky"
            level = probability[frame, slot]
            if not started and level >= on:
                events.append(TouchEvent(when, pointer, "down", *point, surface))
                started, active, down_time = True, True, when
                last_xy, previous_surface = point, surface
            elif active:
                quiet = quiet + 1 if level < off else 0
                if quiet >= patience and when - down_time >= 15:
                    events.append(TouchEvent(when, pointer, "up", *last_xy, surface))
                    active = False
                elif max(abs(a - b) for a, b in zip(point, last_xy)) >= 1 / 128:
                    events.append(TouchEvent(when, pointer, "move", *point, surface))
                    last_xy = point
        if active:
            events.append(TouchEvent(int(times[-1] + 2 * FRAME_MS), pointer,
                                     "up", *last_xy, previous_surface))
    return tuple(sorted(events, key=lambda event: (event.t_ms, event.phase != "up", event.contact_id)))


def read_capture(cache, chart, mode, pulse_frames):
    with np.load(feature_path(cache, chart, mode, pulse_frames), allow_pickle=False) as saved:
        return dict(saved)


def select_thresholds(validation, table, position):
    prepared = [(notes, capture, probabilities(capture, table, "real"),
                 predicted_positions(capture, position)) for notes, capture in validation]

    def quality(settings):
        scores = [score_mixed(notes, emit_touches(capture, values, coordinates, **settings))
                  for notes, capture, values, coordinates in prepared]
        matched = sum(score["complete"] for score in scores)
        total = sum(score["targets"] + score["presses"] for score in scores)
        joints = sum(group["complete"] for score in scores for group in score["overlaps_by_fingers"].values())
        return 2 * matched / total, joints, -sum(score["onset_p95_abs_ms"] or 0 for score in scores)

    candidates = [dict(on=on, off=off, patience=patience)
                  for on in (.25, .45, .65)
                  for off, patience in ((.14, 3), (.30, 2))]
    return max((quality(settings), -index, settings) for index, settings in enumerate(candidates)
               if settings["off"] <= settings["on"])


def onset_delays(history, tracks, notes, model):
    delay_table, sustain_margin_ms = model
    ordered = sorted(notes, key=lambda n: n.start_ms)
    # The current track exposes its AFF object type. Its exact start and end
    # times never enter the delay lookup.
    sustained = np.array([False] + [n.kind in ("arc", "hold") for n in ordered])
    return np.maximum(0, delay_table[history] - sustain_margin_ms * sustained[tracks])


def time_onsets(events, times, delays):
    """Schedule gated DOWNs, retaining the latest available position until due."""
    pending = {}
    output = []
    for event in events:
        slot = event.contact_id
        down = pending.get(slot)
        if down is not None:
            if event.t_ms < down.t_ms or (event.t_ms == down.t_ms and event.phase == "up"):
                if event.phase == "move":
                    pending[slot] = replace(down, x=event.x, y=event.y)
                elif event.phase == "up":
                    del pending[slot]
                else:
                    raise ValueError("repeated DOWN before the pending contact")
                continue
            output.append(pending.pop(slot))
        if event.phase == "down":
            frame = int(np.searchsorted(times, event.t_ms - FRAME_MS))
            delay = int(delays[frame, slot - 1])
            pending[slot] = replace(event, t_ms=event.t_ms + delay)
        else:
            output.append(event)
    output.extend(pending.values())
    return tuple(sorted(output, key=lambda e: (e.t_ms, e.phase != "up", e.contact_id)))


def evaluate(chart, capture, table, position, settings, mode, *, motion=None, onset_model=None):
    notes = chart.notes()
    if mode == "rule":
        values = band_rule(capture)
        xy = capture["positions"]
        settings = dict(on=.5, off=.5, patience=1)
    else:
        values = probabilities(capture, table, mode)
        xy = (motion.predict(capture["positions"], capture["tracks"]) if motion is not None
              else predicted_positions(capture, position))
    events = emit_touches(capture, values, xy, **settings)
    if onset_model is not None and mode != "rule":
        codes = capture["phase_codes"] if mode == "direct" else capture["response_codes"]
        history = phase_history(codes, capture["tracks"])
        delays = onset_delays(history, capture["tracks"], notes, onset_model)
        events = time_onsets(events, capture["times_ms"], delays)
    score = score_mixed(notes, events)
    duration = int(capture["times_ms"][-1])
    score["false_per_minute"] = score["false"] * 60000 / duration
    score["mode"] = mode
    return score, events


def fit_onset_delays(training, validation, table, position, settings):
    """Learn remaining time at the first accepted spike history from training AFFs."""
    def gated_charts(episodes):
        for notes, cap in episodes:
            history = phase_history(cap["response_codes"], cap["tracks"])
            events = emit_touches(cap, probabilities(cap, table, "real"),
                                  predicted_positions(cap, position), **settings)
            yield notes, events, cap["times_ms"], history, cap["tracks"]

    samples = {}
    for notes, events, times, history, tracks in gated_charts(training):
        ordered = sorted(notes, key=lambda n: n.start_ms)
        for event in events:
            if event.phase == "down":
                frame = int(np.searchsorted(times, event.t_ms - FRAME_MS))
                slot = event.contact_id - 1
                note = ordered[tracks[frame, slot] - 1]
                samples.setdefault(history[frame, slot], []).append(note.start_ms - event.t_ms)
    if not samples:
        raise ValueError("onset training requires gated DOWNs")
    count = len(table)
    all_delays = np.concatenate(list(samples.values()))
    candidates = [("original", np.zeros(count, dtype=int))]
    for quantile in (.25, .5):
        fallback = round(float(np.quantile(all_delays, quantile)))
        delays = np.full(count, fallback)
        candidates.append((f"constant_q{quantile}", np.clip(delays, 0, PREVIEW_MS)))
        for key, values in samples.items():
            if len(values) >= 8:
                delays[key] = round(float(np.quantile(values, quantile)))
        candidates.append((f"spike_history_q{quantile}", np.clip(delays, 0, PREVIEW_MS)))

    prepared = list(gated_charts(validation))

    def quality(candidate):
        complete = extra = tight = total_error = 0
        for notes, events, times, history, tracks in prepared:
            delays = onset_delays(history, tracks, notes, (candidate[1], FRAME_MS))
            score = score_mixed(notes, time_onsets(events, times, delays))
            complete += score["complete"]
            extra += score["false"]
            for row in score["details"]:
                if row["matched"]:
                    error = abs(row["down_ms"] - row["start_ms"])
                    tight += int(error <= FRAME_MS)
                    total_error += error
        return complete, -extra, tight, -total_error

    return max(candidates, key=quality)


def load_split(path, available):
    requested = json.loads(path.read_text(encoding="utf-8"))
    assignments = {}
    songs_seen, hashes_seen = set(), set()
    for group in ("train", "validation", "test"):
        charts = [available[key] for key in requested[group]]
        songs = {chart.song_id for chart in charts}
        hashes = {chart.sha256 for chart in charts}
        if not charts or len(hashes) != len(charts) or songs & songs_seen or hashes & hashes_seen:
            raise ValueError("splits must be populated and disjoint by song and chart digest")
        songs_seen.update(songs)
        hashes_seen.update(hashes)
        assignments[group] = charts
    return assignments


def train(args):
    assignments = load_split(args.split, load_charts(args.catalog))
    training = [read_capture(args.cache, chart, "real", args.pulse_frames)
                for chart in assignments["train"]]
    position = fit_position(training)
    validation = [(chart.notes(), read_capture(args.cache, chart, "real", args.pulse_frames))
                  for chart in assignments["validation"]]
    candidates = []
    for lead, tail in ((0, 0), (1, 1), (2, 2), (3, 2)):
        fitted = fit_phase(training, lead_frames=lead, tail_frames=tail)
        quality, _, settings = select_thresholds(validation, fitted, position)
        candidates.append((quality, -lead, -tail, settings, fitted))
    _, lead, tail, settings, table = max(candidates, key=lambda row: row[:3])
    onset_model = None
    if args.precise_onsets:
        labelled = [(c.notes(), cap) for c, cap in zip(assignments["train"], training, strict=True)]
        onset_method, delays = fit_onset_delays(labelled, validation, table, position, settings)
        onset_model = delays, FRAME_MS
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "readout.npz").open("wb") as file:
        extra = {"onset_delay_ms": onset_model[0]} if onset_model is not None else {}
        np.savez_compressed(file, table=table, position=position, **extra)
    config = dict(version=2 if onset_model is not None else VERSION, brain_revision=SOURCE_REVISION,
                  split={group: [dict(song_id=c.song_id, difficulty=c.difficulty, sha256=c.sha256)
                                 for c in charts] for group, charts in assignments.items()},
                  frame_ms=FRAME_MS, preview_ms=PREVIEW_MS, position_grid=POSITION_GRID,
                  phase_step_ms=PHASE_STEP_MS, history_frames=SPIKE_HISTORY, pulse_frames=args.pulse_frames,
                  training_onset_margin_ms=-lead * FRAME_MS, training_release_margin_ms=-tail * FRAME_MS,
                  channel_pairs=[[str(source), str(target)] for source, target in CHANNELS],
                  settings=settings, coordinate_space="AFF chart space")
    if onset_model is not None:
        config["onset_method"] = onset_method
        config["sustain_margin_ms"] = onset_model[1]
    write_json(args.out / "checkpoint.json", config)
    reports = {}
    for group in ("validation", "test"):
        reports[group] = []
        for chart in assignments[group]:
            capture = read_capture(args.cache, chart, "real", args.pulse_frames)
            modes = ["real", "rule", "direct"]
            controls = {}
            if group == "test":
                for mode in MODES[1:]:
                    if feature_path(args.cache, chart, mode, args.pulse_frames).is_file():
                        controls[mode] = read_capture(args.cache, chart, mode, args.pulse_frames)
                        modes.append(mode)
            evaluations = {}
            for mode in modes:
                result, events = evaluate(chart, controls.get(mode, capture), table, position,
                                          settings, mode, onset_model=onset_model)
                evaluations[mode] = result
                if mode == "real":
                    # Chart-space events deliberately use a separate format so
                    # screen injectors cannot mistake this for a device trace.
                    name = f"{chart.song_id}-{chart.difficulty.split()[0]}.json"
                    write_json(args.out / name, dict(format="flywire-chart-space",
                               chart_sha256=chart.sha256, events=[asdict(event) for event in events]))
            stats = dict(zip(("active_neurons", "total_spikes", "input_pulses", "output_symbols",
                              "recovered_codes", "dropped_capacity", "late_allocations"),
                             map(int, capture["statistics"]), strict=True))
            reports[group].append(dict(song_id=chart.song_id, title=chart.title,
                                       difficulty=chart.difficulty, sha256=chart.sha256,
                                       statistics=stats, evaluations=evaluations))
            print(f"{group} {chart.title} {chart.difficulty}: " + ", ".join(
                f"{mode} {row['complete']}/{row['targets']}, {row['false']} extra"
                for mode, row in evaluations.items()), flush=True)
    write_json(args.out / "report.json", dict(config=config, **reports))


def replay(args):
    chart = load_charts(args.catalog)[args.chart]
    config = json.loads((args.model / "checkpoint.json").read_text(encoding="utf-8"))
    expected = dict(brain_revision=SOURCE_REVISION, frame_ms=FRAME_MS,
                    preview_ms=PREVIEW_MS, position_grid=POSITION_GRID,
                    phase_step_ms=PHASE_STEP_MS, history_frames=SPIKE_HISTORY)
    if config.get("version") not in (VERSION, 2) or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint is incompatible with the current observation encoder")
    model = args.model / "readout.npz"
    with np.load(model, allow_pickle=False) as saved:
        table, position = saved["table"], saved["position"]
        onset_model = None
        if config["version"] == 2:
            delays = saved["onset_delay_ms"] if "onset_delay_ms" in saved else None
            margin = config.get("sustain_margin_ms", 0)
            if (delays is None or delays.shape != ((CODE_COUNT + 1)**SPIKE_HISTORY,)
                    or not np.issubdtype(delays.dtype, np.integer)
                    or not np.all((0 <= delays) & (delays <= PREVIEW_MS))
                    or type(margin) is not int or not 0 <= margin <= PREVIEW_MS):
                raise ValueError("invalid onset readout checkpoint")
            onset_model = delays, margin
    pulse_frames = config.get("pulse_frames", 1)
    cache_path = feature_path(args.cache, chart, "real", pulse_frames)
    if not cache_path.is_file():
        _brain_features((chart, args.data_dir, cache_path, "real", pulse_frames))
    capture = read_capture(args.cache, chart, "real", pulse_frames)
    motion = None
    motion_source = None
    if args.motion_network:
        encoded = args.motion_network.read_bytes()
        motion = MotionNetwork.from_checkpoint(json.loads(encoded), frozen=args.frozen_motion)
        motion_source = dict(checkpoint_sha256=hashlib.sha256(encoded).hexdigest(),
                             frozen=args.frozen_motion, graph_sha256=motion.metadata["graph_sha256"])
    score, events = evaluate(chart, capture, table, position, config["settings"], "real",
                             motion=motion, onset_model=onset_model)
    if motion is not None:
        score["motion_network"] = motion_source
    binding = None
    if args.binding_model:
        model = json.loads(args.binding_model.read_text(encoding="utf-8"))
        logical_count = len(events)
        bridges = [] if getattr(args, "continue_arc_bridges", False) else None
        notes = chart.notes(arc_bridges=bridges)
        events, joins = bind_contacts(notes, events, capture, model, arc_bridges=bridges,
                                      continue_rounded_x=getattr(args, "continue_rounded_x", False),
                                      continue_two_ms_gaps=getattr(args, "continue_two_ms_gaps", False),
                                      continue_arc_ends=getattr(args, "continue_arc_ends", False))
        binding = dict(model_sha256=hashlib.sha256(args.binding_model.read_bytes()).hexdigest(),
                       logical_phases=logical_count, physical_phases=len(events), joins=joins)
        score["score_scope"] = "logical chart objects before physical contact binding"
        score["physical_binding"] = binding
    arc_hold = None
    if getattr(args, "arc_hold_readout", None):
        encoded = args.arc_hold_readout.read_bytes()
        decisions = arc_hold_decisions(events, json.loads(encoded))
        transformed = []
        recognised = 0
        for _, output, _, active in decisions:
            recognised += int(active)
            if output is not None:
                transformed.append(output)
        arc_hold = dict(model_sha256=hashlib.sha256(encoded).hexdigest(),
                        recognised_samples=recognised, input_phases=len(events), output_phases=len(transformed))
        events = transformed
        score["arc_hold_readout"] = arc_hold
        score["score_scope"] = "logical chart objects before physical contact binding and arc hold readout"
    screen_trace = None
    if args.screen_trace:
        text = chart.path.read_text(encoding="utf-8-sig")
        mapping = ScreenMap(**json.loads(args.map.read_text(encoding="utf-8"))) if args.map else ScreenMap()
        wide = None
        if args.wide_camera_16x9:
            from .wide_projection import project_wide_16x9
            screen_events, wide = project_wide_16x9(text, events, mapping)
        else:
            parse_aff(text, fixed_projection=True)
            screen_events = []
            for event in events:
                x, y = mapping.project(event.surface, event.x, event.y, context=f"contact at {event.t_ms:g} ms")
                screen_events.append(replace(event, x=x, y=y))
        _validate_events(screen_events)
        screen_trace = dict(version=1, screen_map=asdict(mapping), report=dict(
            chart=str(chart.path), chart_sha256=chart.sha256, audio_offset_ms=parse_audio_offset(text),
            event_clock="chart_ms", flywire_revision=SOURCE_REVISION),
            events=[asdict(event) for event in screen_events])
        if binding is not None:
            screen_trace["report"]["physical_binding"] = binding
        if wide is not None:
            screen_trace["report"]["wide_projection"] = wide
        if motion_source is not None:
            screen_trace["report"]["motion_network"] = motion_source
        if arc_hold is not None:
            screen_trace["report"]["arc_hold_readout"] = arc_hold
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "report.json", score)
    trace = dict(format="flywire-chart-space", chart_sha256=chart.sha256,
                 events=[asdict(event) for event in events])
    if motion_source is not None:
        trace["motion_network"] = motion_source
    if arc_hold is not None:
        trace["arc_hold_readout"] = arc_hold
    write_json(args.out / "touch-trace.json", trace)
    if screen_trace is not None:
        write_json(args.out / "screen-trace.json", screen_trace)
    print(f"{chart.title} {chart.difficulty}: {score['complete']}/{score['targets']} complete")


def train_bindings(args):
    split = load_split(args.split, load_charts(args.catalog))
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, fit_bindings(split["train"], include_floor_taps=args.include_floor_taps))


def train_motion(args):
    split = load_split(args.split, load_charts(args.catalog))
    if args.out.exists():
        raise FileExistsError(args.out)
    provenance = select_circuits(args.data_dir)
    training = (asdict(observe_chart(chart.notes())) for chart in split["train"])
    currents = fit_currents(training)
    model = dict(version=MOTION_VERSION, frame_ms=FRAME_MS, **provenance,
                 trained_currents=currents.tolist(),
                 split={group: [dict(song_id=chart.song_id, sha256=chart.sha256) for chart in charts]
                        for group, charts in split.items()})
    MotionNetwork.from_checkpoint(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, model)


def compare_motion(args):
    charts = load_charts(args.catalog)
    data = json.loads(args.motion_network.read_bytes())
    models = {mode: MotionNetwork.from_checkpoint(data, frozen=(mode == "frozen"))
              for mode in ("frozen", "trained")}
    with np.load(args.model / "readout.npz", allow_pickle=False) as old:
        positions = old["position"]
    report = {"frame_ms": FRAME_MS, "position_space": "AFF", "charts": {}}
    for key in args.chart:
        chart = charts[key]
        notes = chart.notes()
        capture = asdict(observe_chart(notes))
        source = capture["positions"], capture["tracks"]
        spikes = {mode: model.spike_times(*source) for mode, model in models.items()}
        choices = {mode: model.decode(spikes[mode]) for mode, model in models.items()}
        choices["legacy"] = predicted_positions(capture, positions)
        scores = {mode: summarize_errors(motion_errors(capture, xy, notes))
                  for mode, xy in choices.items()}
        active = capture["tracks"] > 0
        latencies = {mode: dict(output_spikes=int(2 * active.sum()),
                                latency_range_ms=[float(s[active].min()), float(s[active].max())],
                                sha256=hashlib.sha256(s[active].astype("<f8").tobytes()).hexdigest())
                     for mode, s in spikes.items() if active.any()}
        report["charts"][key] = dict(title=chart.title, difficulty=chart.difficulty,
                                    sha256=chart.sha256, metrics=scores, spike_latency=latencies)
    report["motion_network_sha256"] = hashlib.sha256(args.motion_network.read_bytes()).hexdigest()
    report["legacy_model_sha256"] = hashlib.sha256((args.model / "readout.npz").read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    cache = commands.add_parser("cache", help="run FlyWire and cache whole-chart observations")
    cache.add_argument("--catalog", required=True, type=Path)
    cache.add_argument("--cache", required=True, type=Path)
    cache.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    cache.add_argument("--chart", required=True, nargs="+")
    cache.add_argument("--mode", choices=MODES, default="real")
    cache.add_argument("--jobs", type=int, default=1)
    cache.add_argument("--pulse-frames", type=int, choices=(1, 3), default=3)
    cache.set_defaults(run=cache_features)
    fit = commands.add_parser("train", help="fit and evaluate a whole-song split")
    fit.add_argument("--catalog", required=True, type=Path)
    fit.add_argument("--cache", required=True, type=Path)
    fit.add_argument("--split", required=True, type=Path)
    fit.add_argument("--out", required=True, type=Path)
    fit.add_argument("--pulse-frames", type=int, choices=(1, 3), default=3)
    fit.add_argument("--precise-onsets", action="store_true",
                     help="train a separate spike readout for DOWN timing and select it on validation songs")
    fit.set_defaults(run=train)
    bind = commands.add_parser("train-bindings", help="fit physical fingertip sharing on training songs")
    bind.add_argument("--catalog", required=True, type=Path)
    bind.add_argument("--split", required=True, type=Path)
    bind.add_argument("--out", required=True, type=Path)
    bind.add_argument("--include-floor-taps", action="store_true",
                      help="also fit the experimental readout for floor taps at arc heads")
    bind.set_defaults(run=train_bindings)
    motion = commands.add_parser("train-motion", help="train signed synapses in a FlyWire motion subgraph")
    motion.add_argument("--catalog", required=True, type=Path)
    motion.add_argument("--split", required=True, type=Path)
    motion.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    motion.add_argument("--out", required=True, type=Path)
    motion.set_defaults(run=train_motion)
    compare = commands.add_parser("compare-motion", help="measure position error with a fixed spike decoder")
    compare.add_argument("--catalog", required=True, type=Path)
    compare.add_argument("--chart", nargs="+", required=True)
    compare.add_argument("--motion-network", required=True, type=Path)
    compare.add_argument("--model", required=True, type=Path, help="existing mixed-training checkpoint directory")
    compare.add_argument("--out", required=True, type=Path)
    compare.set_defaults(run=compare_motion)
    play = commands.add_parser("replay", help="evaluate a frozen chart-space model")
    play.add_argument("--catalog", required=True, type=Path)
    play.add_argument("--chart", required=True)
    play.add_argument("--cache", required=True, type=Path)
    play.add_argument("--model", required=True, type=Path)
    play.add_argument("--out", required=True, type=Path)
    play.add_argument("--data-dir", type=Path, default=Path("data/flywire"))
    play.add_argument("--screen-trace", action="store_true",
                      help="also export validated normalized touches for static playfields")
    play.add_argument("--map", type=Path, help="JSON screen calibration used by --screen-trace")
    play.add_argument("--binding-model", type=Path, help="trained contact sharing for hold tails and floor/sky taps at arc heads")
    play.add_argument("--continue-arc-ends", action="store_true",
                      help="keep a physical finger across unique same-colour endpoints overlapping by 1 ms")
    play.add_argument("--continue-two-ms-gaps", action="store_true",
                      help="keep an active finger across unique same-colour arc endpoints separated by 2 ms")
    play.add_argument("--continue-arc-bridges", action="store_true",
                      help="keep the active finger across an explicit zero-duration coloured AFF connector")
    play.add_argument("--continue-rounded-x", action="store_true",
                      help="continue isolated same-height arc joints differing by one hundredth on the AFF x axis")
    play.add_argument("--arc-hold-readout", type=Path,
                      help="apply a trained lateral hold readout to gated sky contacts")
    play.add_argument("--motion-network", type=Path, help="decode touch positions from the motion circuit's spikes")
    play.add_argument("--frozen-motion", action="store_true", help="restore the motion circuit's initial synaptic currents")
    play.add_argument("--wide-camera-16x9", action="store_true",
                      help="project the built-in enwidencamera transition on a calibrated 16:9 touch plane")
    play.set_defaults(run=replay)
    options = parser.parse_args(argv)
    if getattr(options, "map", None) and not options.screen_trace:
        parser.error("--map requires --screen-trace")
    if getattr(options, "wide_camera_16x9", False) and not (options.screen_trace and options.map):
        parser.error("--wide-camera-16x9 requires --screen-trace and --map")
    if getattr(options, "frozen_motion", False) and not options.motion_network:
        parser.error("--frozen-motion requires --motion-network")
    if getattr(options, "continue_arc_ends", False) and not options.binding_model:
        parser.error("--continue-arc-ends requires --binding-model")
    if getattr(options, "continue_two_ms_gaps", False) and not options.binding_model:
        parser.error("--continue-two-ms-gaps requires --binding-model")
    if getattr(options, "continue_arc_bridges", False) and not options.binding_model:
        parser.error("--continue-arc-bridges requires --binding-model")
    if getattr(options, "continue_rounded_x", False) and not options.binding_model:
        parser.error("--continue-rounded-x requires --binding-model")
    try:
        options.run(options)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
