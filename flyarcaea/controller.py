"""Convert chart stimuli and brain output spikes into contact events."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from statistics import median
from typing import Literal

from .chart import Note, Surface


Point = tuple[float, float]
RESPONSE_WINDOW_MS = 90.0
READOUT_TOLERANCE_MS = 3.0
TAP_MS = 24.0
REARM_MS = 6.0


@dataclass(frozen=True)
class TouchEvent:
    t_ms: float
    contact_id: int
    phase: Literal["down", "move", "up"]
    x: float
    y: float
    surface: Surface | None = None


@dataclass(frozen=True)
class ScreenMap:
    """Five normalized Android screen anchors, with y increasing down."""

    lane1: Point = (0.25, 0.84)
    lane4: Point = (0.75, 0.84)
    sky00: Point = (0.33, 0.73)
    sky10: Point = (0.67, 0.73)
    sky01: Point = (0.33, 0.45)

    def __post_init__(self):
        anchors = (self.lane1, self.lane4, self.sky00, self.sky10, self.sky01)
        if any(len(point) != 2 or any(not 0 <= v <= 1 for v in point) for point in anchors):
            raise ValueError("Screen calibration needs five (x, y) pairs in [0, 1].")

    def position(self, note: Note, t_ms: float) -> Point:
        x, y = note.position(t_ms)
        return self.project(note.surface, x, y, context=f"{note.kind} at {t_ms:g} ms")

    def project(self, surface: Surface, x: float, y: float, *, context="contact") -> Point:
        """Map AFF playfield coordinates into a normalized static viewport."""
        if surface == "floor":
            lane_fraction = (x + 0.25) / 1.5
            point = tuple(
                start + lane_fraction * (end - start)
                for start, end in zip(self.lane1, self.lane4)
            )
        elif surface == "sky":
            point = tuple(
                origin + x * (right - origin) + y * (upper - origin)
                for origin, right, upper in zip(self.sky00, self.sky10, self.sky01)
            )
        else:
            raise ValueError(f"unknown surface {surface!r}")
        if any(not 0 <= value <= 1 for value in point):
            raise ValueError(
                f"{context} projects outside the display: {point}. "
                "Check the screen calibration."
            )
        return point


@dataclass(frozen=True)
class Cue:
    note: Note
    channel: int
    t_ms: float


@dataclass(frozen=True)
class Stimulus:
    note_index: int
    channel: int
    phase: Literal["down", "move", "up"]
    target_ms: float
    cue_ms: float


def _first_response(spikes, start, stop):
    index = bisect_left(spikes, start)
    if index < len(spikes) and spikes[index] <= stop:
        return spikes[index]
    return None


def calibrate(brain, channels: int) -> tuple[float, ...]:
    """Estimate readout latency from isolated cues before exposing the chart."""
    if not 1 <= channels <= 8:
        raise ValueError("Select between 1 and 8 contact channels.")
    pulses = [
        (100.0 + (trial * channels + channel) * 160.0, channel)
        for trial in range(3)
        for channel in range(channels)
    ]
    trace = brain.simulate(pulses, pulses[-1][0] + RESPONSE_WINDOW_MS + 1)
    delays = [[] for _ in range(channels)]
    for t_ms, channel in pulses:
        spike = _first_response(trace.output_spikes[channel], t_ms, t_ms + RESPONSE_WINDOW_MS)
        if spike is not None:
            delays[channel].append(spike - t_ms)
    unresponsive = [str(channel) for channel, values in enumerate(delays) if len(values) < 2]
    if unresponsive:
        raise ValueError("Calibration did not find reliable readout spikes on channels "
                         + ", ".join(unresponsive))
    return tuple(round(median(values), 1) for values in delays)


def _release_time(note: Note) -> float:
    minimum_duration = TAP_MS if note.kind in ("tap", "arctap") else REARM_MS
    return max(note.end_ms, note.start_ms + minimum_duration)


def prepare(notes: tuple[Note, ...], latencies: tuple[float, ...]) -> tuple[Cue, ...]:
    """Reserve one neural channel per simultaneously tracked contact."""
    available = [float("-inf")] * len(latencies)
    cues = []
    for note in sorted(notes, key=lambda note: (note.start_ms, note.end_ms)):
        for channel, ready_at in enumerate(available):
            cue_at = note.start_ms - latencies[channel]
            if cue_at >= ready_at:
                available[channel] = _release_time(note) - latencies[channel] + REARM_MS
                cues.append(Cue(note, channel, cue_at))
                break
        else:
            raise ValueError(f"All {len(latencies)} channels are occupied at {note.start_ms} ms.")
    return tuple(cues)


def observations(cues: tuple[Cue, ...], move_ms: float = 1000 / 60) -> tuple[Stimulus, ...]:
    if not isfinite(move_ms) or move_ms < REARM_MS:
        raise ValueError(f"Move interval must be at least {REARM_MS:g} ms.")
    stimuli = []
    for index, cue in enumerate(cues):
        note = cue.note
        latency = note.start_ms - cue.t_ms
        end_ms = _release_time(note)
        stimuli.append(Stimulus(index, cue.channel, "down", note.start_ms, cue.t_ms))
        if note.kind == "arc":
            at = note.start_ms + move_ms
            while at <= end_ms - REARM_MS:
                stimuli.append(Stimulus(index, cue.channel, "move", at, at - latency))
                at += move_ms
        stimuli.append(Stimulus(index, cue.channel, "up", end_ms, end_ms - latency))
    return tuple(sorted(stimuli, key=lambda stimulus: stimulus.cue_ms))


def stimulate(brain, stimuli: tuple[Stimulus, ...]):
    """Run one continuous simulation, allowing overlap and cross-channel effects."""
    origin = min((stimulus.cue_ms for stimulus in stimuli), default=0)
    preroll = 100.0 - min(0, origin)
    pulses = [(round(value.cue_ms + preroll, 1), value.channel) for value in stimuli]
    end_ms = max((t_ms for t_ms, _ in pulses), default=0) + RESPONSE_WINDOW_MS + 1
    return brain.simulate(pulses, end_ms), preroll


def decode(cues, stimuli, trace, preroll, mapping: ScreenMap):
    """Emit a contact phase when its output neuron fires after the stimulus."""
    per_note = [[] for _ in cues]
    next_on_channel = {}
    missed_phases = Counter()
    for stimulus in reversed(stimuli):
        start = round(stimulus.cue_ms + preroll, 1)
        expected = stimulus.target_ms + preroll
        stop = min(expected + READOUT_TOLERANCE_MS,
                   next_on_channel.get(stimulus.channel, float("inf")))
        next_on_channel[stimulus.channel] = start - 0.05
        spike = _first_response(trace.output_spikes[stimulus.channel],
                                max(start, expected - READOUT_TOLERANCE_MS), stop)
        if spike is None:
            missed_phases[stimulus.phase] += 1
        else:
            per_note[stimulus.note_index].append((stimulus, round(spike - preroll, 3)))

    events = []
    errors = []
    phase_errors = []
    missed = Counter()
    decoded_onsets = emitted_notes = 0
    for cue, responses in zip(cues, per_note):
        note = cue.note
        responses.reverse()
        if responses and responses[0][0].phase == "down":
            decoded_onsets += 1
        if not responses or responses[0][0].phase != "down" or responses[-1][0].phase != "up":
            missed[note.kind] += 1
            continue
        emitted_notes += 1
        errors.append(round(responses[0][1] - note.start_ms, 3))
        for stimulus, t_ms in responses:
            point = mapping.position(note, stimulus.target_ms)
            events.append(TouchEvent(t_ms, cue.channel + 1, stimulus.phase, *point, surface=note.surface))
            phase_errors.append(abs(round(t_ms - stimulus.target_ms, 3)))
    events.sort(key=lambda event: event.t_ms)
    down_counts = Counter(event.phase for event in events)
    active = peak = 0
    for _, frame in groupby(events, key=lambda event: event.t_ms):
        changes = Counter(event.phase for event in frame)
        active += changes["down"] - changes["up"]
        peak = max(peak, active)
    report = {
        "notes": len(cues),
        "decoded_onsets": decoded_onsets,
        "emitted_notes": emitted_notes,
        "missed_by_kind": dict(missed),
        "stimuli_by_phase": dict(Counter(stimulus.phase for stimulus in stimuli)),
        "missed_phases": dict(missed_phases),
        "median_abs_error_ms": median(map(abs, errors)) if errors else None,
        "max_abs_error_ms": max(map(abs, errors)) if errors else None,
        "max_phase_abs_error_ms": max(phase_errors) if phase_errors else None,
        "events_by_phase": dict(down_counts),
        "max_simultaneous_contacts": peak,
        "active_neurons": trace.active_neurons,
        "total_spikes": trace.total_spikes,
    }
    return events, report
