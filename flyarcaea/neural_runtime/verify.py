"""Cross-checks for the incremental runtime.

Every mode is checked twice against the unmodified offline
``Brain.simulate``: the isolated calibration pulse fixture and the full demo
chart fixture.  The contact gate is then checked against ``controller.decode``
for the real graph, and against the expected zero-contact behaviour of the
target-permuted and silenced controls.  This module never touches a device.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Iterable

from ..brain import CHANNELS, MODES, SOURCE_REVISION, Brain, SpikeTrace
from ..chart import Note, load_aff
from ..controller import (
    RESPONSE_WINDOW_MS,
    ScreenMap,
    calibrate as offline_calibrate,
    decode,
    observations,
    prepare,
    stimulate,
)
from .contact import ContactGate, Observation
from .runtime import CalibrationError, NeuralRuntime, open_runtime


def _trace_summary(trace: SpikeTrace) -> dict[str, object]:
    return {
        "output_spikes_by_channel": [len(times) for times in trace.output_spikes],
        "total_spikes": trace.total_spikes,
        "active_neurons": trace.active_neurons,
    }


def _trace_exact(left: SpikeTrace, right: SpikeTrace) -> bool:
    return (
        left.output_spikes == right.output_spikes
        and left.total_spikes == right.total_spikes
        and left.active_neurons == right.active_neurons
    )


def _first_response(spikes: Iterable[float], start: float, stop: float) -> float | None:
    for spike in spikes:
        if start <= spike <= stop:
            return spike
        if spike > stop:
            break
    return None


def _latencies_from_trace(
    trace: SpikeTrace,
    pulses: list[tuple[float, int]],
    channels: int,
    window_ms: float = RESPONSE_WINDOW_MS,
) -> tuple[float, ...]:
    delays: list[list[float]] = [[] for _ in range(channels)]
    for time_ms, channel in pulses:
        spike = _first_response(trace.output_spikes[channel], time_ms, time_ms + window_ms)
        if spike is not None:
            delays[channel].append(spike - time_ms)
    unresponsive = [
        str(channel) for channel, values in enumerate(delays) if len(values) < 2
    ]
    if unresponsive:
        raise CalibrationError(
            "Offline calibration did not find reliable readout spikes on channels "
            + ", ".join(unresponsive)
        )
    return tuple(round(median(values), 1) for values in delays)


def _calibration_pulses(channels: int, trials: int = 3) -> list[tuple[float, int]]:
    return [
        (100.0 + (trial * channels + channel) * 160.0, channel)
        for trial in range(trials)
        for channel in range(channels)
    ]


def _offline_chart(brain: Brain, latencies: tuple[float, ...], notes: tuple[Note, ...], move_ms: float):
    cues = prepare(notes, latencies)
    stimuli = observations(cues, move_ms)
    trace, preroll = stimulate(brain, stimuli)
    events, decoded = decode(cues, stimuli, trace, preroll, ScreenMap())
    return cues, stimuli, trace, preroll, events, decoded


def _pulses_from_stimuli(stimuli, preroll: float) -> list[tuple[float, int]]:
    return [(round(stimulus.cue_ms + preroll, 1), stimulus.channel) for stimulus in stimuli]


def verify(
    data_dir: Path | str,
    chart_path: Path | str,
    *,
    modes: Iterable[str] = MODES,
    channels: int = 8,
    move_ms: float = 1000 / 60,
) -> dict[str, object]:
    """Run all mode, convergence, gate, and real-time checks."""
    data_dir = Path(data_dir)
    chart_path = Path(chart_path)
    modes = tuple(modes)
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        raise ValueError(f"Unknown modes: {', '.join(unknown)}")
    if not chart_path.is_file():
        raise FileNotFoundError(f"Chart fixture {chart_path} is missing")
    notes = load_aff(chart_path)
    if not notes:
        raise ValueError("The chart fixture has no playable notes")

    failures: list[str] = []
    report: dict[str, object] = {
        "version": 1,
        "flywire_revision": SOURCE_REVISION,
        "data_dir": str(data_dir.resolve()),
        "chart": str(chart_path.resolve()),
        "modes": {},
        "failures": failures,
        "ok": False,
    }
    modes_report: dict[str, object] = report["modes"]  # type: ignore[assignment]

    real_latencies: tuple[float, ...] | None = None
    for mode in modes:
        runtime = open_runtime(data_dir, mode=mode)
        brain = runtime.brain
        mode_report: dict[str, object] = {}
        modes_report[mode] = mode_report

        # 1. Isolated calibration pulses: exact offline/runtime convergence.
        calibration_pulses = _calibration_pulses(channels)
        calibration_end = calibration_pulses[-1][0] + RESPONSE_WINDOW_MS + 1.0
        started = perf_counter()
        offline_trace = brain.simulate(calibration_pulses, calibration_end)
        offline_seconds = perf_counter() - started
        runtime.reset()
        started = perf_counter()
        runtime_trace = runtime.run_pulses(calibration_pulses, calibration_end)
        calibration_runtime_seconds = perf_counter() - started
        calibration_exact = _trace_exact(offline_trace, runtime_trace)
        if not calibration_exact:
            failures.append(f"{mode}: calibration-pulse trace differs from Brain.simulate")
        mode_report["calibration_fixture"] = {
            "exact": calibration_exact,
            "offline": _trace_summary(offline_trace),
            "runtime": _trace_summary(runtime_trace),
            "offline_seconds": round(offline_seconds, 3),
            "runtime_seconds": round(calibration_runtime_seconds, 3),
        }

        try:
            offline_latencies = _latencies_from_trace(
                offline_trace, calibration_pulses, channels
            )
        except CalibrationError as error:
            offline_latencies = None
            mode_report["offline_calibration"] = {"ok": False, "error": str(error)}
        else:
            mode_report["offline_calibration"] = {
                "ok": True,
                "latencies": list(offline_latencies),
            }

        try:
            measured_latencies = runtime.calibrate(channels)
        except CalibrationError as error:
            mode_report["runtime_calibration"] = {"ok": False, "error": str(error)}
            if mode == "real":
                failures.append(f"real: runtime calibration failed: {error}")
        else:
            mode_report["runtime_calibration"] = {
                "ok": True,
                "latencies": list(measured_latencies),
            }
            if mode != "real":
                failures.append(
                    f"{mode}: control unexpectedly calibrated on the isolated fixture"
                )
            if offline_latencies is not None and measured_latencies != offline_latencies:
                failures.append(
                    f"{mode}: runtime latencies {measured_latencies} differ from "
                    f"offline latencies {offline_latencies}"
                )
            if mode == "real":
                real_latencies = measured_latencies
                try:
                    controller_latencies = offline_calibrate(brain, channels)
                except ValueError as error:
                    failures.append(f"real: controller.calibrate failed: {error}")
                else:
                    if controller_latencies != measured_latencies:
                        failures.append(
                            "real: runtime calibration differs from "
                            f"controller.calibrate {controller_latencies}"
                        )
                    mode_report["controller_calibration"] = {
                        "latencies": list(controller_latencies)
                    }

        if real_latencies is None:
            # Only reachable if real calibration failed; keep the diagnostic
            # runnable with the nominal readout scale.
            real_latencies = tuple(2.4 for _ in range(channels))
        gate_latencies = real_latencies
        if len(gate_latencies) < runtime.n_channels:
            gate_latencies = gate_latencies + (gate_latencies[-1],) * (
                runtime.n_channels - len(gate_latencies)
            )
        elif len(gate_latencies) > runtime.n_channels:
            failures.append(
                f"{mode}: {len(gate_latencies)} latencies for "
                f"{runtime.n_channels} runtime channels"
            )
            gate_latencies = gate_latencies[: runtime.n_channels]

        # 2. Incremental state preservation: schedule cues up front, then
        # advance in irregular chunks across many calls.  This must equal the
        # one-shot offline trace, not just a single long runtime call.
        incremental_pulses = [(100.0, 0), (180.0, 1), (260.0, 2)]
        incremental_end = 360.0
        offline_incremental = brain.simulate(incremental_pulses, incremental_end)
        runtime.reset()
        for time_ms, channel in incremental_pulses:
            runtime.cue(time_ms, channel)
        chunks = (0.0, 3.7, 11.2, 57.9, 99.9, 100.0, 123.4, 179.9, 180.0,
                  259.9, 260.0, 300.0, incremental_end)
        for chunk in chunks:
            runtime.advance_to(chunk)
        incremental_trace = SpikeTrace(
            runtime.output_spikes,
            runtime.total_spikes,
            runtime.active_neurons,
        )
        incremental_exact = _trace_exact(offline_incremental, incremental_trace)
        if not incremental_exact:
            failures.append(
                f"{mode}: incremental chunked advance differs from Brain.simulate"
            )
        mode_report["incremental_fixture"] = {
            "exact": incremental_exact,
            "chunks": len(chunks),
            "offline": _trace_summary(offline_incremental),
            "runtime": _trace_summary(incremental_trace),
        }

        # 3. Full demo chart: exact offline/runtime convergence.
        cues, stimuli, offline_trace, preroll, events, decoded = _offline_chart(
            brain, real_latencies, notes, move_ms
        )
        pulses = _pulses_from_stimuli(stimuli, preroll)
        chart_end = max(time_ms for time_ms, _ in pulses) + RESPONSE_WINDOW_MS + 1.0
        runtime.reset()
        started = perf_counter()
        runtime_trace = runtime.run_pulses(pulses, chart_end)
        chart_runtime_seconds = perf_counter() - started
        chart_exact = _trace_exact(offline_trace, runtime_trace)
        if not chart_exact:
            failures.append(f"{mode}: chart trace differs from Brain.simulate")
        mode_report["chart_fixture"] = {
            "exact": chart_exact,
            "pulses": len(pulses),
            "last_step_ms": chart_end,
            "offline": _trace_summary(offline_trace),
            "runtime": _trace_summary(runtime_trace),
            "runtime_seconds": round(chart_runtime_seconds, 3),
            "realtime_factor": round((chart_end / 1000.0) / chart_runtime_seconds, 3)
            if chart_runtime_seconds
            else None,
            "offline_decode": decoded,
        }
        if chart_runtime_seconds and chart_end / 1000.0 / chart_runtime_seconds < 1.0:
            failures.append(
                f"{mode}: chart runtime is slower than real time "
                f"({chart_runtime_seconds:.3f} s CPU for {chart_end / 1000.0:.3f} s sim)"
            )

        # 4. Observation -> calibrated-readout-gated contact conversion.
        runtime.reset()
        gate = ContactGate(runtime, gate_latencies)
        mapping = ScreenMap()
        for stimulus in stimuli:
            note = cues[stimulus.note_index].note
            x, y = mapping.position(note, stimulus.target_ms)
            gate.observe(
                Observation(
                    t_ms=stimulus.target_ms + preroll,
                    contact_id=stimulus.channel + 1,
                    phase=stimulus.phase,
                    x=x,
                    y=y,
                    channel=stimulus.channel,
                    cue_ms=stimulus.cue_ms + preroll,
                )
            )
        started = perf_counter()
        contacts = gate.advance_to(chart_end)
        gate_seconds = perf_counter() - started
        contact_keys = [
            (round(contact.t_ms - preroll, 3), contact.contact_id, contact.phase)
            for contact in contacts
        ]
        offline_keys = [
            (event.t_ms, event.contact_id, event.phase) for event in events
        ]
        contacts_exact = contact_keys == offline_keys
        expected_controls_zero = mode in ("shuffled", "silenced")
        if not contacts_exact:
            failures.append(
                f"{mode}: gated contacts differ from controller.decode "
                f"({len(contacts)} vs {len(events)})"
            )
        if expected_controls_zero and contacts:
            failures.append(
                f"{mode}: control emitted {len(contacts)} readout-confirmed contacts"
            )
        mode_report["contact_gate"] = {
            "exact_against_decode": contacts_exact,
            "emitted": len(contacts),
            "offline_events": len(events),
            "missed": gate.missed,
            "late_observations": gate.late_observations,
            "pending_after": gate.pending_count,
            "seconds": round(gate_seconds, 3),
        }

        # 5. State-preservation smoke check: an extra 1 ms advance must leave
        # already-recorded readout history untouched.
        history = runtime.output_spikes
        runtime.advance_ms(1.0)
        mode_report["state_preserved"] = runtime.output_spikes[: len(history)] == history

        del gate
        del runtime
        del brain

    report["ok"] = not failures
    return report


def write_report(report: dict[str, object], path: Path | str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
