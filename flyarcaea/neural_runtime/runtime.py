"""Stateful 0.1 ms LIF runtime over the full Eon FlyWire graph.

The arithmetic order here deliberately mirrors :meth:`flyarcaea.brain.Brain.simulate`:
one dense voltage/conductance update per 0.1 ms step, delayed synaptic delivery
through the same 18-step ring, and the same signed weights. When the state
is at rest and no cue is due, the clock can jump to the next cue without
executing the intervening steps. During integration a voltage reduction
detects steps with no spikes before allocating a threshold mask.
There is no lossy "small enough" damping, so fixture traces stay identical to
the offline simulator.
"""

from __future__ import annotations

import math
from statistics import median
from pathlib import Path
from typing import Iterable

import numpy as np

from ..brain import (
    CHANNELS,
    DT_MS,
    MODES,
    Brain,
    SpikeTrace,
    _DELAY_STEPS,
    _REFRACTORY_STEPS,
    _STIMULUS_MV,
    _TAU_CONDUCTANCE,
    _TAU_MEMBRANE,
    _THRESHOLD_MV,
    load_brain,
)


_NO_SPIKES = np.empty(0, dtype=np.intp)
_MAX_CUE_MV = float(np.finfo(np.float32).max)


class CueTooLate(ValueError):
    """A cue was requested for a step that the runtime has already integrated."""


class CalibrationError(ValueError):
    """A channel did not produce the readout spikes required for calibration."""


class NeuralRuntime:
    """A persistent whole-graph LIF simulation that the caller advances.

    ``clock_ms`` is the time of the last integrated step (0.0 before the first
    step).  ``advance_to(t)`` integrates every 0.1 ms step through ``t``,
    exactly like ``Brain.simulate`` does for its ``end_ms``.  Cue times are
    quantised with the same ``round(t / 0.1)`` used by the offline model and
    must be scheduled before that step is integrated.

    The caller owns all I/O and timing: this class performs no sleeping,
    networking, screen access, or device operations.
    """

    def __init__(self, brain: Brain, *, probe_indices: Iterable[int] = ()):
        if brain.mode not in MODES:
            raise ValueError(f"Unknown brain mode {brain.mode!r}")
        self._brain = brain
        self._n_neurons = int(brain.n_neurons)
        self._n_channels = len(CHANNELS)
        probes = tuple(dict.fromkeys(self._validate_neuron(index) for index in probe_indices))
        self._probe_indices = np.asarray(probes, dtype=np.intp)
        self._membrane_decay = np.float32(math.exp(-DT_MS / _TAU_MEMBRANE))
        self._conductance_decay = np.float32(math.exp(-DT_MS / _TAU_CONDUCTANCE))
        self._gain = np.float32(
            _TAU_CONDUCTANCE
            / (_TAU_MEMBRANE - _TAU_CONDUCTANCE)
            * (float(self._membrane_decay) - float(self._conductance_decay))
        )
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Return to the exact rest state at time zero."""
        self._vm = np.zeros(self._n_neurons, dtype=np.float32)
        self._conductance = np.zeros_like(self._vm)
        self._drive = np.zeros_like(self._vm)
        self._refractory_until = np.zeros(self._n_neurons, dtype=np.int64)
        self._refractory_steps = np.full(self._n_neurons, _REFRACTORY_STEPS, dtype=np.int64)
        self._refractory_steps[self._brain._input_indices] = 0
        self._fired_before = np.zeros(self._n_neurons, dtype=bool)
        self._arrivals = [() for _ in range(_DELAY_STEPS)]
        self._cues: dict[int, dict[int, float]] = {}
        self._output_spikes: list[list[float]] = [[] for _ in range(self._n_channels)]
        self._probe_spikes: list[list[float]] = [[] for _ in self._probe_indices]
        self._read_cursor = [0] * self._n_channels
        self._total_spikes = 0
        self._integrated_steps = 0
        self._next_step = 0
        self._clock_ms = 0.0
        # True only while the arrays are exactly zero, so skipping cannot
        # change any voltage, conductance, refractory timer, or arrival.
        self._resting = True

    @property
    def brain(self) -> Brain:
        """The full loaded graph, including its mode-specific control wiring."""
        return self._brain

    @property
    def mode(self) -> str:
        return self._brain.mode

    @property
    def n_neurons(self) -> int:
        return self._n_neurons

    @property
    def n_edges(self) -> int:
        return self._brain.n_edges

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def clock_ms(self) -> float:
        """Time of the last integrated step (0.0 before any step)."""
        return self._clock_ms

    @property
    def next_step_ms(self) -> float:
        """Time of the next unintegrated step; valid cue times are >= this."""
        return self._next_step * DT_MS

    @property
    def total_spikes(self) -> int:
        return self._total_spikes

    @property
    def active_neurons(self) -> int:
        return int(self._fired_before.sum())

    @property
    def output_spikes(self) -> tuple[tuple[float, ...], ...]:
        """Cumulative readout spike times held by the runtime."""
        return tuple(tuple(times) for times in self._output_spikes)

    @property
    def probe_spikes(self) -> dict[int, tuple[float, ...]]:
        """Return cumulative spike times keyed by opted-in dense neuron index."""
        return {int(index): tuple(times) for index, times in zip(self._probe_indices, self._probe_spikes)}

    def probe_spike_counts(self) -> np.ndarray:
        """Return cumulative spike counts in declared probe order."""
        return np.fromiter(map(len, self._probe_spikes), dtype=np.int64, count=len(self._probe_spikes))

    def probe_voltage_mv(self) -> np.ndarray:
        """Read the current membrane offsets from rest in the declared probe order."""
        return self._vm[self._probe_indices]

    # -------------------------------------------------------------- scheduling
    def cue(self, time_ms: float, channel: int) -> None:
        """Schedule one stimulus at an absolute time on the 0.1 ms grid."""
        if not isinstance(channel, int) or not 0 <= channel < self._n_channels:
            raise ValueError(f"Unknown stimulation channel {channel}")
        step = self._cue_step(time_ms)
        index = int(self._brain._input_indices[channel])
        weights = self._cues.setdefault(step, {})
        weights[index] = max(weights.get(index, 0.0), _STIMULUS_MV)

    def cue_neurons(self, time_ms: float, stimuli: Iterable[tuple[int, float]]) -> None:
        """Schedule membrane pulses in mV for selected dense neuron indices.

        Multiple pulses for one neuron in the same step use the largest
        amplitude. Every selected neuron still follows the signed full graph.
        """
        step = self._cue_step(time_ms)
        pending: dict[int, float] = {}
        for index, amplitude_mv in stimuli:
            index = self._validate_neuron(index)
            if not math.isfinite(amplitude_mv) or not 0.0 < amplitude_mv <= _MAX_CUE_MV:
                raise ValueError("Pulse amplitude must be positive and representable as float32")
            pending[index] = max(pending.get(index, 0.0), float(amplitude_mv))
        if pending:
            weights = self._cues.setdefault(step, {})
            for index, amplitude_mv in pending.items():
                weights[index] = max(weights.get(index, 0.0), amplitude_mv)

    def _validate_neuron(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < self._n_neurons:
            raise ValueError(f"Unknown dense neuron index {index}")
        return int(index)

    def _cue_step(self, time_ms: float) -> int:
        if not math.isfinite(time_ms) or time_ms < 0:
            raise ValueError("Cue time must be finite and nonnegative")
        step = round(time_ms / DT_MS)
        if step < self._next_step:
            raise CueTooLate(
                f"Cue at {time_ms:g} ms maps to step {step}, but the runtime has "
                f"already integrated through step {self._next_step - 1} "
                f"({self._clock_ms:g} ms)"
            )
        return step

    def step(self) -> float:
        """Integrate exactly one 0.1 ms step and return the new clock."""
        step = self._next_step
        self._execute_step(step)
        self._next_step = step + 1
        self._clock_ms = step * DT_MS
        return self._clock_ms

    def advance_to(self, time_ms: float) -> int:
        """Advance through ``time_ms``; return the number of steps covered.

        The boundary is inclusive, matching ``Brain.simulate(end_ms=...)``.
        Steps before the first cue are skipped only when the state is exactly
        at rest, which cannot alter any result.
        """
        if not math.isfinite(time_ms) or time_ms < 0:
            raise ValueError("Advance time must be finite and nonnegative")
        target_step = round(time_ms / DT_MS)
        if target_step < self._next_step:
            return 0
        start_step = self._next_step
        while self._next_step <= target_step:
            if self._resting:
                next_cue = min(
                    (step for step in self._cues if step >= self._next_step),
                    default=None,
                )
                if next_cue is None or next_cue > target_step:
                    # The state is exactly invariant at rest; no equation can
                    # observe the skipped steps.
                    self._next_step = target_step + 1
                    self._clock_ms = target_step * DT_MS
                    break
                if self._next_step < next_cue:
                    self._next_step = next_cue
                    self._clock_ms = next_cue * DT_MS
                    continue
            self._execute_step(self._next_step)
            self._next_step += 1
            self._clock_ms = (self._next_step - 1) * DT_MS
        return self._next_step - start_step

    def advance_ms(self, milliseconds: float) -> int:
        """Advance by a relative interval."""
        if not math.isfinite(milliseconds) or milliseconds < 0:
            raise ValueError("Relative advance must be finite and nonnegative")
        return self.advance_to(self._clock_ms + milliseconds)

    @property
    def integrated_steps(self) -> int:
        """Steps actually integrated since reset, excluding exact-rest skips."""

        return self._integrated_steps

    # ----------------------------------------------------------------- stepping
    def _execute_step(self, step: int) -> None:
        self._integrated_steps += 1
        vm = self._vm
        conductance = self._conductance
        drive = self._drive

        # Same sequence and dtypes as Brain.simulate.
        vm *= self._membrane_decay
        np.multiply(conductance, self._gain, out=drive)
        vm += drive
        conductance *= self._conductance_decay

        cues = self._apply_cues(step)

        # Most steps have no spikes. fmax ignores NaNs, just like the threshold test.
        if np.fmax.reduce(vm, initial=-np.inf) > _THRESHOLD_MV:
            spiking = np.flatnonzero(vm > _THRESHOLD_MV)
        else:
            spiking = _NO_SPIKES
        self._propagate_spikes(step, spiking)

    def _apply_cues(self, step: int) -> dict[int, float] | None:
        cues = self._cues.pop(step, None)
        if cues:
            indices = np.fromiter(cues, dtype=np.intp)
            self._vm[indices] += np.fromiter(cues.values(), dtype=np.float32)
            self._resting = False
        return cues

    def _propagate_spikes(self, step: int, spiking: np.ndarray) -> None:
        vm = self._vm
        conductance = self._conductance
        arrival_index = step % _DELAY_STEPS
        if self.mode != "silenced":
            for presynaptic in self._arrivals[arrival_index]:
                start, end = self._brain._source_starts[presynaptic : presynaptic + 2]
                targets = self._brain._targets[start:end]
                ready = self._refractory_until[targets] <= step
                conductance[targets[ready]] += self._brain._weights_mv[start:end][ready]
            self._arrivals[arrival_index] = spiking

        if spiking.size:
            spike_ms = round(step * DT_MS, 1)
            readout = np.flatnonzero(
                vm[self._brain._output_indices] > _THRESHOLD_MV
            )
            for channel in readout:
                self._output_spikes[int(channel)].append(spike_ms)
            if self._probe_indices.size:
                for ordinal in np.flatnonzero(vm[self._probe_indices] > _THRESHOLD_MV):
                    self._probe_spikes[int(ordinal)].append(spike_ms)
            vm[spiking] = 0.0
            conductance[spiking] = 0.0
            self._refractory_until[spiking] = step + self._refractory_steps[spiking]
            self._fired_before[spiking] = True
            self._total_spikes += int(spiking.size)
            self._resting = False

    # ------------------------------------------------------------------ readout
    def readout(self) -> dict[int, tuple[float, ...]]:
        """Drain readout spikes recorded since the previous call, per channel."""
        fresh: dict[int, tuple[float, ...]] = {}
        for channel in range(self._n_channels):
            log = self._output_spikes[channel]
            cursor = self._read_cursor[channel]
            fresh[channel] = tuple(log[cursor:]) if cursor < len(log) else ()
            self._read_cursor[channel] = len(log)
        return fresh

    # --------------------------------------------------------------- calibration
    def calibrate(
        self,
        channels: int = 8,
        *,
        trials: int = 3,
        window_ms: float = 90.0,
    ) -> tuple[float, ...]:
        """Measure isolated down-cue readout latency for each channel.

        Uses the same pulse pattern and median rule as
        ``flyarcaea.controller.calibrate``.  The runtime is reset before and
        after calibration so the caller receives a clean rest state.
        """
        if not 1 <= channels <= self._n_channels:
            raise ValueError(f"Select between 1 and {self._n_channels} contact channels")
        if not isinstance(trials, int) or trials < 2:
            raise ValueError("At least two calibration trials are required")
        if not math.isfinite(window_ms) or window_ms <= 0:
            raise ValueError("Calibration window must be finite and positive")
        pulses = [
            (100.0 + (trial * channels + channel) * 160.0, channel)
            for trial in range(trials)
            for channel in range(channels)
        ]
        self.reset()
        for time_ms, channel in pulses:
            self.cue(time_ms, channel)
        self.advance_to(pulses[-1][0] + window_ms + 1.0)
        delays: list[list[float]] = [[] for _ in range(channels)]
        for time_ms, channel in pulses:
            spikes = self._output_spikes[channel]
            for spike in spikes:
                if time_ms <= spike <= time_ms + window_ms:
                    delays[channel].append(spike - time_ms)
                    break
        unresponsive = [
            str(channel)
            for channel, values in enumerate(delays)
            if len(values) < 2
        ]
        if unresponsive:
            self.reset()
            raise CalibrationError(
                "Calibration did not find reliable readout spikes on channels "
                + ", ".join(unresponsive)
            )
        latencies = tuple(round(median(values), 1) for values in delays)
        self.reset()
        return latencies

    # ------------------------------------------------------------------ fixtures
    def run_pulses(
        self,
        pulses: Iterable[tuple[float, int]],
        end_ms: float,
        *,
        reset: bool = True,
    ) -> SpikeTrace:
        """Replay pulses exactly like ``Brain.simulate(pulses, end_ms)``.

        Intended for convergence fixtures and replay; live callers should use
        ``cue``/``advance_to`` so state is preserved across calls.
        """
        if not math.isfinite(end_ms) or end_ms < 0:
            raise ValueError("end_ms must be finite and nonnegative")
        pulse_list = list(pulses)
        pulses_by_step: dict[int, set[int]] = {}
        for time_ms, channel in pulse_list:
            if not math.isfinite(time_ms) or not 0 <= time_ms <= end_ms:
                raise ValueError(f"Pulse time {time_ms} ms is outside the trial")
            if not isinstance(channel, int) or not 0 <= channel < self._n_channels:
                raise ValueError(f"Unknown stimulation channel {channel}")
            pulses_by_step.setdefault(round(time_ms / DT_MS), set()).add(channel)
        if reset:
            self.reset()
        if not pulses_by_step:
            return SpikeTrace(
                tuple(() for _ in range(self._n_channels)),
                0,
                0,
            )
        for step, channels in pulses_by_step.items():
            if step < self._next_step:
                raise CueTooLate(
                    f"Pulse maps to step {step}, already integrated through "
                    f"{self._next_step - 1}"
                )
            for channel in channels:
                self.cue(step * DT_MS, channel)
        self.advance_to(end_ms)
        return SpikeTrace(
            self.output_spikes,
            self._total_spikes,
            self.active_neurons,
        )


def open_runtime(
    data_dir: Path | str,
    *,
    mode: str = "real",
    native_library: Path | str | None = None,
    probe_indices: Iterable[int] = (),
) -> NeuralRuntime:
    """Load the full signed Eon graph once and return a runtime at rest."""
    brain = load_brain(Path(data_dir), mode=mode)
    if native_library is not None:
        from .native import NativeRuntime

        return NativeRuntime(brain, native_library, probe_indices=probe_indices)
    return NeuralRuntime(brain, probe_indices=probe_indices)
