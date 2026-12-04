"""Eon v783 FlyWire graph with the Shiu leaky integrate-and-fire equations."""

from __future__ import annotations

import csv
import hashlib
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq


SOURCE_REVISION = "72b04ce1436cd2a6d864bfac7d278e3a168a6d4a"
SOURCE_URL = f"https://raw.githubusercontent.com/eonsystemspbc/fly-brain/{SOURCE_REVISION}/data"
COMPLETENESS = "2025_Completeness_783.csv"
CONNECTIVITY = "2025_Connectivity_783.parquet"
DATA_HASHES = {
    COMPLETENESS: "52b0ac6094cd32c546f8d4c341e094376f48f4e791f8db9b166de5dff8199ea4",
    CONNECTIVITY: "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347",
}
MODES = ("real", "shuffled", "silenced")

# Engineered I/O assignment. Each pair is a strong excitatory connection in the
# published graph. Source and output neurons are disjoint across the channels.
# These are timing channels; they are not natural sensorimotor finger circuits.
CHANNELS = (
    (720575940622132545, 720575940628908548),
    (720575940625959667, 720575940626979621),
    (720575940621619627, 720575940606756030),
    (720575940624931888, 720575940618321364),
    (720575940622364854, 720575940616736198),
    (720575940620975696, 720575940624547622),
    (720575940612976497, 720575940632069583),
    (720575940631945815, 720575940629959759),
)

# Shiu/Eon parameters in ms and mV. Voltage here is relative to the -52 mV rest.
DT_MS = 0.1
_TAU_MEMBRANE = 20.0
_TAU_CONDUCTANCE = 5.0
_SYNAPSE_SCALE = 0.275
_STIMULUS_MV = _SYNAPSE_SCALE * 250
_THRESHOLD_MV = 7.0
_DELAY_STEPS = round(1.8 / DT_MS)
_REFRACTORY_STEPS = round(2.2 / DT_MS)


def _digest(path: Path) -> str:
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def fetch_data(data_dir: Path) -> None:
    """Download and verify the two fixed upstream data files."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, checksum in DATA_HASHES.items():
        destination = data_dir / filename
        if destination.is_file():
            if _digest(destination) != checksum:
                raise ValueError(f"{destination} has the wrong SHA-256; use a clean data directory")
            continue
        with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
            partial = Path(temporary) / filename
            with urlopen(f"{SOURCE_URL}/{filename}", timeout=90) as remote, partial.open("wb") as local:
                shutil.copyfileobj(remote, local)
            if _digest(partial) != checksum:
                raise ValueError(f"The downloaded {filename} has the wrong SHA-256")
            partial.replace(destination)


@dataclass(frozen=True)
class SpikeTrace:
    output_spikes: tuple[tuple[float, ...], ...]
    total_spikes: int
    active_neurons: int


@dataclass(frozen=True)
class Brain:
    mode: str
    n_neurons: int
    _source_starts: np.ndarray
    _targets: np.ndarray
    _weights_mv: np.ndarray
    _input_indices: np.ndarray
    _output_indices: np.ndarray

    @property
    def n_edges(self) -> int:
        return len(self._targets)

    def simulate(self, pulses: Iterable[tuple[float, int]], end_ms: float) -> SpikeTrace:
        """Apply deterministic voltage pulses and record distinct downstream spike times.

        Pulses are (time in milliseconds, zero-based channel) pairs. Trials
        start at rest and quantize pulse times to the 0.1 ms simulation grid.
        All graph neurons run together so activity can propagate across channels.
        """
        if not math.isfinite(end_ms) or end_ms < 0:
            raise ValueError("end_ms must be finite and nonnegative")
        pulses_by_step: dict[int, set[int]] = {}
        for time_ms, channel in pulses:
            if not math.isfinite(time_ms) or not 0 <= time_ms <= end_ms:
                raise ValueError(f"Pulse time {time_ms} ms is outside the trial")
            if not isinstance(channel, int) or not 0 <= channel < len(CHANNELS):
                raise ValueError(f"Unknown stimulation channel {channel}")
            pulses_by_step.setdefault(round(time_ms / DT_MS), set()).add(channel)
        if not pulses_by_step:
            return SpikeTrace(tuple(() for _ in CHANNELS), 0, 0)

        vm = np.zeros(self.n_neurons, dtype=np.float32)
        conductance = np.zeros_like(vm)
        drive = np.zeros_like(vm)
        fired_before = np.zeros(self.n_neurons, dtype=bool)
        refractory_until = np.zeros(self.n_neurons, dtype=np.int64)
        refractory_steps = np.full(self.n_neurons, _REFRACTORY_STEPS, dtype=np.int64)
        refractory_steps[self._input_indices] = 0
        arrivals = [() for _ in range(_DELAY_STEPS)]
        output_spikes = [[] for _ in CHANNELS]
        total_spikes = 0
        membrane_decay = np.float32(math.exp(-DT_MS / _TAU_MEMBRANE))
        conductance_decay = np.float32(math.exp(-DT_MS / _TAU_CONDUCTANCE))
        gain = np.float32(
            _TAU_CONDUCTANCE / (_TAU_MEMBRANE - _TAU_CONDUCTANCE)
            * (float(membrane_decay) - float(conductance_decay))
        )

        for step in range(min(pulses_by_step), round(end_ms / DT_MS) + 1):
            vm *= membrane_decay
            np.multiply(conductance, gain, out=drive)
            vm += drive
            conductance *= conductance_decay

            if step in pulses_by_step:
                indices = self._input_indices[sorted(pulses_by_step[step])]
                vm[indices] += _STIMULUS_MV

            spiking = np.flatnonzero(vm > _THRESHOLD_MV)
            arrival_index = step % _DELAY_STEPS
            if self.mode != "silenced":
                for presynaptic in arrivals[arrival_index]:
                    start, end = self._source_starts[presynaptic:presynaptic + 2]
                    targets = self._targets[start:end]
                    ready = refractory_until[targets] <= step
                    # The input graph contains unique ordered neuron pairs.
                    conductance[targets[ready]] += self._weights_mv[start:end][ready]
                arrivals[arrival_index] = spiking

            if spiking.size:
                for channel in np.flatnonzero(vm[self._output_indices] > _THRESHOLD_MV):
                    output_spikes[channel].append(round(step * DT_MS, 1))
                vm[spiking] = 0
                conductance[spiking] = 0
                refractory_until[spiking] = step + refractory_steps[spiking]
                fired_before[spiking] = True
                total_spikes += int(spiking.size)

        return SpikeTrace(
            tuple(tuple(times) for times in output_spikes),
            total_spikes,
            int(fired_before.sum()),
        )


def load_brain(data_dir: Path, *, mode: str = "real") -> Brain:
    """Load the full released Eon graph or a target-permuted/silenced control."""
    if mode not in MODES:
        raise ValueError(f"Unknown brain mode {mode!r}; choose from {', '.join(MODES)}")
    data_dir = Path(data_dir)
    for filename, checksum in DATA_HASHES.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; fetch the FlyWire data first")
        if _digest(path) != checksum:
            raise ValueError(f"{path} has the wrong SHA-256 for Eon {SOURCE_REVISION}")
    index_by_id = load_root_indices(data_dir)
    columns = ["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]
    graph = pq.read_table(data_dir / CONNECTIVITY, columns=columns)
    sources = graph.column(0).to_numpy().astype(np.int32)
    targets = graph.column(1).to_numpy().astype(np.int32)
    weights = graph.column(2).to_numpy().astype(np.float32)
    del graph
    n_neurons = len(index_by_id)
    starts = np.empty(n_neurons + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(np.bincount(sources, minlength=n_neurons), out=starts[1:])
    # Upstream rows are not required to be grouped by presynaptic neuron.
    order = np.argsort(sources, kind="stable")
    targets = targets[order]
    weights = weights[order]
    weights *= _SYNAPSE_SCALE
    if mode == "shuffled":
        target_permutation = np.random.default_rng(1710).permutation(n_neurons).astype(np.int32)
        targets = target_permutation[targets]
    return Brain(
        mode,
        n_neurons,
        starts,
        targets,
        weights,
        np.array([index_by_id[source] for source, _ in CHANNELS]),
        np.array([index_by_id[target] for _, target in CHANNELS]),
    )


def load_root_indices(data_dir: Path | str) -> dict[int, int]:
    """Map v783 root IDs to the dense node order expected by the Eon graph."""
    with (Path(data_dir) / COMPLETENESS).open(newline="", encoding="utf-8") as content:
        reader = csv.reader(content)
        next(reader)
        return {int(row[0]): index for index, row in enumerate(reader)}
