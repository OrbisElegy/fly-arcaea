"""First-spike position control on two signed paths from the FlyWire graph."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .brain import CHANNELS, COMPLETENESS, CONNECTIVITY, DATA_HASHES, SOURCE_REVISION, load_root_indices
from .mixed_observation import FRAME_MS, SKY


HISTORY = 5
MEMBRANE_MS = 20.
EDGE_DELAY_MS = 1.8
INTEGRATION_MS = .75
MIN_POSITION = -4.
POSITION_SPAN = 10.
PHASE_SCALE = np.expm1(.125 / MEMBRANE_MS) / POSITION_SPAN
THRESHOLD = -np.expm1(-INTEGRATION_MS / MEMBRANE_MS)
SIGNED_RESERVE = .025
MAX_INHIBITION = 1.75
VERSION = 1


def _source_sha(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != DATA_HASHES[path.name]:
        raise ValueError("motion network requires the released FlyWire graph")
    return digest


def select_circuits(data_dir):
    """Select disjoint signed inputs, a hidden LIF cell and a fixed output per axis."""
    path = Path(data_dir) / CONNECTIVITY
    digest = _source_sha(path)
    _source_sha(path.with_name(COMPLETENESS))
    indices = load_root_indices(data_dir)
    roots = list(indices)
    input_ids, output_ids = zip(*CHANNELS[:2], strict=True)
    hidden = [indices[root] for root in input_ids]
    table = pq.read_table(path, columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    sources, targets, strengths = [column.to_numpy() for column in table.columns]
    available = set(input_ids + output_ids)
    circuits = []
    for center, output in zip(hidden, output_ids, strict=True):
        upstream = targets == center
        relay = (sources == center) & (targets == indices[output])
        positive, negative = [], []
        for sign, rows in ((1, positive), (-1, negative)):
            edges = sorted(zip(sources[upstream], strengths[upstream], strict=True),
                           key=lambda row: (-sign * row[1], row[0]))
            for source, strength in edges:
                root = roots[source]
                if root not in available and sign * strength > 0:
                    rows.append([root, float(strength)])
                    available.add(root)
                    if len(rows) == HISTORY:
                        break
            if len(rows) < HISTORY:
                raise ValueError("the FlyWire cell has too few signed input edges")
        if relay.sum() != 1 or strengths[relay][0] <= 0:
            raise ValueError("the fixed FlyWire output relay must be excitatory")
        circuits.append(dict(hidden=roots[center], output=output, positive=positive,
                             negative=negative, relay_strength=float(strengths[relay][0])))
    return dict(graph_sha256=digest, brain_revision=SOURCE_REVISION, circuits=circuits)


def sensory_history(positions, tracks):
    """Use current and past observations only, resetting history at each track change."""
    history = np.repeat(positions[..., None], HISTORY, axis=-1)
    same = tracks > 0
    for lag in range(1, HISTORY):
        previous = np.zeros_like(same)
        previous[1:] = same[:-1] & (tracks[1:] == tracks[:-1])
        same = previous
        history[lag:, :, :, lag] = np.where(same[lag:, :, None], positions[:-lag], positions[lag:])
    return history


def _edge_currents(coefficients):
    # Both input cells for an observation emit its latency code. The signed
    # synapses maintain drive = 1 for a stationary observation at any position.
    return np.stack((np.maximum(coefficients, 0.) + SIGNED_RESERVE,
                     -np.maximum(-coefficients, 0.) - SIGNED_RESERVE), axis=-2)


def fit_currents(training):
    """Fit internal signed currents for one-step-ahead position prediction."""
    normal = np.broadcast_to(np.eye(HISTORY - 1) * .25, (2, HISTORY - 1, HISTORY - 1)).copy()
    rhs = np.zeros((2, HISTORY - 1))
    for capture in training:
        active = capture["active_label"] & (capture["surfaces"] > 0)
        history = sensory_history(capture["positions"], capture["tracks"])[active].astype(float)
        baseline = history[..., 0]
        design = (history[..., 1:] - baseline[..., None]).transpose(1, 0, 2)
        target = (capture["position_label"][active] - baseline).T
        speed = np.linalg.norm(history[..., 0] - history[..., 2], axis=-1)
        weight = 1 + np.minimum(speed * 16, 3)
        normal += (design.transpose(0, 2, 1) * weight) @ design
        rhs += np.einsum("anh,an,n->ah", design, target, weight)
    past = np.linalg.solve(normal, rhs[..., None])[..., 0]
    coefficients = np.column_stack((1 - past.sum(axis=1), past))
    total = -np.minimum(coefficients, 0).sum(axis=1, keepdims=True)
    scale = np.minimum(1., MAX_INHIBITION / np.maximum(total, 1.))
    coefficients *= scale
    coefficients[:, 0] += 1 - scale[:, 0]
    return _edge_currents(coefficients)


@dataclass(frozen=True)
class MotionNetwork:
    """One causal latency-coded LIF integration window for each active slot."""

    metadata: dict
    currents: np.ndarray

    def __post_init__(self):
        currents = self.currents
        if (self.metadata.get("version") != VERSION or self.metadata.get("frame_ms") != FRAME_MS
                or self.metadata.get("graph_sha256") != DATA_HASHES[CONNECTIVITY]
                or self.metadata.get("brain_revision") != SOURCE_REVISION
                or currents.shape != (2, 2, HISTORY) or not np.isfinite(currents).all()
                or not np.allclose(currents.sum(axis=(1, 2)), 1.)
                or (currents[:, 0] <= 0).any() or (currents[:, 1] >= 0).any()
                or (-(currents.sum(axis=1)).clip(max=0).sum(axis=1) > MAX_INHIBITION + 1e-8).any()):
            raise ValueError("invalid signed motion-network checkpoint")
        if len(self.metadata["circuits"]) != 2:
            raise ValueError("expected an x and a y circuit")
        relay = np.array([c["relay_strength"] for c in self.metadata["circuits"]], dtype=float)
        if not np.isfinite(relay).all() or (relay / 200. <= THRESHOLD).any():
            raise ValueError("the fixed relays must reach the firing threshold")

    @classmethod
    def from_checkpoint(cls, data, *, frozen=False):
        currents = np.asarray(data["trained_currents"], dtype=float)
        if frozen:
            currents = _edge_currents(np.tile([1., 0., 0., 0., 0.], (2, 1)))
        return cls(data, currents)

    def spike_times(self, positions, tracks):
        history = sensory_history(positions, tracks).astype(float)
        if not np.isfinite(history).all() or (history < MIN_POSITION).any() or (
                history > MIN_POSITION + POSITION_SPAN).any():
            raise ValueError("observed coordinates outside the motion encoder's supported range")
        stimulus = MEMBRANE_MS * np.log1p(PHASE_SCALE * (history - MIN_POSITION))
        # A signed input pulse opens a constant current for this window.
        # Exact leaky integration gives V(t) = sum(w * (1 - exp((s - t)/tau))).
        # The documented bounds keep the first threshold crossing after every
        # arrival. Integrate at continuous times to preserve the position code.
        weighted = np.einsum("...ah,ah->...a", np.exp(stimulus / MEMBRANE_MS),
                             self.currents.sum(axis=1))
        fired = MEMBRANE_MS * np.log(weighted / (1 - THRESHOLD))
        relay = self.relay_latency_ms()
        output = fired + 2 * EDGE_DELAY_MS + relay
        if (fired < stimulus.max(axis=-1)).any() or (output >= FRAME_MS).any():
            raise ValueError("motion circuit spikes outside the causal frame budget")
        return np.where((tracks > 0)[..., None], output, np.nan)

    def relay_latency_ms(self):
        # Fixed gain on the two recorded excitatory relay edges. Each output
        # neuron receives a current only when its upstream LIF neuron fires.
        relay_current = np.array([c["relay_strength"] for c in self.metadata["circuits"]]) / 200.
        return -MEMBRANE_MS * np.log1p(-THRESHOLD / relay_current)

    def decode(self, spikes):
        reference = INTEGRATION_MS + 2 * EDGE_DELAY_MS + self.relay_latency_ms()
        return MIN_POSITION + np.expm1((spikes - reference) / MEMBRANE_MS) / PHASE_SCALE

    def predict(self, positions, tracks):
        return self.decode(self.spike_times(positions, tracks))


def motion_errors(capture, predicted, notes):
    """Collect errors at decision time, with a separate rapid diagonal descent subset."""
    target = capture["position_label"]
    sky = (capture["surfaces"] == SKY) & capture["active_label"]
    continuous = (capture["tracks"][1:] == capture["tracks"][:-1]) & sky[1:] & sky[:-1]
    step = target[1:] - target[:-1]
    moving = np.linalg.norm(step, axis=-1) >= .025
    track_start = np.full(len(notes) + 1, np.inf)
    track_end = np.full_like(track_start, -np.inf)
    for index, note in enumerate(sorted(notes, key=lambda n: n.start_ms), 1):
        if note.kind != "arc":
            continue
        end = min(note.start_ms + 120, note.end_ms)
        times = set(range(note.start_ms, end, 10))
        times.add(end)
        times.update(segment.end_ms for segment in getattr(note, "segments", ()) if segment.end_ms <= end)
        for tick in times:
            x, y = note.position(tick)
            if abs(x - .5) - abs(note.x0 - .5) >= .25 and note.y0 - y >= .30:
                track_start[index], track_end[index] = note.start_ms, end
                break
    track = capture["tracks"]
    decision = (capture["times_ms"] + FRAME_MS)[:, None]
    diagonal = sky & (decision >= track_start[track]) & (decision <= track_end[track])
    error = np.linalg.norm(predicted - target, axis=-1)
    return dict(all_sky=error[sky], moving_sky=error[1:][continuous & moving],
                rapid_outward_down=error[diagonal])


def summarize_errors(errors):
    results = {}
    for kind, error in errors.items():
        results[kind] = dict(samples=len(error), mean=float(error.mean()) if len(error) else None,
                             p95=float(np.percentile(error, 95)) if len(error) else None,
                             outside_004=int((error > .04).sum()))
    return results
