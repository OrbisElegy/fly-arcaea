"""Causal retinal encoding and four independent floor-tap readouts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..brain import MODES, load_brain, load_root_indices
from ..neural_runtime import NeuralRuntime
from .encoder import RetinalEncoder, RetinalEncoderConfig, load_retinal_inputs


class LaneFeatures:
    """Sample retinal input or disjoint T4/T5 probes up through the given frame PTS.

    The normalized aperture is (left, top, right, bottom); the four fixed lane
    centres refer to the full screen. No note positions or timing labels enter
    the stream. reset() starts a new episode at rest without reloading the graph.
    """

    def __init__(self, mapping: Path, data: Path, mode: str, *,
                 aperture=(0.10, 0.20, 0.90, 0.81), gain_mv: float = 96.0,
                 threshold: float = 0.025, receptive_radius: float = 0.012,
                 center_surround_weight: float = 0.25):
        if mode not in ("encoder_only", *MODES):
            raise ValueError(f"unsupported feature mode {mode!r}")
        left, top, right, bottom = map(float, aperture)
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("aperture must have normalized xyxy bounds")
        if not np.isfinite(gain_mv) or gain_mv <= 0:
            raise ValueError("gain_mv must be finite and positive")
        self.mode = mode
        self.gain_mv = float(gain_mv)
        self.aperture = left, top, right, bottom
        self.config = RetinalEncoderConfig(threshold=threshold, max_rate_hz=None,
                                           receptive_radius=receptive_radius,
                                           center_surround_weight=center_surround_weight)
        mapping = Path(mapping)
        metadata = json.loads(mapping.read_text(encoding="utf-8"))
        self.inputs = load_retinal_inputs(mapping)
        self._ordinals = {p.root_id: i for i, p in enumerate(self.inputs)}
        probes = metadata["probes"]
        probe_ids = [int(p["root_id"]) for p in probes]
        if len(set(probe_ids)) != len(probes) or not probes or self._ordinals.keys() & set(probe_ids):
            raise ValueError("recorded probes must be unique and disjoint from the stimulated cells")
        self.runtime = None
        if mode == "encoder_only":
            cells = metadata["inputs"]
            family = np.array([int(p["polarity"] == "off") for p in cells])
            self._input_indices = []
        else:
            cells = probes
            if any(p["cell_type"][:2] not in ("T4", "T5") for p in probes):
                raise ValueError("expected T4/T5 probe identities")
            family = np.array([int(p["cell_type"].startswith("T5")) for p in probes])
            roots = load_root_indices(data)
            self._input_indices = [roots[p.root_id] for p in self.inputs]
            self.runtime = NeuralRuntime(load_brain(data, mode=mode),
                                         probe_indices=[roots[rid] for rid in probe_ids])
        screen_x = left + (right-left) * np.array([p["x"] for p in cells])
        distance = np.abs(screen_x[:, None] - np.array([.2, .4, .6, .8]))
        lane = distance.argmin(axis=1)
        keep = distance.min(axis=1) <= 0.077
        self._bins_y = 9
        row = np.clip((np.array([p["y"] for p in cells]) * self._bins_y).astype(int),
                      0, self._bins_y - 1)
        self._kept = np.flatnonzero(keep)
        self._groups = ((lane * self._bins_y + row) * 2 + family)[keep]
        self._n_groups = 4 * self._bins_y * 2
        self._sizes = np.maximum(1, np.bincount(self._groups, minlength=self._n_groups))
        self._n_cells = len(cells)
        self.n_features = self._bins_y * 2 * 3 * 3
        self.reset()

    def reset(self):
        if self.runtime is not None:
            self.runtime.reset()
        self._encoder = None
        self._shape = None
        self._last_pts = None
        self._traces = np.zeros((2, 4, self.n_features // 3), np.float32)
        self._spike_counts = np.zeros(self._n_cells, dtype=np.int64)
        self.frames = self.input_pulses = self.probe_spikes = 0

    def observe(self, rgb, pts_ns, *, timing_ns: dict[str, int] | None = None) -> np.ndarray:
        """Sample one frame, optionally recording exclusive wall times by stage."""
        if timing_ns is not None:
            started = perf_counter_ns()
        h, w = rgb.shape[:2]
        if self._encoder is None:
            left, top, right, bottom = self.aperture
            x0, y0, x1, y1 = round(left*w), round(top*h), round(right*w), round(bottom*h)
            self._encoder = RetinalEncoder(self.inputs, self.config, crop=(x0, y0, x1-x0, y1-y0))
            self._shape = h, w
        elif self._shape != (h, w):
            raise ValueError("reset before changing the screen geometry")
        batch = self._encoder.encode(rgb, pts_ns)
        self.input_pulses += len(batch.stimuli)
        self.frames += 1
        if timing_ns is not None:
            encoded = perf_counter_ns()
            queued = advanced = encoded
        if self.runtime is None:
            strengths = np.zeros(self._n_cells, np.float32)
            for pulse in batch.stimuli:
                strengths[self._ordinals[pulse.root_id]] = pulse.strength
            spikes = strengths > 0
        else:
            # Events in an already-integrated 0.1 ms bin go to the next bin.
            # The readout never integrates a step beyond this frame's clock.
            if batch.stimuli:
                self.runtime.cue_neurons(max(batch.time_ms, self.runtime.next_step_ms), (
                    (self._input_indices[self._ordinals[p.root_id]], self.gain_mv * p.strength)
                    for p in batch.stimuli))
            if timing_ns is not None:
                queued = perf_counter_ns()
            self.runtime.advance_to(batch.time_ms)
            if timing_ns is not None:
                advanced = perf_counter_ns()
            strengths = self.runtime.probe_voltage_mv()
            counts = self.runtime.probe_spike_counts()
            spikes = counts - self._spike_counts
            self._spike_counts = counts
            self.probe_spikes += int(spikes.sum())
        strength = strengths[self._kept]
        peak = np.zeros(self._n_groups, np.float32)
        np.maximum.at(peak, self._groups, strength)
        mean = np.bincount(self._groups, weights=strength, minlength=self._n_groups) / self._sizes
        events = np.bincount(self._groups, weights=spikes[self._kept],
                             minlength=self._n_groups) / self._sizes
        current = np.stack((mean, peak, events), axis=-1).reshape(4, -1).astype(np.float32)
        if self._last_pts is not None:
            elapsed_ms = (pts_ns - self._last_pts) * 1e-6
            decay = np.exp(-elapsed_ms / np.array([40.0, 135.0], np.float32))[:, None, None]
            self._traces = self._traces * decay + current * (1 - decay)
        self._last_pts = pts_ns
        features = np.concatenate((current, self._traces[0], self._traces[1]), axis=-1)
        if timing_ns is not None:
            timing_ns.update(retinal_encoder=encoded-started, cue_queue=queued-encoded,
                             integrator=advanced-queued, probes_and_pooling=perf_counter_ns()-advanced)
        return features


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


@dataclass(frozen=True)
class LaneReadout:
    mean: np.ndarray
    scale: np.ndarray
    hazard: np.ndarray
    eta: np.ndarray
    min_eta_ms: float
    max_eta_ms: float
    eta_feature_clip: float | None = None

    def predict(self, features):
        """Return independent hazard probabilities and conditional ETA for each lane."""
        x = np.asarray(features, np.float64)
        if x.ndim not in (2, 3) or x.shape[-2:] != self.mean.shape:
            raise ValueError("prediction expects features shaped (4,d) or (n,4,d)")
        x = (x - self.mean) / self.scale
        probability = _sigmoid((x * self.hazard[:, :-1]).sum(axis=-1) + self.hazard[:, -1])
        if self.eta_feature_clip is not None:
            # The pooled ETA fit uses bounded float32 features; hazard uses the original values.
            x = np.clip(x, -self.eta_feature_clip, self.eta_feature_clip).astype(np.float32)
        eta = (x * self.eta[:, :-1]).sum(axis=-1) + self.eta[:, -1]
        return probability, np.clip(eta, self.min_eta_ms, self.max_eta_ms)

    def save(self, path):
        extra = {} if self.eta_feature_clip is None else {"eta_feature_clip": self.eta_feature_clip}
        with Path(path).open("wb") as out:
            np.savez_compressed(out, version=2 if extra else 1, mean=self.mean, scale=self.scale,
                                hazard=self.hazard, eta=self.eta,
                                min_eta_ms=self.min_eta_ms, max_eta_ms=self.max_eta_ms, **extra)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            version = int(saved["version"])
            if version not in (1, 2):
                raise ValueError("unsupported lane readout file")
            clip = float(saved["eta_feature_clip"]) if version == 2 else None
            if clip is not None and not (0 < clip < np.inf):
                raise ValueError("invalid ETA feature clipping limit")
            return cls(*(saved[k] for k in ("mean", "scale", "hazard", "eta")),
                       float(saved["min_eta_ms"]), float(saved["max_eta_ms"]), clip)


def fit_readout(features, target_eta_ms, min_eta_ms=0., max_eta_ms=300., *, l2=2.) -> LaneReadout:
    """Fit separate four-lane logistic hazard and positive-only ridge ETA models.

    NaN denotes an observed window without a target. The caller must remove
    right-censored windows before fitting, as well as all held-out songs.
    """
    x = np.asarray(features, np.float64)
    target = np.asarray(target_eta_ms, np.float64)
    if x.ndim != 3 or x.shape[1] != 4 or not len(x) or not x.shape[2] or target.shape != x.shape[:2]:
        raise ValueError("expected (n,4,d) features and (n,4) targets")
    if not (np.isfinite(x).all() and not np.isinf(target).any() and np.isfinite(l2)
            and l2 > 0 and 0 <= min_eta_ms < max_eta_ms < np.inf):
        raise ValueError("invalid feature values, regularization, or ETA bounds")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-5)
    hazard = np.zeros((4, x.shape[2] + 1))
    eta = np.zeros_like(hazard)
    penalty = np.eye(hazard.shape[1]) * l2
    penalty[-1, -1] = 0.
    for lane in range(4):
        design = np.column_stack(((x[:, lane] - mean[lane]) / scale[lane], np.ones(len(x))))
        labels = target[:, lane]
        positive = (labels >= min_eta_ms) & (labels <= max_eta_ms)
        n_positive = int(positive.sum())
        hazard[lane, -1] = np.log((n_positive + .5) / (len(x)-n_positive + .5))
        if 0 < n_positive < len(x):
            coef = hazard[lane]
            for _ in range(30):
                probability = _sigmoid(design @ coef)
                weight = np.maximum(probability * (1-probability), 1e-8)
                grad = design.T @ (probability-positive) + penalty @ coef
                hessian = design.T @ (weight[:, None] * design) + penalty
                step = np.linalg.solve(hessian, grad)
                # A bounded logit change prevents overshooting on sparse high-contrast frames.
                step /= max(1., np.max(np.abs(design @ step)) / 4.)
                coef -= step
                if np.linalg.norm(step) < 1e-5:
                    break
        if n_positive:
            relevant = design[positive]
            eta[lane] = np.linalg.solve(relevant.T @ relevant + penalty, relevant.T @ labels[positive])
        else:
            eta[lane, -1] = (min_eta_ms + max_eta_ms) / 2
    return LaneReadout(mean, scale, hazard, eta, float(min_eta_ms), float(max_eta_ms))
