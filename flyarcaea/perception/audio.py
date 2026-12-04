"""Causal streaming audio perception for Arcaea-like music.

The module consumes contiguous stereo (or mono) PCM blocks.  It does not know
the chart, does not assume a fixed sample rate, and never looks ahead:

* incremental Hann-window STFT;
* positive log-magnitude spectral flux and an adaptive causal onset detector;
* 12-bin chroma from the same magnitude spectrum;
* onset-envelope autocorrelation tempo estimate with a broad 60-200 BPM prior;
* causal beat phase from a circular onset-phase estimate.

``pts_ns`` is optional but preferred.  When supplied it is the absolute
presentation timestamp of the FIRST sample in the block, using the same clock
as the video PTS (for example scrcpy's shared monotonic clock).  Large PTS
discontinuities reset the short-term analysis rather than pretending the
missing audio was contiguous.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, exp, floor, hypot, log2, pi
from typing import Any, Mapping

import numpy as np

from .models import AudioFrame


_DEFAULT_CONFIG: dict[str, Any] = {
    "sample_rate": 48000,
    "window_s": 2048.0 / 48000.0,
    "hop_s": 512.0 / 48000.0,
    "n_fft": 2048,
    "history_s": 8.0,
    "onset_history_s": 1.5,
    "recent_onset_s": 2.0,
    "min_bpm": 60.0,
    "max_bpm": 200.0,
    "min_beat_confidence": 0.35,
    "tempo_update_s": 0.25,
    "min_tempo_history_s": 2.0,
    "onset_threshold_k": 2.8,
    "onset_min_flux": 0.006,
    "onset_refractory_s": 0.075,
    "silence_dbfs": -55.0,
    "silence_reset_s": 2.0,
    "pts_tolerance_s": 0.025,
    "chroma_min_hz": 55.0,
    "chroma_max_hz": 5000.0,
    "tempo_prior_bpm": 120.0,
    "tempo_prior_octaves": 0.9,
}


def _validate_config(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    config = dict(_DEFAULT_CONFIG)
    if overrides:
        if not isinstance(overrides, Mapping):
            raise TypeError("audio config must be a mapping")
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError(f"unknown audio config keys: {sorted(unknown)}")
        config.update(overrides)

    sample_rate = config["sample_rate"]
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise ValueError("sample_rate must be an integer")
    config["sample_rate"] = int(sample_rate)
    if not 8000 <= config["sample_rate"] <= 384000:
        raise ValueError("sample_rate must be in [8000, 384000]")

    for key in ("window_s", "hop_s", "history_s", "onset_history_s", "recent_onset_s",
                "min_bpm", "max_bpm", "min_beat_confidence", "tempo_update_s",
                "min_tempo_history_s", "onset_threshold_k", "onset_min_flux",
                "onset_refractory_s", "silence_dbfs", "silence_reset_s",
                "pts_tolerance_s", "chroma_min_hz", "chroma_max_hz",
                "tempo_prior_bpm", "tempo_prior_octaves"):
        try:
            value = float(config[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be numeric") from exc
        if not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
        config[key] = value

    n_fft = config["n_fft"]
    if isinstance(n_fft, bool) or not isinstance(n_fft, (int, np.integer)):
        raise ValueError("n_fft must be an integer")
    config["n_fft"] = int(n_fft)
    if not 64 <= config["n_fft"] <= 32768:
        raise ValueError("n_fft must be in [64, 32768]")
    if config["window_s"] <= 0 or config["hop_s"] <= 0:
        raise ValueError("window_s and hop_s must be positive")
    if config["hop_s"] > config["window_s"]:
        raise ValueError("hop_s must not exceed window_s")
    if not 0 < config["min_bpm"] < config["max_bpm"] < 400:
        raise ValueError("require 0 < min_bpm < max_bpm < 400")
    if not 0 <= config["min_beat_confidence"] <= 1:
        raise ValueError("min_beat_confidence must be in [0, 1]")
    if config["tempo_update_s"] <= 0:
        raise ValueError("tempo_update_s must be positive")
    if config["min_tempo_history_s"] < 0.5:
        raise ValueError("min_tempo_history_s must be >= 0.5")
    if config["history_s"] < config["min_tempo_history_s"]:
        raise ValueError("history_s must be >= min_tempo_history_s")
    if config["onset_history_s"] <= 0 or config["recent_onset_s"] <= 0:
        raise ValueError("onset histories must be positive")
    if config["onset_threshold_k"] < 0:
        raise ValueError("onset_threshold_k must be >= 0")
    if config["onset_min_flux"] < 0:
        raise ValueError("onset_min_flux must be >= 0")
    if config["silence_dbfs"] > 0:
        raise ValueError("silence_dbfs must be <= 0")
    if config["chroma_max_hz"] <= config["chroma_min_hz"]:
        raise ValueError("chroma_max_hz must exceed chroma_min_hz")
    if config["pts_tolerance_s"] < 0:
        raise ValueError("pts_tolerance_s must be >= 0")

    # Keep one sample of hop.  Deriving sample counts from seconds is the point:
    # 44.1 kHz, 48 kHz, and 96 kHz all work without hard-coded 48k leaps.
    config["window_samples"] = max(8, int(round(config["window_s"] * config["sample_rate"])))
    config["hop_samples"] = max(1, int(round(config["hop_s"] * config["sample_rate"])))
    if config["n_fft"] < config["window_samples"]:
        config["n_fft"] = 1 << int(ceil(log2(config["window_samples"])))
    return config


def _pcm_to_mono(pcm: np.ndarray) -> tuple[np.ndarray, int]:
    if not isinstance(pcm, np.ndarray):
        raise TypeError("pcm must be a numpy.ndarray with shape (frames, channels)")
    if pcm.ndim == 1:
        mono = pcm
    elif pcm.ndim == 2 and pcm.shape[1] in (1, 2):
        mono = pcm
    else:
        raise ValueError(
            "pcm must have shape (frames,) or (frames, channels) with 1-2 channels, "
            f"got {pcm.shape}"
        )
    if pcm.ndim == 2:
        if pcm.shape[0] == 0:
            return np.zeros(0, dtype=np.float32), 1
        channels = pcm.shape[1]
        if pcm.dtype == np.uint8:
            values = (pcm.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(pcm.dtype, np.signedinteger):
            if pcm.dtype == np.int16:
                values = pcm.astype(np.float32) / 32768.0
            elif pcm.dtype == np.int32:
                values = pcm.astype(np.float32) / 2147483648.0
            else:
                raise TypeError("integer PCM must be int16 or int32")
        elif np.issubdtype(pcm.dtype, np.floating):
            if not bool(np.isfinite(pcm).all()):
                raise ValueError("pcm contains non-finite values")
            values = pcm.astype(np.float32)
        else:
            raise TypeError(f"unsupported pcm dtype {pcm.dtype}")
        mixed = values.mean(axis=1) if channels > 1 else values[:, 0]
        return np.ascontiguousarray(mixed, dtype=np.float32), channels
    if pcm.size == 0:
        return np.zeros(0, dtype=np.float32), 1
    if pcm.dtype == np.uint8:
        return (pcm.astype(np.float32) - 128.0) / 128.0, 1
    if np.issubdtype(pcm.dtype, np.signedinteger):
        if pcm.dtype == np.int16:
            return pcm.astype(np.float32) / 32768.0, 1
        if pcm.dtype == np.int32:
            return pcm.astype(np.float32) / 2147483648.0, 1
        raise TypeError("integer PCM must be int16 or int32")
    if np.issubdtype(pcm.dtype, np.floating):
        if not bool(np.isfinite(pcm).all()):
            raise ValueError("pcm contains non-finite values")
        return pcm.astype(np.float32), 1
    raise TypeError(f"unsupported pcm dtype {pcm.dtype}")


class AudioPerceiver:
    """Stateful causal audio analyser.

    ``config`` accepts any key in ``_DEFAULT_CONFIG``.  ``sample_rate`` must
    match the submitted PCM; input is not resampled silently.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = _validate_config(config)
        self.sample_rate = int(self.config["sample_rate"])
        self._window = np.hanning(int(self.config["window_samples"])).astype(np.float32)
        n_fft = int(self.config["n_fft"])
        self._window_samples = int(self.config["window_samples"])
        self._hop_samples = int(self.config["hop_samples"])
        self._n_fft = n_fft
        self._sequence = 0
        self._origin_pts_ns: int | None = None
        self._total_samples = 0
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start_sample = 0
        self._previous_log_magnitude: np.ndarray | None = None
        self._flux_history: deque[float] = deque()
        self._frame_times: deque[float] = deque()
        self._onset_times: deque[float] = deque()
        self._last_onset_time = -np.inf
        self._tempo_period_s: float | None = None
        self._beat_offset_s = 0.0
        self._tempo_confidence = 0.0
        self._bpm: float | None = None
        self._last_tempo_update = -np.inf
        self._last_flux = 0.0
        self._last_chroma = np.zeros(12, dtype=np.float32)
        self._last_rms_dbfs = -120.0
        self._silence_duration = 0.0
        self._updated = False
        self._clock_reset = False
        self._new_onsets: list[float] = []

    # Public clock / lifecycle -------------------------------------------------
    @property
    def sequence(self) -> int:
        return self._sequence

    def set_clock(self, pts_ns: int | None) -> None:
        """Set the absolute PTS of the next submitted sample.

        This is only legal before audio has been submitted.  For a mid-stream
        correction, pass ``pts_ns`` to :meth:`process_block` instead; a large
        mismatch there resets short-term state rather than fabricating audio.
        """

        if pts_ns is None:
            self._origin_pts_ns = None
            return
        if isinstance(pts_ns, (bool, np.bool_)) or not isinstance(pts_ns, (int, np.integer)):
            raise TypeError("pts_ns must be an integer number of nanoseconds")
        if self._total_samples or self._pending.size:
            raise RuntimeError(
                "audio clock can only be set before the first sample; "
                "pass pts_ns to process_block for stream timestamps"
            )
        self._origin_pts_ns = int(pts_ns)

    def reset(self) -> None:
        """Clear all signal, tempo, and clock state."""

        self._sequence = 0
        self._origin_pts_ns = None
        self._reset_analysis(clear_clock=True)

    # Public processing --------------------------------------------------------
    def process_block(self, pcm: np.ndarray, pts_ns: int | None = None) -> AudioFrame:
        """Consume PCM and return the causal frame at the end of this block.

        ``pcm`` is ``(frames,)`` or ``(frames, 2)``.  Float samples are expected
        in [-1, 1]; int16/int32 are scaled.  ``pts_ns`` is absolute PTS of the
        first sample in this block.  The returned ``pts_ns`` is the PTS at the
        end of the submitted block (the time at which the causal estimates are
        current).
        """

        self._updated = False
        self._clock_reset = False
        self._new_onsets = []
        mono, channels = _pcm_to_mono(pcm)
        if not isinstance(mono, np.ndarray):
            raise TypeError("pcm conversion failed")
        if pts_ns is not None:
            if isinstance(pts_ns, (bool, np.bool_)) or not isinstance(
                pts_ns, (int, np.integer)
            ):
                raise TypeError("pts_ns must be an integer number of nanoseconds")
            pts_ns = int(pts_ns)
            reset = self._accept_block_clock(pts_ns)
            if reset:
                self._reset_analysis(clear_clock=False)
                self._origin_pts_ns = pts_ns
                self._clock_reset = True

        if mono.size:
            self._pending = np.concatenate((self._pending, mono))
            self._analyze_available()
            block_rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
            self._last_rms_dbfs = 20.0 * np.log10(max(block_rms, 1e-8))
            block_duration = mono.size / self.sample_rate
            if self._last_rms_dbfs < float(self.config["silence_dbfs"]):
                self._silence_duration += block_duration
                if self._silence_duration >= float(self.config["silence_reset_s"]):
                    # Do not keep an old beat grid across a long rest without
                    # evidence; audio timing must not become blind output.
                    self._tempo_period_s = None
                    self._tempo_confidence = 0.0
                    self._bpm = None
                    self._flux_history.clear()
                    self._frame_times.clear()
                    self._previous_log_magnitude = None
            else:
                self._silence_duration = 0.0
            self._total_samples += int(mono.size)

        now_time = self._total_samples / self.sample_rate
        self._sequence += 1

        pts_now = self._current_pts_ns()
        next_beat_s: float | None = None
        if self._tempo_period_s is not None:
            phase = self._beat_phase_at(now_time)
            next_beat_s = (1.0 - phase) * self._tempo_period_s
        next_beat_pts = (
            None
            if pts_now is None or next_beat_s is None
            else int(round(pts_now + next_beat_s * 1_000_000_000.0))
        )
        confident = bool(
            self._bpm is not None
            and self._tempo_confidence >= float(self.config["min_beat_confidence"])
            and self._last_rms_dbfs >= float(self.config["silence_dbfs"])
            and self._silence_duration < float(self.config["silence_reset_s"])
        )
        onsets = tuple(self._onsets_in_window(now_time))
        chroma = tuple(float(value) for value in self._last_chroma)
        new_onsets_pts = self._onset_pts(self._new_onsets)
        onsets_pts = self._onset_pts(onsets)
        return AudioFrame(
            sequence=self._sequence,
            t_s=float(now_time),
            sample_rate=self.sample_rate,
            pts_ns=pts_now,
            next_beat_pts_ns=next_beat_pts,
            onset_strength=float(self._last_flux),
            new_onsets_s=tuple(self._new_onsets),
            onsets_s=onsets,
            chroma=chroma,
            bpm=float(self._bpm) if self._bpm is not None else None,
            beat_phase=float(self._beat_phase_at(now_time)),
            next_beat_s=next_beat_s,
            beat_confidence=float(self._tempo_confidence),
            confident=confident,
            rms_dbfs=float(self._last_rms_dbfs),
            silent=bool(self._last_rms_dbfs < float(self.config["silence_dbfs"])),
            updated=bool(self._updated),
            clock_reset=bool(self._clock_reset),
            new_onsets_pts_ns=new_onsets_pts,
            onsets_pts_ns=onsets_pts,
        )

    def process_offline(
        self, pcm: np.ndarray, block_size: int = 512
    ) -> list[AudioFrame]:
        """Convenience driver for fixtures/tests; no timestamps are invented."""

        if not isinstance(pcm, np.ndarray) or pcm.ndim not in (1, 2):
            raise ValueError("pcm must be a 1-D or 2-D numpy array")
        if block_size < 1:
            raise ValueError("block_size must be positive")
        frames: list[AudioFrame] = []
        for start in range(0, pcm.shape[0], block_size):
            frames.append(self.process_block(pcm[start:start + block_size]))
        return frames

    # Internal clock -----------------------------------------------------------
    def _accept_block_clock(self, pts_ns: int) -> bool:
        if self._origin_pts_ns is None:
            # First timestamp anchors the current sample index, including any
            # pre-clock samples already analysed.
            self._origin_pts_ns = int(
                round(pts_ns - self._total_samples / self.sample_rate * 1e9)
            )
            return False
        expected = self._origin_pts_ns + self._total_samples / self.sample_rate * 1e9
        tolerance = float(self.config["pts_tolerance_s"]) * 1e9
        if abs(pts_ns - expected) <= tolerance:
            return False
        # A gap/overlap is a true discontinuity.  Drop buffered overlap and
        # short-term history; the caller can still use the new absolute clock.
        return True

    def _current_pts_ns(self) -> int | None:
        if self._origin_pts_ns is None:
            return None
        return int(round(
            self._origin_pts_ns + self._total_samples / self.sample_rate * 1e9
        ))

    # Internal analysis --------------------------------------------------------
    def _reset_analysis(self, clear_clock: bool) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_start_sample = 0
        self._total_samples = 0
        self._previous_log_magnitude = None
        self._flux_history.clear()
        self._frame_times.clear()
        self._onset_times.clear()
        self._last_onset_time = -np.inf
        self._tempo_period_s = None
        self._beat_offset_s = 0.0
        self._tempo_confidence = 0.0
        self._bpm = None
        self._last_tempo_update = -np.inf
        self._last_flux = 0.0
        self._last_chroma = np.zeros(12, dtype=np.float32)
        self._last_rms_dbfs = -120.0
        self._silence_duration = 0.0
        self._new_onsets = []
        if clear_clock:
            self._origin_pts_ns = None

    def _analyze_available(self) -> None:
        max_frames = int(self.config["history_s"] * self.sample_rate / self._hop_samples) + 2
        max_flux = max_frames
        while self._pending.size >= self._window_samples:
            frame = self._pending[: self._window_samples]
            frame_end_sample = self._pending_start_sample + self._window_samples
            frame_center_sample = frame_end_sample - self._window_samples * 0.5
            frame_time = frame_center_sample / self.sample_rate
            self._analyze_frame(frame, frame_time)
            self._pending = self._pending[self._hop_samples :]
            self._pending_start_sample += self._hop_samples
            while len(self._flux_history) > max_flux:
                self._flux_history.popleft()
            while len(self._frame_times) > max_flux:
                self._frame_times.popleft()

    def _analyze_frame(self, frame: np.ndarray, frame_time: float) -> None:
        self._updated = True
        spectrum = np.fft.rfft(frame * self._window, n=self._n_fft)
        magnitude = np.abs(spectrum).astype(np.float32)
        log_magnitude = np.log1p(magnitude)
        if self._previous_log_magnitude is None:
            flux = 0.0
        else:
            flux = float(np.mean(np.maximum(0.0, log_magnitude - self._previous_log_magnitude)))
        self._previous_log_magnitude = log_magnitude
        self._last_flux = flux

        self._last_chroma = self._chroma_from_magnitude(magnitude)

        self._flux_history.append(flux)
        self._frame_times.append(frame_time)
        self._detect_onset(flux, frame_time)
        self._maybe_update_tempo(frame_time)

    def _chroma_from_magnitude(self, magnitude: np.ndarray) -> np.ndarray:
        """Peak-interpolated chroma.

        Mapping every FFT bin to a semitone would split a low note's Hann
        leakage across neighbouring pitch classes (especially at 48 kHz with a
        short window).  Interpolating local spectral peaks first keeps a
        220 Hz tone on A rather than on G#/A# while remaining cheap.
        """

        if magnitude.size < 5:
            return np.zeros(12, dtype=np.float32)
        is_peak = (magnitude[1:-1] > magnitude[:-2]) & (
            magnitude[1:-1] >= magnitude[2:]
        )
        indices = np.flatnonzero(is_peak) + 1
        if indices.size == 0:
            return np.zeros(12, dtype=np.float32)
        frequencies = np.fft.rfftfreq(self._n_fft, d=1.0 / self.sample_rate)
        selected = frequencies[indices]
        valid = (
            (selected >= float(self.config["chroma_min_hz"]))
            & (selected <= float(self.config["chroma_max_hz"]))
        )
        indices = indices[valid]
        if indices.size == 0:
            return np.zeros(12, dtype=np.float32)
        left = magnitude[indices - 1].astype(np.float64)
        center = magnitude[indices].astype(np.float64)
        right = magnitude[indices + 1].astype(np.float64)
        denominator = left - 2.0 * center + right
        delta = np.zeros_like(center)
        usable = np.abs(denominator) > 1e-12
        delta[usable] = 0.5 * (left[usable] - right[usable]) / denominator[usable]
        delta = np.clip(delta, -0.5, 0.5)
        peak_frequencies = (indices + delta) * self.sample_rate / self._n_fft
        midi = 69.0 + 12.0 * np.log2(np.maximum(peak_frequencies, 1e-6) / 440.0)
        pitch_class = np.rint(midi).astype(np.int64) % 12
        chroma = np.bincount(
            pitch_class, weights=center * center, minlength=12
        ).astype(np.float32)
        total = float(chroma.sum())
        return chroma / total if total > 1e-12 else np.zeros(12, dtype=np.float32)

    def _detect_onset(self, flux: float, frame_time: float) -> None:
        history_s = float(self.config["onset_history_s"])
        needed = max(3, int(round(history_s / float(self.config["hop_s"]))))
        history = list(self._flux_history)
        # The current sample is in history; threshold from strictly prior data.
        prior = np.asarray(history[-needed - 1:-1], dtype=np.float64)
        if prior.size < 3:
            return
        baseline = float(np.median(prior))
        mad = float(np.median(np.abs(prior - baseline))) * 1.4826
        threshold = max(
            float(self.config["onset_min_flux"]),
            baseline + float(self.config["onset_threshold_k"]) * max(mad, 1e-5),
        )
        refractory = float(self.config["onset_refractory_s"])
        if flux > threshold and (frame_time - self._last_onset_time) >= refractory:
            self._last_onset_time = frame_time
            self._onset_times.append(frame_time)
            self._new_onsets.append(float(frame_time))

    def _maybe_update_tempo(self, frame_time: float) -> None:
        if frame_time - self._last_tempo_update < float(self.config["tempo_update_s"]):
            return
        if len(self._flux_history) < 8:
            return
        times = np.asarray(self._frame_times, dtype=np.float64)
        flux = np.asarray(self._flux_history, dtype=np.float64)
        duration = float(times[-1] - times[0]) if times.size > 1 else 0.0
        hop_s = float(self.config["hop_s"])
        min_duration = max(
            float(self.config["min_tempo_history_s"]),
            2.2 * 60.0 / float(self.config["min_bpm"]),
        )
        if duration < min_duration:
            return
        self._last_tempo_update = frame_time

        envelope = flux - float(np.median(flux))
        envelope = np.maximum(envelope, 0.0)
        energy = float(np.dot(envelope, envelope))
        if energy <= 1e-12:
            self._tempo_confidence = 0.0
            return
        centered = envelope - float(envelope.mean())
        correlation = np.correlate(centered, centered, mode="full")[
            centered.size - 1:
        ]
        correlation = correlation / max(float(correlation[0]), 1e-12)
        minimum_lag = max(2, int(floor(60.0 / float(self.config["max_bpm"]) / hop_s)))
        maximum_lag = min(
            centered.size - 2,
            int(ceil(60.0 / float(self.config["min_bpm"]) / hop_s)),
        )
        if maximum_lag <= minimum_lag:
            return
        prior_bpm = float(self.config["tempo_prior_bpm"])
        prior_octaves = max(float(self.config["tempo_prior_octaves"]), 0.05)
        lags = np.arange(minimum_lag, maximum_lag + 1)
        bpm = 60.0 / (lags * hop_s)
        prior = np.exp(-0.5 * (np.log2(bpm / prior_bpm) / prior_octaves) ** 2)
        # Low-weight harmonics reinforce a beat period without making a
        # half-tempo period win merely because it contains two beats.
        scores = correlation[lags].copy()
        for multiple, weight in ((2, 0.12), (3, 0.04)):
            harmonic_lag = np.minimum(lags * multiple, correlation.size - 1)
            scores += weight * correlation[harmonic_lag]
        scores *= prior
        best_index = int(np.argmax(scores))
        best_lag = int(lags[best_index])
        if best_lag <= 1 or best_lag >= correlation.size - 1:
            return

        # Octave ambiguity: a pattern whose every-other-beat correlation is
        # almost as strong can win the half-tempo period.  Prefer the faster
        # period when it is also strongly supported and remains inside the
        # configured BPM range.  This does not fabricate subdivisions: the
        # faster lag must have substantial correlation of its own.
        chosen_lag = best_lag
        for _ in range(2):
            faster_bpm = 2.0 * 60.0 / (chosen_lag * hop_s)
            if faster_bpm > float(self.config["max_bpm"]):
                break
            half = chosen_lag / 2.0
            half_candidates = [
                lag for lag in (int(floor(half)), int(ceil(half)))
                if minimum_lag <= lag <= maximum_lag
            ]
            if not half_candidates:
                break
            half_lag = max(half_candidates, key=lambda lag: scores[lag - minimum_lag])
            half_score = float(scores[half_lag - minimum_lag])
            chosen_score = float(scores[chosen_lag - minimum_lag])
            if (
                half_score >= 0.70 * chosen_score
                and float(correlation[half_lag]) >= 0.55 * float(correlation[chosen_lag])
            ):
                chosen_lag = half_lag
            else:
                break
        best_lag = chosen_lag

        left = float(correlation[best_lag - 1])
        center = float(correlation[best_lag])
        right = float(correlation[best_lag + 1])
        denominator = left - 2.0 * center + right
        delta = 0.0 if abs(denominator) < 1e-9 else 0.5 * (left - right) / denominator
        delta = float(np.clip(delta, -0.75, 0.75))
        period_s = (best_lag + delta) * hop_s
        if not (60.0 / float(self.config["max_bpm"]) * 0.98 <= period_s
                <= 60.0 / float(self.config["min_bpm"]) * 1.02):
            return

        weights = np.maximum(envelope - float(np.median(envelope)), 0.0)
        if float(weights.sum()) <= 1e-12:
            weights = envelope
        phases = np.mod(times / period_s, 1.0)
        circular = np.sum(weights * np.exp(2j * pi * phases))
        weight_sum = float(weights.sum())
        concentration = float(abs(circular) / max(weight_sum, 1e-12))
        offset = (float(np.angle(circular)) / (2.0 * pi) % 1.0) * period_s
        periodicity = float(np.clip(center, 0.0, 1.0))
        history_factor = float(np.clip(
            (duration - float(self.config["min_tempo_history_s"])) / 1.0 + 0.55,
            0.45,
            1.0,
        ))
        confidence = float(np.clip(
            periodicity * (0.55 + 0.45 * concentration) * history_factor,
            0.0,
            1.0,
        ))
        self._bpm = float(60.0 / period_s)
        self._tempo_period_s = float(period_s)
        self._beat_offset_s = float(offset)
        self._tempo_confidence = confidence

    def _beat_phase_at(self, now_time: float) -> float:
        if self._tempo_period_s is None:
            return 0.0
        return float(((now_time - self._beat_offset_s) % self._tempo_period_s)
                     / self._tempo_period_s)

    def _onset_pts(self, onsets: tuple[float, ...] | list[float]) -> tuple[int, ...]:
        if self._origin_pts_ns is None:
            return ()
        return tuple(
            int(round(self._origin_pts_ns + float(value) * 1_000_000_000.0))
            for value in onsets
        )

    def _onsets_in_window(self, now_time: float) -> list[float]:
        cutoff = now_time - float(self.config["recent_onset_s"])
        while self._onset_times and self._onset_times[0] < cutoff:
            self._onset_times.popleft()
        return list(self._onset_times)
