"""Align captured game music to its reference and schedule chart-space outputs."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


class IntroAudioMatcher:
    """Match two disjoint short PCM windows against the known song intro."""

    def __init__(self, reference, rate_hz):
        self.reference = np.asarray(reference, dtype=np.float64)
        self.rate_hz = rate_hz
        self.width = round(.022 * rate_hz)
        if (rate_hz <= 0 or self.width < 3 or self.reference.ndim != 1
                or len(self.reference) < 2 * self.width or not np.isfinite(self.reference).all()):
            raise ValueError("invalid reference for intro matching")
        # Accumulate in double precision. The quiet intro can be orders of
        # magnitude softer than peaks later in the same reference.
        def window_sum(data):
            prefix = np.r_[0., np.cumsum(data)]
            return prefix[self.width:] - prefix[:-self.width]

        total = window_sum(self.reference)
        energy = window_sum(self.reference ** 2) - total ** 2 / self.width
        self.norm = np.sqrt(np.maximum(0., energy))

    def _unique(self, samples):
        centered = samples - samples.mean()
        norm = np.linalg.norm(centered)
        if norm == 0:
            return None
        products = np.correlate(self.reference, centered)
        scores = np.divide(products, self.norm * norm, out=np.zeros_like(products),
                           where=self.norm > 1e-10)
        index = int(scores.argmax())
        exclusion = max(1, round(.012 * self.rate_hz))
        competitor = max(np.max(scores[:max(0, index - exclusion)], initial=-1.),
                         np.max(scores[index + exclusion + 1:], initial=-1.))
        if scores[index] < .96 or scores[index] - competitor < .10:
            return None
        return index, float(scores[index])

    def match_tail(self, captured, end_pts_us):
        """Return independent (song-zero PTS, correlation) votes for this tail."""
        width = self.width
        tail = np.asarray(captured[-2 * width:], dtype=np.float64)
        if tail.shape != (2 * width,) or not np.isfinite(tail).all():
            return None
        left = self._unique(tail[:width])
        if left is None:
            return None
        right = self._unique(tail[width:])
        if right is None or abs(right[0] - left[0] - width) > .0015 * self.rate_hz:
            return None
        return [(end_pts_us - round((distance + index) * 1e6 / self.rate_hz), score)
                for (index, score), distance in ((left, 2 * width), (right, width))]


def match_music(reference, captured, *, rate_hz, min_duration_ms=80):
    """Return the reference sample at the start of a unique captured PCM window.

    Inputs are mono and sampled at the same rate. Removing the mean and scaling
    each window allows a quiet intro to lock before the first loud transient.
    Callers should confirm the epoch with another window on the same PTS clock.
    """
    reference = np.asarray(reference, dtype=np.float32)
    captured = np.asarray(captured, dtype=np.float32)
    if (rate_hz <= 0 or min_duration_ms <= 0 or reference.ndim != 1
            or captured.ndim != 1 or len(captured) < rate_hz * min_duration_ms / 1000
            or len(captured) > len(reference)):
        return None
    if not np.isfinite(captured).all() or not np.isfinite(reference).all():
        return None
    captured = captured - captured.mean()
    level = float(np.max(np.abs(captured)))
    if level == 0:
        return None
    scores = cv2.matchTemplate(reference[None, :], (captured / level)[None, :],
                               cv2.TM_CCOEFF_NORMED)[0]
    peak = int(scores.argmax())
    correlation = float(scores[peak])
    exclusion = max(1, round(rate_hz * .025))
    competitors = np.r_[scores[:max(0, peak - exclusion)], scores[peak + exclusion + 1:]]
    if (not competitors.size or correlation < .90
            or correlation - float(competitors.max()) < .12):
        return None
    return peak, correlation


@dataclass(frozen=True)
class AffTimingCalibration:
    """Signed visual minus audio time, then positive presentation and input lags."""

    crossing_minus_audio_prediction_ms: float
    capture_pts_minus_draw_ms: float
    send_to_callback_ms: float
    in_game_adjustment_ms: float = 0.

    def __post_init__(self):
        if (not all(map(isfinite, (self.crossing_minus_audio_prediction_ms,
                                    self.capture_pts_minus_draw_ms, self.send_to_callback_ms,
                                    self.in_game_adjustment_ms)))
                or self.capture_pts_minus_draw_ms < 0 or self.send_to_callback_ms < 0):
            raise ValueError("invalid audio, presentation or touch latency measurement")

    @property
    def dispatch_shift_ms(self):
        return (self.crossing_minus_audio_prediction_ms - self.capture_pts_minus_draw_ms
                - self.send_to_callback_ms + self.in_game_adjustment_ms)

    def dispatch_audio_ms(self, chart_ms, aff_offset_ms):
        """Time from matched music sample zero to a planned host send."""
        return chart_ms + aff_offset_ms + self.dispatch_shift_ms
