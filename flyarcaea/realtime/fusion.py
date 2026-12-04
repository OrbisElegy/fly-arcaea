"""Causal vision/audio timing fusion with an observational ablation.

Audio never moves a target unless the vision prediction and an observed onset or
a predicted beat agree within a small window.  There is no blanket snapping of
notes to every onset, and the vision-only prediction is always retained as a
shadow for ablation reporting.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class FusionResult:
    vision_media_ns: int
    fused_media_ns: int
    delta_ms: float
    source: str
    used: bool
    confidence: float
    reason: str
    audio_confident: bool
    audio_age_ms: float | None = None

    @property
    def ablated_media_ns(self) -> int:
        """Counterfactual vision-only time; never used for injection."""

        return self.vision_media_ns


@dataclass(slots=True)
class AudioFusion:
    max_adjust_ms: float = 55.0
    max_correction_ms: float = 42.0
    gain: float = 0.72
    min_vision_confidence: float = 0.20
    min_beat_confidence: float = 0.28
    onset_window_ms: float = 95.0
    onset_max_age_ms: float = 700.0
    pulse_min_onsets: int = 4
    pulse_min_period_ms: float = 65.0
    pulse_max_period_ms: float = 180.0
    pulse_max_residual_ms: float = 12.0
    pulse_extend_periods: int = 2
    pulse_tolerance_ms: float = 20.0
    prediction_horizon_ms: float = 1800.0
    history_ms: float = 2500.0
    max_audio_age_ms: float = 260.0
    _onsets_ns: deque[int] = field(default_factory=deque)
    _beats_ns: deque[int] = field(default_factory=deque)
    _last_pts_ns: int | None = None
    _origin_ns: int | None = None
    _confident: bool = False
    _bpm: float | None = None
    _beat_confidence: float = 0.0
    _onset_strength: float = 0.0
    _rms_dbfs: float = -120.0
    _silent: bool = True
    _updated_host_ns: int = 0
    _last_audio_host_ns: int = 0
    _updates: int = 0
    _used: int = 0
    _correction_sum_ms: float = 0.0
    _clock_resets: int = 0
    _validated_onsets: int = 0

    def observe_energy(self, rms_dbfs: float, host_ns: int) -> None:
        self._rms_dbfs = float(rms_dbfs)
        self._updated_host_ns = int(host_ns)

    def observe(self, result: Any | None, block_pts_ns: int, host_ns: int) -> None:
        """Consume one ordered AudioFrame result (causal).

        A ``clock_reset`` (or a large backwards PTS jump) discards the old
        audio epoch, onset history, and beat grid before the new block is
        interpreted.  Mixing pre- and post-reset audio timestamps would silently
        corrupt fusion timing.
        """

        self._updated_host_ns = int(host_ns)
        self._updates += 1
        if result is None:
            return
        self._last_audio_host_ns = int(host_ns)
        result_pts = getattr(result, "pts_ns", None)
        if result_pts is None:
            result_pts = int(block_pts_ns)
        result_pts = int(result_pts)
        reset = bool(getattr(result, "clock_reset", False))
        if self._last_pts_ns is not None and result_pts < self._last_pts_ns - 500_000_000:
            reset = True
        if reset:
            self._clear_audio_timeline()
            self._clock_resets += 1
        time_s = float(getattr(result, "t_s", 0.0) or 0.0)
        # AudioFrame times are relative to the first audio sample.  Recover the
        # absolute device origin from the frame's original PTS, never by
        # independently zeroing audio at the current video frame.
        if self._origin_ns is None:
            self._origin_ns = result_pts - int(round(time_s * 1e9))
        origin_ns = self._origin_ns
        self._last_pts_ns = result_pts
        self._confident = bool(getattr(result, "confident", False))
        self._bpm = getattr(result, "bpm", None)
        self._beat_confidence = float(getattr(result, "beat_confidence", 0.0) or 0.0)
        self._onset_strength = float(getattr(result, "onset_strength", 0.0) or 0.0)
        self._rms_dbfs = float(getattr(result, "rms_dbfs", self._rms_dbfs) or self._rms_dbfs)
        self._silent = bool(getattr(result, "silent", False))

        # Retained onset PTS are already validated by the causal audio detector.
        # Keep them even when the latest block's flux is below the old .03 gate:
        # quiet passages must not lose all timestamped events.
        for onset_ns in tuple(getattr(result, "onsets_pts_ns", ()) or ()):
            self._add_onset_ns(int(onset_ns), result_pts)
        for onset_ns in tuple(getattr(result, "new_onsets_pts_ns", ()) or ()):
            self._add_onset_ns(int(onset_ns), result_pts)
        for onset in tuple(getattr(result, "onsets_s", ()) or ()):
            self._add_onset_ns(origin_ns + int(round(float(onset) * 1e9)), result_pts)
        for onset in tuple(getattr(result, "new_onsets_s", ()) or ()):
            self._add_onset_ns(origin_ns + int(round(float(onset) * 1e9)), result_pts)
        cutoff = result_pts - int(max(self.history_ms, self.onset_max_age_ms) * 1e6)
        if len(self._onsets_ns) > 1:
            self._onsets_ns = deque(sorted(set(self._onsets_ns)))
        while self._onsets_ns and self._onsets_ns[0] < cutoff:
            self._onsets_ns.popleft()

        next_beat_pts = getattr(result, "next_beat_pts_ns", None)
        bpm = self._bpm
        if next_beat_pts is not None and bpm and 20.0 <= float(bpm) <= 400.0:
            period_ns = int(round(60.0 / float(bpm) * 1e9))
            beat = int(next_beat_pts)
            limit = result_pts + int(self.prediction_horizon_ms * 1e6)
            beats = []
            while beat <= limit:
                if beat >= result_pts - period_ns:
                    beats.append(beat)
                beat += period_ns
                if len(beats) > 16:
                    break
            self._beats_ns = deque(beats)
        elif next_beat_pts is not None:
            self._beats_ns = deque([int(next_beat_pts)])

    def _add_onset_ns(self, onset_ns: int, result_pts: int) -> None:
        if onset_ns < result_pts - int(self.history_ms * 1e6):
            return
        if onset_ns > result_pts + 2_000_000:
            return
        if onset_ns not in self._onsets_ns:
            self._onsets_ns.append(onset_ns)
            self._validated_onsets += 1

    def _clear_audio_timeline(self) -> None:
        self._onsets_ns.clear()
        self._beats_ns.clear()
        self._last_pts_ns = None
        self._origin_ns = None
        self._confident = False
        self._bpm = None
        self._beat_confidence = 0.0
        self._onset_strength = 0.0
        self._silent = True

    def latest_status(self) -> dict[str, Any]:
        return {
            "confident": self._confident,
            "bpm": self._bpm,
            "beat_confidence": self._beat_confidence,
            "onset_strength": self._onset_strength,
            "rms_dbfs": self._rms_dbfs,
            "silent": self._silent,
            "onsets": len(self._onsets_ns),
            "beats": len(self._beats_ns),
            "updates": self._updates,
            "used": self._used,
            "correction_sum_ms": round(self._correction_sum_ms, 3),
            "clock_resets": self._clock_resets,
            "validated_onsets": self._validated_onsets,
            "audio_age_ms": self.audio_age_ms(),
        }

    def audio_age_ms(self, now_host_ns: int | None = None) -> float | None:
        """Host-monotonic age of the last actual audio result.

        This deliberately never subtracts a device PTS from a host timestamp:
        the two clocks are only related through the shared media clock.
        """

        if not self._last_audio_host_ns:
            return None
        now = int(now_host_ns) if now_host_ns is not None else self._updated_host_ns
        return (now - self._last_audio_host_ns) / 1e6

    def reset(self) -> None:
        self._clear_audio_timeline()
        self._last_audio_host_ns = 0
        self._updated_host_ns = 0
        self._updates = 0
        self._used = 0
        self._correction_sum_ms = 0.0
        self._clock_resets = 0
        self._validated_onsets = 0

    def refine(
        self,
        *,
        frame_pts_ns: int,
        eta_s: float,
        confidence: float,
        kind: str = "note",
        track_id: int | None = None,
        hits: int = 0,
        use_audio: bool = True,
        now_host_ns: int | None = None,
    ) -> FusionResult:
        """Return a fused target time, or the exact vision time when unconvinced."""

        vision_ns = int(frame_pts_ns) + int(round(float(eta_s) * 1e9))
        if not use_audio or self._last_pts_ns is None:
            return FusionResult(
                vision_media_ns=vision_ns,
                fused_media_ns=vision_ns,
                delta_ms=0.0,
                source="vision",
                used=False,
                confidence=float(confidence),
                reason="no_audio",
                audio_confident=self._confident,
                audio_age_ms=self.audio_age_ms(now_host_ns),
            )
        age_ms = self.audio_age_ms(now_host_ns)
        if age_ms is None or age_ms > self.max_audio_age_ms:
            return self._vision_only(
                vision_ns,
                confidence,
                "stale_audio" if age_ms is not None else "no_audio_time",
                now_host_ns,
            )
        if self._silent:
            return self._vision_only(vision_ns, confidence, "silent_audio", now_host_ns)
        if float(confidence) < self.min_vision_confidence:
            return self._vision_only(vision_ns, confidence, "low_vision_confidence", now_host_ns)
        if kind != "note":
            return self._vision_only(vision_ns, confidence, "vision_only_kind", now_host_ns)
        if self._last_pts_ns is not None and vision_ns - self._last_pts_ns > self.prediction_horizon_ms * 1e6:
            return self._vision_only(vision_ns, confidence, "beyond_audio_horizon", now_host_ns)

        delta_ns = 0
        source = "vision"
        best = None
        # Validated retained onsets are eligible by age and visual agreement,
        # independent of the latest block's flux.  There is still no audio-only
        # action: refine() only runs for a vision target.
        onset_agreement_ns = min(self.onset_window_ms, self.max_adjust_ms) * 1e6
        if self._last_pts_ns is not None:
            for onset_ns in self._onsets_ns:
                delta = onset_ns - vision_ns
                if abs(delta) > onset_agreement_ns:
                    continue
                if onset_ns > self._last_pts_ns + 2_000_000:
                    continue  # future audio was never observed; stay causal
                if self._last_pts_ns - onset_ns > self.onset_max_age_ms * 1e6:
                    continue
                score = abs(delta)
                if best is None or score < best[0]:
                    best = (score, delta, "onset", 0.85)
        # A short causal pulse train is stronger evidence than a single close
        # onset when the vision strike is still ahead of the current PCM.  It
        # is allowed to project only 1-2 periods and only wins within 20 ms.
        pulse_delta = self._pulse_prediction(vision_ns)
        if pulse_delta is not None:
            score = abs(pulse_delta)
            if best is None or score < best[0]:
                best = (score, pulse_delta, "pulse", 0.92)
        # Predicted rhythm: secondary timing only.  A beat must agree with the
        # vision prediction and the beat grid must be reasonably confident.
        if self._beat_confidence >= self.min_beat_confidence and self._bpm:
            for beat_ns in self._beats_ns:
                delta = beat_ns - vision_ns
                if abs(delta) > self.max_adjust_ms * 1e6:
                    continue
                if abs(delta) > self.prediction_horizon_ms * 1e6:
                    continue
                score = abs(delta) + 2_000_000  # slightly prefer observed onsets
                if best is None or score < best[0]:
                    best = (score, delta, "beat", 0.70 * self._beat_confidence)
        if best is None:
            return self._vision_only(vision_ns, confidence, "no_agreeing_audio", now_host_ns)
        _, delta, source, agreement = best
        # Blend instead of snapping: audio wins only up to max_correction_ms.
        correction = max(
            -self.max_correction_ms * 1e6,
            min(self.max_correction_ms * 1e6, delta * self.gain),
        )
        fused_ns = vision_ns + int(round(correction))
        used = abs(correction) >= 0.5e6
        confidence_out = float(confidence) * (0.75 + 0.25 * agreement)
        if used:
            self._used += 1
            self._correction_sum_ms += correction / 1e6
        return FusionResult(
            vision_media_ns=vision_ns,
            fused_media_ns=fused_ns,
            delta_ms=correction / 1e6,
            source=source,
            used=used,
            confidence=confidence_out,
            reason="audio_agrees" if used else "below_correction_threshold",
            audio_confident=self._confident,
            audio_age_ms=age_ms,
        )

    def _pulse_prediction(self, vision_ns: int) -> int | None:
        """Project a short causal onset pulse train, never more than 2 periods.

        Requires at least four recent observed onsets with consecutive intervals
        in 65-180 ms, a median-period fit with bounded residuals, and a vision
        strike that is still ahead of the current PCM. Returns the signed
        offset to the nearest agreeing future pulse, or None.
        """

        if self._last_pts_ns is None or vision_ns <= self._last_pts_ns:
            return None
        cutoff = self._last_pts_ns - int(self.onset_max_age_ms * 1e6)
        onsets = [
            onset
            for onset in self._onsets_ns
            if onset >= cutoff and onset <= self._last_pts_ns + 2_000_000
        ]
        count = max(4, int(self.pulse_min_onsets))
        if len(onsets) < count:
            return None
        tail = onsets[-count:]
        intervals = [tail[index + 1] - tail[index] for index in range(len(tail) - 1)]
        low = int(self.pulse_min_period_ms * 1e6)
        high = int(self.pulse_max_period_ms * 1e6)
        if any(interval < low or interval > high for interval in intervals):
            return None
        period_ns = int(round(statistics.median(intervals)))
        period_ms = period_ns / 1e6
        residual_ns = max(abs(interval - period_ns) for interval in intervals)
        tolerance_ns = int(
            max(self.pulse_max_residual_ms, min(18.0, period_ms * 0.08)) * 1e6
        )
        if residual_ns > tolerance_ns:
            return None
        # A clear phase fit from the timestamps: each onset should be close to
        # first + i*period over the short tail.
        phase_residual = max(
            abs((tail[index] - tail[0]) - index * period_ns)
            for index in range(len(tail))
        )
        if phase_residual > tolerance_ns * 2:
            return None
        agreement_ns = min(self.pulse_tolerance_ms, self.max_adjust_ms) * 1e6
        best = None
        for step in range(1, max(1, int(self.pulse_extend_periods)) + 1):
            projected = tail[-1] + step * period_ns
            if projected <= self._last_pts_ns:
                continue
            delta = projected - vision_ns
            if abs(delta) > agreement_ns:
                continue
            score = abs(delta)
            if best is None or score < best[0]:
                best = (score, delta)
        return None if best is None else best[1]

    def _vision_only(
        self,
        vision_ns: int,
        confidence: float,
        reason: str,
        now_host_ns: int | None = None,
    ) -> FusionResult:
        return FusionResult(
            vision_media_ns=vision_ns,
            fused_media_ns=vision_ns,
            delta_ms=0.0,
            source="vision",
            used=False,
            confidence=float(confidence),
            reason=reason,
            audio_confident=self._confident,
            audio_age_ms=self.audio_age_ms(now_host_ns),
        )
