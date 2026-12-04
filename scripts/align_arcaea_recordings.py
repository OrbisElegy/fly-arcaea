"""Align two local recordings by independent audio anchors in native media PTS."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np


MIN_AUDIO_COVERAGE = .85


@dataclass(frozen=True)
class AudioWindow:
    samples: np.ndarray
    covered: np.ndarray
    rate: int
    first_sample: int
    packet_indices: np.ndarray | None = None
    packet_first_samples: np.ndarray | None = None
    breaks: np.ndarray | None = None
    window_last_sample: int | None = None

    @property
    def start_s(self) -> float:
        return self.first_sample / self.rate

    @property
    def end_s(self) -> float:
        end = self.window_last_sample if self.window_last_sample is not None else self.first_sample + len(self.samples)
        return end / self.rate

    def pts_at(self, index: float) -> float:
        if self.packet_indices is None:
            return self.start_s + index / self.rate
        packet = np.searchsorted(self.packet_indices, index, side='right') - 1
        return (self.packet_first_samples[packet] + index - self.packet_indices[packet]) / self.rate

    def index_at(self, pts_s: float) -> int:
        target = round(pts_s * self.rate)
        if self.packet_indices is None:
            return target - self.first_sample
        if not self.first_sample <= target < self.window_last_sample:
            return -1
        packet = np.searchsorted(self.packet_first_samples, target, side='right') - 1
        if packet < 0:
            return 0
        end = self.packet_indices[packet + 1] if packet + 1 < len(self.packet_indices) else len(self.samples)
        return min(end, self.packet_indices[packet] + target - self.packet_first_samples[packet])


@dataclass(frozen=True)
class Peak:
    center_s: float
    correlation: float


@dataclass(frozen=True)
class Anchor:
    center_s: float
    peaks: tuple[Peak, ...]
    rejection: str | None = None


def read_audio_window(path: Path, start_s: float, end_s: float, rate: int = 8_000, *, packet_pcm: bool = False) -> AudioWindow:
    """Resample one finite PTS interval, preserving its absolute position and gaps."""
    import av

    if rate <= 0 or not all(map(math.isfinite, (start_s, end_s))) or start_s >= end_s:
        raise ValueError('Audio window requires a finite ordered start and end and a positive sample rate')
    first = math.ceil(start_s * rate)
    last = math.ceil(end_s * rate)
    if last <= first:
        raise ValueError('Audio window contains no samples at the requested rate')
    samples = np.zeros(last - first, dtype=np.float32)
    covered = np.zeros(last - first, dtype=bool)
    previous_end = None
    packet_arrays = []
    packet_indices = []
    packet_starts = []
    breaks = []
    packed_length = 0
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f'No audio stream in {path}')
        stream = container.streams.audio[0]
        native_start = stream.start_time or 0
        seek_to = math.floor((start_s - 2.0) / float(stream.time_base))
        if seek_to > native_start:
            container.seek(seek_to, stream=stream, backward=True)
        jitter_samples = max(2, math.ceil(float(stream.time_base) * rate))
        resampler = av.AudioResampler(format='fltp', layout='mono', rate=rate)

        def copy_resampled(frame):
            nonlocal previous_end, packed_length
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f'Audio block lacks a timestamp in {path}')
            start = round(frame.pts * frame.time_base * rate)
            if not packet_pcm and previous_end is not None and abs(start - previous_end) <= jitter_samples:
                start = previous_end  # Ignore only the container timestamp's quantization.
            discontinuity = previous_end is not None and abs(start - previous_end) > round(.080 * rate)
            previous_end = start + frame.samples
            left, right = max(first, start), min(last, previous_end)
            if left < right:
                block = frame.to_ndarray().reshape(-1)[left - start:right - start]
                if packet_pcm:
                    if packet_starts and left < packet_starts[-1]:
                        raise ValueError(f'Audio packet PTS runs backwards in {path}')
                    if discontinuity and packet_indices:
                        breaks.append(packed_length)
                    packet_arrays.append(block)
                    packet_indices.append(packed_length)
                    packet_starts.append(left)
                    packed_length += len(block)
                else:
                    offset = slice(left - first, right - first)
                    existing = covered[offset]
                    np.copyto(samples[offset], block, where=~existing)
                    covered[offset] = True
            return start >= last if packet_pcm else previous_end >= last

        reached_end = False
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f'Audio block lacks a timestamp in {path}')
            reached_end = any(copy_resampled(out) for out in resampler.resample(frame))
            if reached_end:
                break
        if not reached_end:
            for frame in resampler.resample(None):
                if copy_resampled(frame):
                    break
    if packet_arrays:
        samples = np.concatenate(packet_arrays)
        covered = np.ones(len(samples), dtype=bool)
    if not covered.any():
        raise ValueError(f'No timestamped audio in {path} during {start_s:g}–{end_s:g} seconds')
    if not np.isfinite(samples).all():
        raise ValueError(f'Nonfinite audio samples in {path}')
    if packet_pcm:
        return AudioWindow(samples, covered, rate, first, np.array(packet_indices), np.array(packet_starts),
                           np.array(breaks, dtype=np.int64), last)
    return AudioWindow(samples, covered, rate, first)


def _emphasize(window: AudioWindow) -> np.ndarray:
    audio = window.samples.copy()
    audio[1:] -= .80 * window.samples[:-1] * window.covered[:-1]
    audio[~window.covered] = 0
    return audio


def _prefix(values: np.ndarray, dtype) -> np.ndarray:
    result = np.empty(len(values) + 1, dtype=dtype)
    result[0] = 0
    np.cumsum(values, dtype=dtype, out=result[1:])
    return result


class _Correlator:
    def __init__(self, search: AudioWindow, length: int):
        self.length = length
        self.search = search
        audio = _emphasize(search) if search.packet_indices is None else search.samples
        self.n_fft = 1 << (len(audio) + length - 2).bit_length()
        self.spectrum = np.fft.rfft(audio, n=self.n_fft)
        levels = _prefix(audio, np.float64)
        powers = _prefix(np.square(audio, dtype=np.float64), np.float64)
        gaps = _prefix(~search.covered, np.int64)
        sums = levels[length:] - levels[:-length]
        variance = powers[length:] - powers[:-length] - sums * sums / length
        self.denominator = np.sqrt(np.maximum(0.0, variance))
        missing = gaps[length:] - gaps[:-length]
        self.valid = (missing <= round((1 - MIN_AUDIO_COVERAGE) * length)) & (
            self.denominator >= 1e-5 * math.sqrt(length))
        if search.breaks is not None:
            for seam in search.breaks:
                self.valid[max(0, seam - length + 1):seam] = False

    def peaks(self, template: np.ndarray, min_correlation: float, max_peaks: int = 6) -> tuple[Peak, ...]:
        centered = template.astype(np.float64)
        centered -= centered.mean()
        energy = np.linalg.norm(centered)
        if energy < 1e-5 * math.sqrt(self.length):
            return ()
        spectrum = np.fft.rfft(centered[::-1], n=self.n_fft)
        raw = np.fft.irfft(self.spectrum * spectrum, n=self.n_fft)[self.length - 1:len(self.search.samples)]
        scores = np.divide(raw, self.denominator * energy, out=np.zeros_like(raw), where=self.valid)
        amplitudes = np.minimum(np.abs(scores), 1.0)
        exclusion = round(.080 * self.search.rate)
        result = []
        for _ in range(max_peaks):
            peak = int(amplitudes.argmax())
            strength = amplitudes[peak]
            if strength < min_correlation:
                break
            adjustment = 0.0
            if 0 < peak < len(amplitudes) - 1 and self.valid[peak - 1:peak + 2].all():
                before, middle, after = amplitudes[peak - 1:peak + 2]
                denominator = before - 2 * middle + after
                if denominator < -1e-12:
                    adjustment = float(np.clip(.5 * (before - after) / denominator, -.5, .5))
            center = self.search.pts_at(peak + adjustment + (self.length - 1) / 2)
            result.append(Peak(center, math.copysign(float(strength), scores[peak])))
            amplitudes[max(0, peak - exclusion):peak + exclusion + 1] = 0
        return tuple(result)


@dataclass(frozen=True)
class _Fit:
    offset_s: float
    ratio: float
    members: tuple[tuple[int, int], ...]
    residual_s: tuple[float, ...]
    strength: float


def _support(anchors: list[Anchor], offset: float, ratio: float, sign: float, tolerance: float):
    result = []
    for index, anchor in enumerate(anchors):
        estimated = offset + ratio * anchor.center_s
        eligible = [(rank, peak) for rank, peak in enumerate(anchor.peaks)
                    if peak.correlation * sign > 0 and abs(peak.center_s - estimated) <= tolerance]
        if eligible:
            rank, _ = min(eligible, key=lambda item: (abs(item[1].center_s - estimated), -abs(item[1].correlation)))
            result.append((index, rank))
    return tuple(result)


def _least_squares(anchors: list[Anchor], members: tuple[tuple[int, int], ...]) -> _Fit:
    x = np.array([anchors[i].center_s for i, _ in members])
    peaks = [anchors[i].peaks[j] for i, j in members]
    y = np.array([peak.center_s for peak in peaks])
    dx, dy = x - x.mean(), y - y.mean()
    ratio = float(np.dot(dx, dy) / np.dot(dx, dx))
    offset = float(y.mean() - ratio * x.mean())
    residuals = tuple(float(value) for value in y - (offset + ratio * x))
    return _Fit(offset, ratio, members, residuals, float(np.mean([abs(peak.correlation) for peak in peaks])))


def _hypotheses(anchors: list[Anchor], min_support: int, rate_tolerance: float, tolerance: float) -> list[_Fit]:
    fits = {}
    tested = set()
    for first, anchor in enumerate(anchors):
        for other in anchors[first + 1:]:
            span = other.center_s - anchor.center_s
            for left in anchor.peaks:
                for right in other.peaks:
                    ratio = (right.center_s - left.center_s) / span
                    if abs(ratio - 1.0) > rate_tolerance or left.correlation * right.correlation <= 0:
                        continue
                    offset = left.center_s - ratio * anchor.center_s
                    sign = math.copysign(1, left.correlation)
                    members = _support(anchors, offset, ratio, sign, tolerance)
                    if len(members) < min_support or members in tested:
                        continue
                    tested.add(members)
                    fitted = _least_squares(anchors, members)
                    members = _support(anchors, fitted.offset_s, fitted.ratio, sign, tolerance)
                    if len(members) < min_support or members in fits:
                        continue
                    fitted = _least_squares(anchors, members)
                    if abs(fitted.ratio - 1.0) <= rate_tolerance and max(map(abs, fitted.residual_s)) <= tolerance:
                        fits[members] = fitted
    return sorted(fits.values(), key=lambda fit: (-len(fit.members), -fit.strength,
                                                   np.mean(np.square(fit.residual_s))))


def _anchor_starts(reference: AudioWindow, length: int, count: int, explicit_s: tuple[float, ...]) -> list[int]:
    if explicit_s:
        starts = sorted(reference.index_at(t) for t in explicit_s)
    else:
        count = min(count, len(reference.samples) // length)
        starts = np.rint(np.linspace(0, len(reference.samples) - length, count)).astype(int).tolist()
    if len(starts) < 3:
        raise ValueError('At least three disjoint reference anchors must fit inside the window')
    if starts[0] < 0 or starts[-1] + length > len(reference.samples):
        raise ValueError('A reference anchor lies outside the reference window')
    if any(right - left < length for left, right in zip(starts, starts[1:])):
        raise ValueError('Reference anchors overlap; select distinct start PTS')
    return starts


def _window_metadata(window: AudioWindow) -> dict:
    result = {'start_pts_s': window.start_s, 'end_pts_s': window.end_s}
    if window.packet_indices is None:
        result['covered_fraction'] = round(float(window.covered.mean()), 6)
    else:
        result.update(decoded_pcm_duration_seconds=len(window.samples) / window.rate,
                      decoded_packet_count=len(window.packet_indices),
                      large_packet_pts_jumps=len(window.breaks))
    return result


def align(reference: AudioWindow, candidate: AudioWindow, *, anchor_s: float = 4.0, anchors: int = 7,
          anchor_at: tuple[float, ...] = (), min_correlation: float = .32,
          rate_tolerance: float = .01, max_residual_ms: float = 18.0) -> dict:
    """Find a coherent absolute-time mapping, or return a rejected report."""
    if reference.rate != candidate.rate:
        raise ValueError('Both recordings must use the same analysis sample rate')
    if (reference.packet_indices is None) != (candidate.packet_indices is None):
        raise ValueError('Both recordings must use the same time representation')
    values = (anchor_s, min_correlation, rate_tolerance, max_residual_ms, *anchor_at)
    if not all(map(math.isfinite, values)) or anchor_s < .25 or anchors < 3:
        raise ValueError('Three or more anchors of at least 0.25 seconds are required')
    if not 0 < min_correlation <= 1 or not 0 <= rate_tolerance < 1 or not 0 < max_residual_ms <= 100:
        raise ValueError('Invalid correlation, rate, or residual threshold')
    rate = reference.rate
    length = round(anchor_s * rate)
    starts = _anchor_starts(reference, length, anchors, anchor_at)
    if len(candidate.samples) < length:
        raise ValueError('The candidate search window is shorter than a reference anchor')
    correlator = _Correlator(candidate, length)
    packet_pcm = reference.packet_indices is not None
    audio = reference.samples if packet_pcm else _emphasize(reference)
    measured = []
    for start in starts:
        stop = start + length
        center = reference.pts_at(start + (length - 1) / 2)
        if reference.covered[start:stop].mean() < MIN_AUDIO_COVERAGE:
            measured.append(Anchor(center, (), 'insufficient_observed_reference_audio'))
            continue
        if reference.breaks is not None and ((reference.breaks > start) & (reference.breaks < stop)).any():
            measured.append(Anchor(center, (), 'reference_audio_discontinuity'))
            continue
        peaks = correlator.peaks(audio[start:stop], min_correlation)
        measured.append(Anchor(center, peaks, None if peaks else 'no_strong_peak'))

    required = max(3, math.ceil(len(starts) * .55))
    tolerance = max_residual_ms / 1_000
    span = measured[-1].center_s - measured[0].center_s
    fits = [fit for fit in _hypotheses(measured, required, rate_tolerance, tolerance)
            if measured[fit.members[-1][0]].center_s - measured[fit.members[0][0]].center_s >= .55 * span]
    report = {
        'status': 'rejected',
        'mapping': 'candidate_pts_seconds = offset_seconds + playback_rate_ratio * reference_pts_seconds',
        'rate_convention': 'Candidate elapsed PTS seconds per reference elapsed PTS second. Reciprocal is candidate music speed relative to reference.',
        'audio_scope': 'Audio waveform alignment only. Arcaea note travel or visual scroll speed is a separate parameter.',
        'correlation_timeline': 'packet_pcm_with_native_pts' if packet_pcm else 'native_pts_sample_grid',
        'timing_limits': ('Correlation uses consecutive decoded PCM to avoid intra-packet PTS jitter. Every match center '
                          'maps back to its actual packet PTS plus sample offset. No anchor crosses a packet-clock '
                          'jump greater than 80 ms. This aligns music and does not establish video/audio sync.' if packet_pcm else
                          'Correlation uses the native media PTS sample grid, with unobserved samples masked to zero.'),
        'analysis_sample_rate_hz': rate,
        'reference_window': _window_metadata(reference),
        'candidate_window': _window_metadata(candidate),
        'thresholds': {'anchor_s': length / rate, 'minimum_support': required,
                       'minimum_audio_coverage_per_anchor': MIN_AUDIO_COVERAGE,
                       'minimum_anchor_correlation': min_correlation, 'rate_tolerance': rate_tolerance,
                       'maximum_anchor_residual_ms': max_residual_ms},
        'anchors': [{'reference_center_pts_s': anchor.center_s,
                     'candidate_peaks': [{'center_pts_s': peak.center_s, 'correlation': peak.correlation}
                                         for peak in anchor.peaks], **({'reason': anchor.rejection} if anchor.rejection else {})}
                    for anchor in measured],
    }
    report['anchors_without_eligible_peak'] = sum(not anchor.peaks for anchor in measured)
    if not fits:
        report['reason'] = 'no_coherent_multi_anchor_match'
        return report

    best = fits[0]
    first, last = measured[0].center_s, measured[-1].center_s
    for alternate in fits[1:]:
        if len(alternate.members) < len(best.members):
            break
        separated = max(abs(alternate.offset_s - best.offset_s + (alternate.ratio - best.ratio) * point)
                        for point in (first, last))
        if separated > max(.060, 2 * tolerance) and best.strength - alternate.strength <= .035:
            report['reason'] = 'ambiguous_multiple_consistent_matches'
            return report

    used = [
        {'reference_center_pts_s': measured[i].center_s, 'candidate_center_pts_s': measured[i].peaks[j].center_s,
         'correlation': measured[i].peaks[j].correlation, 'residual_ms': residual * 1_000}
        for (i, j), residual in zip(best.members, best.residual_s)
    ]
    midpoint = (used[0]['reference_center_pts_s'] + used[-1]['reference_center_pts_s']) / 2
    candidate_midpoint = best.offset_s + best.ratio * midpoint
    left_out = [_least_squares(measured, best.members[:i] + best.members[i + 1:])
                for i in range(len(best.members))]
    report.update(status='aligned', offset_seconds=best.offset_s, playback_rate_ratio=best.ratio,
                  candidate_speed_relative_to_reference=1.0 / best.ratio, rate_drift_ppm=(best.ratio - 1.0) * 1e6,
                  center_reference_pts_s=midpoint, center_candidate_pts_s=candidate_midpoint,
                  offset_at_center_seconds=candidate_midpoint - midpoint,
                  median_absolute_residual_ms=float(np.median(np.abs(best.residual_s))) * 1_000,
                  max_absolute_residual_ms=max(map(abs, best.residual_s)) * 1_000,
                  leave_one_anchor_out_rate_range=[min(fit.ratio for fit in left_out), max(fit.ratio for fit in left_out)],
                  supporting_anchors=len(used), rejected_anchors=len(measured) - len(used),
                  support_span_seconds=used[-1]['reference_center_pts_s'] - used[0]['reference_center_pts_s'],
                  mean_absolute_correlation=best.strength, matches=used)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    for window in ('reference', 'candidate'):
        for edge in ('start', 'end'):
            parser.add_argument(f'--{window}-{edge}', type=float, required=True, metavar='SEC',
                                help=f'Absolute media PTS of the {window} window {edge}, in seconds')
    parser.add_argument('--out', type=Path, help='Write JSON report to a file (default prints JSON)')
    parser.add_argument('--sample-rate', type=int, default=8_000, metavar='HZ')
    parser.add_argument('--anchor-seconds', type=float, default=4.0)
    parser.add_argument('--anchors', type=int, default=7, help='Maximum evenly spaced disjoint reference anchors')
    parser.add_argument('--anchor-at', type=float, action='append', default=[], metavar='SEC',
                        help='Use a reference anchor starting at absolute PTS SEC. Repeat at least three times.')
    parser.add_argument('--minimum-correlation', type=float, default=.32)
    parser.add_argument('--rate-tolerance', type=float, default=.01,
                        help='Maximum deviation of inferred audio time scale from 1.0')
    parser.add_argument('--max-residual-ms', type=float, default=18.0)
    parser.add_argument('--timeline', choices=('auto', 'pts-grid', 'packet-pcm'), default='auto',
                        help='Auto falls back from native-PTS grid to packet PCM when no coherent grid match exists')
    args = parser.parse_args(argv)
    if not 1_000 <= args.sample_rate <= 48_000:
        parser.error('--sample-rate must be between 1000 and 48000 Hz')
    try:
        def comparison(packet_pcm):
            reference = read_audio_window(args.reference, args.reference_start, args.reference_end, args.sample_rate, packet_pcm=packet_pcm)
            candidate = read_audio_window(args.candidate, args.candidate_start, args.candidate_end, args.sample_rate, packet_pcm=packet_pcm)
            return align(reference, candidate, anchor_s=args.anchor_seconds, anchors=args.anchors,
                         anchor_at=tuple(args.anchor_at), min_correlation=args.minimum_correlation,
                         rate_tolerance=args.rate_tolerance, max_residual_ms=args.max_residual_ms)

        report = comparison(args.timeline == 'packet-pcm')
        if args.timeline == 'auto' and report.get('reason') == 'no_coherent_multi_anchor_match':
            grid = report
            report = comparison(True)
            report['native_grid_attempt'] = grid
        report['reference_path'] = str(args.reference)
        report['candidate_path'] = str(args.candidate)
        text = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding='utf-8')
        else:
            print(text, end='')
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f'Audio alignment error: {error}', file=sys.stderr)
        return 2
    if report['status'] != 'aligned':
        print(f"Audio alignment rejected ({report['reason']})", file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
