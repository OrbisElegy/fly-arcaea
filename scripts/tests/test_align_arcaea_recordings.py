from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.align_arcaea_recordings import AudioWindow, align, read_audio_window


RATE = 8_000


def music(samples, seed):
    random = np.random.default_rng(seed)
    # Nonperiodic, band-limited audio. It retains waveform agreement after
    # mild capture-clock drift without making a periodic beat a unique match.
    return np.interp(np.arange(samples), np.arange(0, samples + 32, 32),
                     random.normal(0, .15, samples // 32 + 1)).astype(np.float32)


def window(samples, start_s, missing=None):
    covered = np.ones(len(samples), dtype=bool)
    if missing is not None:
        covered[missing] = False
        samples = np.where(covered, samples, 0)
    return AudioWindow(samples, covered, RATE, round(start_s * RATE))


def mux_pcm(av, path, samples, start_s, block_size, jitter_per_block=(0,)):
    with av.open(str(path), mode='w') as output:
        stream = output.add_stream('pcm_s16le', rate=RATE, layout='mono')
        for index, start in enumerate(range(0, len(samples), block_size)):
            frame = av.AudioFrame.from_ndarray(samples[None, start:start + block_size], format='s16', layout='mono')
            frame.sample_rate = RATE
            frame.time_base = Fraction(1, RATE)
            frame.pts = round(start_s * RATE) + start + jitter_per_block[index % len(jitter_per_block)]
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


class AudioAlignmentTests(unittest.TestCase):
    def test_matches_disjoint_anchors_with_gain_polarity_drift_and_gaps(self):
        samples = music(16 * RATE, 12)
        ratio = 1.00035
        insertion = 3 * RATE + 1660
        target = music(22 * RATE, 13) * .08
        length = round(len(samples) * ratio)
        target[insertion:insertion + length] += -.43 * np.interp(
            np.arange(length) / ratio, np.arange(len(samples)), samples)
        # Real captures can drop short blocks. Their PTS stays in the timeline.
        missing = np.arange(len(samples)) % 4000 >= 3800
        result = align(window(samples, 811, missing), window(target, 5), anchor_s=2)
        self.assertEqual(result['status'], 'aligned')
        self.assertGreaterEqual(result['supporting_anchors'], 6)
        self.assertAlmostEqual(result['playback_rate_ratio'], ratio, delta=.00008)
        at_center = 5 + insertion / RATE + (result['center_reference_pts_s'] - 811) * ratio
        self.assertAlmostEqual(result['center_candidate_pts_s'], at_center, delta=.001)
        self.assertTrue(all(row['correlation'] < 0 for row in result['matches']))

    def test_rejects_unrelated_music(self):
        result = align(window(music(14 * RATE, 13), 17), window(music(18 * RATE, 15), 3), anchor_s=2)
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['reason'], 'no_coherent_multi_anchor_match')
        self.assertNotIn('offset_seconds', result)

    def test_rejects_two_equally_consistent_repeated_copies(self):
        samples = music(14 * RATE, 17)
        target = np.concatenate((samples, music(2 * RATE, 42), samples))
        result = align(window(samples, 22), window(target, 0), anchor_s=2)
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['reason'], 'ambiguous_multiple_consistent_matches')

    def test_decodes_at_absolute_pts_and_marks_unavailable_prefix(self):
        try:
            import av
        except ImportError:
            self.skipTest('PyAV is only installed with the realtime dependencies')
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'timestamped.mkv'
            signal = np.arange(2 * RATE, dtype=np.int16) - RATE
            mux_pcm(av, path, signal, 5, len(signal))
            extracted = read_audio_window(path, 4.75, 6.5, RATE)
            self.assertEqual(extracted.start_s, 4.75)
            prefix = RATE // 4
            self.assertFalse(extracted.covered[:prefix].any())
            self.assertTrue(extracted.covered[prefix:].all())
            np.testing.assert_array_equal(extracted.samples[prefix:], signal[: RATE * 3 // 2] / 32768)

    def test_packet_pcm_keeps_sample_content_and_returns_packet_native_pts(self):
        try:
            import av
        except ImportError:
            self.skipTest('PyAV is only installed with the realtime dependencies')
        with TemporaryDirectory() as folder:
            reference = Path(folder) / 'jittered.mkv'
            candidate = Path(folder) / 'regular.mkv'
            signal = np.random.default_rng(7).integers(-25_000, 25_000, RATE * 14, dtype=np.int16)
            mux_pcm(av, reference, signal, 810, RATE // 50, (0, 96, -32, 64))
            mux_pcm(av, candidate, signal, 22, RATE // 50)
            ref = read_audio_window(reference, 810, 824, RATE, packet_pcm=True)
            other = read_audio_window(candidate, 22, 36, RATE, packet_pcm=True)
            self.assertAlmostEqual(ref.pts_at(160), 810.032, places=6)
            self.assertAlmostEqual(other.pts_at(160), 22.020, places=6)
            result = align(ref, other, anchor_s=2)
            self.assertEqual(result['status'], 'aligned')
            self.assertGreater(result['mean_absolute_correlation'], .98)
            self.assertAlmostEqual(result['offset_at_center_seconds'], -788, delta=.0125)
            self.assertLessEqual(result['max_absolute_residual_ms'], 18)


if __name__ == '__main__':
    unittest.main()
