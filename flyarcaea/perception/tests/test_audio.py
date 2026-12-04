from __future__ import annotations

import unittest

import numpy as np

from flyarcaea.perception.audio import AudioPerceiver
from flyarcaea.perception.synthetic import make_click_track, make_silence


class AudioTests(unittest.TestCase):
    def test_tempo_phase_onsets_and_chroma(self) -> None:
        sample_rate = 48000
        pcm = make_click_track(duration=7.0, bpm=120.0, sample_rate=sample_rate, seed=3)
        audio = AudioPerceiver({"sample_rate": sample_rate})
        frames = audio.process_offline(pcm, block_size=777)
        last = frames[-1]
        self.assertIsNotNone(last.bpm)
        assert last.bpm is not None
        self.assertAlmostEqual(last.bpm, 120.0, delta=2.0)
        self.assertGreaterEqual(last.beat_confidence, 0.35)
        self.assertTrue(last.confident)
        self.assertFalse(last.silent)
        self.assertGreaterEqual(len(last.onsets_s), 3)
        self.assertGreaterEqual(len(last.onsets_pts_ns), 0)  # no PTS supplied

        period = 60.0 / last.bpm
        for onset in last.onsets_s:
            nearest = round(onset / period) * period
            self.assertLess(abs(onset - nearest), 0.06)
        assert last.next_beat_s is not None
        predicted_beat = last.t_s + last.next_beat_s
        nearest_beat = round(predicted_beat / period) * period
        self.assertLess(abs(predicted_beat - nearest_beat), 0.03)

        # Average out a single transient frame; the fixture holds an A-major
        # triad under the clicks.
        mean_chroma = np.mean([frame.chroma for frame in frames[-120:]], axis=0)
        top = set(np.argsort(mean_chroma)[-3:].tolist())
        self.assertEqual(top, {1, 4, 9})  # C#, E, A (A-major triad)

    def test_variable_sample_rate_no_fixed_hz(self) -> None:
        for sample_rate in (44100, 48000):
            pcm = make_click_track(
                duration=7.0, bpm=150.0, sample_rate=sample_rate, seed=5
            )
            audio = AudioPerceiver({"sample_rate": sample_rate})
            last = audio.process_offline(pcm, block_size=640)[-1]
            self.assertEqual(last.sample_rate, sample_rate)
            self.assertIsNotNone(last.bpm)
            assert last.bpm is not None
            self.assertAlmostEqual(last.bpm, 150.0, delta=3.0)
            self.assertTrue(last.confident)

    def test_silence_does_not_claim_confidence(self) -> None:
        audio = AudioPerceiver({"sample_rate": 48000})
        last = audio.process_offline(make_silence(duration=3.0), block_size=512)[-1]
        self.assertTrue(last.silent)
        self.assertFalse(last.confident)
        self.assertIsNone(last.bpm)
        self.assertEqual(last.beat_confidence, 0.0)

    def test_shared_pts_and_clock_reset(self) -> None:
        sample_rate = 48000
        pcm = make_click_track(duration=4.0, bpm=120.0, sample_rate=sample_rate, seed=2)
        audio = AudioPerceiver({"sample_rate": sample_rate})
        base = 10_000_000_000
        frames = []
        for start in range(0, pcm.shape[0], 512):
            pts = base + int(round(start / sample_rate * 1e9))
            frames.append(audio.process_block(pcm[start:start + 512], pts_ns=pts))
        last = frames[-1]
        expected_pts = base + int(round(pcm.shape[0] / sample_rate * 1e9))
        self.assertEqual(last.pts_ns, expected_pts)
        self.assertTrue(last.onsets_pts_ns)
        assert last.onsets_pts_ns[0] is not None

        reset = audio.process_block(
            pcm[:512], pts_ns=last.pts_ns + 750_000_000
        )
        self.assertTrue(reset.clock_reset)
        self.assertFalse(reset.confident)
        self.assertIsNone(reset.bpm)
        self.assertGreaterEqual(reset.pts_ns or 0, last.pts_ns + 750_000_000)

    def test_clock_setter_and_gap(self) -> None:
        audio = AudioPerceiver({"sample_rate": 48000})
        audio.set_clock(30_000_000_000)
        frame = audio.process_block(np.zeros((512, 2), dtype=np.float32))
        self.assertEqual(frame.pts_ns, 30_000_000_000 + 10_666_667)
        with self.assertRaises(RuntimeError):
            audio.set_clock(1)

    def test_pcm_validation(self) -> None:
        audio = AudioPerceiver({"sample_rate": 48000})
        with self.assertRaises(ValueError):
            audio.process_block(np.zeros((10, 3, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            audio.process_block(np.full((10, 2), np.nan, dtype=np.float32))
        with self.assertRaises(TypeError):
            audio.process_block(np.zeros((10, 2), dtype=np.complex64))
        mono = np.zeros(10, dtype=np.int16)
        frame = audio.process_block(mono)
        self.assertEqual(frame.sample_rate, 48000)

    def test_odd_blocks_are_equivalent_approximately(self) -> None:
        sample_rate = 48000
        pcm = make_click_track(duration=6.0, bpm=120.0, sample_rate=sample_rate, seed=4)
        a = AudioPerceiver({"sample_rate": sample_rate}).process_offline(pcm, 512)[-1]
        b = AudioPerceiver({"sample_rate": sample_rate}).process_offline(pcm, 1000)[-1]
        self.assertIsNotNone(a.bpm)
        self.assertIsNotNone(b.bpm)
        assert a.bpm is not None and b.bpm is not None
        self.assertAlmostEqual(a.bpm, b.bpm, delta=1.5)
        self.assertAlmostEqual(a.beat_confidence, b.beat_confidence, delta=0.2)


if __name__ == "__main__":
    unittest.main()
