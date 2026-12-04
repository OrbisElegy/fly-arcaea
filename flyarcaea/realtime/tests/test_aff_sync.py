from unittest import TestCase

import numpy as np

from flyarcaea.realtime.aff_sync import AffTimingCalibration, IntroAudioMatcher, match_music


class AffTimingTests(TestCase):
    def test_short_lock_uses_two_disjoint_unambiguous_pieces(self):
        rng = np.random.default_rng(123)
        ref = rng.normal(size=12000)
        ref[:3000] *= .002
        fast = IntroAudioMatcher(ref, 6000)
        tail = ref[1200:1200 + 2 * fast.width] * .1 + .04
        end = 3000000 + round((1200 + len(tail)) * 1e6 / 6000)
        self.assertEqual([pts for pts, _ in fast.match_tail(tail, end)], [3000000, 3000000])
        self.assertIsNone(fast.match_tail(np.ones_like(tail), end))
        self.assertIsNone(fast.match_tail(tail[:-1], end))
        self.assertIsNone(fast.match_tail(np.r_[tail[:fast.width], tail[:fast.width]], end))
        self.assertIsNone(IntroAudioMatcher(np.tile(ref, 2), 6000).match_tail(tail, end))

    def test_quiet_unique_intro_and_ambiguous_or_silent_audio(self):
        ref = np.random.default_rng(21).normal(size=12000).astype(np.float32)
        window = ref[110:1110] * .002 + .4
        self.assertEqual(match_music(ref, window, rate_hz=6000)[0], 110)
        self.assertIsNone(match_music(np.tile(ref, 2), window, rate_hz=6000))
        self.assertIsNone(match_music(ref, np.ones(1000), rate_hz=6000))

    def test_clock_sign_and_no_double_application_of_chart_header(self):
        timing = AffTimingCalibration(-336, 19.5, 1.3)
        self.assertAlmostEqual(timing.dispatch_audio_ms(1530, -857), 316.2)
        trimmed = AffTimingCalibration(-336, 19.5, 1.3, in_game_adjustment_ms=8.)
        self.assertAlmostEqual(trimmed.dispatch_audio_ms(1530, -857), 324.2)
        with self.assertRaises(ValueError):
            AffTimingCalibration(-336, 19.5, -1.)
