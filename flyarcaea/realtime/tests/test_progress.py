from __future__ import annotations

import unittest

import numpy as np

from flyarcaea.realtime.progress import SongProgress, song_progress_position
from flyarcaea.realtime.retry import RetryHandoff


def _score_view(fill: int) -> np.ndarray:
    image = np.full((720, 1280, 3), 75, dtype=np.uint8)
    image[108:112, 900:900 + fill] = 220
    return image


class SongProgressTests(unittest.TestCase):
    def test_fill_is_attached_to_the_score_anchor(self):
        image = _score_view(33)
        image[108:112, 1120:1200] = 255
        self.assertEqual(song_progress_position(image), 33)
        self.assertIsNone(song_progress_position(np.full_like(image, 220)))
        image[108:112, :1000] = 75
        self.assertIsNone(song_progress_position(image))

    def test_unchanged_or_repeated_frame_cannot_renew_progress(self):
        progress = SongProgress()
        self.assertIsNone(progress.observe(_score_view(33), 1_000_000_000, 1_020_000_000))
        self.assertIsNone(progress.observe(_score_view(34), 1_400_000_000, 1_420_000_000))
        last = progress.observe(_score_view(35), 1_800_000_000, 1_820_000_000)
        self.assertEqual(last, 1_820_000_000)
        self.assertEqual(progress.observe(_score_view(35), 2_000_000_000, 2_020_000_000), last)
        self.assertEqual(progress.observe(_score_view(36), 2_000_000_000, 2_030_000_000), last)
        self.assertIsNone(progress.observe(_score_view(0), 2_400_000_000, 2_420_000_000))

    def test_large_jump_is_not_forward_playback(self):
        progress = SongProgress()
        progress.observe(_score_view(20), 1_000_000_000, 1_020_000_000)
        progress.observe(_score_view(21), 1_400_000_000, 1_420_000_000)
        self.assertIsNone(progress.observe(_score_view(80), 1_800_000_000, 1_820_000_000))
        self.assertIsNone(progress.observe(_score_view(81), 2_200_000_000, 2_220_000_000))

    def test_retry_requires_a_new_visible_reset_and_is_one_shot(self):
        retry = RetryHandoff()
        self.assertFalse(retry.take_if_restarted(_score_view(4), 100))
        paused = _score_view(75) // 2
        self.assertTrue(retry.note_pause(paused, 200))
        self.assertFalse(retry.note_pause(paused, 300))
        self.assertEqual(75, retry.paused_position)
        self.assertFalse(retry.take_if_restarted(_score_view(4), 250))
        self.assertFalse(retry.take_if_restarted(_score_view(75), 350))
        self.assertFalse(retry.take_if_restarted(_score_view(0), 400))
        self.assertTrue(retry.take_if_restarted(_score_view(4), 450))
        self.assertFalse(retry.take_if_restarted(_score_view(5), 500))
        self.assertFalse(retry.note_pause(paused, 550))

    def test_result_retry_waits_for_reset_playfield_progress(self):
        retry = RetryHandoff()
        self.assertTrue(retry.note_results(100))
        self.assertFalse(retry.note_results(200))
        self.assertFalse(retry.take_if_restarted(_score_view(4), 150))
        self.assertFalse(retry.take_if_restarted(_score_view(40), 250))
        self.assertTrue(retry.take_if_restarted(_score_view(7), 300))
        self.assertFalse(retry.note_results(500))
