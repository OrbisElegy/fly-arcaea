from unittest import TestCase

import numpy as np

from .android_touch import _validate_events
from .controller import TouchEvent
from .ground_training import (
    Episode,
    episode_from_aff,
    presses_from_active,
    sample_observations,
    score,
    spike_features,
    split_episodes,
    touch_events,
)


class GroundTrainingTests(TestCase):
    def test_prefix_observes_only_bands_and_past_spikes(self):
        times = np.array([0, 5, 10])
        taps = [(25, 1), (5, 4), (110, 1)]
        near, labels = sample_observations(times, taps)
        extended, _ = sample_observations(times, taps + [(111, 2)])
        np.testing.assert_array_equal(near, extended)
        self.assertEqual(near[0, 0].tolist(), [False, True])
        self.assertEqual(near[1, 0].tolist(), [True, False])
        self.assertTrue(np.isnan(labels[0, 0]))
        self.assertEqual(labels[1, 0], 20)
        # A spike after the right-hand boundary cannot enter today's features.
        outputs = ((4.9, 5, 5.1, 10.1),) * 8
        features = spike_features(times, outputs)
        self.assertEqual(features.shape, (3, 4, 14))
        self.assertEqual(features[0].sum(), 0)
        self.assertEqual(features[1, 0, 0], 2)
        self.assertEqual(features[2, 0, 0], 1)
        self.assertEqual(features[2, 0, 1], 2)

    def test_chart_filters_noinput_and_preserves_independent_contacts(self):
        chart = b"AudioOffset:-10\n-\ntiming(0,100,4);\n(50,1);\n(50,4);\nhold(70,160,3);\n"
        chart += b"timinggroup(noinput){\n(50,2);\n};\n"
        episode = episode_from_aff("example", "PST", chart)
        self.assertEqual(episode.targets, ((50, 1), (50, 4)))
        self.assertEqual(episode.duration_ms, 410)
        times = np.arange(0, 121, 5)
        occupied, _ = sample_observations(times, episode.targets)
        presses = presses_from_active(times, occupied[:, :, 0])
        self.assertEqual(presses, [(30, 1), (30, 4)])
        touches = touch_events(presses)
        self.assertEqual([item["phase"] for item in touches], ["down", "down", "up", "up"])
        self.assertEqual([item["contact_id"] for item in touches], [1, 4, 1, 4])
        _validate_events(TouchEvent(**item) for item in touches)

    def test_all_difficulties_of_one_song_stay_in_one_split(self):
        episodes = [
            Episode(str(song), difficulty, f"{song}-{difficulty}", 250, ((100, 1),))
            for song in range(8) for difficulty in ("PST", "PRE", "FTR")
        ]
        splits = split_episodes(episodes, seed=0, max_songs=6, one_chart_per_song=False)
        self.assertEqual(set(splits), {"train", "validation", "test"})
        group_songs = [{entry.song_id for entry in group} for group in splits.values()]
        self.assertEqual(len(set.union(*group_songs)), sum(map(len, group_songs)))
        self.assertEqual(len(set.union(*group_songs)), 6)
        for group in splits.values():
            self.assertEqual(len(group), 3 * len({entry.song_id for entry in group}))

    def test_three_and_four_fingers_require_independent_overlapping_contacts(self):
        targets = tuple((tick, lane) for tick, fingers in ((100, 3), (200, 4))
                        for lane in range(1, fingers + 1))
        episode = Episode("chords", "FTR", "fixture", 500, targets)
        presses = [(100, 1), (105, 2), (110, 3),
                   (175, 1), (185, 2), (195, 3), (205, 4)]
        events = _validate_events(TouchEvent(**item) for item in touch_events(presses))
        self.assertEqual({event.contact_id for event in events if event.phase == "down"}, {1, 2, 3, 4})
        triplet, quartet = score(episode, presses)["chord_details"]
        self.assertTrue(triplet["complete"])
        self.assertEqual((triplet["fingers"], triplet["overlap_ms"]), (3, 14.))
        self.assertTrue(quartet["complete"])
        self.assertEqual((quartet["fingers"], quartet["overlap_ms"]), (4, 0.))
        self.assertEqual(score(episode, targets)["chord_details"][1]["overlap_ms"], 24.)
