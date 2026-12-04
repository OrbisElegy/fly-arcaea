import unittest

import numpy as np

from flyarcaea.realtime.aff_opening import FirstFloorTapClock, OpeningHeadClock, moving_arc_mask, opening_patch


class OpeningClockTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(100, 311, 35)
        self.empty = np.zeros((180, 320, 3), dtype=np.uint8)
        self.images = []
        for i in range(len(self.times)):
            image = self.empty.copy()
            image[10:19,138+6*i:147+6*i] = (35,145,245)
            self.images.append(image)
        blank = opening_patch(self.empty)
        self.clock = OpeningHeadClock(dict(times=self.times, blank=blank, path="test",
                masks=np.stack([moving_arc_mask(opening_patch(im),blank) for im in self.images])))

    def test_advancing_heads_yield_the_known_epoch_before_music(self):
        for ms, image in zip(self.times[:3], self.images):
            self.assertIsNone(self.clock.observe(4000000 + int(ms)*1000, image))
        match = self.clock.observe(4205000, self.images[3])
        self.assertEqual(match["pts_us"], 4000000)

    def test_static_blank_and_duplicate_packets_do_not_lock(self):
        for i in range(10):
            self.assertIsNone(self.clock.observe(i*17000,self.empty))
        for i in range(12):
            self.assertIsNone(self.clock.observe(200000+i*17000,self.images[1]))
            self.assertIsNone(self.clock.observe(200000+i*17000,self.images[3]))


class FirstFloorTapTests(unittest.TestCase):
    @staticmethod
    def approaching_frame(remaining_ms, slope, lane_x):
        line = .852 * 360
        height = 1 / (1/(line+17) + remaining_ms/slope) - 17
        image = np.zeros((360, 640, 3), np.uint8)
        # Static coloured lines should not capture the moving candidate.
        image[143:147] = (65, 185, 225)
        x = round(320+(lane_x*640-320)*(height+10)/(line+10))
        width = max(5, round(38*(height+10)/(line+10)))
        y = max(0, round(height))
        image[y:y+3, x-width:x+width+1] = (65, 185, 225)
        return image

    def test_same_geometry_forecasts_different_scroll_speeds(self):
        for travel_scale in (20000, 38000, 64000):
            with self.subTest(travel_scale=travel_scale):
                clock = FirstFloorTapClock(.18164, .852, -300)
                for time_ms in range(0, 1000, 16):
                    image = self.approaching_frame(1000-time_ms, travel_scale, .18164)
                    lock = clock.observe(time_ms*1000, image)
                    if lock:
                        break
                self.assertIsNotNone(lock)
                self.assertLess(abs(lock["crossing_pts_us"]-1000000), 10000)
                self.assertGreater(lock["horizon_ms"], 75)

    def test_other_lane_and_static_line_cannot_arm_first_tap(self):
        clock = FirstFloorTapClock(.18164, .852, -300)
        for time_ms in range(0, 1000, 16):
            frame = self.approaching_frame(1000-time_ms, 38000, .81836)
            self.assertIsNone(clock.observe(time_ms*1000, frame))
