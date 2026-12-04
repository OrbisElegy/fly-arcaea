import math
from unittest import TestCase

from .arc_projection import project_arc_16x9


class ArcProjectionTests(TestCase):
    def test_symmetry_and_center(self):
        for widen in (0, 0.25, 0.75, 1):
            for height in (0, 0.5, 1.5):
                with self.subTest(widen=widen, height=height):
                    left, ly = project_arc_16x9(-0.4, height, widen=widen)
                    right, ry = project_arc_16x9(1.4, height, widen=widen)
                    self.assertAlmostEqual(left + right, 1)
                    self.assertAlmostEqual(ly, ry)
                    self.assertEqual(project_arc_16x9(0.5, height, widen=widen)[0], 0.5)

    def test_camera_center_ray_in_normal_and_wide_pose(self):
        # At pitch atan(1/2), a point half a camera-distance below the
        # camera lies on the optical axis at the judgement plane.
        for widen in (0, 0.37, 1):
            distance = 9 + 4.5 * widen
            x, y = project_arc_16x9(0.5, (distance / 2 - 1) / 4.5, widen=widen)
            self.assertAlmostEqual(x, 0.5)
            self.assertAlmostEqual(y, 0.5)

    def test_roll_rotates_in_pixels(self):
        x, y = project_arc_16x9(0.8, 0.7)
        rx, ry = project_arc_16x9(0.8, 0.7, roll_degrees=90)
        self.assertAlmostEqual((rx - 0.5) * 16 / 9, -(y - 0.5))
        self.assertAlmostEqual(ry - 0.5, (x - 0.5) * 16 / 9)

    def test_widening_and_height_change_visible_width(self):
        fixed = project_arc_16x9(1, 0)
        high = project_arc_16x9(1, 1)
        wide = project_arc_16x9(1, 1, widen=1)
        self.assertGreater(high[0], fixed[0])
        self.assertLess(high[1], fixed[1])
        self.assertLess(wide[0], high[0])
        self.assertGreater(wide[1], high[1])

    def test_invalid_and_outside_viewport(self):
        for x,y,w,r in [(math.nan,0,0,0),(0,math.inf,0,0),(0,0,1.1,0),(0,0,0,math.nan),(0,50,0,0)]:
            with self.assertRaises(ValueError):
                project_arc_16x9(x,y,widen=w,roll_degrees=r)
        self.assertGreater(project_arc_16x9(8,0)[0], 1)
