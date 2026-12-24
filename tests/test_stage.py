import math
import unittest

import numpy as np
import support  # noqa: F401  (sets the import path)
import torch

from stereo import depth, job, layout, meters, stage


def shot(lens, near, far):
    """What a perfect measurement gives for a shot with things between two distances in meters."""
    return meters.Real(slope=lens, offset=0.0, lens=lens, miss=0.0), depth.Scale(1 / far, 1 / near)


class Measuring(unittest.TestCase):
    def test_the_line_ignores_a_part_the_models_disagree_on(self):
        rng = np.random.default_rng(1)
        steady = rng.uniform(10, 100, (3, 96, 96))
        measured = (0.02 * steady + 0.3) * rng.normal(1, 0.03, steady.shape)
        measured[:, :20] = 9.0
        slope, offset, miss = meters.fit(steady, measured)
        self.assertAlmostEqual(slope, 0.02, delta=0.001)
        self.assertAlmostEqual(offset, 0.3, delta=0.05)
        self.assertLess(miss, 0.1)

    def test_a_flat_picture_has_no_depth(self):
        slope, offset, _ = meters.fit(np.full((2, 8, 8), 5.0), np.full((2, 8, 8), 0.7))
        self.assertEqual((slope, round(offset, 6)), (0.0, 0.7))

    def test_looks_stay_inside_the_shot(self):
        self.assertEqual(meters.looks(1), [0])
        self.assertEqual(meters.looks(100), [10, 30, 50, 70, 90])

    def test_parallax_is_what_two_eyes_see(self):
        real, scale = shot(lens=1.0, near=2.0, far=6.0)
        self.assertAlmostEqual(real.parallax(scale.high), 3.15)  # 63 mm at 2 m, through a lens of one width
        self.assertAlmostEqual(real.parallax(scale.low), 1.05)

    def test_strength_is_a_limit_for_measured_shots(self):
        real, scale = shot(lens=1.0, near=2.0, far=6.0)
        self.assertAlmostEqual(job.Settings(real=True).parallax(scale, real), 2.1)
        self.assertAlmostEqual(job.Settings(real=True, strength=1.5).parallax(scale, real), 1.5)
        self.assertEqual(job.Settings().parallax(depth.Scale(0, 9), None), 2.5)
        self.assertEqual(job.Settings(strength=0).parallax(depth.Scale(0, 9), None), 0)


class Placing(unittest.TestCase):
    def distance(self, placed, d):
        angle, spread, base = placed
        return 100 * meters.EYES * stage.lens(angle) / (spread * d + base)

    def test_a_wide_shot_through_its_own_lens_is_exactly_real(self):
        placed = stage.place(*shot(stage.lens(70), near=2.5, far=8.0), 70)
        self.assertAlmostEqual(placed[0], 70)
        self.assertAlmostEqual(self.distance(placed, 1), 2.5)
        self.assertAlmostEqual(self.distance(placed, 0), 8.0)

    def test_close_ups_shrink_instead_of_coming_too_near(self):
        placed = stage.place(*shot(lens=2.0, near=1.6, far=3.0), 70)
        self.assertLess(placed[0], 60)
        self.assertAlmostEqual(self.distance(placed, stage.SUBJECT), stage.CLOSE)

    def test_nothing_ever_comes_nearer_than_the_limit(self):
        for lens, near, far in ((3.5, 0.5, 5.0), (5.0, 1.0, 1.1), (0.7, 0.3, 20.0)):
            placed = stage.place(*shot(lens, near, far), 70)
            self.assertGreaterEqual(self.distance(placed, 1), stage.CLOSEST - 1e-6)
            self.assertGreaterEqual(placed[0], stage.NARROWEST - 1e-6)
            self.assertLessEqual(placed[1], stage.WARP)


class Drawing(unittest.TestCase):
    SIDE = 720  # a quarter of a degree per pixel

    def draw(self, picture, angle=70, base=0.0):
        height, width = picture.shape[-2:]
        return stage.Stage((height, width), angle, base, side=self.SIDE, device="cpu").draw(picture, picture)

    def test_directions_and_parallax_are_right(self):
        picture = torch.zeros(3, 270, 480)
        picture[:, 130:140, 355:365] = 1  # a quarter of the width right of the middle
        frame = self.draw(picture, base=6.0)
        self.assertEqual((frame.shape[2], frame.shape[1]), (2 * self.SIDE, self.SIDE))
        for eye, shift in ((0, 0.03), (1, -0.03)):  # the left eye sees near things further right
            seen = frame[0, :, eye * self.SIDE : (eye + 1) * self.SIDE]
            bright = (seen > 0.5).nonzero().float().mean(0)
            wanted = math.degrees(math.atan((0.25 + shift) / stage.lens(70)))
            self.assertAlmostEqual((float(bright[1]) + 0.5) / 4 - 90, wanted, delta=0.2)
            self.assertAlmostEqual((float(bright[0]) + 0.5) / 4 - 90, 0, delta=0.2)

    def test_the_edges_melt_into_a_dim_glow(self):
        row = self.draw(torch.full((3, 270, 480), 0.8))[0, self.SIDE // 2, : self.SIDE]
        self.assertAlmostEqual(float(row[self.SIDE // 2]), 0.8, places=2)
        self.assertLess(float(row.diff().abs().max()), 0.1)  # no hard edge anywhere
        edge = self.SIDE // 2 + 36 * 4  # one degree outside the picture
        self.assertTrue(0.15 < float(row[edge]) < 0.3)
        self.assertLess(float(row[-1]), 0.02)

    def test_the_frame_size_is_promised_to_the_encoder(self):
        self.assertEqual(layout.frame_size("vr180", (2880, 1620)), (2 * stage.SIDE, stage.SIDE))
        self.assertLessEqual(2 * stage.SIDE, layout.LARGEST)


if __name__ == "__main__":
    unittest.main()
