import unittest

import numpy as np
import support  # noqa: F401  (sets the import path)
import torch

from stereo import people

FACE = (0.4, 0.3, 0.1, 0.15)  # left, top, width, height


def room(person=0.5, wall=0.05, shape=(180, 320)):
    """Somebody in front of a wall, a little rounder in the middle of the body."""
    near = np.full(shape, wall, np.float32)
    rows, columns = shape
    across = np.linspace(-1, 1, int(0.2 * columns))
    left = int(0.35 * columns)
    near[int(0.25 * rows) :, left : left + len(across)] = person + 0.03 * (1 - across**2)
    return near


def bent(curve, values):
    return curve.bend(torch.tensor(values, dtype=torch.float32)).numpy()


class Count(unittest.TestCase):
    def test_counts_the_body_and_not_the_wall(self):
        seen = people.count(room(), [FACE])
        middles = (np.arange(people.BINS) + 0.5) / people.BINS
        self.assertAlmostEqual(seen.sum(), FACE[3], 5)
        self.assertTrue(0.49 < (seen * middles).sum() / seen.sum() < 0.54)
        self.assertEqual(seen[:50].sum(), 0)

    def test_nobody(self):
        self.assertEqual(people.count(room(), []).sum(), 0)

    def test_a_face_at_the_edge_of_the_picture(self):
        self.assertTrue(np.isfinite(people.count(room(), [(0.97, 0.9, 0.1, 0.2), (-0.05, -0.1, 0.1, 0.2)])).all())


class Bulge(unittest.TestCase):
    @staticmethod
    def head(height, slope=0.0, shape=(200, 300), box=(0.3, 0.2, 0.2, 0.4)):
        """A dome on a slope, in front of a wall."""
        near = np.full(shape, 0.1, np.float32)
        down, across = np.mgrid[0 : shape[0], 0 : shape[1]]
        across, down = (across + 0.5) / shape[1], (down + 0.5) / shape[0]
        across, down = 2 * (across - box[0]) / box[2] - 1, 2 * (down - box[1]) / box[3] - 1
        dome = 0.5 + height * (1 - across**2 - down**2) + slope * across
        return np.where(across**2 + down**2 < 1, dome, near), box

    def test_measures_the_dome_and_not_the_way_the_head_is_turned(self):
        for slope in (0, 0.05):
            near, box = self.head(0.04, slope)
            self.assertAlmostEqual(people.bulge(near, box), 0.04 / box[2], delta=0.01)
        near, box = self.head(0)
        self.assertAlmostEqual(people.bulge(near, box), 0, 3)

    def test_a_hand_in_front_of_the_face_does_not_count(self):
        near, box = self.head(0.04)
        near[60:80, 100:120] = 0.9
        self.assertAlmostEqual(people.bulge(near, box), 0.04 / box[2], delta=0.02)

    def test_faces_at_the_edge_or_out_of_the_picture(self):
        near, _ = self.head(0.04)
        for face in ((-0.05, -0.1, 0.1, 0.2), (0.97, 0.9, 0.1, 0.2), (1.1, 0.5, 0.1, 0.1), (0.5, 0.5, 0.0001, 0.0001)):
            self.assertTrue(np.isfinite(people.bulge(near, face)), face)

    def test_larger_faces_count_more(self):
        self.assertEqual(people.middle([1, 2, 3], [1, 1, 1]), 2)
        self.assertEqual(people.middle([3, 1, 2], [5, 1, 1]), 3)
        self.assertEqual(people.middle([], []), 0)

    def test_people_only_grow_until_they_are_round(self):
        self.assertAlmostEqual(people.growth(0.25, 2.5), 1.6)
        self.assertEqual(people.growth(0.25, 5), 1)  # a stronger effect makes them round already
        self.assertEqual(people.growth(0, 2.5), people.STEEPEST)
        self.assertEqual(people.growth(-0.1, 2.5), people.STEEPEST)


class Curve(unittest.TestCase):
    def setUp(self):
        self.crowd = people.count(room(), [FACE])

    def test_people_get_more_depth_and_the_ends_stay(self):
        curve = people.Curve(self.crowd)
        far, back, front, near = bent(curve, [0.0, 0.5, 0.53, 1.0])
        self.assertAlmostEqual(float(far), 0, 5)
        self.assertAlmostEqual(float(near), 1, 5)
        self.assertGreater(front - back, 1.8 * 0.03)
        self.assertLessEqual(front - back, 1.01 * people.STEEPEST * 0.03)

    def test_nothing_changes_places(self):
        steps = np.diff(bent(people.Curve(self.crowd), np.linspace(0, 1, 500)))
        self.assertGreater(steps.min(), 0.3 / 499)

    def test_the_screen_goes_to_people_within_limits(self):
        self.assertEqual(people.Curve(people.count(room(person=0.9), [FACE])).screen, people.SCREEN)
        self.assertEqual(people.Curve(people.count(room(person=0.15), [FACE])).screen, people.LOWEST)
        curve = people.Curve(self.crowd)
        self.assertTrue(people.LOWEST <= curve.screen <= people.SCREEN)

    def test_turned_off_or_nobody_in_view(self):
        values = np.linspace(0, 1, 50, dtype=np.float32)
        for curve in (people.Curve(self.crowd, 0), people.Curve(np.zeros(people.BINS))):
            np.testing.assert_allclose(bent(curve, values), values, atol=1e-6)
            self.assertEqual(curve.screen, people.SCREEN)

    def test_no_steeper_than_asked(self):
        for most in (1, 1.3, 1.8):
            back, front = bent(people.Curve(self.crowd, most=most), [0.5, 0.53])
            self.assertAlmostEqual(float(front - back) / 0.03, most, delta=0.05)

    def test_half_is_in_between(self):
        half, full = (bent(people.Curve(self.crowd, a), [0.5, 0.53]) for a in (0.5, 1))
        self.assertAlmostEqual(float(half[1] - half[0]), (float(full[1] - full[0]) + 0.03) / 2, 4)


if __name__ == "__main__":
    unittest.main()
