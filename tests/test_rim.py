import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import support
import torch

from stereo import depth, job, rim
from stereo.shots import Shot

SCALE = depth.Scale(10.0, 110.0)
WIDTHS = (6, 3, 4, 2)  # left, top, right, bottom


def room():
    """Raw depth of a wall that comes nearer toward the left, and somebody at its edge."""
    near = np.tile(np.linspace(60, 10, 300, dtype=np.float32), (200, 1))
    near[120:, :40] = 100
    return near


def framed(widths=WIDTHS, level=110):
    near = room()
    left, top, right, bottom = widths
    near[:, :left] = near[:, 300 - right :] = near[:top] = near[200 - bottom :] = level
    return near


def found(*pictures, scale=SCALE):
    return rim.settle([rim.falls(picture) for picture in pictures], scale)


class Finding(unittest.TestCase):
    def test_a_strip_at_every_side(self):
        # One more than its width, because the last column is often a mix.
        self.assertEqual(found(*[framed()] * 5), tuple(width + 1 for width in WIDTHS))

    def test_a_scene_without_one(self):
        self.assertEqual(found(*[room()] * 5), rim.NONE)

    def test_a_faint_one_is_left_alone(self):
        self.assertEqual(found(*[framed((6, 0, 0, 0), 62)] * 5), rim.NONE)

    def test_a_flat_card_has_noise_and_no_strips(self):
        noise = np.random.default_rng(0)
        cards = [noise.normal(50, 0.5, (200, 300)).astype(np.float32) for _ in range(5)]
        self.assertEqual(found(*cards, scale=depth.Scale(49.0, 51.0)), rim.NONE)

    def test_one_that_shows_for_a_while(self):
        self.assertEqual(found(*[room()] * 8, *[framed()] * 2), tuple(width + 1 for width in WIDTHS))

    def test_a_door_post_near_the_camera_is_not_a_strip(self):
        near = room()
        near[:130, :12] = 110
        self.assertEqual(found(*[near] * 5), rim.NONE)

    def test_something_that_passes_the_edge_is_not_a_strip(self):
        passing = [framed((width, 0, 0, 0)) for width in range(1, 15, 3)]
        self.assertEqual(found(*[room()] * 15, *passing), rim.NONE)


class Flattening(unittest.TestCase):
    def test_strips_get_the_depth_beside_them_and_nothing_else_moves(self):
        strips = tuple(width + 1 for width in WIDTHS)
        for near in (framed(), torch.from_numpy(framed())):
            flat = np.asarray(rim.flatten(near, strips))
            np.testing.assert_array_equal(rim.inside(flat, strips), rim.inside(room(), strips))
            self.assertEqual(found(flat), rim.NONE)
            self.assertLess(flat.max(), 110)

    def test_nothing_to_do(self):
        np.testing.assert_array_equal(rim.flatten(room(), rim.NONE), room())
        self.assertEqual(rim.inside(room(), rim.NONE).shape, (200, 300))


class Shots(unittest.TestCase):
    @support.needs_ffmpeg
    def test_a_strip_takes_no_depth_from_the_scene(self):
        """The depth step of a job, with stand-ins for the models."""

        def notes(raw):
            with tempfile.TemporaryDirectory() as folder:
                work = job.Job.__new__(job.Job)
                work.shots, work.depths = [Shot(0, 12, (0, 0, 300, 200))], Path(folder)
                work.video = SimpleNamespace(rate=Fraction(25))
                model = SimpleNamespace(run=lambda frames: (depth.encode(raw) for _ in frames))
                finder = SimpleNamespace(watch=lambda frames, seen: frames)
                frames = np.zeros((12, 200, 300, 3), np.uint8)
                work._estimate(model, (finder, finder), 0, iter(frames), 1.0, SimpleNamespace(step=lambda: None))
                return job.read_json(work.depth_note(0))

        clean, spoiled = notes(room()), notes(framed(level=400))
        self.assertEqual(clean["strips"], list(rim.NONE))
        self.assertEqual(spoiled["strips"], [width + 1 for width in WIDTHS])
        self.assertAlmostEqual(clean["high"], 100, delta=0.1)
        self.assertAlmostEqual(spoiled["high"], 100, delta=0.1)


if __name__ == "__main__":
    unittest.main()
