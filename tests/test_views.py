import unittest

import numpy as np
import support  # noqa: F401  (sets the import path)
import torch

from stereo import cli, depth, job, layout, views


class Depth(unittest.TestCase):
    def test_stored_depth_is_close_to_exact(self):
        raw = np.array([[0.0, 0.02, 1.0, 46.2, 2767.9]])
        back = depth.decode(torch.from_numpy(depth.encode(raw).astype("int32"))).numpy()
        self.assertTrue(np.allclose(back, raw, rtol=2e-4, atol=2e-4))

    def test_a_shot_is_scaled_by_its_own_range(self):
        histogram = depth.Histogram()
        for near in (100.0, 110.0):
            frame = np.full((40, 40), 10.0)
            frame[:, 20:] = near
            histogram.add(depth.encode(frame))
        scale = histogram.scale()
        self.assertAlmostEqual(scale.low, 10, delta=0.1)
        self.assertAlmostEqual(scale.high, 110, delta=0.1)
        self.assertEqual(scale.effect, 1)

    def test_flat_pictures_get_little_depth(self):
        self.assertAlmostEqual(depth.Scale(100, 105).effect, 0.068, places=3)
        self.assertEqual(depth.Scale(0, 0).effect, 0)

    def test_the_model_fits_the_gpu(self):
        self.assertEqual([depth.pick(g) for g in (16, 12, 8, 4)], ["large", "large", "base", "small"])
        self.assertEqual(depth.smaller("large"), "base")
        self.assertIsNone(depth.smaller("small"))


class Regions(unittest.TestCase):
    def test_one_box_around_the_holes_on_the_grid(self):
        holes = torch.zeros(12, 1, 1620, 2880, dtype=torch.bool)
        self.assertEqual(views.regions(holes, None), [])
        holes[3, 0, 700, 1000] = holes[5, 0, 900, 1100] = True
        [(part, around)] = views.regions(holes, None)
        self.assertEqual(part, (960, 640, 1101, 901))
        self.assertEqual(around, (896, 576, 1165, 965))

    def test_tiles_cover_every_hole_once(self):
        torch.manual_seed(1)
        holes = torch.rand(2, 1, 1000, 1500) > 0.99999
        covered = torch.zeros(1000, 1500, dtype=torch.int)
        for (left, top, right, bottom), around in views.regions(holes, views.TILE):
            covered[top:bottom, left:right] += 1
            self.assertEqual((around[0] % views.GRID, around[1] % views.GRID), (0, 0))
        self.assertEqual(covered.max(), 1)
        self.assertTrue(covered[holes.any(0)[0]].all())


class Windows(unittest.TestCase):
    """The inpainting windows overlap; every frame still has to come out once, in order."""

    def test_any_shot_length(self):
        maker = views.Views.__new__(views.Views)
        maker.model, maker.tiled = object(), False
        maker._inpaint = lambda pictures, holes: pictures
        maker._shift = lambda picture, near, strength, screen, still: (
            picture,
            picture + 0.5,
            *[torch.zeros(1, 2, 4)] * 2,
        )
        for count in (1, 2, 5, 8, 9, 10, 11, 16, 17, 40):
            out = []
            pairs = ((torch.full((3, 2, 4), i / 128), None) for i in range(count))
            maker.run(pairs, strength=1, screen=0.5, sink=lambda left, right: out.append((left, right)))
            self.assertEqual([round(float(left[0, 0, 0]) * 128) for left, _ in out], list(range(count)))
            self.assertTrue(
                all(torch.allclose(right - left, torch.tensor(0.5).half(), atol=1e-3) for left, right in out)
            )


class Layouts(unittest.TestCase):
    def test_packed_frames_have_the_promised_size(self):
        left, right = torch.zeros(3, 36, 64), torch.ones(3, 36, 64)
        for name in (n for n in layout.LAYOUTS if n != "vr180"):  # stage.py draws that one
            packed = layout.pack(name, left, right)
            self.assertEqual((packed.shape[2], packed.shape[1]), layout.frame_size(name, (64, 36)), name)
        self.assertEqual(layout.pack("full-sbs", left, right)[0, 0, 63:65].tolist(), [0, 1])
        self.assertEqual(layout.pack("half-tab", left, right)[0, :, 0].round().tolist(), [0] * 18 + [1] * 18)

    def test_gray_stays_gray_through_red_cyan_glasses(self):
        gray = torch.full((3, 2, 2), 0.5)
        self.assertLess((layout.pack("anaglyph", gray, gray) - 0.5).abs().max(), 0.02)


class Names(unittest.TestCase):
    def test_titles_lose_the_upscaling_label(self):
        self.assertEqual(job.title("A Film (1990) (upscaled 3k)"), "A Film (1990)")
        self.assertEqual(job.title("A Film (1990)"), "A Film (1990)")

    def test_defaults_match_the_settings(self):
        args, settings = cli.parser().parse_args(["x.mkv"]), job.Settings()
        for name in ("layout", "strength", "real", "angle", "screen", "depth", "quality", "start", "duration"):
            self.assertEqual(getattr(args, name), getattr(settings, name), name)


if __name__ == "__main__":
    unittest.main()
