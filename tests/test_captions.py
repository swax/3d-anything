import unittest

import numpy as np
import support  # noqa: F401  (sets the import path)
import torch

from stereo import captions

BOX = (0.25, 0.5, 0.75, 0.6)
STEP = captions.STEP


def split(left=0.2, right=0.8):
    """A picture with something far behind the left half and near behind the right."""
    picture = np.full((100, 200), left, np.float32)
    picture[:, 100:] = right
    return picture


class Following(unittest.TestCase):
    def test_text_that_stays_is_one_line(self):
        nudged = tuple(v + 0.002 for v in BOX)
        [line] = captions.follow([(0, []), (STEP, [BOX]), (2 * STEP, [nudged]), (3 * STEP, [BOX]), (4 * STEP, [])])
        self.assertEqual((line.first, line.last, line.box), (STEP, 3 * STEP, BOX))

    def test_moving_or_passing_text_is_ignored(self):
        moving = [(n * STEP, [tuple(v + 0.03 * n for v in BOX)]) for n in range(5)]
        self.assertEqual(captions.follow(moving), [])
        self.assertEqual(captions.follow([(0, [BOX]), (STEP, [BOX]), (2 * STEP, [])]), [])

    def test_the_whole_frame_is_not_a_caption(self):
        self.assertEqual(captions.follow([(n * STEP, [(0, 0, 1, 1)]) for n in range(5)]), [])


class Settling(unittest.TestCase):
    def lines(self, *boxes):
        return [captions.Line(0, STEP, box) for box in boxes]

    def test_a_caption_over_two_distances_moves_to_the_nearer(self):
        [line] = captions.settle(self.lines(BOX), [(0, split()), (STEP, split())])
        self.assertAlmostEqual(line.level, 0.8, places=5)

    def test_lettering_on_a_tilted_surface_is_left_alone(self):
        tilted = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (100, 1))
        self.assertEqual(captions.settle(self.lines(BOX), [(0, tilted)]), [])

    def test_lines_of_one_caption_share_a_level(self):
        picture = split()
        picture[62:72, 100:] = 0.95
        below, elsewhere = (0.3, 0.62, 0.7, 0.72), (0.25, 0.1, 0.75, 0.2)
        levels = [round(x.level, 2) for x in captions.settle(self.lines(BOX, below, elsewhere), [(0, picture)])]
        self.assertEqual(levels, [0.95, 0.95, 0.8])


class Flattening(unittest.TestCase):
    def test_only_the_box_moves_and_only_while_the_text_shows(self):
        line = captions.Line(5 * STEP, 9 * STEP, BOX, 0.8)
        during = captions.flatten(torch.from_numpy(split()), 6 * STEP, [line])
        self.assertTrue(torch.allclose(during[50:60, 50:150], torch.tensor(0.8)))
        self.assertEqual(int((during != torch.from_numpy(split())).sum()), 10 * 50)
        before = captions.flatten(torch.from_numpy(split()), STEP, [line])
        self.assertTrue(torch.equal(before, torch.from_numpy(split())))

    def test_it_covers_the_gap_between_looks_and_eases_off(self):
        line = captions.Line(5 * STEP, 9 * STEP, BOX, 0.8)
        weights = [line.weight(n) for n in range(4 * STEP - 5, 4 * STEP + 1)]
        self.assertEqual(weights, [0, 0, 0.25, 0.5, 0.75, 1])
        self.assertEqual(line.weight(10 * STEP), 1)


if __name__ == "__main__":
    unittest.main()
