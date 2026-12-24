import unittest

import numpy as np
import support  # noqa: F401  (sets the import path)

from stereo import job, shots

WHOLE = (0, 0, 2880, 1620)


class Spans(unittest.TestCase):
    def test_covers_every_frame_once(self):
        scores = np.zeros(100)
        scores[[2, 29, 69]] = 0.9
        self.assertEqual(shots.spans(scores, 100), [(0, 30), (30, 70), (70, 100)])

    def test_dissolve_is_one_cut_at_its_peak(self):
        scores = np.zeros(60)
        scores[28:33] = [0.6, 0.7, 0.95, 0.7, 0.6]
        self.assertEqual(shots.spans(scores, 60), [(0, 31), (31, 60)])


class Boxes(unittest.TestCase):
    def test_steps_inside_the_soft_edge_of_a_bar(self):
        chosen = shots.choose_boxes([(220, 0, 2660, 1620)] * 2 + [None], [100] * 3, 2880, 1620)
        self.assertEqual(chosen, [(230, 0, 2650, 1620)] * 3)

    def test_thin_borders_count(self):
        # A depth model reads even a sliver of black as the nearest thing there is.
        chosen = shots.choose_boxes([(8, 0, 2876, 1620)] * 2, [100] * 2, 2880, 1620)
        self.assertEqual(chosen, [(18, 0, 2866, 1620)] * 2)

    def test_a_full_width_card_keeps_the_whole_frame(self):
        chosen = shots.choose_boxes([(220, 0, 2660, 1620), WHOLE], [500, 100], 2880, 1620)
        self.assertEqual(chosen[1], WHOLE)

    def test_no_bars(self):
        self.assertEqual(shots.choose_boxes([WHOLE, None], [10, 10], 2880, 1620), [WHOLE] * 2)


class Clips(unittest.TestCase):
    def test_trim_and_pieces(self):
        found = [shots.Shot(0, 100, WHOLE), shots.Shot(100, 2100, WHOLE)]
        kept = job.trim(found, 50, 1950)
        self.assertEqual([(s.start, s.stop) for s in kept], [(50, 100), (100, 1950)])
        parts = job.pieces(kept)
        self.assertEqual([p[0] for p in parts], [0, 1, 1, 1])
        self.assertEqual((parts[0][1], parts[-1][2]), (50, 1950))
        self.assertTrue(all(a[2] == b[1] for a, b in zip(parts, parts[1:])))
        self.assertLessEqual(max(b - a for _, a, b in parts), job.LONGEST)


if __name__ == "__main__":
    unittest.main()
