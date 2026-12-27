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


def film(*scenes, size=(640, 480)):
    """How bright each column and row gets, for scenes of (frames, box, bars' level, scenery's level, lit part)."""
    columns, rows = [], []
    for frames, box, bars, scenery, part in scenes:
        for lines, length, low, high in ((columns, size[0], 0, 2), (rows, size[1], 1, 3)):
            line = np.full(length, bars, np.uint8)
            line[box[low] : box[high]] = scenery
            line[part[low] : part[high]] = 200
            lines.append(np.tile(line, (frames, 1)))
    return np.concatenate(columns), np.concatenate(rows)


def scene(frames, box, *, bars=0, scenery=200, part=None):
    return frames, box, bars, scenery, part or box


class Bars(unittest.TestCase):
    ALL, OLD = (0, 0, 640, 480), (60, 0, 580, 480)
    INNER = (62, 0, 578, 480)  # two pixels inside the soft edges

    def shots(self, *scenes, cuts=()):
        columns, rows = film(*scenes)
        edges = [0, *cuts, len(columns)]
        return [(s.start, s.stop, s.box) for s in shots.frame(list(zip(edges, edges[1:])), columns, rows)]

    def test_no_bars(self):
        self.assertEqual(self.shots(scene(200, self.ALL)), [(0, 200, self.ALL)])

    def test_a_dark_video_has_no_bars(self):
        self.assertEqual(self.shots(scene(200, self.ALL, scenery=0)), [(0, 200, self.ALL)])

    def test_thin_borders_count(self):
        # A depth model reads even a sliver of black as the nearest thing there is.
        self.assertEqual(self.shots(scene(200, (4, 0, 638, 480))), [(0, 200, (6, 0, 636, 480))])

    def test_steps_further_inside_a_large_picture(self):
        columns, rows = film(scene(48, (220, 0, 2660, 1620)), size=(2880, 1620))
        self.assertEqual(shots.frame([(0, 48)], columns, rows)[0].box, (230, 0, 2650, 1620))

    def test_a_card_that_comes_without_a_cut_splits_the_shot(self):
        found = self.shots(scene(500, self.OLD), scene(700, self.ALL))
        self.assertEqual(found, [(0, 500, self.INNER), (500, 1200, self.ALL)])

    def test_a_cut_close_to_that_place_is_the_same_event(self):
        found = self.shots(scene(500, self.OLD), scene(700, self.ALL), cuts=(300, 507))
        self.assertEqual(found, [(0, 300, self.INNER), (300, 500, self.INNER), (500, 1200, self.ALL)])

    def test_a_dark_scene_does_not_hide_the_bars(self):
        # The light moves around, and the scenery beside it is almost black.
        lights = [(100 + 20 * i, 0, 300 + 20 * i, 480) for i in range(10)]
        found = self.shots(*(scene(48, self.OLD, scenery=12, part=part) for part in lights))
        self.assertEqual({box for *_, box in found}, {self.INNER})

    def test_a_dark_stage_is_not_a_bar(self):
        self.assertEqual(self.shots(scene(200, self.ALL, scenery=12, part=(300, 100, 600, 480)))[0][2], self.ALL)

    def test_noisy_bars_count(self):
        self.assertEqual(self.shots(scene(200, self.OLD, bars=15)), [(0, 200, self.INNER)])

    def test_a_noisy_border_beside_clean_bars_counts(self):
        columns, rows = film(scene(200, (60, 12, 580, 480)))
        rows[:, :12] = 15
        self.assertEqual(shots.frame([(0, 200)], columns, rows)[0].box, (62, 14, 578, 480))

    def test_glitches_and_captions_do_not_matter(self):
        found = self.shots(
            scene(500, self.OLD), scene(3, self.ALL), scene(97, self.OLD), scene(72, (55, 0, 585, 480)),
            scene(500, self.OLD),
        )  # fmt: skip
        self.assertEqual(found, [(0, 1172, self.INNER)])

    def test_a_dark_moment_does_not_split_a_wide_shot(self):
        dark = scene(40, self.ALL, scenery=0, part=(250, 200, 390, 280))
        found = self.shots(scene(500, self.OLD), scene(200, self.ALL), dark, scene(200, self.ALL))
        self.assertEqual(found, [(0, 500, self.INNER), (500, 940, self.ALL)])

    def test_one_shot_can_have_bars_of_its_own(self):
        scenes = scene(300, self.ALL), scene(50, (120, 0, 520, 480)), scene(300, self.ALL)
        found = self.shots(*scenes, cuts=(300, 350))
        self.assertEqual([box for *_, box in found], [self.ALL, (122, 0, 518, 480), self.ALL])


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
