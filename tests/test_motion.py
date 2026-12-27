import unittest
from fractions import Fraction
from itertools import accumulate, cycle, islice
from unittest import mock

import numpy as np
import support  # noqa: F401  (sets the import path)
import torch

from stereo import gpu, motion

FILM, VIDEO, FIELDS = Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001)
LOST = (1, 1, 1, 2)
REPEATED = (1, 1, 0, 1, 1)
BOTH = (1, 0, 1, 2)


def places(steps, count):
    """Where the scene has got to in each picture."""
    return list(accumulate(islice(cycle(steps), count - 1), initial=0))


def scene(steps, count, noise=1.0, cuts=()):
    """Tiny pictures of a pattern that moves sideways, a little unevenly."""
    random = np.random.default_rng(1)
    at = np.array(places(steps, count), float)
    at = at * 0.05 + 0.3 * np.sin(at / 40)
    shot = np.searchsorted(cuts, np.arange(count), side="right")
    x, y = np.arange(48) / 6, np.arange(27)[:, None] / 5
    pictures = np.stack([128 + 90 * np.sin(x + y * (1 + s) + a + 2 * s) for a, s in zip(at, shot)])
    grain = random.normal(0, noise, pictures.shape)
    if 0 in steps:  # a repeat has the same grain too
        for number in range(1, count):
            if steps[(number - 1) % len(steps)] == 0:
                grain[number] = grain[number - 1]
    return np.repeat((pictures + grain).clip(0, 255).astype(np.uint8)[..., None], 3, axis=3)


class FindSteps(unittest.TestCase):
    def test_finds_every_pattern(self):
        for steps, rate in ((LOST, FILM), (REPEATED, VIDEO), (BOTH, FILM), ((1,), FILM), ((1,), VIDEO)):
            with self.subTest(steps):
                self.assertEqual(motion.find_steps(scene(steps, 600), rate), steps)

    def test_cuts_do_not_matter(self):
        cuts = [60, 131, 200, 222, 317, 401, 480]
        self.assertEqual(motion.find_steps(scene(LOST, 600, cuts=cuts), FILM), LOST)
        self.assertEqual(motion.find_steps(scene((1,), 600, cuts=cuts), FILM), (1,))

    def test_a_card_at_the_end_does_not_hide_the_pattern(self):
        for steps, rate, card in ((LOST, FILM, 1200), (BOTH, FILM, 400), (REPEATED, VIDEO, 400)):
            with self.subTest(steps):
                video = np.concatenate([scene(steps, 1200), scene((1,), card)])
                self.assertEqual(motion.find_steps(video, rate), steps)

    def test_a_pattern_in_a_small_part_is_not_trusted(self):
        for steps, rate in ((REPEATED, VIDEO), (LOST, FILM)):
            with self.subTest(steps):
                mixed = np.concatenate([scene(steps, 300), scene((1,), 1500)])
                self.assertEqual(motion.find_steps(mixed, rate), (1,))

    def test_film_that_was_edited_after_the_repeats_were_put_in(self):
        """The repeat changes places at a cut, so one pattern for all of it would leave out real pictures."""
        video = np.concatenate([scene(steps, 700) for steps in ((1, 1, 0, 1, 1), (1, 0, 1, 1, 1), (1, 1, 1, 1, 0))])
        self.assertEqual(motion.find_steps(video, VIDEO), (1,))

    def test_says_even_when_nothing_moves_or_little_is_known(self):
        still = np.full((600, 27, 48, 3), 90, np.uint8)
        self.assertEqual(motion.find_steps(still, FILM), (1,))
        self.assertEqual(motion.find_steps(scene(LOST, 40), FILM), (1,))
        self.assertEqual(motion.find_steps(scene(LOST, 600), Fraction(25)), (1,))


class Plan(unittest.TestCase):
    def test_rates(self):
        for steps, source, even, smooth in (
            (LOST, FILM, VIDEO, FIELDS), (REPEATED, VIDEO, FILM, 2 * FILM), (BOTH, FILM, FILM, 2 * FILM),
            ((1,), VIDEO, VIDEO, FIELDS), ((1,), FIELDS, FIELDS, FIELDS), ((1,), Fraction(25), 25, 50),
        ):  # fmt: skip
            with self.subTest(steps=steps, source=source):
                self.assertEqual(motion.Timing.plan(steps, source, "even").rate(source), even)
                self.assertEqual(motion.Timing.plan(steps, source, "smooth").rate(source), smooth)
                self.assertEqual(motion.Timing.plan(steps, source, "keep").rate(source), source)

    def test_only_asks_for_the_card_when_it_makes_pictures(self):
        makes = [motion.Timing.plan(steps, VIDEO, "even").makes_pictures for steps in ((1,), REPEATED, LOST, BOTH)]
        self.assertEqual(makes, [False, False, True, True])
        self.assertTrue(motion.Timing.plan((1,), VIDEO, "smooth").makes_pictures)

    def test_a_pattern_that_would_leave_a_part_empty_is_not_used(self):
        self.assertEqual(motion.Timing.plan(REPEATED, VIDEO, "even", [(0, 8), (8, 20)]).steps, REPEATED)
        self.assertEqual(motion.Timing.plan(REPEATED, VIDEO, "even", [(0, 8), (8, 9)]).steps, (1,))
        self.assertEqual(motion.Timing.plan(REPEATED, VIDEO, "smooth", [(0, 8), (8, 9)]).times, 2)

    def test_a_card_that_cannot_make_pictures_keeps_the_movement_unless_smooth_was_asked_for(self):
        with mock.patch.object(motion, "check", side_effect=gpu.Unsupported("no")), mock.patch("builtins.print"):
            self.assertEqual(motion.prepare(LOST, FILM, "even", []), motion.Timing())
            self.assertEqual(motion.prepare(REPEATED, VIDEO, "even", []).steps, REPEATED)
            with self.assertRaises(gpu.Unsupported):
                motion.prepare(LOST, FILM, "smooth", [])

    def test_says_what_it_does(self):
        self.assertEqual(motion.Timing().describe(VIDEO), "")
        self.assertIn("missing", motion.Timing.plan(LOST, FILM, "even").describe(FILM))
        self.assertIn("-> 29.970 fps", motion.Timing.plan(LOST, FILM, "even").describe(FILM))
        self.assertIn("-> 59.940 fps", motion.Timing.plan((1,), VIDEO, "smooth").describe(VIDEO))

    def test_the_length_stays_the_same(self):
        for steps, rate in ((LOST, FILM), (REPEATED, VIDEO), (BOTH, FILM)):
            for way in motion.WAYS:
                timing = motion.Timing.plan(steps, rate, way)
                self.assertAlmostEqual(float(timing.total(0, 7000) / timing.rate(rate)), float(7000 / rate), delta=0.05)


class Filler(unittest.TestCase):
    def play(self, timing, steps, first, last, before=None):
        """What comes out for pictures that hold nothing but where the scene has got to, per view."""
        shown, at = [], places(steps, last)
        filler = motion.Filler(timing, first, lambda a, b, t: a + (b - a) * t, lambda *v: shown.append(v), before)
        for number in range(first, last):
            filler(torch.tensor(float(at[number])), torch.tensor(float(at[number] + 100)))
        self.ending = filler.before
        self.assertEqual(len(shown), timing.total(first, last))
        self.assertTrue(all(float(right - left) == 100 for left, right in shown))
        return [float(left) for left, _ in shown]

    def test_movement_comes_out_even(self):
        for steps, rate in ((LOST, FILM), (REPEATED, VIDEO), (BOTH, FILM), ((1,), VIDEO)):
            for way, step in (("even", 1), ("smooth", 0.5)):
                with self.subTest(steps=steps, way=way):
                    shown = self.play(motion.Timing.plan(steps, rate, way), steps, 0, 41)
                    shown = shown[1:] if way == "smooth" else shown  # the very first one is shown twice
                    self.assertEqual(set(np.diff(shown)), {step})

    def test_keep_changes_nothing(self):
        self.assertEqual(self.play(motion.Timing.plan(LOST, FILM, "keep"), LOST, 0, 21), places(LOST, 21))

    def test_a_long_shot_goes_on_in_the_next_part(self):
        for way in ("even", "smooth"):
            timing = motion.Timing.plan(LOST, FILM, way)
            whole = self.play(timing, LOST, 0, 30)
            for cut in (11, 12, 13):
                parts = self.play(timing, LOST, 0, cut) + self.play(timing, LOST, cut, 30, before=self.ending)
                self.assertEqual(parts, whole)

    def test_nothing_is_made_across_a_cut(self):
        shown = self.play(motion.Timing.plan(LOST, FILM, "even"), LOST, 4, 8)
        self.assertEqual(shown, [5, 5, 6, 7, 8])

    def test_nothing_is_made_from_a_picture_of_another_size(self):
        """The bars beside a shot can end within it, when a card slides in."""
        shown, before = [], (torch.zeros(3, 4, 6),)
        filler = motion.Filler(motion.Timing(times=2), 5, None, lambda view: shown.append(tuple(view.shape)), before)
        filler(torch.zeros(3, 4, 8))
        self.assertEqual(shown, [(3, 4, 8)] * 2)

    def test_keeps_no_part_of_a_larger_tensor(self):
        batch = torch.zeros(12, 4)
        filler = motion.Filler(motion.Timing((1,), 2), 0, None, lambda view: None)
        filler(batch[3])
        batch += 1
        self.assertEqual(float(filler.before[0].sum()), 0)


if __name__ == "__main__":
    unittest.main()
