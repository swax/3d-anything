"""Keep movement even: put back pictures that a copy lost, leave out repeated ones, or double the rate.

Live television moved 50 or 60 times a second. Most copies kept 30 pictures a second, and many were cut
down to 24 later by leaving out every fifth one, so everything that moves hitches six times a second.
Film shown on television has the opposite: one picture in five is a repeat. Both follow a fixed pattern
from the first picture to the last, which the size of the changes between pictures gives away. Only the
cards that video sites add at the end don't follow it, so every part of a video has a vote.

NVIDIA's frame generation makes the missing pictures. It needs an RTX 40 or 50 card.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import gpu

WAYS = ("even", "smooth", "keep")
PERIODS = {Fraction(24000, 1001): 4, Fraction(24): 4, Fraction(30000, 1001): 5, Fraction(30): 5}
STILL = 0.15  # mean change per picture, in 8-bit levels, below which nothing moves enough to tell
CUT = 3.2  # a change this many times the mean around it is a cut and not a movement
ENOUGH = 20  # patterns with movement in them that it takes to tell
LONGER = 1.15  # a missing picture makes a change this much larger than the next largest. Real ones: 1.3 to 1.8
REPEAT = 0.4  # and a repeated one this much smaller than the next smallest. Real ones: 0 to 0.13
AGREE = 0.5  # share of a part's patterns that must have their largest or smallest change there
PIECE = 60  # patterns in a part that has one vote: ten seconds, if something moves all the time
LOST = 0.4  # share of the votes for a missing picture. Real ones: 0.56 to 1. Even videos: 0, a few films up to 0.33
TWICE = 0.65  # and for a repeated one. Film edited after the repeats were put in has 0.07 to 0.5: better left alone


@dataclass(frozen=True)
class Timing:
    """How many pictures to show for each one of the source."""

    steps: tuple = (1,)  # how far the scene moves on from each picture to the next, as a pattern that repeats
    times: int = 1

    @classmethod
    def plan(cls, steps, rate, way, parts=()):
        """`way` is one of WAYS, and `parts` are pairs of the first and last frame of every part."""
        if way == "keep":
            return cls()
        even = cls(tuple(steps))
        # A part can only end up empty when a repeat falls on a cut, so then the pattern doesn't fit.
        if not all(even.total(start, stop) for start, stop in parts):
            even = cls()
        return cls(even.steps, 2 if way == "smooth" and even.rate(rate) <= 30 else 1)

    def rate(self, rate):
        """The finished video's rate for a source with this one."""
        return rate * sum(self.steps) / len(self.steps) * self.times

    def count(self, number):
        """Pictures from after the one before up to this one, which comes last. 0 leaves it out."""
        return (self.steps[(number - 1) % len(self.steps)] if number else 1) * self.times

    def total(self, start, stop):
        return sum(self.count(number) for number in range(start, stop))

    @property
    def makes_pictures(self):
        return max(self.steps) * self.times > 1

    def describe(self, rate):
        """What happens to a source with this rate, or nothing."""
        found = ["one picture in five is missing"] * (2 in self.steps) + ["one in five is a repeat"] * (0 in self.steps)
        plan = [f"In this copy {' and '.join(found)}: evening it out"] * bool(found)
        plan += ["making pictures in between" if plan else "Making pictures in between"] * (self.times > 1)
        return f"{', '.join(plan)} -> {float(self.rate(rate)):.3f} fps" if plan else ""


def find_steps(small, rate):
    """The pattern of 0, 1 and 2 steps between the pictures of a video. (1,) is even.

    `small` holds the whole video as tiny pictures: (frames, height, width, colors) in 8 bits.
    """
    change = [
        np.abs(np.diff(small[a : a + 1001].astype(np.int16), axis=0)).mean((1, 2, 3))
        for a in range(0, len(small) - 1, 1000)
    ]
    return vote(np.concatenate(change), PERIODS[rate]) if rate in PERIODS and change else (1,)


def vote(change, period):
    """The pattern that most parts of a video agree on, from the size of the change at every picture after the first."""
    groups = change[: len(change) // period * period].reshape(-1, period)
    mean = groups.mean(1)
    groups = groups[(mean > STILL) & (groups.max(1) < CUT * mean)]
    if len(groups) < ENOUGH:
        return (1,)
    lost, twice = np.mean([_places(part) for part in np.array_split(groups, max(1, len(groups) // PIECE))], axis=0)
    steps = [1] * period
    if lost.max() > LOST:
        steps[lost.argmax()] = 2
    if twice.max() > TWICE:
        steps[twice.argmax()] = 0
    return tuple(steps) if set(steps) != {1} else (1,)


def _places(groups):
    """Where one part of a video misses a picture, and where it repeats one: a 1 in each of two rows, or nothing."""
    share = groups / groups.mean(1, keepdims=True)
    typical, found = np.median(share, axis=0), np.zeros((2, groups.shape[1]))
    order = np.argsort(typical)
    least, most = order[0], order[-1]
    if typical[most] > LONGER * typical[order[-2]] and (share.argmax(1) == most).mean() > AGREE:
        found[0, most] = 1
    if typical[least] < REPEAT * typical[order[1]] and (share.argmin(1) == least).mean() > AGREE:
        found[1, least] = 1
    return found


class Maker:
    """Makes a picture between two, all (3, height, width) tensors in 0 to 1."""

    def __init__(self):
        self.effect, self.size = None, None

    def __call__(self, before, after, place):
        """`place` is where it lies in time, from 0 for the one before to 1 for the one after."""
        import torch

        before, after = (x.float().clamp(0, 1).contiguous() for x in (before, after))
        if self.size != after.shape:
            self.close()
            self.effect, self.size = self._load(*after.shape[1:]), after.shape
        # The effect reuses its output buffer, so take a copy.
        return torch.from_dlpack(self.effect.run_at_timestep(before, after, place).image).clone().clamp(0, 1)

    @staticmethod
    def _load(height, width):
        try:
            from nvvfx.effects.video_frame_generation import Mode, VideoFrameGeneration

            # It never sees both sides of a cut: every shot starts afresh.
            effect = VideoFrameGeneration(Mode.HIGH, automatic_shot_change_detection_enabled=False)
            effect.input_width, effect.input_height = width, height
            effect.load()
        except Exception as error:
            raise gpu.Unsupported(
                f"Making pictures needs an RTX 40 or 50 card and a recent driver ({error})"
            ) from error
        return effect

    def close(self):
        if self.effect is not None:
            self.effect.close()
        self.effect = self.size = None


class Filler:
    """Passes the pictures of a shot on to `sink` at even times, and makes those that are missing.

    A picture can have several views, one tensor each. At the start of a shot there is nothing to make
    one from, so the first picture is shown longer. `before` is the last picture of the part before, if
    this part goes on with the same shot. `number` is the source frame that comes first.
    """

    def __init__(self, timing, number, maker, sink, before=None):
        self.timing, self.number, self.maker, self.sink, self.before = timing, number, maker, sink, before

    def __call__(self, *picture):
        count = self.timing.count(self.number)
        self.number += 1
        for place in range(1, count):
            made = picture
            # Where black bars end within a shot, the two pictures differ in size.
            if self.before and self.before[0].shape == picture[0].shape:
                made = [self.maker(a, b, place / count) for a, b in zip(self.before, picture, strict=True)]
            self.sink(*made)
        if count:
            self.sink(*picture)
        if count and self.timing.makes_pictures:
            # A view can be a slice of a large batch, which should not stay in memory.
            self.before = tuple(view.clone() for view in picture)


def check():
    """Fail now if this card can't make pictures, and not after hours of other work."""
    import torch

    maker = Maker()
    try:
        maker(*torch.rand(2, 3, 360, 640, device="cuda"), 0.5)
    finally:
        maker.close()


def prepare(steps, rate, way, parts):
    """The timing for one video on this computer. See `Timing.plan`."""
    timing = Timing.plan(steps, rate, way, parts)
    if timing.makes_pictures:
        try:
            check()
        except gpu.Unsupported as error:
            if way == "smooth":
                raise
            print(f"Leaving the movement as it is. {error}", flush=True)
            return Timing()
    return timing
