"""Put a pair of views into VR180: a picture without a frame, standing in the dark.

A 3D player shows an ordinary 3D video on a screen, and everything seems to sit behind or in
front of that rectangle. VR180 instead says in which direction each pixel lies. So the picture is
placed at a chosen width around straight ahead, and each point gets the parallax that two eyes at
the camera would see, with nothing beyond infinity. The edges melt into a dim, blurred glow of the
picture's own colors, so there is no window to look through.
"""

import math

from .meters import EYES

SIDE = 4096  # pixels per eye, across and down 180 degrees
FEATHER = 0.07  # soft edge, as a share of the picture's width
GLOW = 0.35  # brightness of the surroundings right beside the picture
FADE = 0.45  # distance over which the glow falls to a third, in picture widths
COARSE = 24  # the glow is the picture at this many pixels across
CALM = 0.08  # how fast the glow follows the picture, so cuts and movement don't flash

WARP = 6.0  # percent of parallax the second view can be made with cleanly
SUBJECT = 0.6  # where people usually are between far (0) and near (1)
CLOSE = 1.0  # meters to the subject of a close-up
CLOSEST = 0.6  # meters to anything at all: nearer than this strains the eyes
NARROWEST = 45.0  # degrees: close-ups don't shrink further than this


def lens(angle):
    """Focal length in picture widths of a picture that spans this many degrees."""
    return 0.5 / math.tan(math.radians(angle) / 2)


def place(real, scale, widest):
    """(angle, spread, base) for one shot: a point at depth d from 0 to 1 gets spread * d + base
    percent of the picture's width in parallax.

    Those are the true values, so people are life-size. A close-up would put a face right at your
    nose, though: its picture gets narrower until the subject is at arm's length. Shots that need
    more than the views can be made with are squeezed around the subject.
    """
    far, near = real.parallax(scale.low), real.parallax(scale.high)
    spread = min(near - far, WARP)
    subject = far + SUBJECT * (near - far)
    focal = min(max(subject * CLOSE / (100 * EYES), lens(widest)), lens(min(NARROWEST, widest)))
    base = min(subject - SUBJECT * spread, 100 * EYES * focal / CLOSEST - spread)
    return 2 * math.degrees(math.atan(0.5 / focal)), spread, max(0.0, base)


class Stage:
    """Draws the two views of one shot."""

    def __init__(self, shape, angle, base, side=SIDE, device="cuda"):
        """`shape` is a view's (height, width); `base` is the parallax to add to the views, in percent."""
        import torch

        height, width = shape
        steps = (torch.arange(side, device=device) + 0.5) / side * math.pi - math.pi / 2
        focal = lens(angle)
        self.side, self.shape, self.calm = side, shape, None
        self.across = torch.tan(steps) * focal  # from the middle, in picture widths
        down = torch.tan(steps)[:, None] / torch.cos(steps) * focal
        self.down = down * width / height
        self.shift = base / 100 / 2
        self.eyes = [self._maps(sign) for sign in (1, -1)]
        middle = self._outside(0.0)
        self.glow = GLOW * torch.exp(-middle / FADE)
        self.spread = torch.stack([self.across.expand(side, side), self.down], -1).clamp(-0.5, 0.5) * 2

    def _outside(self, shift):
        """How far each direction is outside the picture, in picture widths. Negative is inside."""
        aspect = self.shape[0] / self.shape[1]
        return self._corner((self.across - shift).abs() - 0.5, (self.down.abs() - 0.5) * aspect)

    @staticmethod
    def _corner(x, y):
        import torch

        x = x.expand_as(y)
        return torch.hypot(x.clamp(min=0), y.clamp(min=0)) + torch.maximum(x, y).clamp(max=0)

    def _maps(self, sign):
        """The part of the frame this eye's picture covers, where to read it and how strongly."""
        import torch

        shift = sign * self.shift  # a near point sits further right for the left eye
        columns = ((self.across - shift).abs() < 0.5).nonzero().flatten()
        rows = (self.down.abs() < 0.5).any(1).nonzero().flatten()
        area = slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1)
        x = (self.across[area[1]] - shift) * 2
        y = self.down[area] * 2
        edge = (-self._outside(shift)[area] / FEATHER).clamp(0, 1)
        return area, torch.stack([x.expand_as(y), y], -1)[None], edge * edge * (3 - 2 * edge)

    def draw(self, *views):
        """Both eyes side by side, as a (3, side, 2 * side) tensor."""
        import torch
        import torch.nn.functional as F

        height, width = self.shape
        coarse = COARSE, max(2, round(COARSE * height / width))
        now = F.interpolate(sum(v.float() for v in views)[None] / 2, size=coarse[::-1], mode="area")
        now = F.avg_pool2d(F.pad(now, (2, 2, 2, 2), mode="replicate"), 5, 1)
        self.calm = now if self.calm is None else self.calm + CALM * (now - self.calm)
        glow = F.grid_sample(self.calm, self.spread[None], mode="bicubic", padding_mode="border", align_corners=False)
        glow = glow[0].clamp(0, 1) * self.glow
        out = []
        for view, (area, where, strength) in zip(views, self.eyes, strict=True):
            eye = glow.clone()
            picture = F.grid_sample(
                view[None].float(), where, mode="bicubic", padding_mode="border", align_corners=False
            )
            eye[:, area[0], area[1]] += (picture[0].clamp(0, 1) - eye[:, area[0], area[1]]) * strength
            out.append(eye)
        return torch.cat(out, -1)
