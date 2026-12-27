"""Keep a strip at the edge of the picture from standing out.

Old cameras and tape leave one: a few dark, smeared or tinted columns that belong to nothing in the
scene. A depth model takes it for the nearest thing there is. That does damage twice. The strip floats in
front of the picture, and it uses up depth, so the scene has to make do with what is left of the range.

The depth shows a strip far better than the picture does: along most of one side it falls off sharply, and
always at the same place. Something in the scene that reaches the edge covers only part of the side. The strip
gets the depth of what is right beside it, and the shot is scaled without it.
"""

import numpy as np

STEP = 8  # look at every this many frames
ZONE = 0.05  # share of the picture's width or height that a strip can take up
FALL = 3  # columns or rows over which its depth may fall off
LENGTH = 0.75  # share of the side along which it has to
VISIBLE = 0.05  # share of the full effect by which it has to stand out
OFTEN = 0.1  # share of the looks that have to agree on where it ends
NONE = (0, 0, 0, 0)  # columns or rows at the left, top, right and bottom


def falls(depth):
    """How far depth falls off from each of the outermost columns to FALL columns further in, along most of the side.

    One array for each side, outermost first: left, top, right, bottom. At the top and bottom, rows and columns swap.
    """
    found = []
    for side in (depth, depth.T, depth[:, ::-1], depth[::-1].T):
        reach = max(1, round(side.shape[1] * ZONE))
        found.append(np.quantile(side[:, :reach] - side[:, FALL : FALL + reach], 1 - LENGTH, axis=0))
    return found


def settle(looks, scale):
    """How many columns or rows the strips of a shot take up, from what `falls` found on some of its frames."""
    strips = []
    for side in zip(*looks):
        high = np.array(side) * scale.effect / max(scale.high - scale.low, 1e-6) > VISIBLE
        reach = high.shape[1]
        ends = np.where(high.any(axis=1), reach - high[:, ::-1].argmax(axis=1), 0)
        agree = [np.mean((ends > 0) & (abs(ends - width) <= 1)) for width in range(1, reach + 1)]
        strips.append(max((width for width, share in enumerate(agree, 1) if share >= OFTEN), default=0))
    return tuple(strips)


def inside(picture, strips):
    """The part of a picture between its strips."""
    left, top, right, bottom = strips
    height, width = picture.shape
    return picture[top : height - bottom, left : width - right]


def flatten(near, strips):
    """Give the strips the depth of what is right beside them. `near` is a tensor or an array."""
    left, top, right, bottom = strips
    height, width = near.shape
    if left:
        near[:, :left] = near[:, left : left + 1]
    if right:
        near[:, width - right :] = near[:, width - right - 1 : width - right]
    if top:
        near[:top] = near[top : top + 1]
    if bottom:
        near[height - bottom :] = near[height - bottom - 1 : height - bottom]
    return near
