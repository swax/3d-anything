"""Find lettering that sits on top of the picture, and give each line one distance.

A depth model sees a caption as part of whatever is behind it, so half a word lands on a
person and half on the wall, and the letters tear apart when the two views are made.
Text is looked for a few times a second. Lines that stay put and got broken depth are moved,
box and all, to just in front of what they cover. Lettering on a sign or a box in the scene lies
on one surface, tilted or not, and is left alone.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

STEP = 8  # look for text every this many frames
EASE = 4  # frames to move a box in or out of place
SAME = 0.85  # overlap (intersection over union) that makes two boxes the same line
UNEVEN = 0.12  # a line whose depth strays from one flat surface by more than this gets fixed
TALL = 0.25  # a taller box is not a line of text. With no text at all, the detector returns the whole frame.
LOOKS = 3  # a line has to be there this many looks in a row
SIDE = 960  # longest side of the picture the detector sees


@dataclass
class Line:
    first: int  # the first and last frame of the shot it was seen on
    last: int
    box: tuple  # left, top, right, bottom as shares of the shot's picture
    level: float = 0.0  # its distance once settled, 0 far to 1 near

    def to_json(self):
        return asdict(self)

    def weight(self, frame):
        """How far into place the box is: 1 wherever the text may be showing, easing off around that."""
        outside = max(self.first - STEP - frame, frame - self.last - STEP, 0)
        return max(0.0, 1 - outside / EASE)


def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def follow(seen):
    """Join (frame, boxes) sightings into lines that stay put."""
    lines, live = [], []
    for frame, boxes in seen:
        still = []
        for box in (b for b in boxes if b[3] - b[1] <= TALL):
            line = next((x for x in live if overlap(x.box, box) >= SAME), None)
            if line:
                live.remove(line)
                line.last = frame
            else:
                line = Line(frame, frame, tuple(box))
                lines.append(line)
            still.append(line)
        live = still
    return [line for line in lines if line.last - line.first >= (LOOKS - 1) * STEP]


def _window(box, shape):
    height, width = shape
    left, top = int(box[0] * width), int(box[1] * height)
    return slice(top, max(top + 1, round(box[3] * height))), slice(left, max(left + 1, round(box[2] * width)))


def unevenness(depth):
    """How far an area strays from the flat, possibly tilted, surface that fits it best."""
    rows, columns = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]].reshape(2, -1)
    surface = np.stack([rows, columns, np.ones_like(rows)], 1).astype(np.float64)
    fit = np.linalg.lstsq(surface, depth.ravel(), rcond=None)[0]
    low, high = np.percentile(depth.ravel() - surface @ fit, (5, 95))
    return high - low


def settle(lines, near):
    """Keep the lines with uneven depth and choose each one's level.

    `near` yields (frame, depth from 0 to 1) for some or all of the shot's frames.
    """
    found = [[] for _ in lines]
    for frame, picture in near:
        for line, values in zip(lines, found, strict=True):
            if line.first <= frame <= line.last:
                area = picture[_window(line.box, picture.shape)]
                values.append((unevenness(area), np.percentile(area, 95)))
    kept = []
    for line, values in zip(lines, found, strict=True):
        uneven, near_end = np.median(values, axis=0) if values else (0, 0)
        if uneven > UNEVEN:
            line.level = float(near_end)
            kept.append(line)
    # Lines of one caption belong together, so they share the nearest level among them.
    changed = True
    while changed:
        changed = False
        for a in kept:
            for b in kept:
                if a.level < b.level and _together(a, b):
                    a.level, changed = b.level, True
    return kept


def _together(a, b):
    tall = max(a.box[3] - a.box[1], b.box[3] - b.box[1])
    apart = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
    beside = min(a.box[2], b.box[2]) > max(a.box[0], b.box[0])
    return a.first <= b.last and b.first <= a.last and beside and apart < tall


def flatten(near, frame, lines):
    """Move the lines showing on a frame of the shot to their levels. `near` is a tensor."""
    for line in lines:
        if weight := line.weight(frame):
            rows, columns = _window(line.box, near.shape)
            near[rows, columns] += (line.level - near[rows, columns]) * weight
    return near


class Finder:
    """Look for text on the CPU while the GPU works on depth."""

    def __init__(self):
        from rapidocr import RapidOCR

        self.model = RapidOCR(params={"Global.log_level": "error", "Det.limit_side_len": SIDE, "Det.limit_type": "max"})
        self.pool = ThreadPoolExecutor(1)

    def watch(self, frames, seen):
        """Pass frames through, adding (frame, future boxes) to `seen` for every one looked at."""
        for number, frame in enumerate(frames):
            if number % STEP == 0:
                seen.append((number, self.pool.submit(self._find, frame.copy())))
            yield frame

    def _find(self, frame):
        height, width = frame.shape[:2]
        found = self.model(frame[:, :, ::-1], use_det=True, use_cls=False, use_rec=False).boxes
        boxes = []
        for corners in [] if found is None else found:
            (left, top), (right, bottom) = corners.min(0), corners.max(0)
            boxes.append((left / width, top / height, right / width, bottom / height))
        return [tuple(float(min(max(v, 0), 1)) for v in box) for box in boxes]

    def close(self):
        self.pool.shutdown(cancel_futures=True)
