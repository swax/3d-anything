"""Give people shape, instead of showing them as cardboard cut-outs.

Most of a shot's depth is empty: the air between someone and the wall, or a table close to the camera.
Spread evenly, the parallax goes there, and a head gets about half the depth it should have. Faces
show where people are. Every shot then gets one curve for its depth, steep where people are and gentle
elsewhere, and a screen position that keeps them near the screen, so eyes needn't jump at every cut.
It is as steep as heads need to look round, and no steeper. Far stays behind near, and the parallax
between the farthest and nearest point doesn't change.

A real head, seen by eyes 63 mm apart on a screen 60 degrees wide, has a parallax between its middle
and its sides of 1% of the width it fills. So it is round when bulge / width * strength is 1, with its
bulge in depth from 0 to 1, its width in picture widths and the strength in percent.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import paths
from .captions import STEP

BINS = 128  # steps of depth, from 0 (far) to 1 (near)
SOFT = 4  # bins that the curve bends over
REST = 0.25  # how steep depth without people is, compared with depth full of them
STEEPEST = 2.5  # the most that people's depth grows
REACH = 0.12  # a body is within this much of its face's depth
SCREEN = 0.6  # depth at the screen when nobody is in view
LOWEST = 0.42  # and the farthest the screen moves back to meet people
SIDE = 960  # longest side of the picture the finder sees
SURE = 0.7

FINDER = paths.MODELS / "faces" / "face_detection_yunet_2023mar.onnx"
SOURCE = "opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/" + FINDER.name


def download():
    if not FINDER.is_file():
        import torch

        FINDER.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Downloading {FINDER.name}...", flush=True)
        torch.hub.download_url_to_file(f"https://huggingface.co/{SOURCE}", str(FINDER), progress=False)


class Finder:
    """Look for faces on the CPU while the GPU works on depth."""

    def __init__(self):
        import cv2

        download()
        self.model = cv2.FaceDetectorYN.create(str(FINDER), "", (320, 320), SURE)
        self.pool = ThreadPoolExecutor(1)

    def watch(self, frames, seen):
        """Pass frames through, adding (frame, future faces) to `seen` for every one looked at."""
        for number, frame in enumerate(frames):
            if number % STEP == 0:
                seen.append((number, self.pool.submit(self._find, frame.copy())))
            yield frame

    def _find(self, frame):
        """Left, top, width and height of every face, as shares of the picture."""
        import cv2

        height, width = frame.shape[:2]
        zoom = SIDE / max(height, width)
        size = round(width * zoom), round(height * zoom)
        self.model.setInputSize(size)
        shrunk = cv2.resize(frame[:, :, ::-1], size, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC)
        faces = self.model.detect(shrunk)[1]
        return [] if faces is None else [tuple(float(v) for v in f[:4] / (*size, *size)) for f in faces]

    def close(self):
        self.pool.shutdown(cancel_futures=True)


def count(near, faces):
    """How much of each depth people take up on one frame, larger faces counting more.

    `near` is the frame's depth from 0 to 1. A body is what surrounds a face at about the same distance.
    """
    total = np.zeros(BINS)
    rows, columns = near.shape

    def cut(left, top, right, bottom):
        x0, x1 = (int(min(max(v, 0), 1) * columns) for v in (left, right))
        y0, y1 = (int(min(max(v, 0), 1) * rows) for v in (top, bottom))
        return near[y0 : y1 + 1, x0 : x1 + 1]

    for x, y, w, h in faces:
        face = cut(x + 0.2 * w, y + 0.2 * h, x + 0.8 * w, y + 0.9 * h)
        if face.size:
            body = cut(x - w, y - 0.5 * h, x + 2 * w, y + 5 * h)
            body = body[np.abs(body - np.median(face)) < REACH]
            total += np.histogram(body, BINS, (0, 1))[0] / max(body.size, 1) * h
    return total


def bulge(near, face):
    """How much nearer the middle of a face is than its sides, for its width."""
    x, y, w, h = face
    rows, columns = near.shape
    x0, y0 = max(0, int(x * columns)), max(0, int(y * rows))
    part = near[y0 : int((y + h) * rows) + 1, x0 : int((x + w) * columns) + 1]
    down, across = np.mgrid[0 : part.shape[0], 0 : part.shape[1]]
    across, down = (2 * ((across + x0 + 0.5) / columns - x) / w - 1, 2 * ((down + y0 + 0.5) / rows - y) / h - 1)
    inside = across**2 + down**2 < 1
    if not inside.any():
        return 0.0
    inside &= np.abs(part - np.median(part[inside])) < REACH  # not a hand in front of it
    # The best fit of a dome on a slope, because heads turn and tilt.
    dome = np.stack([1 - across**2 - down**2, np.ones(part.shape), across, down], axis=-1)
    return float(np.linalg.lstsq(dome[inside], part[inside], rcond=None)[0][0] / w)


def middle(values, weights):
    """The weighted median, or 0 without values."""
    order = np.argsort(values)
    share = np.cumsum(np.asarray(weights, float)[order])
    return float(np.asarray(values)[order][np.searchsorted(share, share[-1] / 2)]) if len(order) else 0.0


def growth(bulge, strength):
    """How many times deeper people have to get to look round, at a strength in percent of the width."""
    return float(np.clip(1 / max(bulge * strength, 1e-6), 1, STEEPEST))


class Curve:
    """How one shot's depth is spread, and what sits at the screen."""

    def __init__(self, people, amount=1.0, most=STEEPEST):
        """`people` is the sum of `count` over the shot, and `most` how many times deeper they may get.

        `amount` 0 leaves depth as it was measured.
        """
        people = np.asarray(people, np.float64)
        steep, self.screen = np.ones(BINS), SCREEN
        if amount and people.sum() > 0:
            shape = np.exp(-((np.arange(-3 * SOFT, 3 * SOFT + 1) / SOFT) ** 2) / 2)
            density = np.convolve(np.pad(people / people.mean(), 3 * SOFT, "symmetric"), shape / shape.sum(), "valid")
            # Wherever people are denser than an even spread, depth gets its full share.
            steep = REST + (1 - REST) * np.minimum(density, 1)
            steep /= steep.mean()
            steep = 1 + (steep - 1) * amount * min(1, (most - 1) / max(steep.max() - 1, 1e-6))
        self.knots = np.r_[0, np.cumsum(steep) / BINS]
        if amount and people.sum() > 0:
            middle = np.interp(0.5, np.r_[0, np.cumsum(people)] / people.sum(), self.knots)
            self.screen += (float(np.clip(middle, LOWEST, SCREEN)) - SCREEN) * amount

    def bend(self, near):
        """Place depth from 0 to 1 (a tensor) on the curve."""
        import torch

        knots = torch.as_tensor(self.knots, dtype=near.dtype, device=near.device)
        spot = near.clamp(0, 1) * BINS
        low = spot.long().clamp(max=BINS - 1)
        return knots[low] + (knots[low + 1] - knots[low]) * (spot - low)
