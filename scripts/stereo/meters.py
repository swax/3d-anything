"""Tie each shot's depth to real distances.

Video Depth Anything is steady but has no unit. Depth Pro measures in meters but shakes, so it
looks at a few frames of each shot and one straight line turns the steady depth into its scale.

Everything here is in `nearness`: the lens's focal length in picture widths, divided by the
distance in meters. Two eyes standing at the camera see a point shifted by nearness times the
distance between them, in picture widths. Depth Pro gives this number directly, before it guesses
the lens, so a wrong guess about the lens does no harm.
"""

from dataclasses import asdict, dataclass

import numpy as np

from . import depth, paths

WEIGHTS = "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt"
EYES = 0.063  # meters between an adult's eyes
LOOKS = 5  # frames measured in each shot
SIDE = 1536  # the model's own picture size, whatever the shape of the video
GRID = 96  # points across that are compared
ROUNDS = 10


@dataclass(frozen=True)
class Real:
    """The line from a shot's raw disparity to nearness."""

    slope: float
    offset: float
    lens: float  # focal length in picture widths, only used to describe the shot
    miss: float  # typical error of the line, as a share of the nearness

    def to_json(self):
        return asdict(self)

    def nearness(self, disparity):
        return max(0.0, self.slope * disparity + self.offset)

    def parallax(self, disparity):
        """How far apart two eyes at the camera would see this, in percent of the picture's width."""
        return 100 * EYES * self.nearness(disparity)


def looks(frames):
    """The frames of a shot to measure: spread evenly, away from its ends."""
    return sorted({int(frames * (i + 0.5) / LOOKS) for i in range(LOOKS)})


def save(path, picture):
    """Keep a frame for measuring later, as small as the model wants it."""
    import cv2

    small = cv2.resize(picture, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    path.write_bytes(data)


def load(path):
    import cv2

    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


def grid(picture):
    """Average a picture down to the points that are compared."""
    import cv2

    return cv2.resize(picture.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA)


def fit(disparity, nearness):
    """The line through matching points that most of them agree on, as (slope, offset, miss)."""
    x, y = (np.concatenate([np.ravel(v) for v in values]).astype(np.float64) for values in (disparity, nearness))
    weight = 1 / np.maximum(y, 1e-3)  # judge errors as shares, so the background counts too
    base = weight.copy()
    slope, offset = 0.0, float(np.median(y))
    for _ in range(ROUNDS):
        total = weight.sum()
        mx, my = (weight * x).sum() / total, (weight * y).sum() / total
        spread = (weight * (x - mx) ** 2).sum()
        slope = max(0.0, float((weight * (x - mx) * (y - my)).sum() / spread)) if spread > 1e-9 else 0.0
        offset = float(my - slope * mx)
        errors = np.abs(slope * x + offset - y) * base
        typical = float(np.median(errors))
        weight = base / np.maximum(errors, max(typical, 1e-4))
    return slope, offset, typical


class Meter:
    """Apple's Depth Pro, through iw3."""

    def __init__(self):
        paths.use_iw3()
        from iw3.depth_model_factory import create_depth_model

        depth.fetch(WEIGHTS)
        self.model = create_depth_model("DepthPro")
        self.model.load(gpu=0)

    def measure(self, picture):
        """(nearness, lens) of an RGB uint8 picture that was squeezed to SIDE by SIDE."""
        import torch

        with torch.inference_mode():
            pixels = torch.from_numpy(picture.copy()).cuda().permute(2, 0, 1)[None].half() / 127.5 - 1
            nearness, view = self.model.get_model()(pixels)
        lens = 0.5 / np.tan(np.radians(float(view.squeeze()) / 2))
        return nearness.squeeze().float().cpu().numpy(), float(lens)


def combine(measured, disparity):
    """One Real for a shot, from its measured looks and the steady depth of the same frames."""
    line = fit([grid(d) for d in disparity], [grid(near) for near, _ in measured])
    slope, offset, miss = line
    return Real(slope, offset, float(np.median([lens for _, lens in measured])), miss)
