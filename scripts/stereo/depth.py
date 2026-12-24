"""Estimate how near everything is, steadily through each shot.

Video Depth Anything looks at 32 frames at a time, so a still wall stays still. Its
answer is relative disparity: larger is nearer, with no unit. Raw values are stored, and
each shot is scaled by its own range afterwards, which never breathes the way a running
range does.
"""

from dataclasses import asdict, dataclass

import numpy as np

from . import paths

CODE = 65535 / 14  # raw disparity is stored as log2(1 + disparity), up to 16383
LINES = 518  # the resolution the models were trained at
NEAR, FAR = 99.5, 1.0  # percentiles of a shot that become 1 and 0
DEEP = 0.7  # a shot this deep gets the full effect; flatter ones get less

MODELS = {"large": "VDA_L", "base": "VDA_B", "small": "VDA_S"}
NEEDS_GIB = {"large": 10.5, "base": 6.0, "small": 0.0}
FILES = {  # pinned to the versions this was tested with
    "large": "depth-anything/Video-Depth-Anything-Large/resolve/7aafbcb5c6af0bac741aad2b6471894fb4761afa/video_depth_anything_vitl.pth",
    "base": "depth-anything/Video-Depth-Anything-Base/resolve/7231d0c6e260f54f103eba5005d01f6efa4f43db/video_depth_anything_vitb.pth",
    "small": "depth-anything/Video-Depth-Anything-Small/resolve/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth",
}


def pick(total_gib):
    """The best model this much GPU memory holds."""
    return next(name for name, need in NEEDS_GIB.items() if total_gib >= need)


def smaller(name):
    names = list(MODELS)
    index = names.index(name) + 1
    return names[index] if index < len(names) else None


def fetch(url):
    """Download weights to where iw3 looks for them."""
    import torch

    target = paths.MODELS / "iw3" / "pretrained_models" / "hub" / "checkpoints" / url.rsplit("/", 1)[1]
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Downloading {target.name}...", flush=True)
        torch.hub.download_url_to_file(url, str(target), progress=False)


def download(name):
    fetch(f"https://huggingface.co/{FILES[name]}")


@dataclass(frozen=True)
class Scale:
    """How one shot's raw disparity maps to 0 (far) and 1 (near)."""

    low: float
    high: float

    @property
    def depth(self):
        """How much of the near end's disparity the far end lacks: 0 for a flat card."""
        return 1 - self.low / self.high if self.high > 0 else 0.0

    @property
    def effect(self):
        return min(1.0, max(0.0, self.depth / DEEP))

    def share(self, disparity):
        """Place raw disparity (a tensor or an array) between 0, far, and 1, near."""
        return ((disparity - self.low) / max(self.high - self.low, 1e-6)).clip(0, 1)

    def to_json(self):
        return asdict(self)


def encode(disparity):
    return np.round(np.log2(1 + np.clip(disparity, 0, 16382)) * CODE).astype(np.uint16)


def decode(codes):
    """Raw disparity from a tensor of stored codes."""
    return (codes.float() / CODE).exp2() - 1


def decode_array(codes):
    return np.exp2(codes.astype(np.float32) / CODE) - 1


class Histogram:
    """Percentiles of a shot of any length, without holding it."""

    def __init__(self):
        self.counts = np.zeros(65536, np.int64)

    def add(self, codes):
        self.counts += np.bincount(codes[::2, ::2].ravel(), minlength=65536)

    def scale(self):
        ladder = np.cumsum(self.counts)
        low, high = (np.searchsorted(ladder, ladder[-1] * p / 100) for p in (FAR, NEAR))
        return Scale(*(float(2 ** (code / CODE) - 1) for code in (low, high)))


class Estimator:
    def __init__(self, name):
        paths.use_iw3()
        from iw3.depth_model_factory import create_depth_model

        download(name)
        self.model = create_depth_model(MODELS[name])
        self.model.load(gpu=0, resolution=LINES)

    def run(self, frames):
        """Yield one stored-code array per frame of a single shot, a little behind the input."""
        import torch

        self.model.reset()
        with torch.inference_mode():
            for frame in frames:
                picture = torch.from_numpy(frame.copy()).cuda().permute(2, 0, 1)[None].float() / 255
                yield from self._codes(self.model.infer(picture, streaming=True))
            yield from self._codes(self.model.flush())

    @staticmethod
    def _codes(batch):
        for disparity in [] if batch is None else batch[:, 0].float().cpu().numpy():
            yield encode(disparity)
