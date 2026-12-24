"""Arrange two views in one frame, the way 3D players expect them."""

from dataclasses import dataclass

from . import stage


@dataclass(frozen=True)
class Layout:
    suffix: str  # players read the arrangement from the end of the file name
    across: float  # frame width and height, in views
    down: float
    stereo: str | None  # the container's own label, only right for full-size views


LAYOUTS = {
    "full-sbs": Layout("_LRF_Full_SBS", 2, 1, "left_right"),
    "half-sbs": Layout("_LR", 1, 1, None),
    "full-tab": Layout("_TBF_fulltb", 1, 2, "top_bottom"),
    "half-tab": Layout("_TB", 1, 1, None),
    "anaglyph": Layout("_redcyan", 1, 1, None),
    "vr180": Layout("_180x180_LR", 0, 0, "left_right"),  # a fixed size, drawn by stage.py
}
LARGEST = 8192  # NVENC's limit for HEVC, either way

# Dubois' least-squares matrices for red-cyan glasses: rows are output R, G, B.
RED = ((0.4155, 0.4710, 0.1670), (-0.0458, -0.0484, -0.0258), (-0.0547, -0.0615, 0.0128))
CYAN = ((-0.0109, -0.0365, -0.0060), (0.3756, 0.7333, 0.0111), (-0.0651, -0.1287, 1.2971))


def frame_size(name, view):
    if name == "vr180":
        return 2 * stage.SIDE, stage.SIDE
    layout = LAYOUTS[name]
    return int(view[0] * layout.across), int(view[1] * layout.down)


def pack(name, left, right):
    """One (3, height, width) frame from two views of that shape."""
    import torch
    import torch.nn.functional as F

    height, width = left.shape[-2:]
    if name == "anaglyph":
        matrix = [torch.tensor(m, device=left.device) for m in (RED, CYAN)]
        views = [v.float().clamp(0, 1) ** 2.2 for v in (left, right)]
        mixed = sum(torch.einsum("ij,jhw->ihw", m, v) for m, v in zip(matrix, views))
        return mixed.clamp(0, 1) ** (1 / 2.2)
    if name.startswith("half"):
        size = (height, width // 2) if name == "half-sbs" else (height // 2, width)
        left, right = (
            F.interpolate(v[None].float(), size=size, mode="bicubic", antialias=True, align_corners=False)[0]
            for v in (left, right)
        )
    return torch.cat([left, right], dim=-1 if name.endswith("sbs") else -2)
