"""Convert finished pictures to the encoder's own pixel format on the GPU.

ffmpeg does this on one CPU thread, which is slower than everything else in the chain
once a picture is 5760 pixels wide.
"""


def to_p010(rgb):
    """BT.709 limited-range P010 as a uint16 array, from a (3, height, width) tensor in 0 to 1."""
    import torch
    import torch.nn.functional as F

    red, green, blue = rgb.float().clamp(0, 1)
    luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    chroma = torch.stack([(blue - luma) / 1.8556, (red - luma) / 1.5748])[:, None]
    # Chroma samples sit on every second column, halfway between two rows.
    chroma = F.pad(chroma, (1, 1, 0, 0), mode="replicate")
    kernel = torch.tensor([[1.0, 2.0, 1.0], [1.0, 2.0, 1.0]], device=rgb.device)[None, None] / 8
    chroma = F.conv2d(chroma, kernel, stride=2)[:, 0]
    luma = (64 + 876 * luma).round().clamp(0, 1023)
    chroma = (512 + 896 * chroma).round().clamp(0, 1023)
    rows = torch.cat([luma, torch.stack([chroma[0], chroma[1]], dim=-1).flatten(1)])
    # Half the size, so it leaves the GPU in half the time.
    return (rows.to(torch.int32) << 6).to(torch.uint16).cpu().numpy()
