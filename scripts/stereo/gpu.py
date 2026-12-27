"""Keep PyTorch inside the card's own memory.

Windows lets a full GPU spill into system RAM. Nothing fails: the job just runs ten or
more times slower. A hard cap turns that into an out-of-memory error, which the caller
can answer with a smaller working size.
"""

import os

HEADROOM_GIB = 1.1  # for the desktop, the encoder and the NVIDIA upscaler

# PyTorch's idle threads would spin for 0.2 seconds after every bit of work, which keeps up to ten cores
# hot for nothing. They read this when it loads.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


class Unsupported(RuntimeError):
    """This computer or checkout can't do what was asked. The message says what to change."""


def setup():
    """Apply the cap and return the card's memory in GiB. Call it before anything uses the GPU."""
    # Must be set before the first allocation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise Unsupported("An NVIDIA GPU with a CUDA build of PyTorch is required (run scripts/setup.py)")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(max(0.5, (total - HEADROOM_GIB) / total))
    return total
