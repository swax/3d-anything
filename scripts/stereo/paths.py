"""Where the app keeps its models, jobs and results, and how it finds iw3."""

import os
import sys
from pathlib import Path

from . import gpu

ROOT = Path(__file__).resolve().parents[2]
NUNIF = ROOT / "vendor" / "nunif"
MODELS = Path(os.environ.get("THREED_MODELS", ROOT / "models"))
WORK = Path(os.environ.get("THREED_WORK", ROOT / "work"))
OUTPUT = Path(os.environ.get("THREED_OUTPUT", ROOT / "output"))
UPSCALER = Path(os.environ.get("UPSCALE_ANYTHING", ROOT.parent / "upscale-anything"))


def use_iw3():
    """Make iw3 importable, with its downloads in this app's model folder."""
    if not (NUNIF / "iw3").is_dir():
        raise gpu.Unsupported("vendor/nunif is empty (run scripts/setup.py)")
    os.environ["NUNIF_HOME"] = str(MODELS)
    if str(NUNIF) not in sys.path:
        sys.path.insert(0, str(NUNIF))
