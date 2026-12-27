"""Set up this checkout: the pinned iw3 code, a virtual environment and a health check.

Run it with any Python 3.11 to 3.13: python scripts/setup.py
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CHECK = """
import sys
sys.path.insert(0, "scripts")
import torch
from stereo import depth, gpu, motion, views
total = gpu.setup()
print(f"GPU: {torch.cuda.get_device_name(0)}, {total:.0f} GB, CUDA {torch.version.cuda}")
print("Depth model for this GPU:", depth.pick(total))
maker, done = views.Views(), []
pairs = ((torch.rand(3, 360, 640, device="cuda"), torch.rand(90, 160, device="cuda")) for _ in range(3))
maker.run(pairs, strength=2.5, screen=0.6, sink=lambda left, right: done.append(left.shape))
assert done == [(3, 360, 640)] * 3
print("View synthesis: works")
try:
    motion.check()
    print("Making pictures that a copy lost: works")
except gpu.Unsupported as error:
    print(error)
"""

DOWNLOAD = """
import sys
sys.path.insert(0, "scripts")
from stereo import depth, gpu, people
depth.download(depth.pick(gpu.setup()))
people.download()
"""


def run(*command, **options):
    print("+", " ".join("..." if "\n" in str(c) else str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], check=True, cwd=ROOT, **options)


def check_tools():
    for tool in ("git", "ffmpeg", "ffprobe", "nvidia-smi"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is missing. Install it, open a new terminal and run this again.")
    encoders = subprocess.run(["ffmpeg", "-v", "error", "-encoders"], capture_output=True, text=True).stdout
    if "hevc_nvenc" not in encoders and "libx265" not in encoders:
        sys.exit("This ffmpeg can't encode HEVC (no hevc_nvenc or libx265). Install a full build.")


def install():
    if (ROOT / ".git").exists():  # a copy sent to a rented machine has the submodule's files instead
        run("git", "submodule", "update", "--init", "--depth", "1")
    if not PYTHON.is_file():
        if not (3, 11) <= sys.version_info[:2] <= (3, 13):
            sys.exit(f"Use Python 3.11 to 3.13; this is {sys.version.split()[0]}")
        run(sys.executable, "-m", "venv", ROOT / ".venv")
    if uv := shutil.which("uv"):
        # uv stops at the first index that has a package unless told to compare them.
        run(uv, "pip", "install", "--python", PYTHON, "--index-strategy", "unsafe-best-match", "-r", "requirements.txt")
    else:
        run(PYTHON, "-m", "pip", "install", "-r", "requirements.txt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="only check what is installed")
    p.add_argument("--models", action="store_true", help="also download the depth model now (up to 1.5 GB)")
    args = p.parse_args()
    check_tools()
    if not args.check:
        install()
    run(PYTHON, "-c", CHECK)
    if args.models:
        run(PYTHON, "-c", DOWNLOAD)
    print("Ready. Try: python scripts/3d_anything.py VIDEO --start 60 --duration 10  (with .venv's Python)")


if __name__ == "__main__":
    main()
