"""Command line for 3D Anything."""

import argparse
import dataclasses
import sys

from . import depth, gpu, layout, media
from .job import Job, Settings, upscale


def between(low, high):
    def parse(text):
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"choose a number from {low} to {high}")
        return value

    return parse


def parser():
    p = argparse.ArgumentParser(description="Turn a flat video into 3D for a headset or 3D screen.")
    p.add_argument("video", nargs="+", help="video files")
    p.add_argument("-l", "--layout", choices=list(layout.LAYOUTS), default="full-sbs",
                   help="full-sbs for headsets (default), vr180 to stand in front of the scene instead of a screen, "
                   "half-sbs or half-tab for 3D TVs, anaglyph for red-cyan glasses")  # fmt: skip
    p.add_argument("-s", "--strength", type=between(0, 6),
                   help="parallax between far and near, in percent of the width: 1.5 gentle, 2.5 default, 4 strong. "
                   "With --real, the most that any shot gets (default 4)")  # fmt: skip
    p.add_argument("--real", action="store_true",
                   help="measure each shot in meters and give it the depth your eyes would see from the camera")  # fmt: skip
    p.add_argument("--angle", type=between(30, 110), default=70.0,
                   help="vr180 only: how wide the picture is at most, in degrees; default 70")  # fmt: skip
    p.add_argument("--screen", type=between(0, 1), default=0.6,
                   help="what sits at screen depth: 1 keeps everything behind the screen, 0 brings it all out; "
                   "default 0.6")  # fmt: skip
    p.add_argument("--upscale", action="store_true", help="run upscale-anything on the video first")
    p.add_argument("-o", "--output", help="output file, for a single video (.mp4 or .mkv)")
    p.add_argument("--start", type=between(0, 1e6), default=0.0, help="start at this second")
    p.add_argument(
        "--duration", type=between(0, 1e6), default=0.0, help="stop after this many seconds: try a few first"
    )
    p.add_argument("--depth", choices=["auto", *depth.MODELS], default="auto",
                   help="depth model (default: the largest the GPU holds)")  # fmt: skip
    p.add_argument("--fast", action="store_true", help="stretch the background into holes instead of painting it in")
    p.add_argument("--quality", type=int, default=20, help="encoder quality, lower is better and larger; default 20")
    p.add_argument(
        "--keep-depth", action="store_true", help="keep the depth, to try another strength or layout quickly"
    )
    return p


def main():
    args = parser().parse_args()
    if args.output and len(args.video) > 1:
        sys.exit("--output takes a single video")
    names = ("layout", "strength", "real", "angle", "screen", "depth", "quality", "start", "duration")
    settings = Settings(**{name: getattr(args, name) for name in names}, fill=not args.fast)
    failed = 0
    for video in args.video:
        try:
            if args.upscale:
                # The upscaled file is already the clip.
                done = upscale(video, settings)
                Job(done, dataclasses.replace(settings, start=0.0, duration=0.0), args.output).run(args.keep_depth)
            else:
                Job(video, settings, args.output).run(args.keep_depth)
        except (media.MediaError, gpu.Unsupported) as error:
            print(f"Error: {error}", file=sys.stderr, flush=True)
            failed += 1
    sys.exit(1 if failed else 0)
