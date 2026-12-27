# 3D Anything

Part of the Anything family: [Dub Anything](https://github.com/swax/dub-anything) · [Upscale Anything](https://github.com/swax/upscale-anything) · [3D Anything](https://github.com/swax/3d-anything)

Turn any flat video into 3D for a VR headset or a 3D screen. A video depth model works out how
near everything is, and each eye gets its own view, with the background behind people
painted in where a second eye would see it.

A headset stretches each eye's picture across most of your sight, so start from about 3K.
[Upscale Anything](https://github.com/swax/upscale-anything) gets old or low-quality video there, and
`--upscale` runs it for you.

> **For non-commercial use as it comes.** The code is MIT-licensed, but the default depth model may only be used
> non-commercially. `--depth small` uses one without that limit. `--real` and `vr180` use a third, with its own
> license: see [Built on](#built-on).

## Getting started

You need Windows or Linux with an **NVIDIA RTX GPU**, about 10 GB of disk space,
[Python 3.11 to 3.13](https://www.python.org), git and a full build of [FFmpeg](https://ffmpeg.org)
(tested with 9.1; 6.1, which Ubuntu 24.04 installs, adds a frame and fails).
Smaller depth models are there for cards with 8 GB, but it has only been run on cards with 16 and 24 GB.
On Ubuntu, also run `sudo apt install python3-venv`.

Or give a coding agent this repository and your video's path: it reads [AGENTS.md](AGENTS.md) and does the rest.

```
python scripts/setup.py
```

Try ten seconds first. The tools run with the Python in `.venv`. On Windows:

```
.venv\Scripts\python scripts\3d_anything.py "D:\videos\my-video.mp4" --start 60 --duration 10
```

On Linux:

```
.venv/bin/python scripts/3d_anything.py ~/videos/my-video.mp4 --start 60 --duration 10
```

To upscale first, clone and set up `upscale-anything` in the folder next to this one, then add
`--upscale`. If a run stops, the same command picks up where it left off.

## Watching it

The result is `output/my-video_LRF_Full_SBS.mp4`: both views side by side, 5760x1620 for a 16:9
video. Copy it to the headset, or stream it from a shared folder. Players read the layout from the
ending of the file name, so keep it when you rename.

- **Headset:** SKYBOX, DeoVR and Pigasus play it. If the picture shows up twice, choose "3D, side by
  side, full" in the player.
- **Headset, without the screen:** use `-l vr180`, described below. Choose "180" and "side by side" in the player.
- **3D TV or projector:** use `-l half-sbs` or `-l half-tab`.
- **Any screen, with red-cyan glasses:** use `-l anaglyph`.

## Real distances, and a stage instead of a screen

By default, every shot gets about the same depth, whatever it shows. Two options measure instead: a second
model estimates how many meters away things are and through what lens they were filmed.

- `--real` gives each shot the depth your own eyes would see from the camera, up to 4% of the
  width (`-s` changes that limit). Close-ups get deeper and flat scenes flatter.
- `-l vr180` also takes away the screen. The picture has soft edges and stands in the dark, up to 70 degrees
  wide (`--angle`), and people are about life-size at a believable distance. In close-ups the picture gets
  smaller, so nobody ends up at your nose. Files are 8192x4096, which needs a recent headset or a PC.

You still look from where the camera stood: turning your head shows darkness, and moving it doesn't
show what is behind someone. An ordinary video doesn't contain that.

## Options

| Option | What it does |
|---|---|
| `-s 1.5` to `-s 4` | Depth: how far apart near and far are, in percent of the width. The default is 2.5. |
| `--real` | Measure each shot and use its true depth, with `-s` as the limit (default 4). |
| `--people 0` | Spread depth evenly over the scene. By default, people get more of it, so that they look round and not like cut-outs. |
| `--screen 1` | Keep everything behind the screen, like a window. `0` brings everything out. By default, people are close to the screen. |
| `--motion smooth` | Double the frame rate as well, the way live TV looked. `keep` leaves the source's pictures alone. |
| `-l LAYOUT` | `full-sbs`, `vr180`, `half-sbs`, `full-tab`, `half-tab` or `anaglyph`. |
| `--angle 50` | How wide the picture is at most in `vr180`, in degrees. |
| `--upscale` | Restore and upscale to 3K first, without the black bars. |
| `--close-ups` | The same with Upscale Anything's `--close-ups`, for old recordings. |
| `--fast` | Stretch the background into gaps instead of painting it. Takes a little over half the time. |
| `--keep-depth` | Keep the depth on disk, so trying another strength or layout takes half the time. |
| `--depth small` | A smaller depth model, free for commercial use. |
| `-o FILE`, `--start`, `--duration`, `--quality` | Output file, part of the video in seconds, encoder quality. |

If it is tiring to watch, lower `-s` first.

## How it works

1. **Find the shots and the black bars.** Bars stay flat and out of the way.
2. **Estimate depth** with [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
   which sees 32 frames at a time, so still things stay still. Each shot is scaled once, so depth never
   pulses. Flat pictures such as title cards get little depth.
   Captions are found and moved to one distance, so their letters don't tear. Some old recordings have a narrow dark
   or tinted strip along the edge, which the model takes for the nearest thing there is. It gets the depth of what is
   beside it.
3. **Give people shape.** Most of the depth in a scene is empty air, and people would look like cardboard cut-outs.
   Faces show how far away they are, and the depth there is stretched at the expense of the air, until heads are as
   round as real ones.
4. **Make both views** with [iw3](https://github.com/nagadomi/nunif/tree/master/iw3), shifting
   each by half. Its video inpainting model paints in what comes out from behind people.
5. **Even out the movement.** Many copies of old television lost every fifth picture, and everything that moves
   hitches six times a second. If the source has such a pattern, the missing pictures are made for both eyes with
   NVIDIA's frame generation, and repeated ones are left out. This needs an RTX 40 or 50 card.
6. **Verify** the frame count, the sound and the sync before the file appears in `output/`.

## How long it takes

On a laptop RTX 4090, at 3K per eye: depth runs at about 8 frames a second and the views at about 6.5.
A five-minute video takes about 45 minutes, and about two hours with `--upscale`. The result has 1 to 2 GB.

## On a rented machine (experimental)

> **This spends your money.** So far it has finished one full video, 5.5 minutes long. Start with something short,
> keep `--max-cost` low, and check with `boxes` afterwards that nothing is still rented.

`scripts/cloud.py` does the same on a rented GPU from [Vast.ai](https://vast.ai), which leaves your
computer free and lets several jobs run at once. It rents a machine, sends the code and your videos,
runs both apps there, brings the results to `output/` and ends the rental. Your videos sit on someone
else's computer while it runs.

It needs Vast's tool, an API key from [your account](https://cloud.vast.ai/manage-keys/), and some credit:

```bash
python -m uv tool install vastai
python -m uv tool run vastai set api-key    # asks for the key without showing it
```

```bash
python scripts/cloud.py offers                          # what fits, cheapest first; needs no key
python scripts/cloud.py run VIDEO [VIDEO ...]           # shows the machine and the cost, then asks
python scripts/cloud.py run VIDEO -- -s 3 --keep-depth  # options for 3d_anything.py go after --
python scripts/cloud.py boxes                           # what is still rented
```

`--max-cost` (default $2) is the most it spends, traffic included. The machine stops itself at that limit,
or when it has been idle and out of touch for half an hour, even if your computer is off. A stopped machine
keeps its files and still costs a little for the disk: `resume` it to go on, or `destroy` it.

A 5.5-minute 480p video took 1 hour 40 minutes on an RTX 4090 at $0.42 an hour, setup and download
included, and cost $0.75. Some machines turn out slow or broken; those are given up after a few minutes,
cost a few cents each and are avoided the next time. A longer video gets a larger disk, by estimate: nothing
longer has been run yet.

## What to expect

- The depth is a model's estimate. Glass, mirrors, smoke and screens within the scene can sit at the wrong distance.
- A caption burned into the picture floats on a small invisible card, just in front of what it covers.
  Scrolling credits aren't caught and can look uneven.
- Loose hair and fast blurs show faint edges at high strengths.
- Only SDR video.

What was compared, with numbers, is in [the research notes](docs/research.md).

## Responsible use

Only process video you have the right to use. A 3D copy of someone else's video is for private use
unless you have permission.

## Built on

- [nunif / iw3](https://github.com/nagadomi/nunif) (MIT): view synthesis and inpainting
- [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything): the `large` and `base`
  weights are CC-BY-NC-4.0, for **non-commercial use only**; `small` is Apache-2.0
- [Depth Pro](https://github.com/apple/ml-depth-pro): distances for `--real` and `vr180`, under Apple's own
  license. The same weights on Hugging Face are marked for **research use only**
- [NVIDIA's video effects](https://pypi.org/project/nvidia-vfx/) (NVIDIA's license): pictures that were missing
- [TransNetV2](https://github.com/soCzech/TransNetV2) (MIT): shot detection
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT): finds faces, without
  knowing whose they are
- [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0): caption detection
- [FFmpeg](https://ffmpeg.org): decoding, encoding and muxing

3D Anything's own code is MIT-licensed ([LICENSE](LICENSE)). Check each model's license before any
commercial use.
