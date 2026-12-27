# 3D Anything: instructions for the AI agent

Shared by every coding agent; Claude Code reads it through `CLAUDE.md`. Users read
[README.md](README.md). What was tried and measured is in [docs/research.md](docs/research.md).

## Making a video 3D for someone

1. Run `python scripts/setup.py --check`, or without `--check` on a new clone.
2. Run everything from the repo root with `.venv`'s Python.
3. Ask or work out what they will watch on: a headset wants `full-sbs`, a 3D TV `half-sbs`.
4. If the source is under about 1400 lines, use `--upscale` (needs `upscale-anything` set up in
   the folder next to this one, or `UPSCALE_ANYTHING` pointing to it).
5. Do ten seconds first, with people in front of a background. You can't see 3D, so check it this way:
   - Look at each half of a frame. Edges of people, hair and thin objects should be clean.
   - Near things must sit further **right in the left half** than in the right half. If not, the eyes are swapped.
   - Letters in captions should be whole in both halves.
   - Overlay the halves (`-l anaglyph` does it): fringes should be widest far away and near zero on faces.
   Ask the user to try the clip in their headset before a long run. Comfort is theirs to judge.
6. Give the time estimate: frames / 8 + frames / 6 seconds, plus frames / 2 with `--upscale`. Run it
   in the background and read its progress lines. Rerunning the same command resumes.
7. Report the output path, and that the end of the file name tells the player it is 3D.

### On a rented machine

`scripts/cloud.py run` (see the README). Renting spends the user's money and puts their video on a stranger's
computer: show them the machine, its price, the estimate and the limit, and get a yes before `--yes`. They set
the API key themselves. Never ask for it, read it or print it, and never print a whole answer from Vast: it can
hold a machine's key. Afterwards run `boxes`, and tell them if anything is still rented. Leave machines without
this app's label alone.

Never write over or delete the source. `work/` holds unfinished parts and can be deleted when
no job is running.

## Changing the code

- `scripts/stereo/`: `cli` parses, `job` runs one video in two passes, `shots` finds cuts and bars,
  `depth` runs the depth model, `meters` ties it to real distances, `stage` draws VR180, `captions` keeps
  lettering in one piece, `rim` keeps strips at the edge of the picture from standing out, `people` gives depth to
  people, `views` makes and fills both eyes, `motion` finds missing and repeated pictures and evens the movement out,
  `layout` packs the eyes, `media` is everything ffmpeg.
- Shots, parts and depth all count the source's frames. Only `motion.Filler`, right before the encoder, knows that the
  finished video can have more or fewer.
- `cloud.py` rents a machine and drives it over SSH. `cloud_guard.sh` is that machine's startup script and
  stops it when it is left alone, `cloud_box.sh` does the work there. Vast's tool reports refusals with exit
  code 0, so check what it says, and never take a failed lookup for "nothing is rented".
- `media.py`, `gpu.py`, `motion.py`, `pixels.py` and `shots.py` have near twins in upscale-anything. Carry fixes across.
- `vendor/nunif` is a pinned submodule. Don't edit it. iw3 is used as a library, not through its command line.
- Raise `FORMAT` in `job.py` when saved depth or finished parts from older code must not be reused.
- **Watch for GPU memory spill.** On Windows a full card borrows system RAM without an error and
  runs ten times slower at half the power draw. `gpu.py` caps the process so it fails instead.
- After changing color or timing, render a clip with `-s 0 --fast --motion keep` and compare one half with the
  source, inside the black borders: every frame should score above 45 dB PSNR.
- Before finishing a change: `uvx ruff format`, `uvx ruff check`, and
  `python -m unittest discover -s tests`. The tests need no GPU. Then render a few seconds and look at it.
- Keep titles, names and descriptions of real videos out of code, docs and commit messages.
