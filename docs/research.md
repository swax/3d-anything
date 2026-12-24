# What was tried

Everything ran on a laptop RTX 4090 (16 GB, 135 W) under Windows, in December 2026, on clips upscaled
to 2880x1620 and 2160x1620: a brightly lit HD scene with two people, a dark five-person scene from
480-line video, and 1970s tape with black bars.

## Depth models

Speed is for 16:9 at 518 lines. *Jitter* is how much depth shakes from frame to frame where the
picture doesn't change, in percent of the depth range, on the two-person and five-person clips.

| Model | Speed | Peak GPU memory | Jitter | License |
|---|---|---|---|---|
| Video Depth Anything Large | 9 fps | 8.0 GB | **0.16, 0.22** | CC-BY-NC-4.0 |
| Video Depth Anything Base | 25 fps | 3.9 GB | 0.19, 0.25 | CC-BY-NC-4.0 |
| Video Depth Anything Small | 47 fps | 2.2 GB | 0.21, 0.27 | Apache-2.0 |
| Depth Anything 3 Mono Large | 15 fps | 2.5 GB | 0.50, 0.40 | Apache-2.0 |

All four draw good outlines. The one that takes single images shakes twice as much, which shows in 3D as
shimmering walls, so the video models won. Large also separated overlapping people best.

- **Thin black borders ruin a shot.** Every model reads a few black pixels at the side as the nearest
  object, which squeezes everything else into the back. `shots.py` finds them and `job.py` leaves them out.
- **Scaling.** Each shot uses one range (its 1st to 99.5th percentile). A running range makes depth pulse
  whenever something passes the camera.
- **Flat pictures.** The raw output shows how deep a shot is: far divided by near was 0.57 for a window filling the
  frame, and 0.05 to 0.13 for ordinary rooms. Above 0.3, parallax shrinks in proportion.

## Captions

Depth models see a caption as part of whatever is behind it. Over a table edge, half a word went to the
table and half to the far wall, and the letters tore apart. `captions.py` looks for text every 8
frames on the CPU (0.2 to 0.3 s a look, alongside the GPU) and gives a line one distance when it

- stays in place for three looks (boxes overlap by 85%) and is no taller than a quarter of the picture, and
- has depth that strays from its best-fitting flat surface by more than 12% of the range. Real captions
  measured 48 to 87%; lettering printed on a tilted box measured 1%, though its plain spread was 13%.

## Second-eye methods

All from iw3, at 2880x1620 per eye and 2.5% parallax.

| Method | Speed | Verdict |
|---|---|---|
| `row_flow_v3` | 33 fps | Smooth, but bends lines that pass behind people |
| `mlbw_l2` | 39 fps | The same, with cleaner edges. Used by `--fast`. |
| `forward_fill` | 18 fps | Smears and combing beside people |
| `forward_inpaint` | 3.8 fps | Lines continue correctly; edges slightly ragged |
| `monobw_inpaint` | 4.3 fps | Close to the next one |
| `mlbw_l2_inpaint` | 4.2 fps | Lines continue correctly, cleanest edges. **Default.** |

The app runs the last one with its own loop: two frames of overlap on each side of a 12-frame window
instead of three, and only on the part of the frame that has holes. That gives about 5 fps. In 384-pixel tiles on the
model's 64-pixel grid it matches a full-frame run to 0.1 of 255, which is the fallback when memory runs out.

Not run: M2SVid paints holes with a diffusion model, but works at 512x512 and about a dozen frames at
a time. StereoPilot makes 832x480 and needs about 23 GB.

## Parallax

The default puts the farthest point 1.5% of the width behind the screen and the nearest 1% in front.
Measured by matching the two halves of finished files: 1.24 to 1.47% behind, 0.55 to 0.84% in front.
Parallax fades to zero at the sides of the picture, where only one eye could see past the edge.

## Real distances

Video Depth Anything has no unit, so `--real` and `vr180` need a second model that measures. To test one without
a tape measure, use faces: adults' eyes are about 63 mm apart, so a model's distance and lens say how large
a face should be. On 40 roughly frontal faces, from close-ups to wide shots of a group:

| Model | Size of faces, 1 = real | 10th to 90th percentile | Peak GPU memory | License |
|---|---|---|---|---|
| Depth Pro | **0.90** | **0.82 to 1.05** | 3.7 GB | Apple's own |
| MoGe-2 Large | 1.16 | 0.84 to 1.86 | 2.2 GB | CC-BY-NC-SA-4.0 |

MoGe-2 took nearly every shot for a 45 to 65 degree lens. Depth Pro found the long lenses, stayed close
to the same answer through a shot, and saw that printed faces were small ones. MoGe-3 was not run: it adds
fine detail, which isn't what is missing here.

- **What is measured.** Depth Pro's raw output is focal length over distance. Times 63 mm, that *is* the
  parallax two eyes at the camera would see, in picture widths, so its guess about the lens cancels out.
- **Steadiness.** It shakes, so it only looks at five frames a shot. One straight line then turns the steady depth
  into its scale. The typical point is 1 to 6% off that line.
- **True parallax is often larger than the default 2.5%.** Four shots in a row, with their distances: a
  whole room 2.0% (1.8 to 4.8 m), one person from nearby 7.4% (0.7 to 3.2 m), a close-up through a long lens
  8.0% (1.9 to 6.3 m) and a group 3.1% (1.6 to 4.7 m). A flat 3D screen can't show 8%: the background would
  make the eyes turn outward. That is why `--real` stops at 4%.

## A stage instead of a screen

In VR180 each pixel is a direction, so the most distant point can sit at infinity and all parallax pulls the eyes
inward, as in life. `stage.py` gives every point its true parallax, up to 6% between far and near.
At 6% the views still had clean hair and fingers, with a faint blur beside dark hair.

- Showing a shot wider than its lens saw it keeps people life-size but brings them nearer by the same factor. A
  close-up 70 degrees wide would stand at half a meter, so `place` narrows the picture until the subject is a
  meter away, down to 45 degrees, and never lets anything come nearer than 0.6 m.
- 8192x4096 gives 23 pixels per degree, about what current headsets show.

Not available yet: **Splatialize** (December 2026) turns video into a scene that lets the head move by some tens of
centimeters, but no code is out. Filling the surroundings with a painted continuation of the set was not tried.
