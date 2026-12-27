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

- **Black borders ruin a shot.** Every model reads a few black pixels at the side as the nearest
  object, which squeezes everything else into the back. `shots.py` finds them and `job.py` leaves them out. With four
  black pixels left in, a quarter of one video's shots used less than three quarters of their depth.
- **So do narrow strips that aren't quite black.** After its bars were cropped, one recording from old tape still
  had 1 to 4 dark columns at each side (of the 770 in the depth), and one shot had a tinted strip of 14. They typically
  stood out by half of the scene's depth, and 6 of the 34 shots had only 37 to 83% of the range left for the scene
  itself. The depth gives them away: the outermost columns fall off sharply, at the same place all through the shot. In
  another video with clean sides, the typical row never fell off there by more than 0.6% of the full effect. `rim.py`
  calls it a strip if three quarters of a side fall off by more than 5%, gives it the depth of what is beside it, and
  scales the shot without it. It found one at 65 of the 68 sides in the first video, none in the second, and one narrow
  strip in short clips from 20 others. With half of a side as the limit, a door post near the camera counted as well.
- **What strips cost in the views.** With depth spread evenly, the 6 shots gained 21 to 172% without them. The default
  share for people had made up for much of the loss: with it, one shot gained 57% and the others 10 to 21%.
- **Bars are easy to miss.** Out of 72 videos copied from a video site, 24 had them. In 17 of those, the site's end card
  slides in over the last scene, and no cut was found there, so that shot seemed to have no bars. In 4 of the 17 the
  bars stayed in for the whole video, up to seven minutes of it. Dark scenery beside the bars hides them too. So
  `shots.py` looks second by second, not shot by shot, and starts with nearly pure black, which scenery rarely is.
  Four more videos had bars in single shots only, such as old photos. All in all, black sides within the picture
  went from 23 minutes to 3, out of 5 hours. What is left is mostly titles on black.
- **Scaling.** Each shot uses one range (its 1st to 99.5th percentile). A running range makes depth pulse
  whenever something passes the camera.
- **Flat pictures.** The raw output shows how deep a shot is: far divided by near was 0.57 for a window filling the
  frame, and 0.05 to 0.13 for ordinary rooms. Above 0.3, parallax shrinks in proportion.
- **Growing near things.** `views.py` lets iw3 grow them by two pixels, which drags a strip of background along: next to
  an outline, 18% of the pixels move with the wrong side instead of 9%. Without it, torn remains of people stay behind
  in the background, and that looks far worse.

### Depth Pro 2

[Depth Pro 2](https://machinelearning.apple.com/research/depth-pro-2-monocular) (November 2026) measures real distances
through a whole video, so it could have replaced this model and the one for `--real`. It replaced neither. Its two
smaller sizes ran at 736 lines on 15 shots, from 1970s tape to HD. *Pulse* is how much everything that stands still
moves together, in percent of the depth range. *Wrong side* is the share of pixels next to an outline whose depth
doesn't match their color, judged only where the two sides have clearly different colors.

| | Speed | Peak GPU memory | Jitter | Pulse | Wrong side |
|---|---|---|---|---|---|
| Video Depth Anything Large | 9 fps | 8.0 GB | **0.16** | **0.18** | 9.0% |
| Video Depth Anything Small | 47 fps | 2.2 GB | 0.20 | 0.32 | 8.1% |
| Depth Pro 2 Base, as published | 7.8 fps | 2.8 GB | 0.36 | 1.64 | 7.4% |
| Depth Pro 2 Base, scales matched | 7.8 fps | 2.8 GB | 0.29 | 0.56 | 7.4% |
| Depth Pro 2 Small, scales matched | 16 fps | 1.4 GB | 0.36 | 0.68 | **6.9%** |

- **It jumps.** The published code works in clips of 16 pictures and fades each into the next over 4, but doesn't match
  their scales. About twice a second the whole room moved, in most shots by up to 5% of its depth. One straight line per
  clip, fitted to the pictures it shares with the last one, takes most of that away. The network doesn't know the order
  of its pictures, so every clip can also carry the same four pictures from all over the shot. With Small, that held the
  whole picture a little steadier (0.60 instead of 0.68), but single places shook more (0.43 instead of 0.36).
- **It drifts.** In a scene filmed by a camera that stood still, Base let a dark desk in the foreground slide back by
  about half the depth of the room within four seconds, with and without the matching. Video Depth Anything kept it in
  place, and so did Small.
- **Its better outlines don't show.** In the finished views, even the places chosen as the worst of either model look
  the same. More lines don't help Video Depth Anything: at 700, it was wrong as often as at 518.
- **Each has mistakes of its own.** Video Depth Anything let a fast, blurred head fade into the background. Depth Pro 2
  lost dark trousers in front of a dark wall.
- **The larger sizes are too slow.** At 544 lines, Large runs at 7.5 fps and Huge at 4.1, measured with random weights.
- **Finished video misleads.** Matching the left view with the right one to see how steady a scene is slips by a whole
  step on repeating patterns such as wall tiles. The stored depth has the truth.

## Cardboard people

A head should bulge by a known amount. Eyes 63 mm apart, on a screen 60 degrees wide, see a head that fills a tenth of
the width with a parallax of 0.1% of the width between its nearest point and its sides. *Roundness* is the measured
bulge divided by that: 1 is a real head, 0 a cut-out.

With depth spread evenly, people came out at about half of what they should have. The rest went to the air between
them and the wall. Close-ups also sat well in front of the screen and wide shots behind it, so eyes had to refocus at
every cut. `people.py` finds faces, takes everything around them at the same distance as their bodies, and makes depth
steep there and gentle elsewhere. The parallax between far and near stays the same.

It also measures the bulge of every face in the depth map, and stops where heads are round. Without that, close-ups of
one person came out up to 1.9 times rounder than real. In the medians of three videos, with the small depth model:

| | Roundness, small faces | Roundness, large faces | Main face moves at a cut, % of the width |
|---|---|---|---|
| Video 1, before | 0.55 | 0.60 | 0.43 |
| Video 1, after | **0.82** | **0.85** | **0.33** |
| Video 2, before | 0.49 | 0.49 | 0.61 |
| Video 2, after | **0.81** | **0.69** | **0.48** |
| Video 3, before | 0.80 | 0.49 | 0.54 |
| Video 3, after | **0.96** | **0.70** | **0.38** |

The same in finished films, by matching the two views at 50 moments of one video, with the default model: from
0.48 to **0.84** for small faces and from 0.51 to **0.85** for large ones. Nine out of ten large faces stay below 1.03.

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
instead of three, and only on the part of the frame that has holes. That gives about 6.5 fps over a whole film. In
384-pixel tiles on the model's 64-pixel grid it matches a full-frame run to 0.1 of 255, which is the fallback when
memory runs out.

- **Speed.** Frames used to travel between processor and GPU as 32-bit numbers, and the GPU waited for them. As
  16-bit numbers, a whole film went from 4.4 to 6.5 fps, with the same picture. Filling one box around each hole
  instead of one around them all was slower, because every call of the model costs 50 ms before it does anything.
- **Idle threads.** PyTorch's processor threads spin for 0.2 seconds after every bit of work, which kept six to ten
  cores busy with nothing. `OMP_WAIT_POLICY=PASSIVE` stops that, and depth came out about 15% faster.
- **Sampling.** iw3 reads the picture between its pixels with bilinear interpolation, which kept 88% of the finest
  detail in a direct test. Bicubic keeps 94%, Lanczos 95%, without ringing. `views.py` replaces it with bicubic.

Not run: M2SVid paints holes with a diffusion model, but works at 512x512 and about a dozen frames at
a time. StereoPilot makes 832x480 and needs about 23 GB.

## Parallax

By default, far and near are 2.5% of the width apart. The farthest point is 1.05 to 1.5% behind the screen, depending on
where people are, and the nearest 1 to 1.45% in front. Measured by matching the two halves of a finished film at 50
moments: 1.36% behind and 0.93% in front, in the median. Parallax fades to zero at the sides of the picture, where only
one eye could see past the edge.

## Movement

Many copies of live television lost every fifth picture, and film often has every fifth one twice. How `motion.py`
finds that, and how good the pictures are that it makes, is in the [research notes of Upscale
Anything](https://github.com/swax/upscale-anything/blob/main/docs/research.md#movement). In 3D each eye's picture is
made on its own, so the two could disagree about depth. They hardly do: in what moves, the depth of a made picture was
0.7 and 1.4 pixels off the real one (two films, more than 2100 pixels wide), and it changes by 0.8 pixels from one
real picture to the next.

## Encoding

On its own, NVIDIA's encoder stays below the limit of the format's basic tier, which is 25 Mbit/s at 4320x1620, and
`--quality` changes nothing above that. The app now allows 100 Mbit/s, the limit of the next tier. The format's level
stays the same, so players need nothing new. Compared with frames that were never encoded, at the default quality:

| | Limit of 25 | Limit of 100 |
|---|---|---|
| Busiest wide shot | 23.7 Mbit/s, 39.9 dB, 85% of the finest detail | **58.2 Mbit/s, 43.3 dB, 91%** |
| Calmer wide shot | 23.0 Mbit/s, 45.6 dB, 91% | **41.2 Mbit/s, 48.3 dB, 95%** |
| Three people | 22.1 Mbit/s, 50.9 dB, 90% | **25.9 Mbit/s, 51.2 dB, 91%** |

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

[Depth Pro 2](#depth-pro-2) took the same test later, the way `--real` works: five looks at each of the 44 shots of one
video, with 224 faces.

| Model | Size of faces | 10th to 90th percentile | Loading | A shot | Peak GPU memory | Download |
|---|---|---|---|---|---|---|
| Depth Pro | 1.00 | 0.89 to 1.18 | 33 s | 2.3 s | 3.7 GB | 1.9 GB |
| Depth Pro 2 Small | 1.00 | 0.91 to 1.17 | 13 s | **0.26 s** | **0.5 GB** | **97 MB** |
| Depth Pro 2 Base | 1.02 | 0.92 to 1.19 | | 0.37 s | 1.0 GB | 386 MB |

Small is as accurate and would save two minutes on such a video. But its weights are for research only, and Apple also
offers those of Depth Pro under a license that allows more. So Depth Pro stays.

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
