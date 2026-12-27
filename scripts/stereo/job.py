"""Run one video from input to finished 3D file, resuming where an earlier run stopped."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from . import captions, depth, gpu, layout, media, meters, motion, paths, people, pixels, rim, shots, stage, views

DEPTH_HEIGHT = 1080  # taller video is decoded at this height for the depth model
LONGEST = 900  # frames per finished part, so a crash never costs much
STRENGTH = 2.5  # percent of the width between far and near
STRONGEST = 4.0  # the most a measured shot gets on a flat screen
FORMAT = 4  # raise when saved work from older code should not be reused


@dataclass(frozen=True)
class Settings:
    layout: str = "full-sbs"
    strength: float | None = None
    real: bool = False
    angle: float = 70.0
    screen: float | None = None
    people: float = 1.0
    depth: str = "auto"
    fill: bool = True
    motion: str = "even"
    quality: int = 20
    start: float = 0.0
    duration: float = 0.0

    @property
    def measured(self):
        return self.real or self.layout == "vr180"

    def describe(self):
        if self.layout == "vr180":
            return f"measured depth, up to {self.angle:g} degrees wide"
        most = self.strength if self.strength is not None else STRONGEST if self.real else STRENGTH
        screen = f", screen {self.screen:g}" if self.screen is not None else ""
        if self.real:
            return f"measured depth up to {most:g}{screen}"
        return f"strength {most:g}, people {self.people:g}{screen}"

    def parallax(self, scale, real):
        """The parallax between far and near for one shot, in percent of the width."""
        if not self.real:
            return (STRENGTH if self.strength is None else self.strength) * scale.effect
        most = STRONGEST if self.strength is None else self.strength
        return min(most, real.parallax(scale.high) - real.parallax(scale.low))


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "video"


def digest(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:10]


def identity(path):
    stat = path.stat()
    return [str(path.resolve()).lower(), stat.st_size, stat.st_mtime_ns]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def say(text):
    print(text, flush=True)


def clock(seconds):
    seconds = round(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def analyze(video):
    """Find the shots and the pattern of movement, once: the answer is kept for later runs."""
    cache = paths.WORK / "analysis" / f"{slug(video.path.stem)}-{digest(identity(video.path), FORMAT)}.json"
    if not cache.is_file():
        say("Finding shots and black bars...")
        found, steps = shots.analyze(video)
        write_json(cache, {"steps": steps, "shots": [s.to_json() for s in found]})
    kept = read_json(cache)
    return [shots.Shot.from_json(s) for s in kept["shots"]], kept["steps"]


def trim(found, first, last):
    """Keep the part of each shot between two frames."""
    kept = [(max(s.start, first), min(s.stop, last), s.box) for s in found]
    return [shots.Shot(*k) for k in kept if k[1] > k[0]]


def pieces(found):
    """Split long shots into (shot index, first frame, last frame) parts."""
    out = []
    for index, shot in enumerate(found):
        count = -(-shot.frames // LONGEST)
        edges = [shot.start + shot.frames * i // count for i in range(count + 1)]
        out += [(index, a, b) for a, b in zip(edges, edges[1:])]
    return out


def title(stem):
    """The name without the label that upscale-anything adds."""
    return re.sub(r" \(upscaled[^)]*\)$", "", stem)


def clip_label(settings):
    s = settings
    return f" {s.start:g}s+{s.duration:g}s" if s.duration else f" from {s.start:g}s" if s.start else ""


def upscale(source, settings, close_ups=False):
    """Run the sibling app on the source and return its finished file."""
    app = paths.UPSCALER / "scripts" / "upscale_anything.py"
    python = next((p for p in (paths.UPSCALER / ".venv/Scripts/python.exe", paths.UPSCALER / ".venv/bin/python")
                   if p.is_file()), None)  # fmt: skip
    if not app.is_file() or not python:
        raise media.MediaError(f"--upscale needs upscale-anything set up at {paths.UPSCALER} (or set UPSCALE_ANYTHING)")
    source = Path(source)
    if not source.is_file():
        raise media.MediaError(f"No such file: {source}")
    way = "upscaled with close-ups" if close_ups else "upscaled"
    output = paths.OUTPUT / f"{source.stem}{clip_label(settings)} ({way} 3k).mkv"
    if output.is_file() and output.stat().st_mtime > source.stat().st_mtime:
        say(f"Using the upscaled file from an earlier run: {output}")
        return output
    # Bars only make the picture smaller on the player's screen. Pictures that are missing cost less at the end.
    command = [python, app, source, "--crop", "--motion", "keep", "-o", output]
    command += ["--start", settings.start, "--duration", settings.duration] if clip_label(settings) else []
    command += ["--close-ups"] if close_ups else []
    if subprocess.run([str(c) for c in command]).returncode:
        raise media.MediaError("Upscaling failed. Run the same command again to resume.")
    return output


class Job:
    def __init__(self, source, settings, output=None):
        total_gib = gpu.setup()
        self.video, self.settings = media.probe(source), settings
        self.view = self.video.square
        self.size = layout.frame_size(settings.layout, self.view)
        if max(self.size) > layout.LARGEST:
            raise media.MediaError(
                f"{settings.layout} would be {self.size[0]}x{self.size[1]}, and the encoder stops at "
                f"{layout.LARGEST}. Use a half layout or a smaller source."
            )
        found, steps = analyze(self.video)
        total = found[-1].stop
        self.first = min(round(settings.start * self.video.rate), total)
        last = min(self.first + round(settings.duration * self.video.rate), total) if settings.duration else total
        self.shots = trim(found, self.first, last)
        if not self.shots:
            raise media.MediaError(f"--start is past the end of {self.video.path.name}")
        self.frames, self.parts = last - self.first, pieces(self.shots)
        spans = [(start, stop) for _, start, stop in self.parts]
        self.timing = motion.prepare(steps, self.video.rate, settings.motion, spans)
        self.rate = self.timing.rate(self.video.rate)
        self.ending = None, None  # the frame after the part before, and that part's last views
        self.model = depth.pick(total_gib) if settings.depth == "auto" else settings.depth
        name, source_id = slug(self.video.path.stem), identity(self.video.path)
        clip = [settings.start, settings.duration]
        # Depth has its own folder: another strength or layout can use it again.
        self.depths = paths.WORK / "depth" / f"{name}-{digest(source_id, clip, self.model, FORMAT)}"
        self.folder = paths.WORK / "jobs" / f"{name}-{digest(source_id, asdict(settings), self.model, FORMAT)}"
        self.output = Path(output) if output else self._default_output()
        if self.output.resolve() == self.video.path.resolve():
            raise media.MediaError("The output would replace the source. Choose another --output")

    def _default_output(self):
        s = self.settings
        label = clip_label(s) + (f" {round(self.rate)} fps" if s.motion == "smooth" else "")
        return paths.OUTPUT / f"{title(self.video.path.stem)}{label}{layout.LAYOUTS[s.layout].suffix}.mp4"

    def part(self, index):
        return self.folder / "parts" / f"{index:05}.mkv"

    def finished(self, index):
        return self.part(index).is_file()

    def depth_file(self, index):
        return self.depths / f"{index:05}.mkv"

    def depth_note(self, index):
        return self.depth_file(index).with_suffix(".json")

    def describe(self):
        v, s = self.video, self.settings
        bars = sum(shot.box != (0, 0, *self.view) for shot in self.shots)
        say(f"{v.path.name}: {self.view[0]}x{self.view[1]} at {float(v.rate):.3f} fps, {clock(self.frames / v.rate)}")
        say(f"  {len(self.shots)} shots, {bars} with black bars -> {self.size[0]}x{self.size[1]} {s.layout}")
        if change := self.timing.describe(v.rate):
            say(f"  {change}")
        if self.view[1] < 1400:
            say(f"  {self.view[1]} lines per eye looks soft in a headset. Try upscale-anything first, or --upscale.")

    def run(self, keep_depth=False):
        self.describe()
        write_json(self.folder / "job.json", {
            "source": str(self.video.path), "settings": asdict(self.settings), "depth": self.model,
            "output": str(self.output), "shots": [s.to_json() for s in self.shots],
        })  # fmt: skip
        self.part(0).parent.mkdir(exist_ok=True)
        done = sum(self.finished(i) for i in range(len(self.parts)))
        if done:
            say(f"  Resuming: {done} of {len(self.parts)} parts are finished")
        if done < len(self.parts):
            self.estimate()
            if self.settings.measured:
                self.measure()
            self.render()
        self.deliver()
        if not keep_depth:
            shutil.rmtree(self.depths, ignore_errors=True)
        return self.output

    def _walk(self, spans, wanted, **options):
        """Pair each wanted span with an iterator over its frames, decoding once."""
        ahead = [(index, start, stop) for index, (start, stop) in enumerate(spans) if wanted(index)]
        position, end = ahead[0][1], ahead[-1][2]
        frames = media.read_frames(self.video, first=position, frames=end - position, **options)
        try:
            for index, start, stop in ahead:
                for _ in islice(frames, start - position):
                    pass
                part = islice(frames, stop - start)
                yield index, part
                for _ in part:
                    pass
                position = stop
        finally:
            frames.close()

    def estimate(self):
        """Find the depth of every shot that doesn't have it yet."""
        import torch

        def missing(index):
            return not self.depth_note(index).is_file()

        left = sum(s.frames for i, s in enumerate(self.shots) if missing(i))
        if not left:
            say("  Using the depth from an earlier run")
            return
        self.depths.mkdir(parents=True, exist_ok=True)
        model = self.model
        while True:
            say(f"  Estimating depth with the {model} model...")
            estimator, progress = depth.Estimator(model), Progress(left)
            finders = captions.Finder(), people.Finder()
            try:
                height = min(self.view[1], DEPTH_HEIGHT)
                size = max(2, round(self.view[0] * height / self.view[1] / 2) * 2), height
                spans = [(s.start, s.stop) for s in self.shots]
                with closing(self._walk(spans, missing, size=size)) as wanted:
                    for index, part in wanted:
                        self._estimate(estimator, finders, index, part, size[1] / self.view[1], progress)
                self.model = model
                break
            except torch.OutOfMemoryError:
                model = depth.smaller(model)
                if not model:
                    raise
                say("  Out of GPU memory")
                left = sum(s.frames for i, s in enumerate(self.shots) if missing(i))
            finally:
                for finder in finders:
                    finder.close()
                del estimator
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()

    def _estimate(self, estimator, finders, index, frames, scale, progress):
        shot = self.shots[index]
        left, top, right, bottom = (round(v * scale) for v in shot.box)
        temporary = self.depth_file(index).with_suffix(".partial.mkv")
        histogram, writer, text, faces, falls = depth.Histogram(), None, [], [], []
        looks = meters.looks(shot.frames)

        def pictures():
            for number, frame in enumerate(frames):
                picture = frame[top:bottom, left:right]
                if number in looks:
                    meters.save(self.look(index, number), picture)
                yield picture

        try:
            watched = finders[0].watch(finders[1].watch(pictures(), faces), text)
            for number, codes in enumerate(estimator.run(watched)):
                if not writer:
                    writer = media.gray_writer(temporary, codes.shape[::-1], self.video.rate)
                if number % rim.STEP == 0:
                    falls.append(rim.falls(depth.decode_array(codes)))
                histogram.add(codes)
                writer.write(codes)
                progress.step()
            writer.close()
        except BaseException:
            if writer:
                writer.abort()
            raise
        if writer.frames != shot.frames:
            raise media.MediaError(f"Depth for shot {index} has {writer.frames} frames, not {shot.frames}")
        os.replace(temporary, self.depth_file(index))
        scale, size = histogram.scale(), writer.shape[::-1]
        strips = rim.settle(falls, scale)
        if any(strips):
            histogram = depth.Histogram()
            for codes in media.read_gray(self.depth_file(index), size):
                histogram.add(rim.inside(codes, strips))
            scale = histogram.scale()
        lines = captions.follow((number, boxes.result()) for number, boxes in text)
        faces = {number: found.result() for number, found in faces}
        crowd, heads = np.zeros(people.BINS), []

        def look_again():
            for number, codes in enumerate(media.read_gray(self.depth_file(index), size)):
                if number % captions.STEP == 0:
                    near = rim.flatten(scale.share(depth.decode_array(codes)), strips)
                    crowd[:] += people.count(near, faces[number])
                    heads.extend((people.bulge(near, face), face[3]) for face in faces[number])
                    yield number, near

        if lines or any(faces.values()):
            lines = captions.settle(lines, look_again())
        write_json(self.depth_note(index), {
            "size": size, **scale.to_json(), "strips": strips, "captions": [line.to_json() for line in lines],
            "people": [round(float(v), 4) for v in crowd], "bulge": round(people.middle(*zip(*heads)), 4) if heads else 0,
        })  # fmt: skip

    def look(self, index, number):
        return self.depths / f"{index:05}-{number}.jpg"

    def measure(self):
        """Find the real scale of every shot's depth."""
        import torch

        notes = {i: read_json(self.depth_note(i)) for i in range(len(self.shots))}
        left = [i for i, note in notes.items() if "real" not in note]
        if not left:
            return
        say("  Measuring distances...")
        meter = meters.Meter()
        for index in left:
            measured, steady = [], []
            for number in meters.looks(self.shots[index].frames):
                measured.append(meter.measure(meters.load(self.look(index, number))))
                [codes] = media.read_gray(self.depth_file(index), notes[index]["size"], first=number, frames=1)
                steady.append(rim.flatten(depth.decode_array(codes), notes[index].get("strips", rim.NONE)))
            real = meters.combine(measured, steady)
            write_json(self.depth_note(index), {**notes[index], "real": real.to_json()})
        del meter
        torch.cuda.empty_cache()

    def render(self):
        """Render every part that isn't finished."""
        say("  Making the two views...")
        makers = views.Views(self.settings.fill), motion.Maker()
        progress = Progress(sum(b - a for i, (_, a, b) in enumerate(self.parts) if not self.finished(i)))
        spans = [(a, b) for _, a, b in self.parts]
        with closing(makers[1]), closing(self._walk(spans, lambda i: not self.finished(i), deep=True)) as wanted:
            for index, part in wanted:
                self._render(makers, index, part, progress)

    def _render(self, makers, index, frames, progress):
        temporary = self.part(index).with_suffix(".partial.mkv")
        s, label = self.settings, layout.LAYOUTS[self.settings.layout].stereo
        writer = media.video_writer(temporary, self.size, self.rate, quality=s.quality, stereo=label)
        try:
            self._views(*makers, index, frames, writer, progress)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        wanted = self.timing.total(*self.parts[index][1:])
        if writer.frames != wanted or media.count_frames(temporary) != wanted:
            raise media.MediaError(f"Part {index} has {writer.frames} frames, not {wanted}")
        os.replace(temporary, self.part(index))

    def _views(self, maker, between, index, frames, writer, progress):
        import torch

        number, start, stop = self.parts[index]
        shot, note, s = self.shots[number], read_json(self.depth_note(number)), self.settings
        scale = depth.Scale(note["low"], note["high"])
        real = meters.Real(**note["real"]) if s.measured else None
        lines = [captions.Line(**line) for line in note["captions"]]
        strips = note.get("strips", rim.NONE)  # older depth has none
        left, top, right, bottom = shot.box
        stored = media.read_gray(self.depth_file(number), note["size"], first=start - shot.start, frames=stop - start)

        def pairs():
            for number, (frame, codes) in enumerate(zip(frames, stored, strict=True), start - shot.start):
                picture = torch.from_numpy(frame[top:bottom, left:right].copy()).cuda()
                near = scale.share(depth.decode(torch.from_numpy(codes.astype("int32")).cuda()))
                near = rim.flatten(near, strips)
                near = curve.bend(captions.flatten(near, number, lines))
                yield picture.permute(2, 0, 1).float() / 65535, near

        if s.layout == "vr180":
            angle, strength, base = stage.place(real, scale, s.angle)
            screen = 0.5  # the views move as little as possible and the stage adds the rest
            scene = stage.Stage((bottom - top, right - left), angle, base + strength * screen)
        else:
            strength, screen, scene = s.parallax(scale, real), s.screen, None
        curve = people.Curve(note["people"], 0 if s.measured else s.people, people.growth(note["bulge"], strength))
        screen = curve.screen if screen is None else screen

        def draw(*eyes):
            if scene:
                return writer.write(pixels.to_p010(scene.draw(*eyes)))
            full = []
            for eye in eyes:
                canvas = torch.zeros(3, self.view[1], self.view[0], device="cuda", dtype=eye.dtype)
                canvas[:, top:bottom, left:right] = eye
                full.append(canvas)
            writer.write(pixels.to_p010(layout.pack(s.layout, *full)))

        before = self.ending[1] if start > shot.start and start == self.ending[0] else None
        show = motion.Filler(self.timing, start, between, draw, before)

        def sink(*eyes):
            with torch.autocast("cuda", enabled=False):
                show(*eyes)
            progress.step()

        # The edges of a screen need a still frame. The stage hides them.
        maker.run(pairs(), strength=strength, screen=screen, still=not scene, sink=sink)
        self.ending = stop, show.before

    def deliver(self):
        parts = [(self.part(i), self.timing.total(start, stop)) for i, (_, start, stop) in enumerate(self.parts)]
        total = sum(frames for _, frames in parts)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_name(f".{self.output.stem}.partial{self.output.suffix}")
        s, trimmed = self.settings, self.first > 0 or self.settings.duration > 0
        media.join(
            parts, self.rate, self.folder / "parts.txt", temporary, self.video.path,
            title=title(self.video.path.stem),
            comment=f"3D Anything: {s.layout}, {s.describe()}, {self.model} depth",
            stereo=layout.LAYOUTS[s.layout].stereo,
            start=float(self.first / self.video.rate), length=float(total / self.rate) if trimmed else None,
        )  # fmt: skip
        frames = media.count_frames(temporary)
        if frames != total:
            raise media.MediaError(f"{temporary} has {frames} frames, not {total}. The parts are kept.")
        if self.video.has_audio and media.start_of(temporary, "a") > 1:
            raise media.MediaError(f"{temporary} lost the start of its audio. The parts are kept.")
        # The video is written from time zero, so anything else means the sound has slipped.
        late = media.start_of(temporary, "v")
        if late > 0.1:
            raise media.MediaError(f"The picture in {temporary} starts {late:.2f}s late. The parts are kept.")
        os.replace(temporary, self.output)
        shutil.rmtree(self.part(0).parent)
        say(f"Finished: {self.output}")


class Progress:
    def __init__(self, total):
        self.total, self.done = total, 0
        self.started = self.reported = 0.0

    def step(self):
        self.done += 1
        now = time.time()
        if self.done == 1:  # the first frame waits for models to load, which says nothing about speed
            self.started = self.reported = now
            return
        if now - self.reported < 20 and self.done != self.total:
            return
        self.reported = now
        fps = (self.done - 1) / max(now - self.started, 0.001)
        say(f"  {self.done}/{self.total} frames, {fps:.1f} fps, {clock((self.total - self.done) / fps)} left")
